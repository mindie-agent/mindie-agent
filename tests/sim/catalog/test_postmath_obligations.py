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

from dataclasses import replace
from typing import cast

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.cache_pools import evaluate_hybrid_pool_receipt
from mindie_agent.sim.catalog.draft_weights import draft_terms, require_model_quant
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.ops import barrier_op, gemm_op
from mindie_agent.sim.catalog.parameter_obligations import parameter_consumer_roles
from mindie_agent.sim.catalog.weights import stage_weight_decomposition
from mindie_agent.sim.hub.lowering import logical_nodes
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    PortName,
    SymbolName,
    domain_id_text,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.cache import _COMPONENT_POOL_MAP
from mindie_agent.sim.prediction.frontend.body import _scope
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.frontend.moe_fusion import FUSED_MC2_SHARED_MODE, make_op
from mindie_agent.sim.prediction.frontend.ports import project_rank_reshard_actions
from mindie_agent.sim.prediction.frontend.speculation import _build_draft_model
from mindie_agent.sim.prediction.sharding.local_tp import lower_local_projection_tp_cohort
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import (
    ModelingError,
    _elem_bits_for_dtype,
    _normalize_dtype,
    dtype_bytes,
)
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

_GLM = "glm-5.3-flash"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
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
    dcp = ParallelSpec(tp=2, cp=cp, dcp=2)
    replicated = stage_weight_decomposition(model, dcp, dcp_q_replicate=True)
    assert replicated[0]["total_bytes"] > stage_weight_decomposition(model, dcp)[0]["total_bytes"]
    moe = load_model("deepseek-v3.2")
    shared = stage_weight_decomposition(moe, dcp, enable_shared_expert_dp=True)
    assert shared[0]["total_bytes"] > stage_weight_decomposition(moe, dcp)[0]["total_bytes"]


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


@pytest.mark.parametrize("absorbed", [False, True])
def test_prolog_claims_only_declared_input_norm(absorbed: bool) -> None:
    norm = TensorGeometry(PortName("input_norm_weight"), shape=Slot.of((64,)))
    attention = AttentionKernelSpec(
        variant="mla_prolog", query_tokens=1,
        prolog=Slot.of(MlaPrologParams(64, 32, 32, 16, 16)),
    )
    pre_norm = barrier_op(
        op_id="draft0.s0.l0.norm1", deps=(), stage=0, layer=0, requests=("r",),
        phase="draft", recipe="test_input", shape=(1, 64),
    )
    prolog = barrier_op(
        op_id="draft0.s0.l0.mla_prolog_v3", deps=() if absorbed else (pre_norm.op_id,),
        stage=0, layer=0, requests=("r",), phase="draft", recipe="draft_context_mla_prolog_v3",
        shape=(1, 64),
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_contract=Slot.of(NativeAttentionContract(
                SymbolName("MlaPrologV3"), attention,
            ))),
            lowering=OpLoweringContract(native_call=Slot.of(NativeCallDeclaration(
                inputs=(norm,) if absorbed else (),
            ))),
        ),
    )
    source = (prolog,) if absorbed else (pre_norm, prolog)
    nodes = tuple(logical_nodes(_scope(source, "attention"), "decode", _CACHE))
    assert set(parameter_consumer_roles(nodes[-1])) >= _PROLOG_WEIGHTS
    assert tuple(node.op_id for node in nodes if "input_norm" in parameter_consumer_roles(node)) == (
        prolog.op_id if absorbed else pre_norm.op_id,
    )


@pytest.mark.parametrize(("shared_inter", "absorbed"), [(0, False), (8, False), (8, True)])
def test_megamoe_claims_shared_parameters_only_for_absorbed_branch(shared_inter: int, absorbed: bool) -> None:
    fused = make_op(
        op_id="s0.l0.join" if absorbed else "s0.l0.unpack", layer=0,
        tokens=1, hidden=64, moe_inter=32, top_k=2, routed_rows=2,
        w13_bytes=2048, w2_bytes=1024, enable_fused_mc2=FUSED_MC2_SHARED_MODE,
        shared_inter=shared_inter, shared_w13_bytes=512, shared_w2_bytes=256,
    )
    sources = [fused]
    shared_up, shared_down = "s0.l0.shared.gate_up", "s0.l0.shared.down"
    if not absorbed:
        quant = require_model_quant(load_model(_GLM))
        sources.extend((
            gemm_op(op_id=shared_up, deps=(), stage=0, layer=0, requests=(),
                    m=1, n=16, k=64, quant=quant, category="shared_expert", phase="decode"),
            gemm_op(op_id=shared_down, deps=(shared_up,), stage=0, layer=0, requests=(),
                    m=1, n=64, k=8, quant=quant, category="shared_expert", phase="decode"),
        ))
    nodes = tuple(logical_nodes(_scope(sources, "ffn"), "decode", _CACHE))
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


@pytest.mark.parametrize(("sku", "scoped"), [(_A3, False), (_A5, True)])
@pytest.mark.parametrize("row_counts", [(3, 1), (3, 0), (0, 0)])
def test_logits_witness_conserves_target_and_shared_draft_exits(
    sku: str, scoped: bool, row_counts: tuple[int, int],
) -> None:
    case = compose_case(_GLM, sku, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 2, "tp": 2, "ep": 4, "quant": "bf16",
        "graph_capture_mode": "none", "va_recommended": False,
    })
    auxiliary = case.model.auxiliary.value
    draft = replace(auxiliary.mtp.value, vocab_size=257)
    model = replace(case.model, vocab_size=draft.vocab_size, auxiliary=Slot.of(replace(auxiliary, mtp=Slot.of(draft))))
    parallel = case.runtime.parallel
    if not scoped:
        parallel = replace(parallel, linear_sharding=LinearShardingPlan((("logits", 2),)))
    metadata = (*case.runtime.metadata, ("lmhead_tensor_parallel_size", 2)) if scoped else case.runtime.metadata
    runtime = replace(case.runtime, parallel=parallel, metadata=metadata)
    assert draft.target_shared_lm_head
    assert any(term.category == "target_alias_lm_head" for term in draft_terms(draft, model))
    draft_model, _ = _build_draft_model(
        model, draft, tuple(draft.layer_plans), runtime, case.machine, external_context=False,
    )
    frontend = Frontend()
    graphs: dict[int, tuple[OpSpec, ...]] = {}
    for replica, rows in enumerate(row_counts):
        views = (
            RequestView(f"r{replica}", max(1, rows), 128, bool(rows), "decode"),
            RequestView(f"pad{replica}", 1, 128, True, "decode", padding=True),
        )
        target_ops, _ = frontend.logits(
            model, runtime, views, "hidden", normalized=True, sample=False, vocab_padding_size=64,
        )
        draft_ops, draft_ready = frontend.logits(
            draft_model, runtime, views, "draft_hidden", prefix="draft0.", mode="draft",
            normalized=True, sample=False, vocab_padding_size=64,
        )
        assert (draft_ready == "draft_hidden") is (rows == 0)
        graphs[replica] = (*target_ops, *draft_ops)
    lowered = lower_local_projection_tp_cohort(graphs, model=model, runtime=runtime, machine=case.machine)
    padded = max(row_counts)
    gathered = 2 * padded
    for replica, rows in enumerate(row_counts):
        ops = lowered[replica]
        assert all(op.family != "sampling" for op in ops)
        by_id = {op.op_id: op for op in ops}
        exits = tuple(op for op in ops if op.ports.component_exit.value_or(False))
        assert len(exits) == 2
        actions = project_rank_reshard_actions(ops, parallel=runtime.parallel)
        nodes = tuple(logical_nodes(ops, "decode", _CACHE))
        nodes_by_id = {node.op_id: node for node in nodes}
        for source, active_model, role in zip(exits, (model, draft_model), ("logits", "draft_logits"), strict=True):
            head = by_id[source.deps[0]]
            gather = by_id[head.deps[0]]
            hidden, vocab = active_model.hidden_size, active_model.vocab_size
            storage_vocab = source.local_shape[-1]
            assert storage_vocab == 320 > vocab
            assert (gather.family, head.family, source.family) == ("allgather", "logits", "alltoall")
            assert (gather.local_shape, head.local_shape, source.local_shape) == (
                (gathered, hidden), (gathered, storage_vocab // 2, hidden), (padded, storage_vocab),
            )
            assert gather.ports.input_shape.value == (padded, hidden)
            assert nodes_by_id[gather.op_id].logical_inputs[0].shape == (padded, hidden)
            assert nodes_by_id[head.op_id].logical_outputs[0].shape == (gathered, storage_vocab // 2)
            assert nodes_by_id[source.op_id].logical_inputs[0].shape == (gathered, storage_vocab // 2)
            if scoped and rows == padded:
                assert not source.ports.input_shape.present
                assert source.ports.tensor_inputs[0].shape.value == (gathered, storage_vocab // 2)
            else:
                assert source.ports.input_shape.value == (gathered, storage_vocab // 2)
            assert source.link_bytes == padded * (storage_vocab // 2) * dtype_bytes(source.dtype)
            assert actions[source.op_id].directional_bytes_per_rank == source.link_bytes
            assert source.ports.primary_output.value.value == "logits"
            assert source.ports.source_views == source.ports.tensor_outputs
            assert source.ports.output_layout == source.ports.tensor_outputs[0].layout
            assert not source.ports.published_call_output.present
            assert domain_id_text(source.execution.lowering.linear_role) == role
            value, = produced_values(source)
            assert value["logical_shape"] == [rows, vocab]
            assert value["storage_shape"] == [padded, storage_vocab]
            assert value["layout"]["strides"] == (storage_vocab, 1)
            assert value["layout"]["offset"] == 0
            assert value["bytes"] == rows * vocab * dtype_bytes(source.dtype)
        assert [(node.role, node.logical_outputs[0].shape) for node in nodes if node.is_component_exit] == [
            ("decode", (rows, model.vocab_size)), ("draft", (rows, draft_model.vocab_size)),
        ]


def test_standard_tp_retains_logits_allgather() -> None:
    case = compose_case("qwen3-32b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "quant": "bf16",
    })
    view = RequestView("r", 1, 128, True, "decode")
    ops, last = Frontend().logits(case.model, case.runtime, (view,), "hidden", normalized=True, sample=False)
    head, gather = ops
    assert last == gather.op_id == "logits_gather"
    assert gather.family == "allgather" and gather.deps == (head.op_id,)
    assert gather.sharding.group_axis.value.value == "tp"
    assert not head.ports.component_exit.present and gather.ports.component_exit.value


def test_c8_mla_128k_mtp_component_conservation() -> None:
    case = compose_case(_GLM, _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4, "quant": "w8a8",
        "kv_cache_dtype": "int8", "spec_method": "mtp", "mtp_proposal_tokens": 1,
        "prompt_tokens": _CONTEXT_128K - 16, "output_tokens": 16, "max_model_len": _CONTEXT_128K,
    })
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
        group_payload_b=0, group_meta_b=0, cohort_alloc={}, cohort_valid={},
        hybrid_b=plain_receipt, hybrid_1=None, rank_base_per_req_b=0, c8_static_b=c8_static,
        hbm_ratio=1.0, proj_staging_b=0, pool_map=_COMPONENT_POOL_MAP,
    )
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
