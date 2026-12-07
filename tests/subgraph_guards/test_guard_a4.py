# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A4 catalog, layout, and rank-local lowering contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache_format import resolve_layer_cache_abis
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms
from mindie_agent.sim.catalog.weights import engram_weight_terms, stage_weight_decomposition
from mindie_agent.sim.prediction.frontend.moe_transport_config import _transport_format
from mindie_agent.sim.prediction.graph_analysis import analysis_view
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.operators.attention.leaf import SFA_V1_ABI, AttentionContract
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.stacks.vllm_ascend import draft_invocation_count_for_method

DT = "Ascend950DT_9582"
LEGACY_SKUS = ("Ascend910B4-1", "Ascend910_9362", "Ascend910_9382")
SKUS = (*LEGACY_SKUS, DT, "Ascend950DT_9581", "Ascend950PR_9579", "Ascend950PR_958b")
DATA = Path(__file__).resolve().parents[2] / "mindie_agent" / "sim" / "_data"
MODELS = (
    ("deepseek-v3.2", 61, 256, 8, 2048, "mtp", 1),
    ("deepseek-v3.2-prune-3l", 3, 64, 8, 0, "none", 1),
    ("deepseek-v4-flash-0731", 43, 256, 6, 512, "dspark", 5),
    ("deepseek-v4-pro-0813", 61, 384, 6, 1024, "dspark", 3),
    ("deepseek-v4.1-flash", 40, 384, 6, 512, "dspark", 3),
    ("deepseek-v4-10t", 61, 384, 6, 1024, "dspark", 3),
    ("glm-5.2", 78, 256, 8, 2048, "mtp", 1),
    ("glm-5.3", 78, 256, 8, 2048, "mtp", 1),
    ("glm-5.3-flash", 45, 288, 8, 2048, "mtp", 6),
)
CHECKPOINTS = (
    ("deepseek-v3.2", "Eco-Tech/DeepSeek-V3.2-Exp-w4a8-mtp-QuaRot", "int8", "int4", "bf16", "bf16"),
    ("deepseek-v3.2", "Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot", "int8", "int8", "bf16", "bf16"),
    ("deepseek-v4-flash-0731", "Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp", "int8", "int8", "bf16", "bf16"),
    ("deepseek-v4-pro-0813", "Eco-Tech/DeepSeek-V4-Pro-0813-w4a8", "int8", "int4", "bf16", "bf16"),
    ("deepseek-v4.1-flash", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8", "int8", "int4", "bf16", "bf16"),
    ("glm-5.2", "Eco-Tech/GLM-5.2-w4a4c8-mxfp4", "fp8_e4m3", "mxfp4", "fp8_e4m3", "fp8_e4m3"),
    ("glm-5.2", "Eco-Tech/GLM-5.2-w4a8c8", "int8", "int4", "bf16", "int8"),
    ("glm-5.2", "Eco-Tech/GLM-5.2-w8a8c8", "int8", "int8", "int8", "int8"),
    ("glm-5.3-flash", "Eco-Tech/GLM-5.3-Flash-w8a8", "int8", "int8", "bf16", "bf16"),
    ("glm-5.3-flash", "Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8", "fp8_e4m3", "fp8_e4m3", "bf16", "bf16"),
    ("glm-5.3", "Eco-Tech/GLM-5.3-W8A8C8-mxfp8", "fp8_e4m3", "fp8_e4m3", "fp8_e4m3", "fp8_e4m3"),
    ("glm-5.3", "Eco-Tech/GLM-5.3-w8a8c8", "int8", "int8", "int8", "int8"),
    ("deepseek-v4-flash-0731", "deepseek-ai/DeepSeek-V4-Flash-0731", "fp8_e4m3", "mxfp4", "bf16", "bf16"),
    ("deepseek-v4-pro-0813", "deepseek-ai/DeepSeek-V4-Pro-0813", "fp8_e4m3", "mxfp4", "bf16", "bf16"),
    ("deepseek-v4.1-flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "fp8_e4m3", "mxfp4", "bf16", "bf16"),
)
TOPOLOGIES = ((8, 1, 8), (16, 1, 16), (4, 2, 8), (2, 4, 8))
SPEC_REGIMES = ((3, 2.0), (7, 4.0))
DSPARK_TARGETS = {
    "deepseek-v4-flash-0731": (40, 41, 42),
    "deepseek-v4-pro-0813": (58, 59, 60),
    "deepseek-v4.1-flash": (37, 38, 39),
    "deepseek-v4-10t": (58, 59, 60),
}


@pytest.mark.parametrize("name,layers,experts,top_k,index_topk,method,limit", MODELS)
def test_model_catalog_and_attention_graph(name, layers, experts, top_k, index_topk, method, limit):
    raw = sim.compose_case(name, hardware=DT, tp=2, ep=2)
    model = sim.parse_case(raw).model
    assert len(model.layer_plans) == layers
    assert {(p.num_experts, p.top_k) for p in model.layer_plans if p.ffn == "moe"} == {(experts, top_k)}
    assert max(p.index_topk for p in model.layer_plans) == index_topk
    ops = sim.target_operators(raw, phase="decode", tokens=1, context=4096, scope="model", layer_limit=limit)
    assert any(op.family == "attention" for op in ops)
    assert any(op.family == "indexer" for op in ops) == bool(index_topk)
    if method == "dspark":
        assert {p.o_lora_rank for p in model.layer_plans} == {1024}
        assert {p.window for p in model.layer_plans} == {128}
        if name != "deepseek-v4.1-flash":
            assert [p.index for p in model.layer_plans if p.router_mode == "hash"] == [0, 1, 2]
    if name == "glm-5.3-flash":
        assert {p.attention for p in model.layer_plans} == {"kda", "mla"}
        assert any("kda" in op.recipe for op in ops)


@pytest.mark.parametrize("name,repo,attention,expert,kv,index", CHECKPOINTS)
def test_curated_checkpoint_roles_and_residency(name, repo, attention, expert, kv, index):
    checkpoint = lookup_curated_checkpoint(repo)
    assert checkpoint is not None
    quant = quant_spec_from_checkpoint_map(checkpoint)
    assert (quant.format_for("mla"), quant.format_for("routed_expert"), quant.kv_dtype, quant.index_dtype) == (
        attention, expert, kv, index,
    )
    case = sim.parse_case(sim.compose_case(name, hardware=DT, tp=2, ep=2, quant=quant))
    assert case.model.quant.format_for("mla") == attention
    assert case.model.quant.format_for("routed_expert") == expert
    stage, = stage_weight_decomposition(case.model, case.runtime.parallel, runtime=case.runtime)
    assert stage["total_bytes"] == stage["payload_bytes"] + stage["quant_metadata_bytes"]
    assert stage["quant_metadata_bytes"] > 0
    if expert == "mxfp4":
        assert (quant.expert_block, quant.scale_format) == (32, "fp8_e8m0")
        assert quant.matrix_bytes(128, 128, "routed_expert") == 128 * 128 // 2 + 128 * 4
    if quant.activation_group_size == 32:
        assert quant.scale_format == "fp8_e8m0"
        assert quant.weight_block in {(1, 32), (32, 32)}
        rows, cols = quant.weight_block
        assert quant.matrix_bytes(128, 128, "mla") == 128 * 128 + (128 // rows) * (128 // cols)
    assert quant.matrix_bytes(128, 128, "attn_res_proj") == 2 * 128 * 128


@pytest.mark.parametrize("hardware", SKUS)
def test_w8a8_dsa_on_each_hardware_variant(hardware):
    raw = sim.compose_case("deepseek-v3.2", hardware=hardware, tp=2, quant="w8a8")
    ops = sim.target_operators(raw, phase="decode", tokens=1, context=4096, scope="model", layer_limit=1)
    indexer, = (op for op in ops if op.family == "indexer")
    attention, = (op for op in ops if op.family == "attention")
    assert indexer.recipe == "quant_lightning_indexer"
    assert attention.local_shape[:2] == (1, 4097)
    assert attention.execution.attention.logical_pairs.value == 2048
    assert tuple(row.tokens for row in indexer.execution.token_work.selected_tokens_by_request) == (2048,)
    assert attention.flops > 0 and indexer.hbm_bytes > 0


@pytest.mark.parametrize("hardware", LEGACY_SKUS)
@pytest.mark.parametrize("quant", ("fp8", "mxfp8", "mxfp4"))
def test_native_float_quant_is_rejected_on_arch22(hardware, quant):
    with pytest.raises(ModelingError, match=f"quant_unsupported_on_hardware:{hardware}:{quant}"):
        sim.compose_case("deepseek-v3.2", hardware=hardware, tp=2, quant=quant)


def test_aclgraph_dsa_replay_conserves_exposed_time():
    raw = sim.compose_case("deepseek-v3.2", hardware=DT, tp=2, quant="w8a8", graph_capture_mode="full")
    graphs = sim.target_graphs(raw, phase="decode", tokens=1, context=4096, layer_limit=1)
    entry = next(op for op in graphs[0] if op.op_id == "iteration_input")
    assert entry.capture.value.graph_replay_scope.value == "full"
    costs = sim.graph_costs(raw, graphs, compact=True)
    duration = costs["duration_ms"]
    assert 0 < costs["bounds"]["combined_ms"] <= duration + 1e-9
    assert duration <= costs["isolated"]["operator_sum_ms"] + 1e-9
    assert sum(costs["exposed_breakdown_ms"].values()) == pytest.approx(duration)


@pytest.mark.parametrize("q,measured_us", ((1, 27.962), (4, 28.175), (8, 28.807)))
def test_wave1b_sfa_measured_time_exceeds_cube_floor(q, measured_us):
    raw = sim.compose_case("deepseek-v3.2", hardware=DT, tp=2, quant="w8a8")
    peak = sim.parse_case(raw).machine.peak_flops_for("bf16")
    contract = AttentionContract(
        query_tokens=4 * q, num_heads=64, num_kv_heads=1, head_dim=576, v_head_dim=512,
        selected_tokens=512, sequences=((q, 4096),) * 4, abi=SFA_V1_ABI,
        causal=True, kv_layout="PA_BLK_BSND", block_size=128, batch_size=4,
    )
    pairs = sum(contract.row_counts())
    assert pairs == 4 * q * 512
    cube_flops = 2 * pairs * contract.num_heads * (contract.head_dim + contract.v_head_dim)
    assert 0 < cube_flops / peak * 1e6 <= measured_us


@pytest.mark.parametrize("dp,tp,ep", TOPOLOGIES)
def test_balanced_attention_and_moe_cohorts(dp, tp, ep):
    raw = sim.compose_case(
        "deepseek-v3.2", hardware=DT, dp=dp, tp=tp, ep=ep, sp=False,
        quant="w8a8", moe_comm_mode="alltoall",
    )
    raw["runtime"]["routing"] = {"policy": "balanced"}
    global_batch = 256
    graphs = sim.target_graphs(raw, phase="decode", tokens=1, context=4096,
                               sequences=(global_batch // dp,) * dp, layer_limit=4)
    assert set(graphs) == set(range(dp))
    for ops in graphs.values():
        attn, = (op for op in ops if op.family == "attention" and op.layer == 3)
        assert attn.local_shape[0] == global_batch // dp
        tp_reduce = [op for op in ops if op.layer == 3 and op.family == "allreduce"
                     and (op.sharding.group_axis.value.value if op.sharding.group_axis.present else None) == "tp"]
        assert bool(tp_reduce) == (tp > 1)
        if tp > 1:
            assert "s0.l3.output_reduce" in {op.op_id for op in tp_reduce}
            assert all(op.link_bytes == 2 * (tp - 1) / tp * (global_batch // dp) * 7168 * 2
                       for op in tp_reduce)
            assert {op.sharding.comm_group_size.value for op in tp_reduce
                    if op.sharding.comm_group_size.present} == {tp}
        exchange = [op for op in ops if op.layer == 3 and op.link_bytes > 0
                    and (op.sharding.group_axis.value.value if op.sharding.group_axis.present else None) == "ep"]
        assert len(exchange) == 2
        for op in exchange:
            if op.family == "mc2_protocol":
                assert op.sharding.steps.value + 1 == ep
            else:
                assert op.family == "alltoall" and op.sharding.comm_group_size.value == ep
        ledger = next(op.execution.moe.assignment_ledger.value for op in ops
                      if op.layer == 3 and op.execution.moe.assignment_ledger.present)
        rows_per_expert = global_batch * 8 // 256
        assert ledger.basis == "forced_balanced_integer_counts"
        assert ledger.global_tokens == global_batch
        assert ledger.global_expert_rows == (rows_per_expert,) * 256
        assert ledger.rank_assignment_rows == (global_batch * 8 // ep,) * ep
        assert ledger.local_expert_rows == (rows_per_expert,) * (256 // ep)
    case = sim.parse_case(raw)
    assert _transport_format(case, case.model.layer_plans[3], case.model.hidden_size)["eplb_peak_to_avg"] == 1.0


def test_skewed_transport_and_source_forced_load_balancing():
    raw = sim.compose_case("deepseek-v3.2", hardware=DT, tp=8, ep=8, sp=True,
                           quant="w8a8", moe_comm_mode="alltoall")
    raw["runtime"]["metadata"]["eplb_peak_to_avg"] = 4.0
    case = sim.parse_case(raw)
    assert _transport_format(case, case.model.layer_plans[3], case.model.hidden_size)["eplb_peak_to_avg"] == 4.0
    del raw["runtime"]["metadata"]["eplb_peak_to_avg"]
    raw["runtime"]["routing"] = {"policy": "balanced"}
    kernels = raw["runtime"]["kernels"]
    kernels["force_eplb_source"] = {"kind": "vllm_ascend_sp_mc2", "global_bs": 0}
    kernels["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
    ops = sim.target_operators(raw, phase="decode", tokens=1, context=4096, sequences=17,
                               scope="model", layer_limit=4)
    ledger = next(op.execution.moe.assignment_ledger.value for op in ops
                  if op.layer == 3 and op.execution.moe.assignment_ledger.present)
    assert ledger.basis == "source_force_eplb_masked_integer_counts"
    assert sum(ledger.global_expert_rows) == 17 * 8


def test_v41_pcp_prefill_ring_and_quantized_activation_gather():
    raw = sim.compose_case("deepseek-v4.1-flash", hardware=DT, tp=2, ep=2, pcp=2,
                           feature_track="proposed", enable_pcp_o_proj_weight_sharding=True)
    ops = sim.target_operators(raw, phase="prefill", tokens=64, context=4096, sequences=4,
                               scope="model", layer_limit=3)
    by_id = {op.op_id: op for op in ops}
    ring = by_id["s0.l2.pcp_c2_ring_tail_gather"]
    assert (ring.sharding.pcp_c2_ring_rows.value, ring.sharding.comm_group_size.value, ring.dtype) == (32, 2, "fp32")
    assert ring.link_bytes == ring.sharding.pcp_c2_send_rows.value * 2 * 512 * 4
    weight_gather = by_id["s0.l2.pcp_o_proj_weight_allgather"]
    assert weight_gather.family == "allgather" and weight_gather.stream == "cp_weight_stream"
    assert weight_gather.link_bytes * 2 == weight_gather.local_shape[0]
    gather = by_id["pcp_hidden_gather"]
    quantize = by_id["pcp_hidden_gather_quant"]
    dequantize = by_id["pcp_hidden_gather_dequant"]
    assert (gather.dtype, gather.local_shape) == ("int8", (256, 5120))
    assert gather.link_bytes == 128 * (5120 + 4)
    assert quantize.op_id in gather.deps and gather.op_id in dequantize.deps


@pytest.mark.parametrize("pcp", (1, 2))
def test_v41_mqsmla_dsl_and_projection_pcp_layout(pcp):
    raw = sim.compose_case("deepseek-v4.1-flash", hardware=DT, tp=2, ep=2, pcp=pcp,
                           feature_track="proposed", enable_pcp_o_proj_weight_sharding=True)
    if pcp > 1:
        assert raw["runtime"]["metadata"]["pcp_decode_request_sharding"]
        raw["runtime"]["parallel"]["pcp_lane_policy"] = "shard_decode_requests"
    ops = sim.target_operators(raw, phase="decode", tokens=1, context=4096, sequences=4,
                               scope="model", layer_limit=3)
    by_id = {op.op_id: op for op in ops}
    attention = by_id["s0.l2.mqsmla"]
    regions = {region.region: region.row_bytes.value for region in attention.execution.attention.cache_representations}
    assert (regions["window"], regions["compressed_kv"]) == (544, 320)
    assert attention.execution.attention.sel_topk.value == 512
    lowering = attention.execution.lowering
    assert lowering.abi_id.value == "a5_dsl_mixed_quant_sparse_flash_mla"
    assert lowering.native_call.value.selection.value.basis == "admitted_proposed_pr"
    if pcp > 1:
        gather = by_id["s0.l2.pcp_o_proj_token_allgather"]
        scatter = by_id["s0.l2.pcp_o_proj_reduce_scatter"]
        assert [op.sharding.group_axis.value.value for op in (gather, scatter)] == ["pcp", "pcp"]
        assert gather.link_bytes == 4 * (64 // 2) * 512 * 2
        assert scatter.link_bytes == 4 * 5120 * 2


def test_v41_ckpt_engram_output_projection_and_indexer_cache_bytes():
    case = sim.parse_case(sim.compose_case("deepseek-v4.1-flash", hardware=DT, tp=2, ep=2))
    model = case.model
    plan = model.layer_plans[2]
    assert plan.o_lora_rank == 1024 and plan.o_groups == 8
    terms = {term.name: term for term in layer_weight_terms(plan, model)}
    assert (terms["wo_a"].rows, terms["wo_a"].cols) == (8192, 4096)
    assert (terms["wo_b"].rows, terms["wo_b"].cols) == (5120, 8192)
    assert (terms["indexer_wk"].rows, terms["indexer_wk"].cols) == (128, 512)
    engram = engram_weight_terms(model)
    assert sum(term.logical_parameters for term in engram if term.category == "engram_table") == (
        384006168 + 384016682) * 256
    gates = [term for term in engram if term.name == "engram_gate_wkv"]
    assert [(term.rows, term.cols) for term in gates] == [(25600, 6144)] * len(model.engram.tables)
    abis = resolve_layer_cache_abis(model, plan, case.runtime.parallel, runtime=case.runtime)
    assert {abi.component_role: abi.total_plane_bytes() for abi in abis} == {
        "window_kv": 544, "compressed_kv": 320, "index_k": 68,
    }


def test_dcp_sharded_indexer_preserves_topk_and_candidate_exchange():
    lowered = {}
    for sharded in (False, True):
        raw = sim.compose_case("deepseek-v3.2", hardware=DT, tp=2, dcp=2, quant="w8a8",
                               enable_sfa_dcp_sharded_indexer=sharded)
        lowered[sharded] = sim.target_operators(raw, phase="decode", tokens=1, context=4096,
                                                sequences=2, scope="model", layer_limit=1)
    before = next(op for op in lowered[False] if op.family == "indexer")
    after = next(op for op in lowered[True] if op.family == "indexer")
    assert before.hbm_bytes - after.hbm_bytes == 2 * 2048 * 128
    assert before.local_shape == after.local_shape == (2, 64, 128)
    gathered = {op.recipe: op for op in lowered[True] if op.op_id.endswith(("gather_ids", "gather_scores"))}
    assert set(gathered) == {"candidate_gather_ids", "candidate_gather_scores"}
    assert all(op.hbm_bytes == 65536 and op.link_bytes == 0 for op in gathered.values())
    merge = next(op for op in lowered[True] if op.recipe == "candidate_gather")
    assert merge.sharding.dcp_degree.value == 2
    assert merge.link_bytes == 2 * 2048 * 8
    assert not any(op.recipe in gathered for op in lowered[False])


@pytest.mark.parametrize("k,accept", SPEC_REGIMES)
@pytest.mark.parametrize("name,method,limit", [(row[0], row[5], row[6]) for row in MODELS if row[5] != "none"])
def test_speculative_verify_and_draft_program(name, method, limit, k, accept):
    raw = sim.compose_case(name, hardware=DT, tp=2, ep=2, spec_method=method,
                           mtp_proposal_tokens=k, mtp_acceptance_length=accept)
    case = sim.parse_case(raw)
    assert _resolve_speculative_tokens(case, output_budget=None, tokens_per_seq=None,
                                       emitted_tokens_per_seq=None) == (k + 1, accept)
    ops = sim.target_operators(raw, phase="decode", tokens=k + 1, context=4096,
                               scope="model", layer_limit=limit)
    acceptance, = (op for op in ops if op.family == "acceptance")
    assert acceptance.local_shape == (k,)
    drafts = [op for op in ops if (op.capture.present and op.capture.value.draft_step.present)]
    steps = {op.capture.value.draft_step.value for op in drafts}
    assert steps == set(range(k if method == "mtp" else 1))
    verify = [op for op in ops if op.family == "attention" and op.phase == "decode"]
    assert any(op.local_shape[0] == k + 1 for op in verify)
    target = [op for op in ops if op.phase == "decode" and not op.op_id.startswith("draft")]
    if name in {"deepseek-v3.2", "glm-5.3"}:
        prolog = next(op for op in target if op.op_id == "s0.l0.mla_prolog.native")
        assert prolog.execution.attention.query_rows.value == k + 1
        assert any(op.op_id.endswith(".index_store") and op.local_shape[0] == k + 1 for op in target)
    else:
        assert any(op.op_id.endswith(".kv_store") and op.local_shape[0] == k + 1 for op in target)
    if method == "dspark":
        assert optional_draft_spec(case.model, "dspark").target_layer_ids == DSPARK_TARGETS[name]
        prep = [op for op in drafts if ".context_" in op.op_id]
        assert any(op.family == "cache_store" for op in prep)
        assert not {op.family for op in prep} & {"attention", "grouped_gemm", "router"}
        assert not any("vocab" in op.op_id or "markov" in op.op_id for op in drafts if op.link_bytes > 0)
    if name in {"glm-5.2", "glm-5.3", "glm-5.3-flash"}:
        assert sum(op.family == "indexer" for op in drafts) == 1


@pytest.mark.parametrize("name", ("glm-5.2", "glm-5.3"))
def test_glm_periodic_indexer_selection_owners(name):
    raw = sim.compose_case(name, hardware=DT, tp=2, ep=2)
    case = sim.parse_case(raw)
    config = json.loads((DATA / "model_configs" / f"{name}.json").read_text())
    assert config["index_topk_freq"] == 4
    assert case.model.auxiliary.mtp.index_share_for_mtp_iteration
    owner = None
    for layer, kind in zip(case.model.layer_plans, config["indexer_types"], strict=True):
        assert layer.indexer == (kind == "full")
        if kind == "full":
            owner = layer.index
        assert layer.index_k_owner_layer_id == owner
    ops = sim.target_operators(raw, phase="decode", tokens=1, context=4096,
                               scope="model", layer_limit=7)
    assert {op.layer for op in ops if op.family == "indexer"} == {0, 1, 2, 6}
    assert {op.layer for op in ops if op.family == "attention"} == set(range(7))


@pytest.mark.parametrize("method,name", (("mtp", "deepseek-v3.2"), ("dspark", "deepseek-v4.1-flash")))
@pytest.mark.parametrize("k,accept", SPEC_REGIMES)
def test_speculative_commit_and_effective_tpot(method, name, k, accept):
    raw = sim.compose_case(name, hardware=DT, tp=2, ep=2, spec_method=method,
                           mtp_proposal_tokens=k, mtp_acceptance_length=accept,
                           prompt_tokens=4096, output_tokens=1 + int(accept), concurrency=1)
    case = sim.parse_case(raw)
    request, = case.workload.requests
    progress = Progress(request)
    progress.commit(analysis_view(case, request.request_id, 4096, 0, "model", "prefill"), 10.0)
    verify = analysis_view(case, request.request_id, k + 1, 4096, "model", "decode")
    assert verify.q_len + verify.draft_proposal_tokens == k + 1
    progress.commit(verify, 18.0)
    result = progress.to_dict()
    assert result["committed_tokens"] == 1 + accept
    assert result["visible_context_tokens"] == 4096 + accept
    assert result["tpot_ms"] == 8.0 / accept
    assert result["speculative"] == {
        "proposed_tokens": k, "accepted_tokens": accept - 1, "rolled_back_tokens": k + 1 - accept,
    }


@pytest.mark.parametrize("k,accept", SPEC_REGIMES)
def test_dflash_method_requires_a_compatible_block_draft(k, accept):
    assert draft_invocation_count_for_method("dflash", k) == 1
    with pytest.raises(ModelingError, match="draft_structure_incompatible_for_speculative_method:dflash:mtp"):
        sim.compose_case("glm-5.3-flash", hardware=DT, tp=2, spec_method="dflash",
                         mtp_proposal_tokens=k, mtp_acceptance_length=accept)
    raw = sim.compose_case("deepseek-v4.1-flash", hardware=DT, tp=2, ep=2, spec_method="dflash",
                           mtp_proposal_tokens=k, mtp_acceptance_length=accept)
    ops = sim.target_operators(raw, phase="decode", tokens=k + 1, context=4096,
                               scope="model", layer_limit=3)
    assert {op.capture.value.draft_step.value for op in ops if (op.capture.present and op.capture.value.draft_step.present)} == {0}


def test_asymmetric_pd_handoff_conserves_destination_cache():
    args = dict(hardware=DT, quant="w8a8", prompt_tokens=128, output_tokens=2, concurrency=1,
                moe_comm_mode="alltoall", raw_eager=True)
    prefill = sim.compose_case("deepseek-v3.2-prune-3l", dp=2, tp=4, ep=8, **args)
    decode = sim.compose_case("deepseek-v3.2-prune-3l", dp=8, tp=1, ep=8, **args)
    pd = {**prefill, "pools": {"prefill": {}, "decode": {"runtime": decode["runtime"], "machine": decode["machine"]}},
          "connector": {"bytes_per_s": 12.5e9}}
    result = sim.predict_pd(pd, trace_limit=2, event_limit=0)
    assert result["status"] == "modeled"
    execution = result["execution"]
    handoff, = execution["pd_handoffs"]
    assert tuple(prefill["runtime"]["parallel"][axis] for axis in ("dp", "tp", "ep")) == (2, 4, 8)
    assert tuple(decode["runtime"]["parallel"][axis] for axis in ("dp", "tp", "ep")) == (8, 1, 8)
    assert len(handoff["source_ranks"]) == len(handoff["destination_ranks"]) == 1
    assert handoff["transport_binding"] == "actual_rank" and handoff["complete_ms"] > 0
    assert execution["handoff_bytes"] == sum(t["payload_bytes"] for t in handoff["transfers"])
    assert execution["handoff_bytes"] == 128 * 3 * (512 + 64) * 2
    assert handoff["complete_ms"] >= execution["handoff_bytes"] / 12.5e6


@pytest.mark.parametrize("arch", ("a2", "a3", "a5"))
def test_cann93_a4_symbol_and_dsl_availability(arch):
    registry = default_abi_registry()
    snapshot = registry.snapshot_for(arch, "9.3")
    rows = {entry.entry_id: entry for entry in snapshot.entries}
    expected = {
        "cann_sparse_flash_attention": "aclnnSparseFlashAttention",
        "cann_mla_prolog_v3": "aclnnMlaPrologV3WeightNz",
        "cann_grouped_matmul": "aclnnGroupedMatmulV4",
        "cann_mixed_quant_sparse_flash_mla": "aclnnMixedQuantSparseFlashMla",
        "triton_engram_int8_lookup": "_engram_int8_gather_dequant_kernel",
    }
    for suffix, symbol in expected.items():
        assert rows[f"{arch}_{suffix}"].symbol_or_kernel == symbol
        assert rows[f"{arch}_{suffix}"].available_on_device is True
    catalog = {entry.entry_id: entry for entry in snapshot.catalog.entries}
    dsl = catalog[f"{arch}_dsl_mixed_quant_sparse_flash_mla"]
    assert dsl.required_mechanism_id == "mqsmla_dsl_544_320"
    assert dsl.available_on_device == (arch == "a5")
    assert dsl.entry_id not in rows
    with_tilelang = registry.snapshot_for(arch, "9.3", installed_providers=frozenset({"tilelang"}))
    assert (dsl in with_tilelang.entries) == (arch == "a5")
