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
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache_format import resolve_layer_cache_abis
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.draft import optional_draft_spec
from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms
from mindie_agent.sim.catalog.weights import engram_weight_terms, stage_weight_decomposition
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.graph_analysis import analysis_view
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.operators.attention.leaf import SFA_V1_ABI, AttentionContract
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.subgraph_guards._helpers import (
    SKU_A2,
    SKU_A3_9362,
    SKU_A3_9382,
    SKU_A5_DT,
    SKU_A5_PR,
    DecodeRequest,
    PrefillRequest,
    VerifyRequest,
    assert_conserved_report,
    build_clean_graph,
    build_spec,
    compile_clean_step,
    evaluate_clean_modeling,
    find_op_suffix,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

DT = SKU_A5_DT
LEGACY_SKUS = (SKU_A2, SKU_A3_9362, SKU_A3_9382)
SKUS = (*LEGACY_SKUS, DT, SKU_A5_PR)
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


def _target_width(model: str) -> int:
    # BF16 V4.1 Flash has 64 Q heads. Splitting those across two A5
    # ranks violates the MQ-SMLA kernel's minimum head count.
    return 1 if model == "deepseek-v4.1-flash" else 2


@pytest.mark.parametrize(("name", "layers", "experts", "top_k", "index_topk", "method", "limit"), MODELS)
def test_model_catalog_and_attention_graph(
    name: str, layers: int, experts: int, top_k: int, index_topk: int, method: str, limit: int,
) -> None:
    model = resolve_contracts(build_spec(name, DT, tp=_target_width(name), ep=_target_width(name))).case.model
    assert len(model.layer_plans) == layers
    assert {(p.num_experts, p.top_k) for p in model.layer_plans if p.ffn == "moe"} == {(experts, top_k)}
    assert max(p.index_topk for p in model.layer_plans) == index_topk
    nodes = rank_nodes(
        build_clean_graph(build_spec(name, DT, tp=_target_width(name), ep=_target_width(name), layers=limit), DecodeRequest(bs=1, ctx=4096)).nodes_by_rank,
        0,
    )
    assert any(n.semantic_kind in {"mla", "kda"} for n in nodes)
    assert any(n.semantic_kind == "indexer" for n in nodes) == bool(index_topk)
    if method == "dspark":
        assert {p.o_lora_rank for p in model.layer_plans} == {1024}
        assert {p.window for p in model.layer_plans} == {128}
        if name != "deepseek-v4.1-flash":
            assert [p.index for p in model.layer_plans if p.router_mode == "hash"] == [0, 1, 2]
    if name == "glm-5.3-flash":
        assert {p.attention for p in model.layer_plans} == {"kda", "mla"}
        assert any(n.semantic_kind == "kda" for n in nodes)


@pytest.mark.parametrize(("name", "repo", "attention", "expert", "kv", "index"), CHECKPOINTS)
def test_curated_checkpoint_roles_and_residency(
    name: str, repo: str, attention: str, expert: str, kv: str, index: str,
) -> None:
    checkpoint = lookup_curated_checkpoint(repo).value
    quant = quant_spec_from_checkpoint_map(checkpoint)
    assert (quant.format_for("mla"), quant.format_for("routed_expert"), quant.kv_dtype, quant.index_dtype) == (
        attention, expert, kv, index,
    )
    base_case = resolve_contracts(build_spec(name, DT, tp=_target_width(name), ep=_target_width(name))).case
    with_q = replace(base_case.model, quant=Slot.of(quant))
    stage, = stage_weight_decomposition(with_q, base_case.runtime.parallel, runtime=Slot.of(base_case.runtime))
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
def test_w8a8_dsa_on_each_hardware_variant(hardware: str) -> None:
    spec = build_spec("deepseek-v3.2", hardware, tp=2, ep=2, quant="w8a8", layers=1)
    if hardware in {SKU_A3_9362, SKU_A3_9382, DT}:
        compiled = compile_clean_step(spec, DecodeRequest(bs=1, ctx=4096), evaluate=True)
        assert compiled.span_ns > 0
        nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
    else:
        nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=1, ctx=4096)).nodes_by_rank, 0)
    indexer, = (n for n in nodes if n.semantic_kind == "indexer")
    attention, = (n for n in nodes if n.semantic_kind == "mla")
    assert indexer.layer_idx == 0 and attention.layer_idx == 0
    assert attention.logical_outputs[0].shape[0] == 1


@pytest.mark.parametrize("hardware", LEGACY_SKUS)
@pytest.mark.parametrize("quant", ("fp8", "mxfp8", "mxfp4"))
def test_native_float_quant_is_rejected_on_arch22(hardware: str, quant: str) -> None:
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
        resolve_contracts(build_spec("deepseek-v3.2", hardware, tp=2, ep=2, quant=quant))


def test_aclgraph_dsa_replay_conserves_exposed_time() -> None:
    spec = build_spec("deepseek-v3.2", DT, tp=2, ep=2, quant="w8a8", graph_capture="full", layers=1)
    compiled, receipt, report = evaluate_clean_modeling(spec, DecodeRequest(bs=1, ctx=4096))
    assert compiled.capture_audit.present and compiled.capture_audit.value.effective_scope == "full"
    assert_conserved_report(receipt, report)


@pytest.mark.parametrize(("q", "measured_us"), ((1, 27.962), (4, 28.175), (8, 28.807)))
def test_wave1b_sfa_measured_time_exceeds_cube_floor(q: int, measured_us: float) -> None:
    case = resolve_contracts(build_spec("deepseek-v3.2", DT, tp=2, ep=2, quant="w8a8")).case
    peak = case.machine.peak_flops_for("bf16")
    contract = AttentionContract(
        query_tokens=4 * q, num_heads=64, num_kv_heads=1, head_dim=576, v_head_dim=512,
        selected_tokens=512, sequences=((q, 4096),) * 4, abi=SFA_V1_ABI,
        causal=True, kv_layout="PA_BLK_BSND", block_size=128, batch_size=4,
    )
    pairs = sum(contract.row_counts())
    assert pairs == 4 * q * 512
    cube_flops = 2 * pairs * contract.num_heads * (contract.head_dim + contract.v_head_dim)
    assert 0 < cube_flops / peak * 1e6 <= measured_us


@pytest.mark.parametrize(("dp", "tp", "ep"), TOPOLOGIES)
def test_balanced_attention_and_moe_cohorts(dp: int, tp: int, ep: int) -> None:
    global_batch = 256
    spec = build_spec(
        "deepseek-v3.2", DT, dp=dp, tp=tp, ep=ep, sp=False,
        quant="w8a8", moe_comm_mode="alltoall", fused_mc2=0, layers=4,
    )
    built = build_clean_graph(spec, DecodeRequest(bs=global_batch // dp, ctx=4096))
    assert len(built.nodes_by_rank) == dp
    for _replica, nodes in built.nodes_by_rank:
        attn, = (n for n in nodes if n.semantic_kind == "mla" and n.layer_idx == 3)
        assert attn.logical_outputs[0].shape[0] == global_batch // dp
        tp_reduce = [n for n in nodes if n.layer_idx == 3 and n.semantic_kind == "allreduce"]
        assert bool(tp_reduce) == (tp > 1)
        assert find_op_suffix(nodes, ".dispatch", layer=3).semantic_kind == "alltoall"
        assert find_op_suffix(nodes, ".combine", layer=3).semantic_kind == "alltoall"
    rows = balanced_expert_rows(global_batch * 8 // ep, 256 // ep)
    assert rows == (global_batch * 8 // 256,) * (256 // ep)


def test_source_forced_load_balancing() -> None:
    spec = build_spec(
        "deepseek-v3.2", DT, tp=8, ep=8, sp=True,
        quant="w8a8", moe_comm_mode="mc2", force_eplb=True, layers=4,
    )
    contracts = resolve_contracts(spec)
    assert contracts.case.runtime.routing.get("policy") == "balanced"
    assert "force_eplb_source" in contracts.case.runtime.kernels
    compiled = compile_clean_step(spec, DecodeRequest(bs=17, ctx=4096), evaluate=True)
    assert compiled.span_ns > 0


def test_v41_pcp_prefill_ring_and_mqsmla_layout() -> None:
    spec_pf = build_spec(
        "deepseek-v4.1-flash", DT, tp=1, ep=1, pcp=2,
        feature_track="proposed", pcp_o_proj_weight_sharding=True, layers=3,
    )
    pf_nodes = rank_nodes(build_clean_graph(spec_pf, PrefillRequest(bs=4, prompt_len=64)).nodes_by_rank, 0)
    assert any(n.semantic_kind == "mla" and n.layer_idx == 2 for n in pf_nodes)
    ring = find_op_suffix(pf_nodes, ".compress_ring_cache_update", layer=2)
    assert ring.semantic_kind == "cache_store"
    assert find_op_suffix(pf_nodes, ".compressed_cache_store", layer=2).semantic_kind == "kv_compress_epilog"
    weight = find_op_suffix(pf_nodes, ".pcp_o_proj_weight_allgather", layer=2)
    assert weight.logical_inputs[0].shape == (5120 * 8192 // 2,)
    projection = find_op_suffix(pf_nodes, ".wo_b", layer=2)
    assert any(n.op_id in projection.data_deps and n.data_deps == (weight.op_id,) for n in pf_nodes)

    for pcp in (1, 2):
        spec_dc = build_spec(
            "deepseek-v4.1-flash", DT, tp=1, ep=1, pcp=pcp,
            feature_track="proposed", pcp_o_proj_weight_sharding=True, layers=3,
        )
        dc_nodes = rank_nodes(build_clean_graph(spec_dc, DecodeRequest(bs=4, ctx=4096)).nodes_by_rank, 0)
        assert any(n.op_id == "s0.l2.attn" and n.semantic_kind == "mla" for n in dc_nodes)


def test_v41_ckpt_engram_output_projection_and_indexer_cache_bytes() -> None:
    case = resolve_contracts(build_spec("deepseek-v4.1-flash", DT, tp=1, ep=1)).case
    model = case.model
    plan = model.layer_plans[2]
    assert plan.o_lora_rank == 1024 and plan.o_groups == 8
    terms = {term.name: term for term in layer_weight_terms(plan, model)}
    assert (terms["wo_a"].rows, terms["wo_a"].cols) == (8192, 4096)
    assert (terms["wo_b"].rows, terms["wo_b"].cols) == (5120, 8192)
    assert (terms["indexer_wk"].rows, terms["indexer_wk"].cols) == (128, 512)
    engram = engram_weight_terms(model)
    assert sum(term.logical_parameters for term in engram if term.category == "engram_table") == (
        384006168 + 384016682
    ) * 256
    gates = [term for term in engram if term.name == "engram_gate_wkv"]
    assert [(term.rows, term.cols) for term in gates] == [(25600, 6144)] * len(model.engram.value.tables)
    abis = resolve_layer_cache_abis(model, plan, case.runtime.parallel, runtime=Slot.of(case.runtime))
    # The checkpoint stores 448 FP8 latent values, 64 BF16 RoPE values
    # and eight bytes of scaling metadata for each KV row.
    expected = 448 + 64 * 2 + 8
    # The indexer maintains its own packed FP4 payload and four E8M0 scales
    # independently of the latent KV precision selected for the backbone.
    index_row = 128 // 2 + 128 // 32
    index, = (abi for abi in abis if abi.component_role == "index_k")
    payload, scales = index.planes
    assert (payload.packed_elements, payload.bytes_per_unit, scales.bytes_per_unit) == (2, 64, 4)
    assert payload.page_pitch == scales.page_pitch == index_row
    assert {abi.component_role: abi.total_plane_bytes() for abi in abis} == {
        "window_kv": expected, "compressed_kv": expected, "index_k": index_row,
    }
    bf16 = resolve_contracts(build_spec("deepseek-v4.1-flash", DT, tp=1, ep=1, quant="bf16")).case
    plain = resolve_layer_cache_abis(
        bf16.model, bf16.model.layer_plans[2], bf16.runtime.parallel, runtime=Slot.of(bf16.runtime),
    )
    assert {abi.component_role: abi.total_plane_bytes() for abi in plain} == {
        "window_kv": 512 * 2, "compressed_kv": 512 * 2, "index_k": index_row,
    }


def test_dcp_sharded_indexer_preserves_topk_and_candidate_exchange() -> None:
    for sharded in (False, True):
        spec = build_spec(
            "deepseek-v3.2", DT, tp=2, ep=2, dcp=2, quant="w8a8",
            feature_track="proposed", stack_pin="nightly",
            sfa_dcp_sharded_indexer=sharded, layers=1,
        )
        built = build_clean_graph(spec, DecodeRequest(bs=2, ctx=4096))
        assert built.step.scenario.moe_comm.sfa_dcp_sharded_indexer is sharded
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert any(n.semantic_kind == "indexer" for n in nodes)


@pytest.mark.parametrize(("k", "accept"), SPEC_REGIMES)
@pytest.mark.parametrize(("name", "method", "limit"), [(row[0], row[5], row[6]) for row in MODELS if row[5] != "none"])
def test_speculative_verify_and_draft_program(
    name: str, method: str, limit: int, k: int, accept: float,
) -> None:
    spec = build_spec(
        name, DT, tp=_target_width(name), ep=_target_width(name), spec_method=method,
        proposal_tokens=k, acceptance_length=accept,
    )
    case = resolve_contracts(spec).case
    assert _resolve_speculative_tokens(
        case, output_budget=None, tokens_per_seq=None, emitted_tokens_per_seq=None,
    ) == (k + 1, accept + 1.0)
    sliced = build_spec(
        name, DT, tp=_target_width(name), ep=_target_width(name), spec_method=method,
        proposal_tokens=k, acceptance_length=accept, layers=limit,
    )
    built = build_clean_graph(
        sliced,
        VerifyRequest(bs=1, ctx=4096, proposal_tokens=k, accepted_tokens=int(accept)),
    )
    nodes = rank_nodes(built.nodes_by_rank, 0)
    assert any(n.semantic_kind == "acceptance" for n in nodes)
    if method == "dspark":
        assert optional_draft_spec(case.model, "dspark").target_layer_ids == DSPARK_TARGETS[name]
    assert built.step.verify_width == k + 1


@pytest.mark.parametrize("name", ("glm-5.2", "glm-5.3"))
def test_glm_periodic_indexer_selection_owners(name: str) -> None:
    case = resolve_contracts(build_spec(name, DT, tp=_target_width(name), ep=_target_width(name))).case
    config = json.loads((DATA / "model_configs" / f"{name}.json").read_text(encoding="utf-8"))
    assert config["index_topk_freq"] == 4
    assert case.model.auxiliary.present and case.model.auxiliary.value.mtp.present
    assert case.model.auxiliary.value.mtp.value.index_share_for_mtp_iteration
    owner = None
    for layer, kind in zip(case.model.layer_plans, config["indexer_types"], strict=True):
        assert layer.indexer == (kind == "full")
        if kind == "full":
            owner = layer.index
        assert layer.index_k_owner_layer_id == owner
    nodes = rank_nodes(
        build_clean_graph(build_spec(name, DT, tp=_target_width(name), ep=_target_width(name), layers=7), DecodeRequest(bs=1, ctx=4096)).nodes_by_rank,
        0,
    )
    assert {n.layer_idx for n in nodes if n.semantic_kind == "indexer"} == {0, 1, 2, 6}
    assert {n.layer_idx for n in nodes if n.semantic_kind == "mla"} == set(range(7))


@pytest.mark.parametrize(("method", "name"), (("mtp", "deepseek-v3.2"), ("dspark", "deepseek-v4.1-flash")))
@pytest.mark.parametrize(("k", "accept"), SPEC_REGIMES)
def test_speculative_commit_and_effective_tpot(method: str, name: str, k: int, accept: float) -> None:
    case = resolve_contracts(
        build_spec(
            name, DT, tp=_target_width(name), ep=_target_width(name), spec_method=method,
            proposal_tokens=k, acceptance_length=accept,
            prompt_tokens=4096, output_tokens=1 + int(accept), concurrency=1,
        ),
    ).case
    request, = case.workload.requests
    progress = Progress(request)
    progress.commit(analysis_view(case, request.request_id, 4096, 0, "model", "prefill"), 10.0)
    verify = analysis_view(case, request.request_id, k + 1, 4096, "model", "decode")
    assert verify.verify_query_len == k + 1
    progress.commit(verify, 18.0)
    expected_commit = accept + 1.0
    result = progress.to_dict()
    assert result["committed_tokens"] == expected_commit
    assert result["visible_context_tokens"] == 4096 + accept
    assert result["tpot_ms"] == 8.0 / accept
    assert result["speculative"] == {
        "proposed_tokens": k,
        "accepted_tokens": accept - 1,
        "rolled_back_tokens": k + 1 - accept,
    }


def test_asymmetric_pd_handoff_conserves_destination_cache() -> None:
    pf = resolve_contracts(
        build_spec("deepseek-v3.2-prune-3l", DT, dp=2, tp=4, ep=8, quant="w8a8", prompt_tokens=128, output_tokens=2, concurrency=1, role="pd_prefill"),
    )
    dc = resolve_contracts(
        build_spec("deepseek-v3.2-prune-3l", DT, dp=8, tp=1, ep=8, quant="w8a8", prompt_tokens=128, output_tokens=2, concurrency=1, role="pd_decode"),
    )
    assert (pf.case.runtime.parallel.dp, pf.case.runtime.parallel.tp, pf.case.runtime.parallel.ep) == (2, 4, 8)
    assert (dc.case.runtime.parallel.dp, dc.case.runtime.parallel.tp, dc.case.runtime.parallel.ep) == (8, 1, 8)
    plan = pd_handoff_plan(pf.case, dc.case, tokens=128)
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == 128 * 3 * (512 + 64) * 2
    assert len(plan["destination_rank_bytes"]) == 1


@pytest.mark.parametrize("arch", ("a2", "a3", "a5"))
def test_cann93_a4_symbol_and_dsl_availability(arch: str) -> None:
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
