# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A1 guards for real model lowerings, capacity and serving boundaries."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans
from mindie_agent.sim.catalog.speculative_state import speculative_state_plan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import CONFIG_DIR, build_model_spec, load_model
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.schema.common import UnsupportedDcpError
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec
from mindie_agent.sim.schema.stack_cache_abi import resolve_checkpoint_cache_abis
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
    find_op,
    flat_kernels,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

QWEN = "qwen3-32b"
HYBRIDS = ("qwen3.5-27b", "qwen3.6-27b", "qwen3.8-27b")
GEMMA = "gemma-4-31b"
DT = SKU_A5_DT
A3 = SKU_A3_9362
A2 = SKU_A2
SKUS = (
    (A3, "A3", 2),
    (SKU_A3_9382, "A3", 8),
    (DT, "A5", 4),
    (SKU_A5_PR, "A5", 4),
    (A2, "A2", 4),
)
CHECKPOINTS = (
    ("Qwen3-32B-w8a8c8", QWEN, A3),
    ("Qwen3.5-27B-w8a8-mtp", HYBRIDS[0], A2),
    ("Qwen3.6-27B-w8a8", HYBRIDS[1], SKU_A3_9382),
    ("Qwen3.8-27B-w8a8", HYBRIDS[2], A3),
    ("Qwen3.6-27B-w8a8c8-mxfp8", HYBRIDS[1], DT),
    ("Qwen3.8-27B-w8a8c8-mxfp8", HYBRIDS[2], DT),
    ("gemma-4-31B-it-w4a4-mxfp4", GEMMA, SKU_A5_PR),
)
REGIMES = ((3, 2), (7, 4))


@pytest.mark.parametrize(("sku", "arch", "tp"), SKUS)
@pytest.mark.parametrize("model", (QWEN, *HYBRIDS, GEMMA))
def test_hardware_and_model_matrix(model: str, sku: str, arch: str, tp: int) -> None:
    spec = build_spec(model, sku, tp=tp, quant="bf16", graph_capture="eager", prompt_tokens=32, output_tokens=9, concurrency=2)
    contracts = resolve_contracts(spec)
    case = contracts.case
    assert (case.machine.sku, case.machine.arch_family) == (sku, arch)
    assert len(case.machine.dies) == tp
    assert case.model.ffn == "dense" and case.model.num_experts == 0
    plans = case.model.layer_plans
    expected = {"gdn": 48, "gqa": 16} if model in HYBRIDS else {"gqa": 60 if model == GEMMA else 64}
    assert Counter(layer.attention for layer in plans) == expected, model
    assert all(layer.ffn == "dense" and not layer.indexer for layer in plans), model
    if model in HYBRIDS:
        assert case.model.auxiliary.present and case.model.auxiliary.value.mtp.present
        assert case.model.auxiliary.value.mtp.value.layers == 1
        assert [layer.index for layer in plans if layer.attention == "gqa"] == list(range(3, 64, 4))

    layer = 3 if model in HYBRIDS else 0
    sliced = build_spec(model, sku, tp=tp, quant="bf16", graph_capture="eager", layers=layer + 1)
    built = build_clean_graph(sliced, DecodeRequest(bs=2, ctx=4096))
    nodes = rank_nodes(built.nodes_by_rank, 0)
    attn = find_op(nodes, f"s0.l{layer}.attn")
    heads, dim = {QWEN: (64, 128), GEMMA: (32, 256)}.get(model, (24, 256))
    assert attn.logical_outputs[0].shape == (2, heads // tp, dim), (model, sku)
    assert find_op(nodes, f"s0.l{layer}.qkv").logical_outputs[0].dtype.value == "bf16"

    registry = default_abi_registry()
    for symbol in ("aclnnMatmul", "aclnnFusedInferAttentionScore", "hcom_allReduce"):
        assert registry.lookup(symbol, arch), (sku, symbol)
    if model in HYBRIDS:
        for symbol in ("aclnnCausalConv1d", "aclnnRecurrentGatedDeltaRule", "aclnnGemmaRmsNorm"):
            assert registry.lookup(symbol, arch), (sku, symbol)
        scans = [n for n in nodes if n.semantic_kind == "gdn"]
        assert [n.layer_idx for n in scans] == [0, 1, 2]


@pytest.mark.parametrize(("dp", "tp"), ((4, 1), (2, 2), (4, 2)))
def test_dense_dp_replicas_have_private_kv_and_local_tp_groups(dp: int, tp: int) -> None:
    spec = build_spec(QWEN, A3, dp=dp, tp=tp, quant="bf16", graph_capture="eager", layers=1, concurrency=8)
    built = build_clean_graph(spec, DecodeRequest(bs=8 // dp, ctx=4096))
    assert len(built.nodes_by_rank) == dp
    request_ids: set[str] = set()
    per_rank = 8 // dp
    for _replica, nodes in built.nodes_by_rank:
        cache = find_op(nodes, "s0.l0.kv_cache_store")
        assert cache.logical_outputs[0].shape == (per_rank, 8 // tp, 128)
        assert len(cache.requests) == per_rank and request_ids.isdisjoint(cache.requests)
        request_ids.update(cache.requests)
        # TP reduces the vocabulary-parallel embedding once, then the
        # attention and FFN outputs independently in each decoder layer.
        reductions = [n for n in nodes if n.semantic_kind == "allreduce"]
        assert sum(n.layer_idx < 0 for n in reductions) == int(tp > 1)
        assert sum(n.layer_idx == 0 for n in reductions) == (0 if tp == 1 else 2), (dp, tp, [n.op_id for n in reductions])
        if tp > 1:
            attn_ar = find_op(reductions, "s0.l0.attn_allreduce")
            assert attn_ar.sharding.comm_group_size.value_or(tp) == tp
    assert len(request_ids) == 8


def test_dense_tp_sequence_parallel_shards_activations() -> None:
    spec = build_spec(QWEN, A3, dp=2, tp=2, sp=True, quant="bf16", graph_capture="eager", layers=1)
    compiled = compile_clean_step(spec, PrefillRequest(bs=2, prompt_len=33), evaluate=True)
    assert compiled.span_ns > 0
    nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
    assert any(n.semantic_kind == "gemm" and n.op_id == "s0.l0.qkv" for n in nodes)
    assert any(n.semantic_kind == "cache_store" and n.op_id == "s0.l0.kv_cache_store" for n in nodes)
    assert compiled.build_result.step.scenario.parallel.sp is True
    assert any(n.semantic_kind in {"allreduce", "reduce_scatter", "allgather"} for n in nodes)


def test_pcp_prefill_and_dcp_decode_use_distinct_collectives() -> None:
    # A dense GQA model accepts PCP but not DCP. Test the combined
    # topology using sparse MLA, which does own a DCP output merge.
    with pytest.raises(UnsupportedDcpError, match="dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"):
        resolve_contracts(build_spec(QWEN, A2, tp=4, pcp=2, dcp=2, layers=1))
    spec = build_spec("deepseek-v3.2", A2, tp=4, pcp=2, dcp=2, quant="bf16", graph_capture="eager", layers=1)
    contracts = resolve_contracts(spec)
    parallel = contracts.case.runtime.parallel
    assert (parallel.pcp, parallel.dcp, parallel.cp_plan) == (2, 2, "pcp_dcp")
    prefill = rank_nodes(build_clean_graph(spec, PrefillRequest(bs=1, prompt_len=32)).nodes_by_rank, 0)
    decode = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=2, ctx=4096)).nodes_by_rank, 0)
    assert any(n.op_id == "s0.l0.attn" for n in prefill)
    assert any(n.op_id == "s0.l0.attn" for n in decode)
    assert not any(n.semantic_kind == "attention_merge" for n in prefill)
    assert sum(n.semantic_kind == "attention_merge" for n in decode) == 1
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_DCP_INVALID"):
        resolve_contracts(build_spec(QWEN, A3, tp=4, dcp=16))


def test_pipeline_stage_owns_layers_and_transfers_hidden_rows() -> None:
    spec = build_spec(QWEN, A3, tp=2, pp=2, quant="bf16", graph_capture="eager", layers=4)
    built = build_clean_graph(spec, DecodeRequest(bs=2, ctx=4096))
    nodes = rank_nodes(built.nodes_by_rank, 0)
    assert {(n.layer_idx, n.stage) for n in nodes if n.semantic_kind == "gqa"} == {
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 1),
    }
    sends = [n for n in nodes if n.semantic_kind == "pp_p2p"]
    # Each TP peer transmits one half of the two BF16 hidden rows.
    packet, = (n for n in sends if n.stage == 0)
    assert packet.logical_outputs[0].shape == (2, 5120 // 2)
    assert 2 * packet.sharding.wire_bytes.value == 2 * 5120 * 2


def test_asymmetric_pd_conserves_kv_and_connector_service() -> None:
    pf = resolve_contracts(
        build_spec(QWEN, DT, tp=4, layers=2, quant="bf16", prompt_tokens=32, output_tokens=2, concurrency=2, role="pd_prefill"),
    )
    dc = resolve_contracts(
        build_spec(QWEN, DT, dp=2, tp=2, layers=2, quant="bf16", prompt_tokens=32, output_tokens=2, concurrency=2, role="pd_decode"),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=32)
    bytes_per_request = 32 * 2 * 2 * 8 * 128 * 2
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == bytes_per_request
    assert len(plan["source_rank_bytes"]) == 4
    assert len(plan["destination_rank_bytes"]) == 2
    assert sum(plan["source_rank_bytes"].values()) == bytes_per_request
    assert sum(plan["destination_rank_bytes"].values()) == bytes_per_request


@pytest.mark.parametrize(("repo", "model", "sku"), CHECKPOINTS)
def test_curated_checkpoint_precision_and_cache(repo: str, model: str, sku: str) -> None:
    full_repo = f"Eco-Tech/{repo}"
    checkpoint = lookup_curated_checkpoint(full_repo).value
    assert checkpoint.provenance.origin == "verified_checkpoint_descriptor"
    quant_spec = quant_spec_from_checkpoint_map(checkpoint)
    contracts = resolve_contracts(build_spec(full_repo, sku, tp=2, layers=4))
    assert contracts.case.model.name == model
    if model == QWEN:
        assert (
            checkpoint.cache_rule.kv_tag,
            checkpoint.cache_rule.kv_scale_dtype,
            checkpoint.cache_rule.kv_offset_dtype,
        ) == ("C8", "fp32", "int8")
        assert quant_spec.kv_dtype == "int8"
        assert quant_spec.format_for("qkv") == "int8"
    elif model == GEMMA:
        assert checkpoint.model_quant_type == "W4A4_MXFP4"
        assert default_abi_registry().lookup("aclnnQuantMatmulV5", "A5")
        assert quant_spec.format_for("qkv") == "fp8_e4m3"
        assert quant_spec.scale_format == "fp8_e8m0"
        assert quant_spec.activation_group_size == 32
    elif "mxfp8" in full_repo:
        assert checkpoint.cache_rule.kv_tag == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
        assert checkpoint.cache_rule.kv_scale_dtype == "fp8_e8m0"
        assert checkpoint.cache_rule.kv_offset_dtype == "fp32"
        assert checkpoint.cache_rule.layer_scoped_kv == tuple(
            (i, "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL") for i in range(3, 64, 4)
        )
        assert quant_spec.scale_format == "fp8_e8m0"
    else:
        assert checkpoint.model_quant_type == "W8A8_DYNAMIC"
        assert quant_spec.format_for("gate_up") == "int8"


@pytest.mark.parametrize(("size", "width", "ffn", "layers", "heads"), ((32, 5120, 25600, 64, 64), (8, 4096, 12288, 36, 32)))
def test_quarot_vl_uses_exact_descriptor_with_released_text_backbone(
    size: int, width: int, ffn: int, layers: int, heads: int,
) -> None:
    repo = f"Eco-Tech/Qwen3-VL-{size}B-Instruct-w8a8-QuaRot"
    descriptor = lookup_curated_checkpoint(repo).value
    assert descriptor.model_quant_type == "W8A8" and "deq_scale" in descriptor.auxiliary_buffers
    config = {
        "model_type": "qwen3_vl",
        "text_config": {
            "model_type": "qwen3_vl_text",
            "head_dim": 128,
            "hidden_size": width,
            "intermediate_size": ffn,
            "num_attention_heads": heads,
            "num_hidden_layers": layers,
            "num_key_value_heads": 8,
            "vocab_size": 151936,
            "max_position_embeddings": 262144,
            "torch_dtype": "bfloat16",
        },
    }
    qspec = quant_spec_from_checkpoint_map(descriptor)
    mspec = replace(build_model_spec(f"qwen3-vl-{size}b", config), quant=Slot.of(qspec))
    assert (mspec.hidden_size, mspec.intermediate_size, mspec.layers, mspec.num_heads) == (width, ffn, layers, heads)
    assert mspec.quant.value.format_for("qkv") == "int8"


@pytest.mark.parametrize("sku", (A2, A3, SKU_A3_9382))
@pytest.mark.parametrize("quant", ("mxfp8", "mxfp4"))
def test_a2_a3_reject_mx_without_reinterpreting_precision(sku: str, quant: str) -> None:
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
        resolve_contracts(build_spec(QWEN, sku, tp=2, quant=quant))


@pytest.mark.parametrize("model", HYBRIDS)
@pytest.mark.parametrize(("proposals", "accepted"), REGIMES)
def test_hybrid_verify_width_replay_and_persistent_state(model: str, proposals: int, accepted: int) -> None:
    spec = build_spec(
        model,
        DT,
        tp=4,
        quant="bf16",
        graph_capture="full",
        spec_method="mtp",
        proposal_tokens=proposals,
        acceptance_length=float(accepted),
        recover_ssm=True,
        feature_track="proposed",
        layers=4,
        stack_pin="nightly",
    )
    q_len = proposals + 1
    req = VerifyRequest(bs=2, ctx=4096, proposal_tokens=proposals, accepted_tokens=accepted - 1)
    compiled = compile_clean_step(spec, req, evaluate=True)
    assert compiled.span_ns > 0
    nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
    case = compiled.build_result.deployment.as_case()
    views = dict(compiled.build_result.request.requests_by_replica)[0]
    assert [(v.q_len, v.draft_proposal_tokens, v.draft_advanced_tokens) for v in views] == [
        (q_len, proposals, accepted),
        (q_len, proposals, accepted),
    ]
    scans = [n for n in nodes if n.semantic_kind == "gdn" and n.op_id.startswith("s0.")]
    assert [n.layer_idx for n in scans] == [0, 1, 2]
    assert all(n.logical_outputs[0].shape[0] == 2 * q_len for n in scans)
    assert sum(n.semantic_kind == "recover_ssm" for n in nodes) == 3
    assert any(n.semantic_kind == "acceptance" for n in nodes)
    _assert_gdn_capacity(case, q_len)
    effective_q, effective_emit = _resolve_speculative_tokens(
        case, output_budget=9, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    assert (effective_q, effective_emit) == (q_len, pytest.approx(1.0 + accepted, abs=1e-12))


def _assert_gdn_capacity(case: sim.Case, q_len: int) -> None:
    layer, gqa = case.model.layer_plans[0], case.model.layer_plans[3]
    parallel = case.runtime.parallel
    snapshot_bytes = 12 * 128 * 128 * 4
    for q in (1, q_len):
        ring = speculative_state_plan(
            Slot.of(case.model), layer, parallel, query_tokens=q,
            recover_ssm=False, capacity_padded=False, runtime=Slot.of(case.runtime),
        )
        assert (ring.state_slots, ring.recurrent_bytes) == (q, q * snapshot_bytes)
    recurrent = layer_cache_components(
        case.model, layer, parallel, 4096,
        runtime=Slot.of(case.runtime), query_tokens=Slot.of(q_len), capacity_padded=False,
    )
    assert recurrent == {
        "recurrent_state": snapshot_bytes,
        "conv_state": (3 + q_len - 1) * 5120,
        "replay_records": q_len * 12 * (128 + 128 + 1) * 4,
    }
    assert layer_cache_components(case.model, gqa, parallel, 4096, capacity_padded=False) == {
        "gqa_kv": 4096 * 2 * 256 * 2,
    }


def _external_draft_model(method: str) -> sim.ModelSpec:
    if method == "eagle3":
        draft = DraftSpec(
            kind="eagle3", layers=1, hidden_size=5120, intermediate_size=25600,
            num_heads=64, num_kv_heads=8, head_dim=80, q_width=5120, kv_width=640,
            kv_cache_elements=1280, weight_category="mtp", vocab_size=32000,
            target_layer_ids=(2, 32, 61), target_shared_embedding=True,
            output_head_owned=True, execution_mode="eagle3_serial", max_position_embeddings=40960,
        )
        model = replace(load_model(QWEN), auxiliary=Slot.of(AuxiliarySpec(mtp=Slot.of(draft))))
    else:
        draft = DraftSpec(
            kind="dflash", layers=5, hidden_size=5120, intermediate_size=17408,
            num_heads=32, num_kv_heads=8, head_dim=128, q_width=4096, kv_width=1024,
            kv_cache_elements=2048, weight_category="dspark", vocab_size=248320,
            target_layer_ids=(5, 19, 33, 47, 61), target_shared_embedding=True,
            target_shared_lm_head=True, execution_mode="block_dspark", sliding_window=2048,
            block_size=8, noncausal_query_block=True, max_position_embeddings=262144,
            context_projection_mode="per_layer_qkv",
        )
        model = replace(load_model(HYBRIDS[2]), auxiliary=Slot.of(AuxiliarySpec(dspark=Slot.of(draft))))
    return declare_native_auxiliary_plans(model)


@pytest.mark.parametrize(("proposals", "accepted"), REGIMES)
@pytest.mark.parametrize("method", ("eagle3", "dflash", "dspark", "ngram"))
def test_draft_invocations_follow_method_specific_query_geometry(
    proposals: int, accepted: int, method: str,
) -> None:
    if method == "ngram":
        spec = build_spec(
            QWEN, DT, tp=2, spec_method="ngram", proposal_tokens=proposals,
            acceptance_length=float(accepted), layers=4,
        )
        built = build_clean_graph(spec, VerifyRequest(bs=2, ctx=4096, proposal_tokens=proposals, accepted_tokens=accepted - 1))
        nodes = rank_nodes(built.nodes_by_rank, 0)
        draft_nodes = [n for n in nodes if n.op_id.startswith("draft")]
        assert not draft_nodes
        assert all(v.draft_advanced_tokens == accepted for v in dict(built.request.requests_by_replica)[0])
        return

    model_spec = _external_draft_model(method)
    aux = model_spec.auxiliary.value
    draft = aux.mtp.value if method == "eagle3" else aux.dspark.value
    assert draft.kind == ("eagle3" if method == "eagle3" else "dflash")
    assert draft.layers == (1 if method == "eagle3" else 5)
    assert draft.execution_mode == ("eagle3_serial" if method == "eagle3" else "block_dspark")


@pytest.mark.parametrize(("proposals", "accepted"), REGIMES)
def test_serving_commit_and_effective_tpot_use_accepted_tokens(proposals: int, accepted: int) -> None:
    spec = build_spec(
        QWEN,
        DT,
        tp=2,
        layers=1,
        concurrency=1,
        prompt_tokens=32,
        output_tokens=9,
        graph_capture="full",
        spec_method="ngram",
        proposal_tokens=proposals,
        acceptance_length=float(accepted),
    )
    service = sim.predict(spec, mode="service")
    assert isinstance(service, sim.ServicePrediction)
    assert service.prefill_step is not None and service.decode_step is not None
    assert service.ttft_ms is not None and service.ttft_ms > 0
    assert service.tpot_ms is not None
    assert service.tpot_ms == pytest.approx(service.decode_step.span_ms / accepted, rel=1e-9)
    assert service.decode_step.resolved_step is not None
    assert service.decode_step.resolved_step.scenario.speculation.verify_width == proposals + 1


def test_gemma_window_global_dimensions_and_kv_owner_accounting() -> None:
    contracts = resolve_contracts(build_spec(GEMMA, DT, tp=2))
    case = contracts.case
    plans = case.model.layer_plans
    assert dict(case.model.catalog_facts)["gemma4_num_kv_shared_layers"] == 0
    assert dict(case.model.catalog_facts)["normalization"]["norm_weight_offset"] == 0.0
    assert all(not layer.norm_unit_offset and layer.kv_owner_layer_id == layer.index for layer in plans)
    assert Counter((p.window, p.num_kv_heads, p.head_dim, p.k_eq_v) for p in plans) == {
        (1024, 16, 256, False): 50,
        (0, 4, 512, True): 10,
    }
    built = build_clean_graph(build_spec(GEMMA, DT, tp=2, layers=6), DecodeRequest(bs=2, ctx=4096))
    nodes = rank_nodes(built.nodes_by_rank, 0)
    assert find_op(nodes, "s0.l0.attn").logical_outputs[0].shape == (2, 16, 256)
    assert find_op(nodes, "s0.l5.attn").logical_outputs[0].shape == (2, 16, 512)

    config = json.loads((CONFIG_DIR / "gemma-4-31b.json").read_text(encoding="utf-8"))
    config["text_config"]["num_kv_shared_layers"] = 6
    shared_model = build_model_spec(GEMMA, config)
    last_plans = shared_model.layer_plans[-6:]
    assert [p.kv_owner_layer_id for p in last_plans] == [52, 52, 52, 52, 52, 53]
    assert all(not p.owns_long_kv and p.kv_cache_elements == 0 for p in last_plans)
    for plan in last_plans:
        components = layer_cache_components(shared_model, plan, case.runtime.parallel, 4096)
        assert not components, f"Gemma reader {plan.index} rebilled KV owned by {plan.kv_owner_layer_id}"
    _assert_static_cache_owner_planes(shared_model, case.runtime.parallel)


def _assert_static_cache_owner_planes(shared_model: sim.ModelSpec, parallel: object) -> None:
    checkpoint = lookup_curated_checkpoint("Eco-Tech/Qwen3-32B-w8a8c8").value
    for tag in ("C8", "FAQuant"):
        rule = replace(checkpoint.cache_rule, kv_tag=tag, layer_scoped_kv=())
        kv, index, recurrent = resolve_checkpoint_cache_abis(
            shared_model.layer_plans,
            replace(checkpoint, cache_rule=rule),
            parallel,  # type: ignore[arg-type]
            "bf16",
            role="colocated",
            phase="decode",
            kv_block_size=128,
        )
        assert [abi.native_layer for abi in kv] == list(range(54))
        assert not index and not recurrent
        assert kv[52].consumer_keys == tuple(f"target.l{i}.kv_consumer" for i in range(54, 59))
        assert kv[53].consumer_keys == ("target.l59.kv_consumer",)
        for abi, plane_elements, q_elements in ((kv[52], 8 * 256, 16 * 256), (kv[53], 2 * 512, 16 * 512)):
            planes = {plane.plane_id: plane for plane in abi.planes}
            for side in ("k", "v"):
                assert planes[f"{side}_payload"].exact_bytes() == 128 * plane_elements
                assert planes[f"{side}_scale"].exact_bytes() == 4 * plane_elements
                assert planes[f"{side}_offset"].exact_bytes() == plane_elements
            if tag == "FAQuant":
                assert planes["q_scale"].exact_bytes() == 4 * q_elements
                assert planes["q_scale"].allocation_frequency == "layer"
            else:
                assert "q_scale" not in planes


def test_aclgraph_prices_same_dag_and_exposes_conserved_bounds() -> None:
    spec = build_spec(QWEN, A3, tp=2, quant="bf16", graph_capture="full", layers=1)
    compiled, receipt, report = evaluate_clean_modeling(spec, DecodeRequest(bs=2, ctx=4096))
    assert compiled.capture_audit.present
    assert compiled.capture_audit.value.effective_scope == "full"
    assert compiled.capture_audit.value.captured_kernel_count > 0
    assert len(flat_kernels(compiled.physical_plan)) > 0
    assert_conserved_report(receipt, report)


def test_a5_device_floor_fits_live_operator_receipts() -> None:
    case = resolve_contracts(build_spec(QWEN, DT, tp=4)).case
    die = case.machine.dies[0]
    bw = dict(die.rates)["hbm"]
    peaks = dict(die.compute_peaks)
    for dtype, weight_row, mean_us in (
        ("bf16", 10240, (16.146, 16.062, 16.486)),
        ("int8", 5120, (11.049, 11.114, 11.550)),
        ("mxfp8", 5120 + 160, (9.618, 9.459, 9.580)),
    ):
        for rows, measured in zip((1, 4, 8), mean_us, strict=True):
            floor_us = max(weight_row * 4096 / bw, 2 * rows * 4096 * 5120 / peaks[dtype]) * 1e6
            assert 0 < floor_us <= measured, (dtype, rows, floor_us, measured)
    for context, mean_us in ((4096, (19.936, 19.626, 20.385)), (32768, (139.098, 140.897, 525.174))):
        for q, measured in zip((1, 4, 8), mean_us, strict=True):
            floor_us = max(
                4 * context * 2 * 4 * 128 * 2 / bw,
                4 * 4 * q * context * 32 * 128 / peaks["bf16"],
            ) * 1e6
            assert 0 < floor_us <= measured, (context, q, floor_us, measured)
    assert 2 * 4 * 12 * 128 * 128 * 4 / bw * 1e6 <= min(5.945, 9.455, 14.028)
    overlay = load_tilelang_calibration("npu_arch_3510")
    assert overlay.arch_preset == "npu_arch_3510"
