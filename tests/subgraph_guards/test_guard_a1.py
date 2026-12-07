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
from mindie_agent.sim.model_catalog import CONFIG_DIR, load_model
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec
from mindie_agent.sim.schema.stack import resolve_checkpoint_cache_abis
from mindie_agent.sim.stacks.vllm_ascend.speculative import draft_invocation_count_for_method

QWEN = "qwen3-32b"
HYBRIDS = ("qwen3.5-27b", "qwen3.6-27b", "qwen3.8-27b")
GEMMA = "gemma-4-31b"
DT = "Ascend950DT_9582"
A3 = "Ascend910_9362"
A2 = "Ascend910B4-1"
SKUS = (
    (A3, "A3", 2), ("Ascend910_9382", "A3", 8), (DT, "A5", 4),
    ("Ascend950DT_9581", "A5", 2), ("Ascend950PR_9579", "A5", 4),
    ("Ascend950PR_958b", "A5", 2), (A2, "A2", 4),
)
CHECKPOINTS = (
    ("Qwen3-32B-w8a8c8", QWEN, A3),
    ("Qwen3.5-27B-w8a8-mtp", HYBRIDS[0], A2),
    ("Qwen3.6-27B-w8a8", HYBRIDS[1], "Ascend910_9382"),
    ("Qwen3.8-27B-w8a8", HYBRIDS[2], A3),
    ("Qwen3.6-27B-w8a8c8-mxfp8", HYBRIDS[1], DT),
    ("Qwen3.8-27B-w8a8c8-mxfp8", HYBRIDS[2], "Ascend950DT_9581"),
    ("gemma-4-31B-it-w4a4-mxfp4", GEMMA, "Ascend950PR_9579"),
)
REGIMES = ((3, 2), (7, 4))
DECODE = dict(phase="decode", tokens=1, context=4096, sequences=2)


def _case(model, sku=DT, **options):
    defaults = dict(tp=2, quant="bf16", va_recommended=False, graph_capture_mode="none",
                    prompt_tokens=32, output_tokens=9, concurrency=2)
    return sim.parse_case(sim.compose_case(model, sku, **(defaults | options)))


def _kv_port_geometry(op):
    return tuple(
        (row.port.value, row.heads, row.width, row.dtype.value, row.row_bytes.value)
        for row in op.ports.kv_ports
    )


def _op(ops, op_id):
    matches = [op for op in ops if op.op_id == op_id]
    assert len(matches) == 1, f"expected exactly one {op_id}, found {len(matches)}"
    return matches[0]


@pytest.mark.parametrize("sku,arch,tp", SKUS)
@pytest.mark.parametrize("model", (QWEN, *HYBRIDS, GEMMA))
def test_hardware_and_model_matrix(model, sku, arch, tp):
    case = _case(model, sku, tp=tp)
    assert (case.machine.sku, case.machine.arch_family) == (sku, arch)
    assert len(case.machine.dies) == tp
    assert case.model.ffn == "dense" and case.model.num_experts == 0
    plans = case.model.layer_plans
    expected = {"gdn": 48, "gqa": 16} if model in HYBRIDS else {"gqa": 60 if model == GEMMA else 64}
    assert Counter(layer.attention for layer in plans) == expected, model
    assert all(layer.ffn == "dense" and not layer.indexer for layer in plans), model
    if model in HYBRIDS:
        assert case.model.auxiliary.mtp.layers == 1
        assert [layer.index for layer in plans if layer.attention == "gqa"] == list(range(3, 64, 4))
    layer = 3 if model in HYBRIDS else 0
    ops = sim.target_operators(case, **DECODE, scope="model", layer_limit=layer + 1)
    attn = _op(ops, f"s0.l{layer}.attention")
    heads, dim = {QWEN: (64, 128), GEMMA: (32, 256)}.get(model, (24, 256))
    assert attn.local_shape[0] == 2 and attn.local_shape[-2:] == (heads // tp, dim), (model, sku)
    assert attn.hbm_bytes > 0 and attn.flops > 0
    assert _op(ops, f"s0.l{layer}.qkv").precision_abi.value.compute_dtype == "bf16"
    registry = default_abi_registry()
    for symbol in ("aclnnMatmul", "aclnnFusedInferAttentionScore", "hcom_allReduce"):
        assert registry.lookup(symbol, arch), (sku, symbol)
    if model in HYBRIDS:
        for symbol in ("aclnnCausalConv1d", "aclnnRecurrentGatedDeltaRule", "aclnnGemmaRmsNorm"):
            assert registry.lookup(symbol, arch), (sku, symbol)
        if arch == "A5":
            scans = [op for op in ops if op.family == "recurrent_vector"]
            assert [op.layer for op in scans] == [0, 1, 2]
            assert all(op.execution.attention.physical_query_rows.value == 2 for op in scans), (sku, model)


@pytest.mark.parametrize("dp,tp", ((4, 1), (2, 2), (4, 2)))
def test_dense_dp_replicas_have_private_kv_and_local_tp_groups(dp, tp):
    case = _case(QWEN, A3, dp=dp, tp=tp, concurrency=8)
    per_rank = len(case.workload.requests) // dp
    assert per_rank == 8 // dp
    request_ids = set()
    for replica in range(dp):
        graphs = sim.target_graphs(case, **(DECODE | {"sequences": (per_rank,) * dp}),
                                   layer_limit=1, selected_replica=replica)
        assert tuple(graphs) == (replica,), "dense DP replicas must lower as independent cohorts"
        ops = graphs[replica]
        cache = _op(ops, "s0.l0.cache")
        row_bytes = 2 * (8 // tp) * 128 * 2
        assert cache.local_shape == (per_rank, row_bytes)
        assert cache.hbm_bytes == 2 * per_rank * row_bytes
        assert len(cache.requests) == per_rank and request_ids.isdisjoint(cache.requests)
        request_ids.update(cache.requests)
        reductions = [op for op in ops if op.family == "allreduce"]
        assert len(reductions) == (0 if tp == 1 else 3), (dp, tp, [op.op_id for op in reductions])
        if tp > 1:
            attention = _op(reductions, "s0.l0.tp_attn")
            assert (attention.sharding.group_axis.value.value, attention.sharding.comm_group_size.value) == ("tp", tp)
    assert len(request_ids) == 8


def test_dense_tp_sequence_parallel_shards_activations():
    case = _case(QWEN, A3, dp=2, tp=2, sp=True)
    ops = sim.target_operators(case, phase="prefill", tokens=33, sequences=1,
                               scope="model", layer_limit=1)
    for suffix, shape, family in (
        ("norm1", (17, 5120), "rmsnorm"),
        ("attention.sp_gather", (34, 5120), "allgather"),
        ("tp_attn.reduce_scatter", (17, 5120), "reduce_scatter"),
        ("ffn.sp_gather", (34, 5120), "allgather"),
        ("tp.reduce_scatter", (17, 5120), "reduce_scatter"),
    ):
        op = _op(ops, f"s0.l0.{suffix}")
        assert (op.local_shape, op.family) == (shape, family), suffix
        if family != "rmsnorm":
            assert (op.sharding.group_axis.value.value, op.sharding.comm_group_size.value) == ("tp", 2)
    assert _op(ops, "s0.l0.cache").local_shape[0] == 33, "SP padding must not enter KV"
    with pytest.raises(sim.ModelingError, match="sequence_parallel_invalid_topology"):
        _case(QWEN, A3, tp=1, sp=True)


def test_pcp_prefill_and_dcp_decode_use_distinct_collectives():
    case = _case(QWEN, A2, tp=4, pcp=2, dcp=2)
    parallel = case.runtime.parallel
    assert (parallel.cp, parallel.pcp, parallel.dcp, parallel.cp_plan) == (2, 2, 2, "pcp_dcp")
    prefill = sim.target_operators(case, phase="prefill", tokens=32, sequences=1,
                                   scope="model", layer_limit=1)
    decode = sim.target_operators(case, **DECODE, scope="model", layer_limit=1)
    hidden_gather = _op(prefill, "pcp_hidden_gather")
    assert hidden_gather.sharding.comm_group_size.value == 2
    gather = next(op for op in prefill if op.recipe == "pcp_kv_gather")
    assert gather.sharding.group_axis.value.value == "pcp"
    assert gather.link_bytes > 0
    assert _op(prefill, "s0.l0.qkv").local_shape[0] == 16
    gather = _op(decode, "s0.l0.dcp_pcp_allgather")
    assert gather.local_shape == (2, 1, 2, 16, 128)
    assert gather.sharding.comm_group_size.value == 2
    assert any(op.recipe == "dcp_lse_merge" for op in decode)
    with pytest.raises(sim.ModelingError, match="cp_exceeds_gqa_decode_domain"):
        _case(QWEN, A3, tp=16, dcp=16)


def test_pipeline_stage_owns_layers_and_transfers_hidden_rows():
    case = _case(QWEN, A3, tp=2, pp=2)
    ops = sim.target_operators(case, **DECODE, scope="model")
    assert {(op.layer, op.stage) for op in ops if op.family == "attention"} == {
        (layer, layer // 32) for layer in range(64)
    }
    sends = [op for op in ops if op.recipe == "pipeline_send"]
    assert len(sends) == 1
    send = sends[0]
    assert (send.stage, send.layer, send.sharding.destination_stage.value) == (0, 31, 1)
    assert (send.local_shape, send.link_bytes) == ((2, 5120), 2 * 5120 * 2)
    assert send.op_id in _op(ops, "s1.l32.norm1").deps


def test_asymmetric_pd_conserves_kv_and_connector_service():
    # Two real Qwen layers keep serving replay small. TP resharding is unchanged.
    prefill = _case(QWEN, tp=4, layers=2, output_tokens=2).to_dict()
    decode = _case(QWEN, dp=2, tp=2, layers=2, output_tokens=2).to_dict()
    rate = 12.5e9
    result = sim.predict_pd({**prefill, "pools": {
        "prefill": {}, "decode": {"machine": decode["machine"], "runtime": decode["runtime"]},
    }, "connector": {"bytes_per_s": rate}}, trace_limit=0, event_limit=0)
    assert result["status"] == "modeled" and result["metrics"]["served_requests"] == 2
    execution = result["execution"]
    handoffs = execution["pd_handoffs"]
    bytes_per_request = 32 * 2 * 2 * 8 * 128 * 2  # tokens, layers, planes, heads, width, bytes
    assert execution["handoffs"] == len(handoffs) == 2
    assert execution["handoff_bytes"] == execution["connector"]["wire_bytes"] == 2 * bytes_per_request
    assert execution["connector"]["link"]["capacity_bytes_per_ms"] == rate / 1000
    assert execution["serviced"]["pd_link"] == pytest.approx(2 * bytes_per_request, abs=1e-6)
    assert execution["resource_busy_ms"]["pd_link"] == pytest.approx(2 * bytes_per_request / rate * 1000)
    assert {tuple(row["destination_ranks"]) for row in handoffs} == {(4, 5), (6, 7)}
    for row in handoffs:
        assert row["source_ranks"] == [0, 1, 2, 3]
        assert sum(flow["payload_bytes"] for flow in row["transfers"]) == bytes_per_request
        req = next(r for r in result["requests"] if r["request_id"] == row["request_id"])
        assert req["first_token_abs_ms"] < row["complete_ms"] < req["last_token_abs_ms"]
        assert bytes_per_request / rate * 1000 <= row["complete_ms"] - req["first_token_abs_ms"]


@pytest.mark.parametrize("repo,model,sku", CHECKPOINTS)
def test_curated_checkpoint_precision_and_cache(repo, model, sku):
    repo = f"Eco-Tech/{repo}"
    checkpoint = lookup_curated_checkpoint(repo)
    assert checkpoint.provenance.origin == "verified_checkpoint_descriptor"
    case = _case(repo, sku, quant="native")
    assert case.model.name == model
    ops = sim.target_operators(case, **DECODE, scope="model", layer_limit=4)
    if model == QWEN:
        assert (checkpoint.cache_rule.kv_tag, checkpoint.cache_rule.kv_scale_dtype,
                checkpoint.cache_rule.kv_offset_dtype) == ("C8", "fp32", "int8")
        assert _op(ops, "s0.l0.qkv").precision_abi.value.linear_method == "w8a8"
        ports = _kv_port_geometry(_op(ops, "s0.l0.cache"))
        assert ports == (("key", 4, 128, "int8", 512.0), ("value", 4, 128, "int8", 512.0))
    elif model == GEMMA:
        assert checkpoint.model_quant_type == "W4A4_MXFP4"
        assert default_abi_registry().lookup("aclnnQuantMatmulV5", "A5")
        assert _op(ops, "s0.l0.qkv").precision_abi.value.linear_method == "mx_fp8"
        assert _op(ops, "s0.l1.gate_up").precision_abi.value.linear_method == "dense"
        _assert_mx_pack(ops, "s0.l0.gate_up", "mx_fp4", "fp4_e2m1", "mxfp4", 5376)
    elif "mxfp8" in repo:
        assert checkpoint.cache_rule.kv_tag == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
        assert checkpoint.cache_rule.kv_scale_dtype == "fp8_e8m0"
        assert checkpoint.cache_rule.kv_offset_dtype == "fp32"
        assert checkpoint.cache_rule.layer_scoped_kv == tuple(
            (i, "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL") for i in range(3, 64, 4)
        )
        _assert_mx_pack(ops, "s0.l0.linear_qkvz", "mx_fp8", "fp8_e4m3", "fp8_e4m3", 5120)
        # These two descriptors explicitly quantize in_proj_a and in_proj_b.
        gate = _op(ops, "s0.l0.linear_beta_alpha")
        assert gate.precision_abi.value.linear_method == "mx_fp8" and gate.precision_abi.value.output_dtype == "bf16"
        for plane in ("key", "value"):
            store = _op(ops, f"s0.l3.cache_{plane}")
            assert _kv_port_geometry(store) == ((plane, 2, 256, "fp8_e4m3", 528.0),)
    else:
        assert checkpoint.model_quant_type == "W8A8_DYNAMIC"
        gemm = _op(ops, "s0.l3.gate_up")
        assert gemm.precision_abi.value.weight_dtype == "int8", repo
        quant = _op(ops, "s0.l3.gate_up.quantize")
        assert quant.quant.activation_scale_bytes.value == 2 * 4, repo
        if model in HYBRIDS[:2]:
            assert _op(ops, "s0.l0.linear_beta_alpha").precision_abi.value.linear_method == "dense"


def _assert_mx_pack(ops, op_id, method, dtype, weight_dtype, width):
    abi = _op(ops, op_id).precision_abi.value
    assert (abi.linear_method, abi.input_dtype, abi.weight_dtype) == (method, dtype, weight_dtype), op_id
    assert (abi.act_group_size, abi.weight_block, abi.act_scale_pack) == (32, (1, 32), "pack2")
    assert (abi.act_scale_dtype, abi.weight_scale_dtype, abi.weight_scale_bytes) == (
        "fp8_e8m0", "fp8_e8m0", 1,
    )
    quant = _op(ops, op_id + ".quantize")
    assert (quant.quant.activation_scale_shape.value, quant.quant.activation_scale_bytes.value) == (
        (2, width // 64, 2), 2 * width // 32,
    ), op_id


@pytest.mark.parametrize("size,width,ffn,layers,heads", ((32, 5120, 25600, 64, 64), (8, 4096, 12288, 36, 32)))
def test_quarot_vl_uses_exact_descriptor_with_released_text_backbone(size, width, ffn, layers, heads):
    # Qwen's released Qwen3-VL-Instruct text geometry and Eco-Tech's sealed descriptor.
    repo = f"Eco-Tech/Qwen3-VL-{size}B-Instruct-w8a8-QuaRot"
    descriptor = lookup_curated_checkpoint(repo)
    assert descriptor.model_quant_type == "W8A8" and "deq_scale" in descriptor.auxiliary_buffers
    config = {"model_type": "qwen3_vl", "text_config": {
        "model_type": "qwen3_vl_text", "head_dim": 128, "hidden_size": width,
        "intermediate_size": ffn, "num_attention_heads": heads, "num_hidden_layers": layers,
        "num_key_value_heads": 8, "vocab_size": 151936, "max_position_embeddings": 262144,
    }}
    case = _case(config, A3, quant=quant_spec_from_checkpoint_map(descriptor))
    ops = sim.target_operators(case, **DECODE, scope="model", layer_limit=1)
    qkv = _op(ops, "s0.l0.qkv")
    assert qkv.local_shape == (2, (heads + 2 * 8) * 128 // 2, width)
    assert qkv.precision_abi.value.weight_dtype == "int8"


@pytest.mark.parametrize("sku", (A2, A3, "Ascend910_9382"))
@pytest.mark.parametrize("quant", ("mxfp8", "w4a4_mxfp4"))
def test_a2_a3_reject_mx_without_reinterpreting_precision(sku, quant):
    with pytest.raises(sim.ModelingError, match="quant_unsupported_on_hardware"):
        _case(QWEN, sku, quant=quant)


@pytest.mark.parametrize("model", HYBRIDS)
@pytest.mark.parametrize("proposals,accepted", REGIMES)
def test_hybrid_verify_width_replay_and_persistent_state(model, proposals, accepted):
    case = _case(model, tp=4, graph_capture_mode="full", spec_method="mtp", recover_ssm=True,
                 feature_track="proposed", mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted)
    q_len = proposals + 1
    graphs = sim.target_graphs(case, **(DECODE | {"tokens": q_len}), layer_limit=4)
    assert [(v.q_len, v.draft_proposal_tokens, v.draft_advanced_tokens) for v in graphs.request_views[0]] == [
        (1, proposals, accepted), (1, proposals, accepted),
    ]
    verify = _op(graphs[0], "s0.l3.cache")
    assert (verify.local_shape, verify.hbm_bytes) == ((2 * q_len, 1024), 2 * q_len * 1024 * 2)
    scans = [op for op in graphs[0] if op.family == "recurrent_vector" and op.op_id.startswith("s0.")]
    assert [(op.layer, op.local_shape) for op in scans] == [(i, (2 * q_len, 12, 128, 128)) for i in range(3)]
    for scan in scans:
        assert "recurrent_gated_delta_rule_arch35_fp32_recover_ssm" in scan.recipe
        assert scan.execution.recurrent.state_contract.value == "compact_record"
    assert sum(op.recipe == "draft_features" for op in graphs[0]) == proposals
    assert sum(op.recipe == "recover_ssm_state_publish" for op in graphs[0]) == 3
    assert _op(graphs[0], "s0.l0.norm1").execution.pointwise.norm_weight_offset.value == 1.0
    _assert_gdn_capacity(case, q_len)
    effective_q, effective_emit = _resolve_speculative_tokens(
        case, output_budget=9, tokens_per_seq=None, emitted_tokens_per_seq=None,
    )
    assert (effective_q, effective_emit) == (q_len, pytest.approx(accepted, abs=1e-12))


def _assert_gdn_capacity(case, q_len):
    layer, gqa = case.model.layer_plans[0], case.model.layer_plans[3]
    parallel = case.runtime.parallel
    snapshot_bytes = 12 * 128 * 128 * 4
    for q in (1, q_len):
        ring = speculative_state_plan(case.model, layer, parallel, query_tokens=q,
                                      recover_ssm=False, capacity_padded=False, runtime=case.runtime)
        assert (ring.state_slots, ring.recurrent_bytes) == (q, q * snapshot_bytes)
    recurrent = layer_cache_components(case.model, layer, parallel, 4096,
                                       runtime=case.runtime, query_tokens=q_len, capacity_padded=False)
    assert recurrent == {"recurrent_state": snapshot_bytes, "conv_state": (3 + q_len - 1) * 5120,
                         "replay_records": q_len * 12 * (128 + 128 + 1) * 4}
    assert layer_cache_components(case.model, gqa, parallel, 4096, capacity_padded=False) == {
        "gqa_kv": 4096 * 2 * 256 * 2,
    }


def _external_draft_model(method):
    # AngelSlim/Qwen3-32B_eagle3 and z-lab/Qwen3.8-27B-DFlash2 config geometry.
    if method == "eagle3":
        draft = DraftSpec(kind="eagle3", layers=1, hidden_size=5120, intermediate_size=25600,
                          num_heads=64, num_kv_heads=8, head_dim=80, q_width=5120, kv_width=640,
                          kv_cache_elements=1280, weight_category="mtp", vocab_size=32000,
                          target_layer_ids=(2, 32, 61), target_shared_embedding=True,
                          output_head_owned=True, execution_mode="eagle3_serial", max_position_embeddings=40960)
        model = replace(load_model(QWEN), auxiliary=Slot.of(AuxiliarySpec(mtp=Slot.of(draft))))
    else:
        draft = DraftSpec(kind="dflash", layers=5, hidden_size=5120, intermediate_size=17408,
                          num_heads=32, num_kv_heads=8, head_dim=128, q_width=4096, kv_width=1024,
                          kv_cache_elements=2048, weight_category="dspark", vocab_size=248320,
                          target_layer_ids=(5, 19, 33, 47, 61), target_shared_embedding=True,
                          target_shared_lm_head=True, execution_mode="block_dspark", sliding_window=2048,
                          block_size=8, noncausal_query_block=True, max_position_embeddings=262144,
                          context_projection_mode="per_layer_qkv")
        model = replace(load_model(HYBRIDS[2]), auxiliary=Slot.of(AuxiliarySpec(dspark=Slot.of(draft))))
    return declare_native_auxiliary_plans(model).to_dict()


@pytest.mark.parametrize("proposals,accepted", REGIMES)
@pytest.mark.parametrize("method", ("eagle3", "dflash", "dspark", "ngram"))
def test_draft_invocations_follow_method_specific_query_geometry(proposals, accepted, method):
    model = QWEN if method == "ngram" else _external_draft_model(method)
    case = _case(model, spec_method=method, mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted)
    graph = sim.target_graphs(case, **(DECODE | {"tokens": proposals + 1}), layer_limit=4)
    logits = [op for op in graph[0] if op.op_id.startswith("draft") and op.family == "logits"]
    expected = {"eagle3": proposals, "dflash": 1, "dspark": 1, "ngram": 0}[method]
    assert len(logits) == draft_invocation_count_for_method(method, proposals) == expected, method
    assert all(view.draft_advanced_tokens == accepted for view in graph.request_views[0])
    if method == "eagle3":
        assert all(op.local_shape == (2, 16000, 5120) for op in logits)
    if method in {"dflash", "dspark"}:
        assert logits[0].local_shape == (2 * proposals, 124160, 5120)
        preparation = [op for op in graph[0] if op.op_id.startswith("draft") and "context" in op.op_id]
        assert not any(op.family in {"attention", "gate_up_projection"} for op in preparation)


@pytest.mark.parametrize("proposals,accepted", REGIMES)
def test_serving_commit_and_effective_tpot_use_accepted_tokens(proposals, accepted):
    case = _case(QWEN, layers=1, concurrency=1, graph_capture_mode="full", spec_method="ngram",
                 mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted)
    result = sim.predict(case, max_model_steps=2, trace_limit=2, event_limit=0)
    assert result["execution"]["cohort_stop"] == "max_model_steps"
    prefill, verify = result["traces"]
    assert prefill["mode"] == "prefill" and verify["mode"] == "decode"
    assert (verify["valid_tokens"], verify["graph_bucket"], verify["replay_scope"]) == (
        proposals + 1, proposals + 1, "full",
    )
    row, = result["requests"]
    assert row["visible_context_tokens"] == 32 + accepted
    assert row["committed_tokens"] == 1 + accepted
    assert row["speculative"] == {
        "proposed_tokens": proposals, "accepted_tokens": accepted - 1,
        "rolled_back_tokens": 1 + proposals - accepted,
    }
    step_ms = row["last_token_abs_ms"] - row["first_token_abs_ms"]
    assert step_ms > 0 and row["itl"]["count"] == accepted
    assert row["itl"]["mean_ms"] == pytest.approx(step_ms / accepted, abs=1e-12)


def test_gemma_window_global_dimensions_and_kv_owner_accounting():
    case = _case(GEMMA)
    plans = case.model.layer_plans
    assert dict(case.model.catalog_facts)["gemma4_num_kv_shared_layers"] == 0
    assert dict(case.model.catalog_facts)["normalization"]["norm_weight_offset"] == 0.0
    assert all(not layer.norm_unit_offset and layer.kv_owner_layer_id == layer.index for layer in plans)
    assert Counter((p.window, p.num_kv_heads, p.head_dim, p.k_eq_v) for p in plans) == {
        (1024, 16, 256, False): 50, (0, 4, 512, True): 10,
    }
    ops = sim.target_operators(case, **DECODE, scope="model", layer_limit=6)
    assert _op(ops, "s0.l0.attention").local_shape == (2, 2048, 16, 256)
    assert _op(ops, "s0.l5.attention").local_shape == (2, 8194, 16, 512)
    assert _op(ops, "s0.l5.cache").hbm_bytes == 2 * 2 * 2 * (4 // 2) * 512 * 2

    # Exercise the explicit owner declaration on the same released layer schedule.
    config = json.loads((CONFIG_DIR / "gemma-4-31b.json").read_text(encoding="utf-8"))
    config["text_config"]["num_kv_shared_layers"] = 6
    shared = _case(config)
    last_plans = shared.model.layer_plans[-6:]
    assert [p.kv_owner_layer_id for p in last_plans] == [52, 52, 52, 52, 52, 53]
    assert all(not p.owns_long_kv and p.kv_cache_elements == 0 for p in last_plans)
    shared_ops = sim.target_operators(shared, **DECODE, scope="model")
    assert len([op for op in shared_ops if op.family == "cache_store"]) == 54
    assert len([op for op in shared_ops if op.family == "attention"]) == 60
    for plan in last_plans:
        components = layer_cache_components(shared.model, plan, shared.runtime.parallel, 4096)
        assert not components, f"Gemma reader {plan.index} rebilled KV owned by {plan.kv_owner_layer_id}"
    _assert_static_cache_owner_planes(shared)


def _assert_static_cache_owner_planes(shared):
    checkpoint = lookup_curated_checkpoint("Eco-Tech/Qwen3-32B-w8a8c8")
    for tag in ("C8", "FAQuant"):
        rule = replace(checkpoint.cache_rule, kv_tag=tag, layer_scoped_kv=())
        kv, index, recurrent = resolve_checkpoint_cache_abis(
            shared.model.layer_plans, replace(checkpoint, cache_rule=rule), shared.runtime.parallel,
            "bf16", role="colocated", phase="decode", kv_block_size=128,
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


def test_aclgraph_prices_same_dag_and_exposes_conserved_bounds():
    case = _case(QWEN, A3, graph_capture_mode="full", layers=1)
    graphs = sim.target_graphs(case, **DECODE)
    graph = sim.graph_costs(case, graphs, replay_scope="full")
    operators = sim.operator_costs(case, graphs, replay_scope="full")
    assert graph["replay_scope"] == "full" and graph["bounds"]["combined_ms"] > 0
    assert graph["bounds"]["combined_ms"] <= graph["duration_ms"] + 1e-10
    assert operators["operator_sum_ms"] == pytest.approx(
        sum(row["duration_ms"] * row["occurrences"] for row in operators["operators"]), abs=1e-10,
    )
    assert sum(graph["exposed_breakdown_ms"].values()) == pytest.approx(graph["duration_ms"], abs=1e-10)
    assert not graph["unmodeled_features"] and not graph["degraded_submodules"]
    assert graph["operator_occurrences"] > 0 and operators["operator_occurrences"] > 0
    predicted = sim.predict(case, scope="model", **DECODE, event_limit=0)
    assert predicted["status"] == "modeled"
    assert predicted["capacity"]["graph_replay_scope_by_replica"] == {0: "full"}
    assert predicted["capacity"]["kv_length"] == 4097


def test_a5_device_floor_fits_live_operator_receipts():
    case = _case(QWEN, tp=4)
    die = case.machine.dies[0]
    bw = dict(die.rates)["hbm"]
    peaks = dict(die.compute_peaks)
    # Wave-2 device-kernel means for cold GEMM M=1/4/8, K=5120, N=4096.
    for dtype, weight_row, mean_us in (
        ("bf16", 10240, (16.146, 16.062, 16.486)),
        ("int8", 5120, (11.049, 11.114, 11.550)),
        ("mxfp8", 5120 + 160, (9.618, 9.459, 9.580)),
    ):
        for rows, measured in zip((1, 4, 8), mean_us, strict=True):
            floor_us = max(weight_row * 4096 / bw, 2 * rows * 4096 * 5120 / peaks[dtype]) * 1e6
            assert 0 < floor_us <= measured, (dtype, rows, floor_us, measured)
    # Wave-2 FIA V2, B=4 H=32 KV=4 D=128, one cold read of K and V per sequence.
    for context, mean_us in ((4096, (19.936, 19.626, 20.385)), (32768, (139.098, 140.897, 525.174))):
        for q, measured in zip((1, 4, 8), mean_us, strict=True):
            floor_us = max(4 * context * 2 * 4 * 128 * 2 / bw,
                           4 * 4 * q * context * 32 * 128 / peaks["bf16"]) * 1e6
            assert 0 < floor_us <= measured, (context, q, floor_us, measured)
    # Wave-1 AscendC GDN, B=4 Hv=12, FP32 resident state read and write.
    assert 2 * 4 * 12 * 128 * 128 * 4 / bw * 1e6 <= min(5.945, 9.455, 14.028)
    overlay = load_tilelang_calibration("npu_arch_3510")
    assert overlay.arch_preset == "npu_arch_3510"
