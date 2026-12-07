# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production A2 subgraph contracts using pinned checkpoints and real lowering."""

from math import isclose, isfinite

import pytest
from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.prediction.call_builders import build_native_call
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives import load_tilelang_calibration

QWEN = "qwen3-30b-a3b"
QWEN_INT8 = "Eco-Tech/Qwen3-30B-A3B-w8a8"
QWEN_C8 = "Eco-Tech/Qwen3-235B-A22B-Instruct-2507-w8a8c8-QuaRot"
GEMMA_MX = "Eco-Tech/gemma-4-26B-A4B-it-w4a4-mxfp4"
BAILING = "Eco-Tech/Ling-3.1-flash-w4a8"
LONGCAT = "longcat-flash-lite"
DT = "Ascend950DT_9582"
A2 = "Ascend910B4-1"
A3 = ("Ascend910_9362", "Ascend910_9382")
PR = ("Ascend950PR_9579", "Ascend950PR_958b")
CONTEXT = 2048


def _case(model=QWEN_INT8, hardware=DT, *, dp=1, tp=4, sp=False, **options):
    raw = sim.compose_case(model, hardware, dp=dp, tp=tp, ep=dp * tp, sp=sp, **options)
    raw["runtime"]["routing"] = {"policy": "balanced"}
    return raw


def _decode(case, *, sequences=16, tokens=1, layer_limit=1):
    return sim.target_graphs(
        case, phase="decode", tokens=tokens, context=CONTEXT,
        sequences=sequences, layer_limit=layer_limit,
    )


def _op(ops, suffix, layer=0):
    return next(op for op in ops if op.layer == layer and op.op_id.endswith(suffix))


def _ledger(op):
    return op.execution.moe.assignment_ledger.value


def _assert_balanced(op, *, tokens, experts, top_k, ep):
    ledger = _ledger(op)
    assert ledger.basis == "forced_balanced_integer_counts"
    assert ledger.global_tokens == tokens
    per_expert, remainder = divmod(tokens * top_k, experts)
    assert remainder == 0 and per_expert > 0
    assert ledger.global_expert_rows == (per_expert,) * experts
    assert ledger.local_expert_rows == (per_expert,) * (experts // ep)
    assert ledger.rank_assignment_rows == (tokens * top_k // ep,) * ep
    assert ledger.matrix_groups == experts // ep
    assert op.local_shape[0] == tokens * top_k // ep


def test_qwen_parallel_groups_and_balanced_weight_reads():
    global_batch = 128
    for dp, tp, ep in ((1, 4, 4), (4, 1, 4), (2, 2, 4), (8, 1, 8), (4, 2, 8)):
        case = _case(dp=dp, tp=tp)
        batch = global_batch // dp
        graphs = _decode(case, sequences=[batch] * dp)
        assert len(graphs) == dp
        assert tuple(len(views) for views in graphs.request_views.values()) == (batch,) * dp
        assert sum(len(views) for views in graphs.request_views.values()) == global_batch
        for ops in graphs.values():
            assert _op(ops, ".qkv").local_shape == (batch, 5120 // tp, 2048)
            reductions = [op for op in ops if op.family == "allreduce" and op.layer == 0]
            assert len(reductions) == int(tp > 1)
            assert [
                (op.sharding.comm_axis.value.value, op.sharding.comm_group_size.value)
                for op in reductions
            ] == [("tp", tp)] * int(tp > 1)
            for suffix in (".dispatch", ".combine"):
                op = _op(ops, suffix)
                assert op.family == "alltoall"
                assert (op.sharding.comm_axis.value.value, op.sharding.comm_group_size.value) == ("ep", ep)
            expert = _op(ops, ".expert_up")
            _assert_balanced(expert, tokens=global_batch, experts=128, top_k=8, ep=ep)
            bank = (128 // ep) * 1536 * 2048
            assert expert.quant.weight_payload_bytes.value == bank
            assert expert.execution.moe.routed_weight_read_bytes.value == bank + (128 // ep) * 1536 * 2


def test_ep8_mc2_and_deepep_lower_distinct_transport():
    for dp, tp in ((8, 1), (4, 2)):
        batch = 128 // dp
        mc2 = _case(dp=dp, tp=tp, moe_comm_mode="always_mc2")
        ops = _decode(mc2, sequences=batch)[0]
        dispatch = _op(ops, ".dispatch")
        assert dispatch.family == "mc2_protocol"
        assert dispatch.execution.lowering.native_kind.value.value == "MoeDistributeDispatchV3"
        assert dispatch.sharding.group_axis.value.value == "ep"
        assert dispatch.execution.transport.value.mc2_phase.value.ep.value == 8
        combine = _op(ops, ".unpack")
        assert combine.family == "mc2_protocol"
        assert combine.execution.lowering.native_kind.value.value == "MoeDistributeCombineV3"
        assert combine.execution.transport.value.mc2_phase.value.ep.value == 8
        _assert_balanced(_op(ops, ".expert_up"), tokens=128, experts=128, top_k=8, ep=8)

        deepep = _case(dp=dp, tp=tp)
        deepep["runtime"]["kernels"]["moe_transport"] = {
            "mode": "deepep", "ranks_per_node": 4, "eplb_peak_to_avg": 1.0,
        }
        ops = _decode(deepep, sequences=batch)[0]
        _assert_balanced(_op(ops, ".expert_up"), tokens=128, experts=128, top_k=8, ep=8)
        transport = [op.execution.moe for op in ops if op.execution.moe.eplb_peak_to_avg.present]
        assert transport and {moe.eplb_peak_to_avg.value for moe in transport} == {1.0}
        assert any(moe.moe_transport_kind.value_or("") == "deepep" for moe in transport)
        assert not any(op.family == "mc2_protocol" for op in ops)


def test_source_force_eplb_masks_sp_padding_and_preserves_peer_counts():
    raw = _case(sp=True, moe_comm_mode="mc2")
    raw["runtime"]["kernels"].update({
        "force_eplb_source": {"kind": "vllm_ascend_sp_mc2", "global_bs": 0},
        "native_moe_protocol": {"kind": "arch35_fullmesh"},
    })
    ops = _decode(raw, sequences=17)[0]
    ledger = _ledger(_op(ops, ".expert_up"))
    assert ledger.basis == "source_force_eplb_masked_integer_counts"
    assert ledger.expert_placement == "contiguous_ep"
    assert ledger.allocated_global_tokens.value == 20
    assert ledger.valid_tokens_per_rank == (5, 5, 5, 2)
    assert ledger.rank_assignment_rows == (34,) * 4
    assert sum(ledger.global_expert_rows) == 17 * 8
    assert tuple(map(sum, ledger.peer_assignment_rows)) == (40, 40, 40, 16)
    assert {"allgather", "reduce_scatter"}.issubset({op.family for op in ops})

    uniform = _ledger(_op(_decode(raw, sequences=64)[0], ".expert_up"))
    assert uniform["global_expert_rows"] == (4,) * 128
    assert uniform["local_expert_rows"] == (4,) * 32

    for sp, ep, expected in (
        (False, 4, "source_force_eplb_requires_"),
        (True, 2, "sequence_parallel_requires_ep_ge_tp_and_divisible"),
    ):
        invalid = _case(sp=sp, moe_comm_mode="mc2")
        invalid["runtime"]["kernels"].update({
            key: raw["runtime"]["kernels"][key]
            for key in ("force_eplb_source", "native_moe_protocol")
        })
        invalid["runtime"]["parallel"]["ep"] = ep
        try:
            _decode(invalid, sequences=17)
        except sim.ModelingError as exc:
            assert str(exc).startswith(expected)
        else:
            raise AssertionError("source routing accepted an incompatible caller")


def test_curated_checkpoint_geometry_and_quantization():
    matches = (
        (QWEN_INT8, "W8A8"),
        (QWEN_C8, "W8A8_DYNAMIC"),
        (GEMMA_MX, "W4A4_MXFP4"),
        (BAILING, "FLOAT"),
        ("Eco-Tech/Qwen3-Coder-480B-A35B-Instruct-w8a8-QuaRot", "W8A8"),
        ("Eco-Tech/Qwen3-VL-30B-A3B-Instruct-w8a8-QuaRot", "W8A8_DYNAMIC"),
        ("Eco-Tech/Qwen3-VL-235B-A22B-Instruct-w8a8-QuaRot", "W8A8_DYNAMIC"),
    )
    for checkpoint, quant_type in matches:
        quant_map = lookup_curated_checkpoint(checkpoint)
        assert quant_map is not None and quant_map.provenance.checkpoint_id == checkpoint
        assert quant_map.model_quant_type == quant_type
    qwen = sim.parse_case(_case(QWEN_INT8)).model
    assert len(qwen.layer_plans) == 48 and (qwen.num_experts, qwen.top_k) == (128, 8)
    assert all(p.attention == "gqa" and p.num_shared_experts == 0 for p in qwen.layer_plans)
    cache = lookup_curated_checkpoint(QWEN_C8).cache_rule
    assert (cache.kv_tag, cache.kv_scale_dtype, cache.kv_offset_dtype) == ("C8", "fp32", "int8")
    for hardware in (A2, *A3):
        case = _case(QWEN_C8, hardware, dp=2, tp=2)
        model = sim.parse_case(case).model
        assert len(model.layer_plans) == 94
        assert model.num_experts == 128 and model.top_k == 8
        assert all(layer.num_shared_experts == 0 for layer in model.layer_plans)
        assert _op(_decode(case)[0], ".qkv").precision_abi.value.weight_dtype == "int8"
        assert model.kv_dtype == "int8"


def test_hardware_quant_capability_and_shipping_abi():
    registry = default_abi_registry()
    profiles = ((A2, "a2"), *((sku, "a3") for sku in A3),
                (DT, "a5"), ("Ascend950DT_9581", "a5"), *((sku, "a5") for sku in PR))
    for sku, arch in profiles:
        raw = _case(QWEN, sku, quant="bf16")
        ops = _decode(raw)[0]
        projection = _op(ops, ".qkv")
        assert projection.precision_abi.value.weight_dtype == "bf16"
        assert registry.is_shipping_available("aclnnFusedInferAttentionScore", arch)
        assert registry.is_shipping_available("aclnnGroupedMatmul", arch)
        assert registry.is_shipping_available("HcclAlltoAll", arch)
        assert _op(ops, ".dispatch").family == "alltoall"
        if arch in {"a2", "a3"}:
            for quant in ("mxfp4", "mxfp8"):
                try:
                    _case(QWEN, sku, quant=quant)
                except sim.ModelingError as exc:
                    assert str(exc) == f"quant_unsupported_on_hardware:{sku}:{quant}"
                else:
                    raise AssertionError(f"{sku} accepted {quant}")

    dynamic = _op(_decode(_case(QWEN, DT, quant="w8a8_dynamic"))[0], ".qkv")
    assert dynamic.precision_abi.value.weight_dtype == "int8"
    assert dynamic.precision_abi.value.act_scale_dtype == "fp32"
    overlay = load_tilelang_calibration("npu_arch_3510")
    assert overlay.arch_preset == "npu_arch_3510"
    assert 0 < overlay.cube_attainment("bf16") <= 1


def test_gemma_parallel_ffn_and_mxfp4_scale_planes():
    raw = _case(GEMMA_MX, PR[1])
    plan = sim.parse_case(raw).model.layer_plans
    assert len(plan) == 30
    assert tuple(p.index for p in plan if p.k_eq_v) == (5, 11, 17, 23, 29)
    assert all(p.kv_owner_layer_id == p.index for p in plan)
    assert (plan[0].window, plan[0].head_dim, plan[0].num_kv_heads) == (1024, 256, 8)
    assert (plan[5].window, plan[5].head_dim, plan[5].num_kv_heads) == (0, 512, 2)
    ops = _decode(raw, layer_limit=6)[0]
    global_qkv = _op(ops, ".qkv", 5)
    assert global_qkv.local_shape == (16, 3072, 2816)
    assert global_qkv.execution.attention.k_eq_v_runtime_cloned_v.value
    assert _op(ops, ".shared.gate_up").local_shape == (16, 1056, 2816)
    assert _op(ops, ".shared.swiglu").family == "geglu"
    assert _op(ops, ".expert_act").family == "geglu"
    expert = _op(ops, ".expert_up")
    _assert_balanced(expert, tokens=16, experts=128, top_k=8, ep=4)
    abi = expert.precision_abi.value
    assert (abi.input_dtype, abi.weight_dtype, abi.compute_dtype) == ("fp4_e2m1", "mxfp4", "mxfp4")
    assert abi.weight_layout == "fp4_group32_packed"
    assert abi.weight_block == (1, 32) and abi.act_group_size == 32
    assert abi.weight_scale_dtype == abi.act_scale_dtype == "fp8_e8m0"
    assert expert.quant.packed_weight_bytes.value - expert.quant.weight_payload_bytes.value == 32 * 1408 * (2816 // 32)


def test_longcat_router_conserves_identity_and_learned_assignments():
    raw = _case(LONGCAT, PR[0], dp=4, tp=2)
    model = sim.parse_case(raw).model
    assert len(model.layer_plans) == 28
    assert all(plan.attention == "mla" for plan in model.layer_plans)
    assert [plan.ffn for plan in model.layer_plans] == ["moe", "dense"] * 14
    assert (model.num_experts, model.zero_expert_num, model.top_k) == (256, 128, 12)
    ops = _decode(raw, sequences=16, layer_limit=2)[0]
    expert = _op(ops, ".expert_up")
    ledger = _ledger(expert)
    assert ledger.basis == "forced_balanced_integer_counts"
    assert ledger.global_expert_rows == (2,) * 256
    assert ledger.shortcut_expert_rows == (2,) * 128
    assert ledger.rank_assignment_rows == (64,) * 8
    assert sum(ledger.rank_assignment_rows) + sum(ledger.shortcut_expert_rows) == 64 * 12
    assert expert.local_shape == (64, 2048, 3072)
    assert expert.flops == 2 * 64 * 2048 * 3072

    for sp, kind, extra in (
        (True, "vllm_ascend_sp_mc2", {"native_moe_protocol": {"kind": "arch35_fullmesh"}}),
        (False, "vllm_ascend_mc2_tp", {"moe_token_partition": {"kind": "vllm_ascend_mc2_tp_slice"}}),
    ):
        sfe_case = _case(LONGCAT, DT, dp=1, tp=8, sp=sp, moe_comm_mode="mc2")
        sfe_case["runtime"]["kernels"].update(
            {"force_eplb_source": {"kind": kind, "global_bs": 0}, **extra}
        )
        with pytest.raises(sim.ModelingError, match="source_force_eplb_unsupported_for_zero_experts"):
            _decode(sfe_case, sequences=64, layer_limit=2)


def test_bailing_hybrid_dense_prefix_shared_expert_and_kda_verify_ceiling():
    for proposals, accepted in ((3, 2), (7, 4)):
        raw = _case(BAILING, "Ascend950DT_9581", spec_method="ngram",
                    mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted)
        case = sim.parse_case(raw)
        plans = case.model.layer_plans
        assert len(plans) == 64
        assert [p.attention for p in plans] == ["kda", "kda", "kda", "mla"] * 16
        assert plans[0].ffn == "dense" and plans[0].num_shared_experts == 0
        assert all(p.ffn == "moe" and p.num_shared_experts == 1 for p in plans[1:])
        assert all(p.expert_latent_size == 1024 for p in plans[1:])
        q = proposals + 1
        graphs = _decode(case, tokens=q, layer_limit=4)
        ops = graphs[0]
        scan = _op(ops, ".recurrent_scan0")
        assert scan.execution.lowering.native_kind.value.value == "RecurrentKda"
        assert scan.local_shape == (16 * q, 8, 128, 128)
        assert scan.execution.attention.sequence_tokens == (q,) * 16
        assert default_abi_registry().is_shipping_available("RecurrentKda", "a5")
        assert _op(ops, ".latent_down", 1).local_shape == (16 * q, 1024, 4096)
        assert _op(ops, ".latent_up", 1).local_shape == (16 * q, 4096, 1024)
        _assert_balanced(_op(ops, ".expert_up", 1), tokens=16 * q, experts=256, top_k=8, ep=4)
        assert {view.draft_advanced_tokens for view in graphs.request_views[0]} == {accepted}


def test_speculation_separates_verify_kv_from_commit_and_replays_aclgraph():
    for proposals, accepted in ((3, 2), (7, 4)):
        q = proposals + 1
        raw = _case(dp=4, tp=1, graph_capture_mode="full", spec_method="ngram",
                    mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted)
        case = sim.parse_case(raw)
        assert _resolve_speculative_tokens(
            case, output_budget=None, tokens_per_seq=None, emitted_tokens_per_seq=None,
        ) == (q, float(accepted))
        graphs = _decode(case, sequences=4, tokens=q)
        assert all(view.q_len == 1 and view.draft_proposal_tokens == proposals
                   and view.draft_advanced_tokens == accepted
                   for views in graphs.request_views.values() for view in views)
        assert _op(graphs[0], ".qkv").local_shape[0] == 4 * q
        store = _op(graphs[0], ".cache")
        assert store.execution.attention.cache_kind.value == "gqa"
        assert store.local_shape[0] == 4 * q
        assert store.mte3_bytes == 4 * q * 2 * 4 * 128 * 2
        _assert_balanced(_op(graphs[0], ".expert_up"), tokens=16 * q, experts=128, top_k=8, ep=4)
        report = sim.graph_costs(case, graphs, compact=True, isolated=False)
        assert report["replay_scope"] == "full"
        assert isfinite(report["duration_ms"]) and report["duration_ms"] > 0


def test_pd_asymmetric_rank_handoff_conserves_destination_kv():
    scenario = {"layers": 1, "prompt_tokens": 16, "output_tokens": 2, "concurrency": 4}
    prefill = _case(dp=2, tp=2, **scenario)
    decode = _case(dp=4, tp=1, **scenario)
    bandwidth = 12.5e9
    response = sim.predict_pd({
        **prefill,
        "pools": {"prefill": {}, "decode": {"machine": decode["machine"], "runtime": decode["runtime"]}},
        "connector": {"bytes_per_s": bandwidth},
    }, trace_limit=0, event_limit=0)
    assert response["status"] == "modeled"
    execution = response["execution"]
    assert execution["handoffs"] == 4
    kv_bytes = 16 * 2 * 4 * 128 * 2
    assert execution["handoff_bytes"] == 4 * kv_bytes
    for handoff, request in zip(execution["pd_handoffs"], response["requests"], strict=True):
        assert handoff["request_id"] == request["request_id"]
        assert handoff["transport_binding"] == "actual_rank"
        assert len(handoff["source_ranks"]) == 2 and len(handoff["destination_ranks"]) == 1
        assert sum(row["payload_bytes"] for row in handoff["transfers"]) == kv_bytes
        transfer_ms = handoff["complete_ms"] - request["first_token_abs_ms"]
        assert isclose(transfer_ms, execution["handoff_bytes"] / bandwidth * 1000, abs_tol=1e-9)
        assert handoff["complete_ms"] < request["finish_ms"]


def test_wave1_grouped_matmul_weight_traffic_tracks_active_experts():
    # Wave 1 device-kernel means, in microseconds. Same M/K/N and 64 resident banks.
    observations = {"bf16": (446.696, 63.826), "int8": (248.655, 35.112)}
    case = sim.parse_case(sim.compose_case(QWEN, DT, tp=1, ep=1, quant="bf16"))
    peak_bytes_per_second = case.machine.dies[0].hbm_read_bytes_per_s
    assert peak_bytes_per_second == 4e12
    for dtype, (balanced_measured, skewed_measured) in observations.items():
        calls = [build_native_call({
            "api": "aclnnGroupedMatmulV5", "m": 512, "k": 5120, "n": 2304,
            "dtype": dtype, "output_dtype": "bf16", "expert_rows": rows,
        }) for rows in ((8,) * 64, (128,) * 4 + (0,) * 60)]
        balanced, skewed = (call.ops[0] for call in calls)
        assert balanced.flops == skewed.flops == 2 * 512 * 5120 * 2304
        for op, peak_to_average in ((balanced, 1.0), (skewed, 16.0)):
            rows = op.execution.matrix.value.grouped.value.group_list
            assert max(rows) / (sum(rows) / len(rows)) == peak_to_average
        payload = 5120 * 2304 * (2 if dtype == "bf16" else 1)
        balanced_bytes = balanced.quant.packed_weight_bytes.value
        skewed_bytes = skewed.quant.packed_weight_bytes.value
        assert balanced_bytes >= 64 * payload
        assert skewed_bytes >= 4 * payload
        assert balanced_bytes == 16 * skewed_bytes
        assert 64 * payload / peak_bytes_per_second * 1e6 <= balanced_measured
        assert 4 * payload / peak_bytes_per_second * 1e6 <= skewed_measured
