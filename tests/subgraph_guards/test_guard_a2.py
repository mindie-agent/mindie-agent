# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production A2 subgraph contracts using pinned checkpoints and clean-sheet lowering."""
from __future__ import annotations

from math import isfinite

import pytest
from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.prediction.call_builders import build_native_call
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.subgraph_guards._helpers import (
    SKU_A2,
    SKU_A3_9362,
    SKU_A3_9382,
    SKU_A5_DT,
    SKU_A5_PR,
    DecodeRequest,
    VerifyRequest,
    build_clean_graph,
    build_spec,
    compile_clean_step,
    find_op_suffix,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

QWEN = "qwen3-30b-a3b"
QWEN_INT8 = "Eco-Tech/Qwen3-30B-A3B-w8a8"
QWEN_C8 = "Eco-Tech/Qwen3-235B-A22B-Instruct-2507-w8a8c8-QuaRot"
GEMMA_MX = "Eco-Tech/gemma-4-26B-A4B-it-w4a4-mxfp4"
BAILING = "Eco-Tech/Ling-3.1-flash-w4a8"
LONGCAT = "longcat-flash-lite"
DT = SKU_A5_DT
A2 = SKU_A2
A3 = (SKU_A3_9362, SKU_A3_9382)
PR = SKU_A5_PR
CONTEXT = 2048


def test_qwen_parallel_groups_and_balanced_weight_reads() -> None:
    global_batch = 128
    for dp, tp, ep in ((1, 4, 4), (4, 1, 4), (2, 2, 4), (8, 1, 8), (4, 2, 8)):
        spec = build_spec(
            QWEN, DT, dp=dp, tp=tp, ep=ep, quant="w8a8",
            moe_comm_mode="alltoall", fused_mc2=0, graph_capture="eager", layers=1,
        )
        built = build_clean_graph(spec, DecodeRequest(bs=global_batch // dp, ctx=CONTEXT))
        assert len(built.nodes_by_rank) == dp
        batch = global_batch // dp
        assert tuple(len(views) for views in dict(built.request.requests_by_replica).values()) == (batch,) * dp
        assert sum(len(views) for views in dict(built.request.requests_by_replica).values()) == global_batch
        for _replica, nodes in built.nodes_by_rank:
            assert find_op_suffix(nodes, ".qkv", layer=0).logical_outputs[0].shape == (batch, 5120 // tp)
            reductions = [n for n in nodes if n.semantic_kind == "allreduce" and n.layer_idx == 0]
            assert len(reductions) == int(tp > 1)
            for op in reductions:
                assert op.sharding.comm_group_size.value_or(tp) == tp
            dispatch = find_op_suffix(nodes, ".dispatch", layer=0)
            combine = find_op_suffix(nodes, ".combine", layer=0)
            assert dispatch.semantic_kind == "alltoall"
            assert combine.semantic_kind == "alltoall"
            assert balanced_expert_rows(global_batch * 8 // ep, 128 // ep) == (global_batch * 8 // 128,) * (128 // ep)
            # W8A8 can fuse gate/up with SwiGLU and the down-input quantizer.
            gate_up, down = (
                n for n in nodes if n.layer_idx == 0
                and n.execution.moe.expert_slot_weight_kind.present
            )
            assert gate_up.semantic_kind == down.semantic_kind == "grouped_gemm"
            assert gate_up.execution.moe.expert_slot_weight_kind.value == "gate_up"
            assert down.execution.moe.expert_slot_weight_kind.value == "down"


def test_ep8_mc2_and_alltoall_lower_distinct_transport() -> None:
    for dp, tp in ((8, 1), (4, 2)):
        mc2_spec = build_spec(
            QWEN, DT, dp=dp, tp=tp, ep=8, quant="w8a8",
            moe_comm_mode="mc2", fused_mc2=1, graph_capture="eager", layers=1,
        )
        mc2_nodes = rank_nodes(build_clean_graph(mc2_spec, DecodeRequest(bs=128 // dp, ctx=CONTEXT)).nodes_by_rank, 0)
        dispatch = find_op_suffix(mc2_nodes, ".dispatch", layer=0)
        combine = find_op_suffix(mc2_nodes, ".unpack", layer=0)
        assert dispatch.semantic_kind == "mc2_protocol"
        assert combine.semantic_kind == "mc2_protocol"

        a2a_spec = build_spec(
            QWEN, DT, dp=dp, tp=tp, ep=8, quant="w8a8",
            moe_comm_mode="alltoall", fused_mc2=0, graph_capture="eager", layers=1,
        )
        a2a_nodes = rank_nodes(build_clean_graph(a2a_spec, DecodeRequest(bs=128 // dp, ctx=CONTEXT)).nodes_by_rank, 0)
        assert not any(n.semantic_kind == "mc2_protocol" for n in a2a_nodes)
        assert find_op_suffix(a2a_nodes, ".dispatch", layer=0).semantic_kind == "alltoall"


def test_source_force_eplb_enforces_compatible_communicator() -> None:
    valid_spec = build_spec(
        QWEN, DT, dp=1, tp=4, ep=4, sp=True, quant="w8a8",
        moe_comm_mode="mc2", force_eplb=True, graph_capture="eager", layers=1,
    )
    contracts = resolve_contracts(valid_spec)
    assert contracts.case.runtime.routing.get("policy") == "balanced"
    assert "force_eplb_source" in contracts.case.runtime.kernels
    compiled = compile_clean_step(valid_spec, DecodeRequest(bs=17, ctx=CONTEXT), evaluate=True)
    assert compiled.span_ns > 0

    invalid_spec = build_spec(
        QWEN, DT, dp=1, tp=4, ep=2, sp=False, quant="w8a8",
        moe_comm_mode="mc2", force_eplb=True, graph_capture="eager", layers=1,
    )
    with pytest.raises(sim.ModelingError, match="force_eplb_requires_compatible_communicator"):
        resolve_contracts(invalid_spec)


def test_curated_checkpoint_geometry_and_quantization() -> None:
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
        quant_map = lookup_curated_checkpoint(checkpoint).value
        assert quant_map.provenance.checkpoint_id == checkpoint
        assert quant_map.model_quant_type == quant_type

    qwen = resolve_contracts(build_spec(QWEN_INT8, DT, tp=4, ep=4)).case.model
    assert len(qwen.layer_plans) == 48 and (qwen.num_experts, qwen.top_k) == (128, 8)
    assert all(p.attention == "gqa" and p.num_shared_experts == 0 for p in qwen.layer_plans)

    c8_map = lookup_curated_checkpoint(QWEN_C8).value
    assert (c8_map.cache_rule.kv_tag, c8_map.cache_rule.kv_scale_dtype, c8_map.cache_rule.kv_offset_dtype) == (
        "C8", "fp32", "int8",
    )
    c8_qspec = quant_spec_from_checkpoint_map(c8_map)
    assert c8_qspec.format_for("qkv") == "int8" and c8_qspec.kv_dtype == "int8"
    for hardware in (A2, *A3):
        model = resolve_contracts(build_spec(QWEN_C8, hardware, dp=2, tp=2, ep=4, quant="w8a8")).case.model
        assert len(model.layer_plans) == 94
        assert model.num_experts == 128 and model.top_k == 8
        assert all(layer.num_shared_experts == 0 for layer in model.layer_plans)


def test_hardware_quant_capability_and_shipping_abi() -> None:
    registry = default_abi_registry()
    profiles = ((A2, "a2"), *((sku, "a3") for sku in A3), (DT, "a5"), (PR, "a5"))
    for sku, arch in profiles:
        spec = build_spec(QWEN, sku, tp=4, ep=4, quant="bf16", moe_comm_mode="alltoall", fused_mc2=0, layers=1)
        nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=16, ctx=CONTEXT)).nodes_by_rank, 0)
        assert find_op_suffix(nodes, ".qkv", layer=0).logical_outputs[0].dtype.value == "bf16"
        assert registry.is_shipping_available("aclnnFusedInferAttentionScore", arch)
        assert registry.is_shipping_available("aclnnGroupedMatmul", arch)
        assert registry.is_shipping_available("HcclAlltoAll", arch)
        assert find_op_suffix(nodes, ".dispatch", layer=0).semantic_kind == "alltoall"
        if arch in {"a2", "a3"}:
            for quant in ("mxfp4", "mxfp8"):
                with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
                    resolve_contracts(build_spec(QWEN, sku, tp=4, ep=4, quant=quant))

    overlay = load_tilelang_calibration("npu_arch_3510")
    assert overlay.arch_preset == "npu_arch_3510"
    assert 0 < overlay.cube_attainment("bf16") <= 1


def test_gemma_parallel_ffn_and_mxfp4_scale_planes() -> None:
    gemma_map = lookup_curated_checkpoint(GEMMA_MX).value
    qspec = quant_spec_from_checkpoint_map(gemma_map)
    assert (qspec.format_for("routed_expert"), qspec.scale_format, qspec.activation_group_size) == (
        "mxfp4", "fp8_e8m0", 32,
    )
    contracts = resolve_contracts(build_spec(GEMMA_MX, PR, tp=4, ep=4, quant="mxfp4"))
    plan = contracts.case.model.layer_plans
    assert len(plan) == 30
    assert tuple(p.index for p in plan if p.k_eq_v) == (5, 11, 17, 23, 29)
    assert all(p.kv_owner_layer_id == p.index for p in plan)
    assert (plan[0].window, plan[0].head_dim, plan[0].num_kv_heads) == (1024, 256, 8)
    assert (plan[5].window, plan[5].head_dim, plan[5].num_kv_heads) == (0, 512, 2)
    nodes = rank_nodes(
        build_clean_graph(build_spec(GEMMA_MX, PR, tp=4, ep=4, quant="mxfp4", layers=6), DecodeRequest(bs=16, ctx=CONTEXT)).nodes_by_rank,
        0,
    )
    assert find_op_suffix(nodes, ".qkv", layer=5).logical_outputs[0].shape[0] == 16
    assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 0 for n in nodes)


def test_longcat_router_conserves_identity_and_learned_assignments() -> None:
    spec = build_spec(LONGCAT, PR, dp=4, tp=2, ep=8, quant="bf16", moe_comm_mode="alltoall", fused_mc2=0)
    model = resolve_contracts(spec).case.model
    assert len(model.layer_plans) == 28
    assert all(plan.attention == "mla" for plan in model.layer_plans)
    assert [plan.ffn for plan in model.layer_plans] == ["moe", "dense"] * 14
    assert (model.num_experts, model.zero_expert_num, model.top_k) == (256, 128, 12)
    compiled = compile_clean_step(
        build_spec(LONGCAT, PR, dp=4, tp=2, ep=8, quant="bf16", moe_comm_mode="alltoall", fused_mc2=0, layers=2),
        DecodeRequest(bs=64, ctx=CONTEXT),
        evaluate=True,
    )
    assert compiled.span_ns > 0
    nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
    assert find_op_suffix(nodes, ".expert_up", layer=0).semantic_kind == "grouped_gemm"


def test_bailing_hybrid_dense_prefix_shared_expert_and_kda_verify_ceiling() -> None:
    for proposals, accepted in ((3, 2), (7, 4)):
        spec = build_spec(
            BAILING, DT, tp=4, ep=4, spec_method="ngram", admission_tier="counterfactual_hypothesis",
            proposal_tokens=proposals, acceptance_length=float(accepted),
        )
        case = resolve_contracts(spec).case
        plans = case.model.layer_plans
        assert len(plans) == 64
        assert [p.attention for p in plans] == ["kda", "kda", "kda", "mla"] * 16
        assert plans[0].ffn == "dense" and plans[0].num_shared_experts == 0
        assert all(p.ffn == "moe" and p.num_shared_experts == 1 for p in plans[1:])
        assert all(p.expert_latent_size == 1024 for p in plans[1:])
        q = proposals + 1
        built = build_clean_graph(
            build_spec(
                BAILING, DT, tp=4, ep=4, spec_method="ngram", admission_tier="counterfactual_hypothesis",
                proposal_tokens=proposals, acceptance_length=float(accepted), layers=4,
            ),
            VerifyRequest(bs=16, ctx=CONTEXT, proposal_tokens=proposals, accepted_tokens=accepted - 1),
        )
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert any(n.semantic_kind == "kda" and n.layer_idx == 0 for n in nodes)
        assert default_abi_registry().is_shipping_available("RecurrentKda", "a5")
        assert {v.draft_advanced_tokens for v in dict(built.request.requests_by_replica)[0]} == {accepted}
        assert built.step.verify_width == q


def test_speculation_separates_verify_kv_from_commit_and_replays_aclgraph() -> None:
    for proposals, accepted in ((3, 2), (7, 4)):
        q = proposals + 1
        spec = build_spec(
            QWEN, DT, dp=4, tp=1, ep=4, quant="w8a8", graph_capture="full",
            spec_method="ngram", proposal_tokens=proposals, acceptance_length=float(accepted), layers=1,
        )
        case = resolve_contracts(spec).case
        assert _resolve_speculative_tokens(
            case, output_budget=None, tokens_per_seq=None, emitted_tokens_per_seq=None,
        ) == (q, float(accepted + 1))
        compiled = compile_clean_step(
            spec,
            VerifyRequest(bs=4, ctx=CONTEXT, proposal_tokens=proposals, accepted_tokens=accepted - 1),
            evaluate=True,
        )
        assert compiled.capture_audit.present and compiled.capture_audit.value.effective_scope == "full"
        assert isfinite(compiled.span_ms) and compiled.span_ms > 0
        nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
        assert find_op_suffix(nodes, ".qkv", layer=0).logical_outputs[0].shape[0] == 4 * q
        assert find_op_suffix(nodes, ".kv_cache_store", layer=0).logical_outputs[0].shape[0] == 4 * q


def test_pd_asymmetric_rank_handoff_conserves_destination_kv() -> None:
    pf = resolve_contracts(build_spec(QWEN, DT, dp=2, tp=2, ep=4, layers=1, prompt_tokens=16, output_tokens=2, concurrency=4, role="pd_prefill"))
    dc = resolve_contracts(build_spec(QWEN, DT, dp=4, tp=1, ep=4, layers=1, prompt_tokens=16, output_tokens=2, concurrency=4, role="pd_decode"))
    plan = pd_handoff_plan(pf.case, dc.case, tokens=16)
    kv_bytes = 16 * 2 * 4 * 128 * 2
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == kv_bytes
    assert len(plan["source_rank_bytes"]) == 2
    assert len(plan["destination_rank_bytes"]) == 1


def test_wave1_grouped_matmul_weight_traffic_tracks_active_experts() -> None:
    observations = {"bf16": (446.696, 63.826), "int8": (248.655, 35.112)}
    case = resolve_contracts(build_spec(QWEN, DT, tp=1, ep=1, quant="bf16")).case
    peak_bytes_per_second = case.machine.dies[0].hbm_read_bytes_per_s.value
    assert peak_bytes_per_second == 4e12
    for dtype, (balanced_measured, skewed_measured) in observations.items():
        calls = [
            build_native_call({
                "api": "aclnnGroupedMatmulV5",
                "m": 512,
                "k": 5120,
                "n": 2304,
                "dtype": dtype,
                "output_dtype": "bf16",
                "expert_rows": rows,
            })
            for rows in ((8,) * 64, (128,) * 4 + (0,) * 60)
        ]
        balanced, skewed = (call.ops[0] for call in calls)
        assert balanced.logical_outputs[0].shape == skewed.logical_outputs[0].shape == (512, 2304)
        for op, peak_to_average in ((balanced, 1.0), (skewed, 16.0)):
            rows = op.execution.matrix.value.grouped.value.group_rows
            assert max(rows) / (sum(rows) / len(rows)) == peak_to_average
        payload = 5120 * 2304 * (2 if dtype == "bf16" else 1)
        balanced_bytes = balanced.quant.packed_weight_bytes.value
        skewed_bytes = skewed.quant.packed_weight_bytes.value
        assert balanced_bytes >= 64 * payload
        assert skewed_bytes >= 4 * payload
        assert balanced_bytes == 16 * skewed_bytes
        assert 64 * payload / peak_bytes_per_second * 1e6 <= balanced_measured
        assert 4 * payload / peak_bytes_per_second * 1e6 <= skewed_measured
