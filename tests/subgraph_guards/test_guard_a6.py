# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi K2/K3 shipping graphs and KDA silicon boundary guards."""
from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.ops import packed_weight_bytes
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction.call_builders import build_native_call
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.graph_analysis import analysis_view
from mindie_agent.sim.prediction.network.capacity_window import capacity_window
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.primitives import load_primitives, load_tilelang_calibration
from mindie_agent.sim.resolve.stack_solvers import mega_moe_model_eligible
from mindie_agent.sim.schema.common import ModelingError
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
    build_clean_graph,
    build_spec,
    evaluate_clean_modeling,
    find_op_suffix,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

DT = SKU_A5_DT
PR = SKU_A5_PR
ARCH22 = (SKU_A2, SKU_A3_9362, SKU_A3_9382)
K2_W4 = "Eco-Tech/KIMI-k2-Instruct-0905-W4A8-QuaRot"
K3_W4 = "Eco-Tech/Kimi-K3-w4a8"
K31_W4 = "Eco-Tech/Kimi-K3.1-Pro-w4a8"
K31_MX = "Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp"


def test_a6_curated_checkpoints_and_skus() -> None:
    lanes = (
        (K2_W4, "kimi-k2", ARCH22[0], "int4", 61),
        ("Eco-Tech/KIMI-k2-Instruct-0905-W8A8-QuaRot", "kimi-k2", DT, "int8", 61),
        ("Eco-Tech/KIMI-k2-Thinking-W8A8-QuaRot", "kimi-k2-thinking", ARCH22[1], "int8", 61),
        ("Eco-Tech/Kimi-K2.5-w4a8", "kimi-k2.5", ARCH22[2], "int4", 61),
        ("Eco-Tech/Kimi-K2.6-w4a8", "kimi-k2.6", PR, "int4", 61),
        (K3_W4, "kimi-k3", ARCH22[2], "int4", 93),
        (K31_W4, "kimi-k3.1", DT, "int4", 93),
        (K31_MX, "kimi-k3.1", PR, "mxfp4", 93),
    )
    for checkpoint, model, hardware, expert_fmt, layers in lanes:
        qmap = lookup_curated_checkpoint(checkpoint).value
        qspec = quant_spec_from_checkpoint_map(qmap)
        assert qspec.format_for("routed_expert") == expert_fmt, checkpoint
        parsed = resolve_contracts(build_spec(checkpoint, hardware, dp=2, tp=2, ep=4)).case
        assert (parsed.model.name, parsed.model.layers) == (model, layers), checkpoint
        plans = Counter(plan.attention for plan in parsed.model.layer_plans)
        assert plans == ({"kda": 69, "mla": 24} if layers == 93 else {"mla": 61}), checkpoint
        nodes = rank_nodes(
            build_clean_graph(build_spec(checkpoint, hardware, dp=2, tp=2, ep=4, layers=4), DecodeRequest(bs=4, ctx=1024)).nodes_by_rank,
            0,
        )
        assert any(n.semantic_kind == "grouped_gemm" for n in nodes), checkpoint

    for hardware in ARCH22:
        with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
            resolve_contracts(build_spec("kimi-k3.1", hardware, dp=2, tp=2, ep=4, quant="mxfp4"))
        with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED"):
            resolve_contracts(build_spec("kimi-k2", hardware, dp=2, tp=2, ep=4, kv_cache_dtype="fp8_e4m3"))


def test_a6_forced_eplb_topologies() -> None:
    for model, dp, tp, ep, batch, experts, top_k in (
        ("kimi-k2", 8, 1, 8, 32, 384, 8),
        ("kimi-k2", 4, 2, 8, 32, 384, 8),
        ("kimi-k2", 2, 4, 8, 32, 384, 8),
        ("kimi-k3", 4, 8, 32, 56, 896, 16),
        ("kimi-k3.1", 4, 8, 32, 56, 896, 16),
    ):
        label = f"{model} DP{dp}/TP{tp}/EP{ep}"
        spec = build_spec(model, DT, dp=dp, tp=tp, ep=ep, sp=False, graph_capture="eager", fused_mc2=0, moe_comm_mode="alltoall", layers=4)
        built = build_clean_graph(spec, DecodeRequest(bs=batch // dp, ctx=1024))
        parallel = built.deployment.runtime.parallel
        assert (parallel.dp, parallel.tp, parallel.ep) == (dp, tp, ep), label
        assert len(built.nodes_by_rank) == dp, label
        for replica, nodes in built.nodes_by_rank:
            assert len(dict(built.request.requests_by_replica)[replica]) == batch // dp, label
            reductions = [
                n for n in nodes if (n.semantic_kind == "allreduce" and n.op_id.endswith(".attn_allreduce"))
                or (n.semantic_kind == "reduce_scatter" and n.op_id.endswith(".sp_post_attn_reduce_scatter"))
            ]
            assert [n.layer_idx for n in reductions] == (list(range(4)) if tp > 1 else []), label
            assert all(n.sharding.comm_group_size.value == tp for n in reductions), label
            if tp == 1:
                assert not any(n.semantic_kind == "allreduce" for n in nodes), label
            assert find_op_suffix(nodes, ".dispatch", layer=1).semantic_kind == "alltoall", label
            assert find_op_suffix(nodes, ".combine", layer=1).semantic_kind == "alltoall", label
        rows = balanced_expert_rows(batch * top_k // ep, experts // ep)
        assert sum(rows) * ep == batch * top_k, label


def test_a6_kda_speculation_and_dspark_companions() -> None:
    for model_id, draft_kind in (("kimi-k3", "gqa"), ("kimi-k3.1", "mla")):
        for proposals, accepted in ((3, 2), (7, 4)):
            label = f"{model_id} spec={proposals}->{accepted}"
            spec = build_spec(
                model_id, DT, dp=4, tp=8, ep=32, sp=False, graph_capture="eager", fused_mc2=0,
                prompt_tokens=1024, output_tokens=8, concurrency=16,
                spec_method="dspark", proposal_tokens=proposals, acceptance_length=float(accepted),
                recover_ssm=True, stack_pin="nightly",
            )
            contracts = resolve_contracts(spec)
            parsed = contracts.case
            assert parsed.model.auxiliary.present and parsed.model.auxiliary.value.dspark.present
            assert parsed.model.auxiliary.value.dspark.value.attention_kind == draft_kind, label
            assert parsed.model.auxiliary.value.dspark.value.layers == 5, label

            width = proposals + 1
            built = build_clean_graph(
                build_spec(
                    model_id, DT, dp=4, tp=8, ep=32, sp=False, graph_capture="eager", fused_mc2=0,
                    spec_method="dspark", proposal_tokens=proposals, acceptance_length=float(accepted),
                    recover_ssm=True, layers=4, stack_pin="nightly",
                ),
                VerifyRequest(bs=4, ctx=1024, proposal_tokens=proposals, accepted_tokens=accepted - 1),
            )
            assert {(v.q_len, v.draft_proposal_tokens, v.draft_advanced_tokens) for v in dict(built.request.requests_by_replica)[0]} == {
                (1 + proposals, proposals, accepted),
            }, label
            nodes = rank_nodes(built.nodes_by_rank, 0)
            # RecoverSSM fuses the KDA recurrence and speculative state
            # verification. A second standalone scan would double-charge it.
            scan, = (n for n in nodes if n.semantic_kind == "recover_ssm" and n.layer_idx == 0)
            assert scan.execution.lowering.native_kind.value.value == "_kda_recoverssm_verify_kernel", label
            assert not any(n.semantic_kind == "kda" and n.layer_idx == 0 for n in nodes), label
            assert any(n.semantic_kind == "acceptance" for n in nodes), label

            active = Memory(parsed).cache_pool_breakdown(1024, padded=True)
            assert active["query_tokens"] == width, label
            components = active["by_component"]
            assert components["recurrent_state"] == 69 * 12 * 128 * 128 * 4, label
            assert components["replay_records"] == 69 * width * 12 * 1024, label

            query, emitted = _resolve_speculative_tokens(parsed, tokens_per_seq=None, emitted_tokens_per_seq=None)
            assert (query, emitted) == (width, float(accepted + 1)), label
            window = capacity_window(
                parsed, context=1024, tokens_per_seq=query,
                emitted_tokens_per_seq=emitted, output_budget=8,
            )
            assert window["window"]["steps_per_wave"] == (8 + int(emitted) - 1) // int(emitted), label


def test_a6_dspark_standalone_and_context_prepare() -> None:
    for draft, kind in (("kimi-k3-dspark", "gqa"), ("kimi-k3-dspark-block5", "mla")):
        spec = build_spec(draft, DT, dp=2, tp=2, ep=1)
        with pytest.raises(ModelingError, match=f"model_standalone_draft_unsupported:{draft}"):
            resolve_contracts(spec)
        model = load_model(draft)
        assert model.is_standalone_draft and model.layers == 5, draft
        assert {plan.attention for plan in model.layer_plans} == {kind}, draft
        assert {i for i, layer in enumerate(model.layer_plans) if layer.attention == kind} == set(range(5)), draft
        assert not any(layer.num_experts for layer in model.layer_plans), draft


def test_a6_kda_pcp_and_mla_dcp_collectives() -> None:
    for degree in (1, 2):
        pf_spec = build_spec("kimi-k3.1", DT, tp=2, ep=2, dp=1, pcp=degree, sp=False, graph_capture="eager", layers=4)
        pf_nodes = rank_nodes(build_clean_graph(pf_spec, PrefillRequest(bs=1, prompt_len=128)).nodes_by_rank, 0)
        assert any(n.semantic_kind == "kda" and n.layer_idx == 0 for n in pf_nodes), f"PCP{degree}"

        dc_spec = build_spec("kimi-k3.1", DT, tp=2, ep=2, dp=1, dcp=degree, sp=False, graph_capture="eager", layers=4)
        dc_nodes = rank_nodes(build_clean_graph(dc_spec, DecodeRequest(bs=2, ctx=1024)).nodes_by_rank, 0)
        assert any(n.semantic_kind == "kda" and n.layer_idx == 0 for n in dc_nodes), f"DCP{degree}"
        assert any(n.semantic_kind == "mla" and n.layer_idx == 3 for n in dc_nodes), f"DCP{degree}"


def test_a6_mxfp_precision_and_shared_expert_overlap() -> None:
    qmap = lookup_curated_checkpoint(K31_MX).value
    qspec = quant_spec_from_checkpoint_map(qmap)
    assert (qspec.format_for("routed_expert"), qspec.scale_format, qspec.activation_group_size) == (
        "mxfp4", "fp8_e8m0", 32,
    )
    assert qspec.format_for("linear") == "fp8_e4m3"
    for track in ("shipping", "proposed"):
        spec = build_spec(
            "kimi-k3.1", DT, tp=8, dp=4, ep=32, feature_track=track,
            fused_mc2=0, multistream_shared_expert=True, graph_capture="eager", sp=False, layers=4,
        )
        built = build_clean_graph(spec, DecodeRequest(bs=16, ctx=1024))
        assert built.step.scenario.moe_comm.multistream_shared_expert is True
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 1 for n in nodes), track


def test_a6_aclgraph_sequence_parallel_and_mc2() -> None:
    for mode, sp, mc2 in (("full", True, 1), ("eager", False, 0)):
        spec = build_spec(
            "kimi-k3.1", ARCH22[2], tp=2, dp=2, ep=4, sp=sp,
            graph_capture=mode, fused_mc2=mc2, moe_comm_mode="mc2" if mc2 else "alltoall", layers=2,
        )
        built = build_clean_graph(spec, DecodeRequest(bs=4, ctx=1024))
        assert built.step.scenario.parallel.sp is sp
        assert (built.step.scenario.capture.capture_mode == "full") == (mode == "full")
        nodes = rank_nodes(built.nodes_by_rank, 0)
        expected_comm = "mc2_protocol" if mc2 else "alltoall"
        assert find_op_suffix(nodes, ".dispatch", layer=1).semantic_kind == expected_comm


def test_a6_mxfp4_megamoe_eligibility() -> None:
    model = resolve_contracts(build_spec("kimi-k3.1", DT, tp=8, ep=8)).case.model
    plan = model.layer_plans[1]
    assert mega_moe_model_eligible(
        hidden_size=model.hidden_size,
        moe_intermediate_size=plan.moe_intermediate_size,
        ep_world=8,
        num_experts=model.num_experts,
        top_k=model.top_k,
        quant_method="mxfp4",
        routed_expert_hidden_size=plan.expert_latent_size or model.hidden_size,
    )


def test_a6_asymmetric_mooncake_handoff() -> None:
    pf = resolve_contracts(
        build_spec("kimi-k3", DT, role="pd_prefill", ttft_slo_ms=1000.0, dp=1, tp=8, ep=8, layers=4, prompt_tokens=16, output_tokens=2, concurrency=1),
    )
    dc = resolve_contracts(
        build_spec("kimi-k3", DT, role="pd_decode", tpot_slo_ms=100.0, dp=2, tp=4, ep=8, layers=4, prompt_tokens=16, output_tokens=2, concurrency=1),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=16)
    assert plan["total_transfer_bytes"] >= plan["unique_kv_bytes"] > 0
    assert len(plan["source_rank_bytes"]) == 8
    assert len(plan["destination_rank_bytes"]) == 4


def test_a6_tilelang_and_native_fp8() -> None:
    tilelang = load_tilelang_calibration("npu_arch_3510")
    assert tilelang.cube_attainment("fp8_e4m3", blockscaled=True) > 0
    for hardware in (DT, PR):
        spec = build_spec("kimi-k2", hardware, tp=2, dp=4, ep=8, quant="fp8", graph_capture="eager", layers=2)
        nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=8, ctx=1024)).nodes_by_rank, 0)
        assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 1 for n in nodes), hardware


def test_a6_speculative_serving_commit_width() -> None:
    for proposals, accepted in ((3, 2), (7, 4)):
        case = resolve_contracts(
            build_spec(
                "kimi-k3.1", DT, tp=8, ep=8, layers=1, sp=False,
                graph_capture="eager", prompt_tokens=128, output_tokens=17, concurrency=1,
                spec_method="dspark", proposal_tokens=proposals, acceptance_length=float(accepted),
                recover_ssm=True,
            ),
        ).case
        request, = case.workload.requests
        progress = Progress(request, generated=1, first_token_ms=1.0, last_token_ms=1.0)
        verify = analysis_view(case, request.request_id, proposals + 1, 128, "model", "decode")
        progress.commit(verify, at_ms=5.0)
        expected_commit = accepted + 1
        row = progress.to_dict()
        assert row["visible_context_tokens"] == expected_commit
        assert row["committed_tokens"] == 1 + expected_commit
        assert row["speculative"] == {
            "proposed_tokens": proposals,
            "accepted_tokens": expected_commit - 1,
            "rolled_back_tokens": proposals + 1 - expected_commit,
        }


def test_a6_wave2_kda_and_wave3_grouped_matmul_conservation() -> None:
    qmap = lookup_curated_checkpoint(K31_MX).value
    qspec = quant_spec_from_checkpoint_map(qmap)
    parsed = resolve_contracts(build_spec("kimi-k3.1", DT, tp=8, ep=8)).case
    die = parsed.machine.dies[0]
    cold_weight = packed_weight_bytes(qspec, 4096, 5120, "linear", source=True)
    assert cold_weight == 4096 * 5120 * (1 + 1 / 32)
    assert 0 < cold_weight / dict(die.rates)["hbm"] * 1e6 <= 9.459

    call = build_native_call({
        "api": "aclnnGroupedMatmulV4",
        "m": 192,
        "n": 2304,
        "k": 5120,
        "groups": 48,
        "expert_rows": (4,) * 48,
        "dtype": "int8",
        "output_dtype": "bf16",
    })
    op, = call.ops
    assert op.logical_outputs[0].shape == (192, 2304)
    op_flops = 2 * 192 * 5120 * 2304
    op_hbm = op.quant.packed_weight_bytes.value
    floor_us = max(
        op_hbm / dict(die.rates)["hbm"],
        op_flops / dict(die.compute_peaks)["int8"],
    ) * 1e6
    for topology, measured_us in (
        ("DP8/TP1", 197.254),
        ("DP4/TP2", 198.059),
        ("DP2/TP4", 198.016),
        ("TP8+SP", 199.464),
    ):
        assert 0 < floor_us <= measured_us, (topology, floor_us, measured_us)


def test_a6_heldout_a3_decode_resource_lower_bound() -> None:
    sku = ARCH22[1]
    assert load_primitives(sku, require_calibrated=True).sku == sku
    spec = build_spec(
        "kimi-k3", sku, tp=8, ep=8, layers=4, sp=False, quant="w4a8",
        prompt_tokens=196608, output_tokens=384, concurrency=1,
    )
    _compiled, _receipt, report = evaluate_clean_modeling(spec, DecodeRequest(bs=1, ctx=196608))
    bound_ns = report.bounds.l_hw_global_ns
    measured_ms = 11.168130059015645
    assert 0 < bound_ns <= measured_ms * 1e6, (bound_ns, measured_ms)


def test_a6_uneven_dp_pod_certifies_local_tp_and_global_ep() -> None:
    assert load_primitives(DT, require_calibrated=True).sku == DT
    spec = build_spec(
        "kimi-k3.1", DT, tp=8, dp=4, ep=32, sp=False, layers=4,
        prompt_tokens=65536, output_tokens=1, concurrency=1,
    )
    compiled, _receipt, report = evaluate_clean_modeling(spec, DecodeRequest(bs=1, ctx=65536))
    assert len(compiled.verified_program.graph.nodes_by_rank) == 4
    bound_ns = report.bounds.l_hw_global_ns
    assert 0 < bound_ns <= 35.735e6, bound_ns
