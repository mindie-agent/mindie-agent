# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production-model guards for MLA, expert exchange, and NextN decoding."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.weights import stage_weight_bytes
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.graph_analysis import analysis_view
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy, Progress
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration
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
    find_op_suffix,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

A3 = SKU_A3_9362
DT = SKU_A5_DT
LITE = "deepseek-v2-lite"


def _available_abi_names(arch: str) -> set[str]:
    snapshot = default_abi_registry().snapshot_for(arch, "9.3")
    return {
        name
        for entry in snapshot.entries
        for name in (entry.abi_id, entry.symbol_or_kernel, entry.entry_id)
    }


def test_model_geometry_and_mla_phases() -> None:
    for model, hardware, arch, layers, dense, experts, topk, shared in [
        (LITE, A3, "a3", 27, 1, 64, 6, 2),
        ("deepseek-v3", SKU_A3_9382, "a3", 61, 3, 256, 8, 1),
        ("deepseek-r1", SKU_A2, "a2", 61, 3, 256, 8, 1),
        ("glm-5.1", DT, "a5", 78, 3, 256, 8, 1),
        (LITE, SKU_A5_PR, "a5", 27, 1, 64, 6, 2),
        ("glm-5.1", SKU_A5_PR, "a5", 78, 3, 256, 8, 1),
    ]:
        contracts = resolve_contracts(
            build_spec(model, hardware, tp=4, ep=4, quant="bf16", sp=False, graph_capture="eager", moe_comm_mode="alltoall"),
        )
        parsed = contracts.case
        spec_model = parsed.model
        assert parsed.machine.sku == hardware
        assert (spec_model.layers, spec_model.num_experts, spec_model.top_k, spec_model.num_shared_experts) == (
            layers, experts, topk, shared,
        )
        assert [p.ffn for p in spec_model.layer_plans] == ["dense"] * dense + ["moe"] * (layers - dense)
        assert all((p.attention, p.kv_lora_rank, p.qk_rope_head_dim) == ("mla", 512, 64) for p in spec_model.layer_plans)

        s1 = build_spec(model, hardware, tp=4, ep=4, quant="bf16", sp=False, graph_capture="eager", moe_comm_mode="alltoall", layers=1)
        prefill = rank_nodes(build_clean_graph(s1, PrefillRequest(bs=4, prompt_len=16)).nodes_by_rank, 0)
        decode = rank_nodes(build_clean_graph(s1, DecodeRequest(bs=4, ctx=4096)).nodes_by_rank, 0)
        index = _available_abi_names(arch)
        if model == "glm-5.1":
            plan = spec_model.layer_plans[0]
            assert (plan.index_heads, plan.index_dim, plan.index_topk) == (32, 128, 2048)
            assert any(n.semantic_kind == "indexer" for n in decode)
            assert any(n.op_id.endswith(".index_cache_store") for n in decode)
        else:
            assert not any(p.indexer for p in spec_model.layer_plans)
            assert any(n.semantic_kind == "mla" for n in decode)
            # A low-rank Q projection may absorb W_k in the fused MLA prolog.
            absorbed = [n for n in decode if n.op_id.endswith(".q_absorb") or n.semantic_kind == "mla_prolog"]
            assert len(absorbed) == 1
            attention, = (n for n in decode if n.semantic_kind == "mla")
            assert absorbed[0].op_id in attention.data_deps
            assert any(n.semantic_kind == "mla" for n in prefill)
            assert "aclnnFusedInferAttentionScore" in index


def test_dp_tp_ep_group_and_routing_conservation() -> None:
    for dp, tp, ep in [(8, 1, 8), (16, 1, 16), (2, 4, 8), (4, 4, 16)]:
        spec = build_spec(
            LITE, A3, dp=dp, tp=tp, ep=ep, sp=False, quant="bf16",
            graph_capture="eager", moe_comm_mode="alltoall", fused_mc2=0, layers=2,
        )
        global_batch = 128
        local_batch = global_batch // dp
        built = build_clean_graph(spec, DecodeRequest(bs=global_batch // dp, ctx=4096))
        assert len(built.nodes_by_rank) == dp
        nodes = rank_nodes(built.nodes_by_rank, 0)
        attn = next(n for n in nodes if n.layer_idx == 0 and n.semantic_kind == "mla")
        assert attn.logical_outputs[0].shape[0] == local_batch
        reductions = [n for n in nodes if n.semantic_kind == "allreduce" and n.op_id.endswith(".attn_allreduce")]
        assert len(reductions) == (2 if tp > 1 else 0)
        if tp == 1:
            assert not any(n.semantic_kind == "allreduce" for n in nodes)
        for suffix in (".dispatch", ".combine"):
            ex = find_op_suffix(nodes, suffix, layer=1)
            assert ex.semantic_kind == "alltoall"
        rows = balanced_expert_rows(global_batch * 6 // ep, 64 // ep)
        assert rows == (global_batch * 6 // 64,) * (64 // ep)
        assert sum(rows) * ep == global_batch * 6


def test_source_force_eplb_masks_sp_padding() -> None:
    spec = build_spec(
        LITE, DT, tp=8, ep=8, sp=True, quant="bf16",
        graph_capture="eager", moe_comm_mode="mc2", force_eplb=True, layers=2,
    )
    contracts = resolve_contracts(spec)
    assert contracts.case.runtime.routing.get("policy") == "balanced"
    assert "force_eplb_source" in contracts.case.runtime.kernels
    compiled = compile_clean_step(spec, DecodeRequest(bs=17, ctx=4096), evaluate=True)
    assert compiled.span_ns > 0
    nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
    assert find_op_suffix(nodes, ".expert_up", layer=1).semantic_kind == "grouped_gemm"


def test_tp8_mc2_and_alltoall_shared_expert_overlap() -> None:
    mc2_spec = build_spec(
        LITE, A3, tp=8, ep=8, sp=False, quant="w8a8",
        graph_capture="eager", moe_comm_mode="mc2", fused_mc2=1, layers=2,
    )
    mc2_nodes = rank_nodes(build_clean_graph(mc2_spec, DecodeRequest(bs=16, ctx=4096)).nodes_by_rank, 0)
    index = _available_abi_names("a3")
    for suffix, kind in ((".dispatch", "MoeDistributeDispatchV2"), (".unpack", "MoeDistributeCombineV2")):
        step = find_op_suffix(mc2_nodes, suffix, layer=1)
        assert step.semantic_kind == "mc2_protocol"
        assert "aclnn" + kind in index

    for overlap in (False, True):
        spec = build_spec(
            LITE, DT, tp=8, ep=8, sp=False, quant="bf16", graph_capture="eager",
            moe_comm_mode="alltoall", fused_mc2=0, multistream_shared_expert=overlap, layers=2,
        )
        built = build_clean_graph(spec, DecodeRequest(bs=16, ctx=4096))
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert find_op_suffix(nodes, ".dispatch", layer=1).semantic_kind == "alltoall"
        assert find_op_suffix(nodes, ".combine", layer=1).semantic_kind == "alltoall"
        assert built.step.scenario.moe_comm.multistream_shared_expert is overlap


def test_dp_sequence_parallel_with_pcp_and_dcp() -> None:
    spec = build_spec(
        LITE, A3, dp=2, tp=4, ep=8, sp=True, dcp=2, pcp=2,
        quant="bf16", graph_capture="eager", pcp_o_proj_weight_sharding=True, layers=1,
    )
    contracts = resolve_contracts(spec)
    runtime = contracts.case.runtime
    assert (runtime.parallel.pcp, runtime.parallel.dcp) == (2, 2)
    prefill = rank_nodes(build_clean_graph(spec, PrefillRequest(bs=4, prompt_len=64)).nodes_by_rank, 0)
    decode = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=4, ctx=4096)).nodes_by_rank, 0)
    assert any(n.semantic_kind == "mla" for n in prefill)
    assert any(n.semantic_kind == "mla" for n in decode)
    model = contracts.case.model
    local_cache = layer_cache_components(
        model, model.layer_plans[0], runtime.parallel, 4096, capacity_padded=False, runtime=Slot.of(runtime),
    )
    assert sum(local_cache.values()) == (4096 // 2) * 576 * 2


def test_glm_dcp_shards_index_cache_with_latent_kv() -> None:
    spec = build_spec(
        "glm-5.1", DT, dp=2, tp=4, ep=8, dcp=2, sp=True,
        quant="bf16", graph_capture="eager", feature_track="proposed", stack_pin="nightly",
        sfa_dcp_sharded_indexer=True, layers=1,
    )
    parsed = resolve_contracts(spec).case
    plan = parsed.model.layer_plans[0]
    ledger = layer_cache_components(
        parsed.model, plan, parsed.runtime.parallel, 4096, capacity_padded=False, runtime=Slot.of(parsed.runtime),
    )
    assert sorted(ledger.values()) == [2048 * 128 * 2, 2048 * 576 * 2]
    nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=4, ctx=4096)).nodes_by_rank, 0)
    assert any(n.semantic_kind == "indexer" for n in nodes)


def test_pipeline_layer_partition_and_activation_transfer() -> None:
    spec = build_spec(LITE, A3, tp=2, ep=2, pp=2, sp=False, quant="bf16", graph_capture="eager")
    built = build_clean_graph(spec, DecodeRequest(bs=2, ctx=4096))
    nodes = rank_nodes(built.nodes_by_rank, 0)
    by_stage = [{n.layer_idx for n in nodes if n.stage == stage and n.layer_idx >= 0} for stage in range(2)]
    assert by_stage == [set(range(14)), set(range(14, 27))]
    sends = [n for n in nodes if n.semantic_kind == "pp_p2p"]
    # Each TP peer transmits one half of the two BF16 hidden rows.
    packet, = (n for n in sends if n.stage == 0)
    assert packet.logical_outputs[0].shape == (2, 2048 // 2)
    assert 2 * packet.sharding.wire_bytes.value == 2 * 2048 * 2


def test_asymmetric_pd_transfers_one_compressed_latent_copy() -> None:
    pf = resolve_contracts(
        build_spec(LITE, A3, dp=2, tp=4, ep=8, prompt_tokens=32, output_tokens=2, concurrency=1, quant="bf16", role="pd_prefill"),
    )
    dc = resolve_contracts(
        build_spec(LITE, A3, dp=16, tp=1, ep=16, prompt_tokens=32, output_tokens=2, concurrency=1, quant="bf16", role="pd_decode"),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=32)
    bytes_per_layer = 32 * (512 + 64) * 2
    assert plan["per_layer_bytes"] == dict.fromkeys(range(27), bytes_per_layer)
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == 27 * bytes_per_layer
    assert len(plan["destination_rank_bytes"]) == 1
    assert sum(plan["source_rank_bytes"].values()) == 27 * bytes_per_layer


def test_mtp_verify_width_commit_and_serial_draft() -> None:
    for model, proposals, committed in [
        ("deepseek-v3", 3, 2),
        ("deepseek-r1", 7, 4),
        ("glm-5.1", 7, 4),
    ]:
        spec = build_spec(
            model, DT, tp=8, ep=8, sp=False, quant="bf16", graph_capture="full",
            moe_comm_mode="alltoall", spec_method="mtp", proposal_tokens=proposals,
            acceptance_length=float(committed), prompt_tokens=128, output_tokens=24, concurrency=1,
        )
        parsed = resolve_contracts(spec).case
        assert parsed.model.auxiliary.present and parsed.model.auxiliary.value.mtp.present
        draft = parsed.model.auxiliary.value.mtp.value
        assert (draft.kind, draft.layers, draft.is_synthetic) == ("mtp", 1, False)
        weight_bytes = stage_weight_bytes(parsed.model, parsed.runtime.parallel)
        with_draft = stage_weight_bytes(parsed.model, parsed.runtime.parallel, include_draft=True)
        assert with_draft[0] > weight_bytes[0] > 0

        verify = proposals + 1
        expected_commit = committed + 1
        view = analysis_view(parsed, "analysis0:0", verify, 4096, "model", "decode")
        assert view.q_len == 1
        assert (view.verify_query_len, view.draft_proposal_tokens, view.draft_advanced_tokens) == (
            1 + proposals, proposals, expected_commit,
        )

        sliced = build_spec(
            model, DT, tp=8, ep=8, sp=False, quant="bf16", graph_capture="full",
            moe_comm_mode="alltoall", spec_method="mtp", proposal_tokens=proposals,
            acceptance_length=float(committed), layers=1,
        )
        compiled = compile_clean_step(
            sliced,
            VerifyRequest(bs=1, ctx=4096, proposal_tokens=proposals, accepted_tokens=committed),
            evaluate=True,
        )
        assert compiled.span_ns > 0
        assert compiled.capture_audit.present and compiled.capture_audit.value.effective_scope == "full"
        nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
        assert any(n.semantic_kind == "acceptance" for n in nodes)
        assert find_op(nodes, "s0.l0.attn").logical_outputs[0].shape[0] == verify

        request = parsed.workload.requests[0]
        progress = Progress(request, generated=1, first_token_ms=1, last_token_ms=1)
        policy = DraftPolicy.for_request(parsed, request)
        assert policy.committed(progress, proposals) == expected_commit
        step_ms = 6.0
        progress.commit(view, at_ms=progress.last_token_ms + step_ms)
        assert (progress.computed, progress.generated) == (expected_commit, 1 + expected_commit)
        assert (progress.proposed, progress.accepted, progress.rolled_back) == (
            proposals, expected_commit - 1, verify - expected_commit,
        )
        assert progress.itl_sum / progress.itl_count == step_ms / expected_commit


def test_a5_absorbed_mla_cube_work_for_q1_q4_q8() -> None:
    measured_us = {4096: (22.471, 40.589, 65.676), 32768: (84.272, 280.203, 540.564)}
    spec = build_spec(LITE, DT, quant="bf16", tp=1, graph_capture="eager", layers=1)
    for ctx in (4096, 32768):
        for q, device_us in zip((1, 4, 8), measured_us[ctx], strict=True):
            req = (
                DecodeRequest(bs=4, ctx=ctx)
                if q == 1
                else VerifyRequest(bs=4, ctx=ctx, proposal_tokens=q - 1, accepted_tokens=1)
            )
            built = build_clean_graph(spec, req)
            nodes = rank_nodes(built.nodes_by_rank, 0)
            attn = next(n for n in nodes if n.semantic_kind == "mla")
            assert attn.logical_outputs[0].shape[0] == 4 * q
            causal_pairs = q * ctx + q * (q + 1) // 2
            attn_flops = 2 * 4 * 16 * causal_pairs * (576 + 512)
            assert 4 * attn_flops / (432.54 * 1e6) <= device_us


def test_curated_checkpoint_precision_and_cache() -> None:
    for repo, hardware, expert_dtype in [
        ("DeepSeek-R1-0528-w4a8c8-mtp-QuaRot", SKU_A2, "int4"),
        ("DeepSeek-R1-0528-w8a8c8-mtp-QuaRot", A3, "int8"),
        ("DeepSeek-V3-0324-w4a8c8-mtp-QuaRot", SKU_A3_9382, "int4"),
        ("DeepSeek-V3-0324-w8a8c8-mtp-QuaRot", DT, "int8"),
        ("DeepSeek-V3.1-Terminus-w4a8c8-mtp-QuaRot", A3, "int4"),
        ("DeepSeek-V3.1-Terminus-w8a8c8-mtp-QuaRot", DT, "int8"),
        ("GLM-5.1-w4a4c8-mxfp4", DT, "mxfp4"),
        ("GLM-5.1-w4a8", A3, "int4"),
    ]:
        checkpoint = f"Eco-Tech/{repo}"
        qmap = lookup_curated_checkpoint(checkpoint).value
        assert qmap.provenance.origin == "verified_checkpoint_descriptor"
        qspec = quant_spec_from_checkpoint_map(qmap)
        assert qspec.format_for("routed_expert") == expert_dtype
        base_model = "deepseek-v3" if "Terminus" in repo else checkpoint
        parsed = resolve_contracts(build_spec(base_model, hardware, tp=8, ep=8)).case
        with_q = replace(parsed.model, quant=Slot.of(qspec))
        if "DeepSeek" in repo:
            assert qspec.kv_dtype == "int8"
            assert qmap.cache_rule.kv_tag == "FAKQuant"
            assert qmap.cache_rule.layer_scoped_kv
            if expert_dtype == "int4":
                assert qmap.layer_exceptions
            assert {"fa_k.scale", "fa_k.offset"} <= set(qmap.auxiliary_buffers)
            layer_id, _ = qmap.cache_rule.layer_scoped_kv[0]
            fmt = cache_format(with_q, "mla_kv", plan=Slot.of(with_q.layer_plans[layer_id]), phase="decode")
            assert fmt.row_parts(576) == (640, 16, 0)
        if expert_dtype == "mxfp4":
            assert (qspec.scale_format, qspec.activation_group_size) == ("fp8_e8m0", 32)
            assert qspec.kv_dtype.startswith("fp8")
            fmt = cache_format(with_q, "mla_kv", plan=Slot.of(with_q.layer_plans[0]), phase="decode")
            assert fmt.row_parts(576) == (640, 8, 0)

    adjacent = lookup_curated_checkpoint("Eco-Tech/GLM-5-w4a8-mtp-QuaRot").value
    assert adjacent.provenance.origin == "verified_checkpoint_descriptor"
    assert adjacent.layer_exceptions


def test_a5_dt_tilelang_calibration() -> None:
    primitives = load_primitives(DT)
    table = load_tilelang_calibration(DT)
    assert table.arch_preset == "npu_arch_3510"
    assert table.envelope_sha256 == table.ascendc_l0_envelope_sha256 == primitives.envelope_sha256
    assert table.aclgraph_supported and table.aclgraph_issue_us > 0
    assert 0 < table.cube_attainment("bf16") <= 1
    assert 0 < table.cube_attainment("mxfp8", blockscaled=True) <= 1


def test_arch22_rejects_mxfp4_and_fp8() -> None:
    for hardware in (A3, SKU_A3_9382, SKU_A2):
        for quant in ("mxfp4", "fp8"):
            with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
                resolve_contracts(build_spec("glm-5.1", hardware, quant=quant, tp=8, ep=8))


def test_graph_timeline_and_bound_conservation() -> None:
    spec = build_spec(LITE, DT, tp=2, ep=2, quant="bf16", sp=False, graph_capture="eager", layers=1)
    _compiled, receipt, report = evaluate_clean_modeling(spec, DecodeRequest(bs=4, ctx=4096))
    assert_conserved_report(receipt, report)
