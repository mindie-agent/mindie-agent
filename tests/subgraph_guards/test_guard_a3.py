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

from math import isclose
from unittest import TestCase

import mindie_agent.sim as sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.weights import stage_weight_bytes
from mindie_agent.sim.prediction.disaggregated.handoff import compute_pd_handoff_plan
from mindie_agent.sim.prediction.graph_analysis import analysis_view
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy, Progress
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.tilelang import load_tilelang_calibration

A3 = "Ascend910_9362"
DT = "Ascend950DT_9582"
LITE = "deepseek-v2-lite"
BALANCED = "forced_balanced_integer_counts"


def _ops(case, *, phase="decode", tokens=1, ctx=4096, sequences=4, layers=1):
    return sim.target_operators(
        case, phase=phase, tokens=tokens, context=ctx, sequences=sequences,
        scope="model", layer_limit=layers,
    )


def _op(ops, name):
    return next(op for op in ops if op.op_id == name)


def _available_abi_names(arch):
    snapshot = default_abi_registry().snapshot_for(arch, "9.3")
    return {
        name
        for entry in snapshot.entries
        for name in (entry.abi_id, entry.symbol_or_kernel, entry.entry_id)
    }


def test_model_geometry_and_mla_phases():
    for model, hardware, arch, layers, dense, experts, topk, shared in [
        (LITE, A3, "a3", 27, 1, 64, 6, 2),
        ("deepseek-v3", "Ascend910_9382", "a3", 61, 3, 256, 8, 1),
        ("deepseek-r1", "Ascend910B4-1", "a2", 61, 3, 256, 8, 1),
        ("glm-5.1", DT, "a5", 78, 3, 256, 8, 1),
        (LITE, "Ascend950DT_9581", "a5", 27, 1, 64, 6, 2),
        (LITE, "Ascend950PR_9579", "a5", 27, 1, 64, 6, 2),
        ("glm-5.1", "Ascend950PR_958b", "a5", 78, 3, 256, 8, 1),
    ]:
        case = sim.compose_case(model, hardware, tp=4, ep=4, quant="bf16", sp=False,
                                graph_capture_mode="none", moe_comm_mode="alltoall")
        parsed = sim.parse_case(case)
        spec = parsed.model
        assert parsed.machine.sku == hardware
        assert (spec.layers, spec.num_experts, spec.top_k, spec.num_shared_experts) == (layers, experts, topk, shared)
        assert [p.ffn for p in spec.layer_plans] == ["dense"] * dense + ["moe"] * (layers - dense)
        assert all((p.attention, p.kv_lora_rank, p.qk_rope_head_dim) == ("mla", 512, 64)
                   for p in spec.layer_plans)
        prefill = _ops(case, phase="prefill", tokens=16, ctx=0)
        decode = _ops(case)
        assert not any(op.op_id.endswith(".kv_b") for op in decode)
        index = _available_abi_names(arch)
        if model == "glm-5.1":
            plan = spec.layer_plans[0]
            assert (plan.index_heads, plan.index_dim, plan.index_topk) == (32, 128, 2048)
            indexer = _op(decode, "s0.l0.index_lightning")
            assert indexer.local_shape == (4, 2048)
            kind = indexer.execution.lowering.native_kind.value.value
            assert kind in index, (hardware, kind)
            assert _op(decode, "s0.l0.index_store").mte3_bytes == 4 * 128 * 2
            assert not any(op.op_id.endswith(".kv_b") for op in prefill)
        else:
            assert not any(p.indexer for p in spec.layer_plans)
            assert _op(prefill, "s0.l0.kv_b").local_shape[0] == 64
            absorbed = [op for op in decode if ".q_absorb" in op.op_id or ".mla_prolog.native" in op.op_id]
            assert len(absorbed) == 1, (model, hardware, absorbed)
            assert absorbed[0].local_shape == (spec.num_heads, 512, 128)
            assert "aclnnFusedInferAttentionScore" in index


def test_dp_tp_ep_group_and_routing_conservation():
    for dp, tp, ep in [(8, 1, 8), (16, 1, 16), (2, 4, 8), (4, 4, 16)]:
        case = sim.compose_case(LITE, A3, dp=dp, tp=tp, ep=ep, sp=False, quant="bf16",
                                graph_capture_mode="none", moe_comm_mode="alltoall")
        case["runtime"]["routing"] = {"policy": "balanced"}
        global_batch = 128
        local_batch = global_batch // dp
        ops = _ops(case, sequences=local_batch, layers=2)
        attn = next(op for op in ops if op.layer == 0 and op.family == "attention")
        assert attn.execution.attention.query_rows.value == local_batch
        reductions = [op for op in ops if op.op_id.endswith(".output_reduce")]
        assert len(reductions) == (2 if tp > 1 else 0)
        assert all(op.sharding.comm_group_size.value == tp for op in reductions)
        if tp == 1:
            assert not any(op.family == "allreduce" for op in ops)
        for suffix in ("dispatch", "combine"):
            exchange = _op(ops, f"s0.l1.{suffix}")
            assert (exchange.family, exchange.sharding.comm_axis.value.value, exchange.sharding.comm_group_size.value) == ("alltoall", "ep", ep)
            assert exchange.execution.moe.routing_basis.value == BALANCED
        grouped = _op(ops, "s0.l1.expert_up")
        ledger = grouped.execution.moe.assignment_ledger.value
        assert grouped.execution.lowering.matrix_group_rows == (global_batch * 6 // 64,) * (64 // ep)
        assert sum(ledger.global_expert_rows) == global_batch * 6
        ranks = ledger.rank_assignment_rows
        assert tuple(ranks) == (global_batch * 6 // ep,) * ep
        assert max(ranks) / (sum(ranks) / ep) == 1.0


def test_forced_routing_vs_declared_skew():
    case = sim.compose_case(LITE, A3, tp=8, ep=8, quant="bf16", sp=False,
                            graph_capture_mode="none", moe_comm_mode="alltoall")
    case["model"]["expert_routing"] = [2] * 8 + [1] * 56
    skewed = _op(_ops(case, layers=2, sequences=32), "s0.l1.expert_up")
    case["runtime"]["routing"] = {"policy": "balanced"}
    balanced = _op(_ops(case, layers=2, sequences=32), "s0.l1.expert_up")
    assert balanced.execution.lowering.matrix_group_rows == (3,) * 8
    assert skewed.execution.moe.routing_basis.value_or(None) != BALANCED
    assert skewed.flops > balanced.flops


def test_source_force_eplb_masks_sp_padding():
    case = sim.compose_case(LITE, DT, tp=8, ep=8, sp=True, quant="bf16",
                            graph_capture_mode="none")
    runtime = case["runtime"]
    runtime["routing"] = {"policy": "balanced"}
    runtime["kernels"]["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
    runtime["kernels"]["force_eplb_source"] = {"kind": "vllm_ascend_sp_mc2", "global_bs": 0}
    op = _op(_ops(case, layers=2, sequences=17), "s0.l1.expert_up")
    ledger = op.execution.moe.assignment_ledger.value
    assert op.execution.moe.routing_basis.value == "source_force_eplb_masked_integer_counts"
    assert (ledger.global_tokens, ledger.allocated_global_tokens.value) == (17, 24)
    assert ledger.valid_tokens_per_rank == (3, 3, 3, 3, 3, 2, 0, 0)
    assert tuple(map(sum, ledger.peer_assignment_rows)) == (18, 18, 18, 18, 18, 12, 0, 0)
    assert ledger.rank_assignment_rows == (13, 14, 13, 12, 13, 12, 12, 13)
    assert sum(ledger.global_expert_rows) == 17 * 6


def test_tp8_mc2_v2_and_alltoall_shared_expert_overlap():
    options = dict(tp=8, ep=8, sp=False, graph_capture_mode="none", moe_comm_mode="alltoall")
    native = sim.compose_case(LITE, A3, quant="w8a8", **options)
    native["runtime"]["routing"] = {"policy": "balanced"}
    native["runtime"]["kernels"]["native_moe_protocol"] = {
        "kind": "arch22_v2_caller", "dispatch_quant": "per_token_int8", "global_bs": 0,
    }
    lowered = _ops(native, layers=2, sequences=16)
    index = _available_abi_names("a3")
    for suffix, kind in (("dispatch", "MoeDistributeDispatchV2"), ("combine", "MoeDistributeCombineV2")):
        step = _op(lowered, f"s0.l1.{suffix}")
        assert step.family == "mc2_protocol"
        assert step.execution.lowering.native_kind.value.value == kind
        assert "aclnn" + kind in index
        assert _op(lowered, f"s0.l1.{suffix}.payload_network").link_bytes > 0

    for overlap in (False, True):
        case = sim.compose_case(LITE, DT, quant="bf16", enable_fused_mc2=0,
                                multistream_overlap_shared_expert=overlap, **options)
        case["runtime"]["routing"] = {"policy": "balanced"}
        ops = _ops(case, layers=2, sequences=16)
        assert _op(ops, "s0.l1.dispatch").family == "alltoall"
        assert _op(ops, "s0.l1.combine").family == "alltoall"
        assert (_op(ops, "s0.l1.shared.down").stream == "shared_stream") is overlap


def test_dp_sequence_parallel_with_pcp_and_dcp():
    case = sim.compose_case(LITE, A3, dp=2, tp=4, ep=8, sp=True, dcp=2, pcp=2,
                            quant="bf16", graph_capture_mode="none",
                            enable_pcp_o_proj_weight_sharding=True)
    runtime = sim.parse_case(case).runtime
    assert (runtime.parallel.prefill_cp_plan, runtime.parallel.decode_cp_plan) == ("pcp", "dcp")
    prefill = _ops(case, phase="prefill", tokens=64, ctx=0)
    assert _op(prefill, "sp_shard").local_shape == (4 * 64 // 2 // 4, 2048)
    assert _op(prefill, 's0.l0.attention.sp_gather').sharding.comm_group_size.value == 4
    assert _op(prefill, "s0.l0.pcp_kv_gather").link_bytes == 128 * 576 * 2
    assert _op(prefill, 's0.l0.pcp_o_proj_weight_allgather').sharding.comm_group_size.value == 2
    decode = _ops(case)
    gathered = _op(decode, "s0.l0.dcp_pcp_allgather")
    merge = _op(decode, "s0.l0.dcp_lse_merge")
    assert (gathered.sharding.comm_axis.value.value, gathered.sharding.comm_group_size.value) == ("dcp", 2)
    assert gathered.op_id in merge.deps
    model = sim.parse_case(case).model
    local_cache = layer_cache_components(model, model.layer_plans[0], runtime.parallel, 4096,
                                         capacity_padded=False, runtime=runtime)
    assert sum(local_cache.values()) == (4096 // 2) * 576 * 2


def test_glm_dcp_shards_index_cache_with_latent_kv():
    case = sim.compose_case("glm-5.1", DT, dp=2, tp=4, ep=8, dcp=2, sp=True,
                            quant="bf16", graph_capture_mode="none",
                            enable_sfa_dcp_sharded_indexer=True)
    parsed = sim.parse_case(case)
    plan = parsed.model.layer_plans[0]
    ledger = layer_cache_components(parsed.model, plan, parsed.runtime.parallel, 4096,
                                    capacity_padded=False, runtime=parsed.runtime)
    assert sorted(ledger.values()) == [2048 * 128 * 2, 2048 * 576 * 2]
    ops = _ops(case)
    assert any("dcp" in op.op_id and op.family == "allgather" for op in ops)
    assert any(op.family == "indexer" for op in ops)


def test_pipeline_layer_partition_and_activation_transfer():
    case = sim.compose_case(LITE, A3, tp=2, ep=2, pp=2, sp=False, quant="bf16",
                            graph_capture_mode="none")
    ops = _ops(case, sequences=2, layers=27)
    by_stage = [{op.layer for op in ops if op.stage == stage and op.layer >= 0} for stage in range(2)]
    assert by_stage == [set(range(14)), set(range(14, 27))]
    (send,) = (op for op in ops if op.family == "pp_p2p")
    assert (send.stage, send.layer, send.sharding.destination_stage.value) == (0, 13, 1)
    assert send.link_bytes == 2 * 2048 * 2
    assert any(op.stage == 1 and send.op_id in op.deps for op in ops)


def test_asymmetric_pd_transfers_one_compressed_latent_copy():
    common = dict(prompt_tokens=32, output_tokens=2, concurrency=1, quant="bf16",
                  sp=False, graph_capture_mode="none", moe_comm_mode="alltoall")
    prefill = sim.compose_case(LITE, A3, dp=2, tp=4, ep=8, **common)
    decode = sim.compose_case(LITE, A3, dp=16, tp=1, ep=16, **common)
    plan = compute_pd_handoff_plan(prefill, decode, tokens=32)
    bytes_per_layer = 32 * (512 + 64) * 2
    assert plan["per_layer_bytes"] == dict.fromkeys(range(27), bytes_per_layer)
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == 27 * bytes_per_layer
    assert len(plan["destination_rank_bytes"]) == 1
    assert sum(plan["source_rank_bytes"].values()) == 27 * bytes_per_layer

    # Run the serving loop on the first dense layer and first routed layer.
    prefill = sim.compose_case(LITE, A3, dp=2, tp=4, ep=8, layers=2, **common)
    decode = sim.compose_case(LITE, A3, dp=16, tp=1, ep=16, layers=2, **common)
    pools = {name: {key: case[key] for key in ("machine", "runtime")}
             for name, case in (("prefill", prefill), ("decode", decode))}
    bytes_per_s = 12.5e9
    latency_us = 2
    result = sim.predict_pd(
        {**prefill, "pools": pools, "connector": {"bytes_per_s": bytes_per_s, "latency_us": latency_us}},
        trace_limit=1, event_limit=0,
    )
    assert result["status"] == "modeled"
    execution = result["execution"]
    (handoff,) = execution["pd_handoffs"]
    assert len(handoff["source_ranks"]) <= 4
    assert len(handoff["destination_ranks"]) == 1
    expected = 2 * bytes_per_layer
    assert execution["handoff_bytes"] == sum(t["payload_bytes"] for t in handoff["transfers"]) == expected
    assert handoff["complete_ms"] >= expected * 1000 / bytes_per_s + latency_us / 1000
    request = result["requests"][0]
    assert request["ttft_ms"] <= handoff["complete_ms"] <= request["e2e_ms"]


def test_mtp_verify_width_commit_and_serial_draft():
    for model, proposals, committed in [
        ("deepseek-v3", 3, 2), ("deepseek-r1", 7, 4), ("glm-5.1", 7, 4),
    ]:
        case = sim.compose_case(
            model, DT, tp=8, ep=8, sp=False, quant="bf16", graph_capture_mode="full",
            moe_comm_mode="alltoall", spec_method="mtp", mtp_proposal_tokens=proposals,
            mtp_acceptance_length=committed, prompt_tokens=128, output_tokens=24, concurrency=1,
        )
        parsed = sim.parse_case(case)
        draft = parsed.model.auxiliary.mtp
        assert (draft.kind, draft.layers, draft.is_synthetic) == ("mtp", 1, False)
        weight_bytes = stage_weight_bytes(parsed.model, parsed.runtime.parallel)
        with_draft = stage_weight_bytes(parsed.model, parsed.runtime.parallel, include_draft=True)
        assert with_draft[0] > weight_bytes[0] > 0
        verify = proposals + 1
        view = analysis_view(parsed, "analysis0:0", verify, 4096, "model", "decode")
        assert (view.q_len, view.draft_proposal_tokens, view.draft_advanced_tokens) == (1, proposals, committed)
        graphs = sim.target_graphs(case, phase="decode", tokens=verify, context=4096, layer_limit=1)
        ops = graphs[0]
        assert _op(ops, 'iteration_input').capture.value.graph_replay_scope.value == "full"
        attn = _op(ops, "s0.l0.latent_attention0")
        assert attn.local_shape[:2] == (verify, 4096 + verify)
        target_cache_writes = [op for op in ops if op.layer == 0 and op.op_id.startswith("s0.l0.")
                               and any(part in op.op_id for part in ("kv_store", "mla_prolog"))]
        assert len(target_cache_writes) == 1
        assert target_cache_writes[0].mte3_bytes >= verify * (512 + 64) * 2
        features = [_op(ops, f"draft{step}.features") for step in range(proposals)]
        assert [op.local_shape[0] for op in features] == [verify] + [1] * (proposals - 1)
        assert {op.capture.value.draft_step.value for op in ops if (op.capture.present and op.capture.value.draft_step.present)} == set(range(proposals))
        assert all(op.flops > 0 and op.hbm_bytes > 0 for op in features)
        request = parsed.workload.requests[0]
        progress = Progress(request, generated=1, first_token_ms=1, last_token_ms=1)
        policy = DraftPolicy.for_request(parsed, request)
        assert policy.committed(progress, proposals) == committed
        step_ms = 6.0
        progress.commit(view, at_ms=progress.last_token_ms + step_ms)
        assert (progress.computed, progress.generated) == (committed, 1 + committed)
        assert (progress.proposed, progress.accepted, progress.rolled_back) == (
            proposals, committed - 1, verify - committed)
        assert progress.itl_sum / progress.itl_count == step_ms / committed


def test_a5_absorbed_mla_cube_work_for_q1_q4_q8():
    # Wave 1D, a5_wave1d_summary.json. BF16 H64, B4, FIA v2 TND/NTD device time.
    measured_us = {4096: (22.471, 40.589, 65.676), 32768: (84.272, 280.203, 540.564)}
    for ctx in [4096, 32768]:
        case = sim.compose_case(LITE, DT, quant="bf16", tp=1, graph_capture_mode="none")
        for q, device_us in zip((1, 4, 8), measured_us[ctx], strict=True):
            ops = _ops(case, tokens=q, ctx=ctx)
            attn = next(op for op in ops if op.family == "attention")
            causal_pairs = q * ctx + q * (q + 1) // 2
            assert attn.flops == 2 * 4 * 16 * causal_pairs * (576 + 512)
            # Scale work from the model's 16 heads to the capture's 64.
            assert 4 * attn.flops / (432.54 * 1e6) <= device_us
            if q == 1:
                assert attn.execution.lowering.native_kind.value.value == "FusedInferAttentionScore"
                assert tuple(pair.query + pair.context for pair in attn.execution.attention.sequences) == (ctx + 1,) * 4
            else:
                assert attn.local_shape == (4 * q, 4 * (ctx + q), 16, 576, 512)


def test_curated_checkpoint_precision_and_cache():
    for repo, hardware, expert_dtype in [
        ("DeepSeek-R1-0528-w4a8c8-mtp-QuaRot", "Ascend910B4-1", "int4"),
        ("DeepSeek-R1-0528-w8a8c8-mtp-QuaRot", A3, "int8"),
        ("DeepSeek-V3-0324-w4a8c8-mtp-QuaRot", "Ascend910_9382", "int4"),
        ("DeepSeek-V3-0324-w8a8c8-mtp-QuaRot", DT, "int8"),
        ("DeepSeek-V3.1-Terminus-w4a8c8-mtp-QuaRot", A3, "int4"),
        ("DeepSeek-V3.1-Terminus-w8a8c8-mtp-QuaRot", DT, "int8"),
        ("GLM-5.1-w4a4c8-mxfp4", DT, "mxfp4"),
        ("GLM-5.1-w4a8", A3, "int4"),
    ]:
        checkpoint = f"Eco-Tech/{repo}"
        qmap = lookup_curated_checkpoint(checkpoint)
        assert qmap.provenance.origin == "verified_checkpoint_descriptor"
        options = dict(tp=8, ep=8, sp=False, graph_capture_mode="none", moe_comm_mode="alltoall")
        model = checkpoint
        if "Terminus" in repo:
            model = "deepseek-v3"
            options["quant"] = quant_spec_from_checkpoint_map(qmap)
        case = sim.compose_case(model, hardware, **options)
        parsed = sim.parse_case(case)
        assert dict(parsed.model.quant.source)["checkpoint"] == checkpoint
        ops = _ops(case, layers=4)
        routed = _op(ops, "s0.l3.expert_up")
        assert routed.precision_abi.value.weight_dtype == expert_dtype
        if "DeepSeek" in repo:
            assert parsed.model.kv_dtype == "int8"
            assert qmap.cache_rule.kv_tag == "FAKQuant"
            assert qmap.cache_rule.layer_scoped_kv
            if expert_dtype == "int4":
                assert qmap.layer_exceptions
            assert {"fa_k.scale", "fa_k.offset"} <= set(qmap.auxiliary_buffers)
            layer_id, _ = qmap.cache_rule.layer_scoped_kv[0]
            fmt = cache_format(parsed.model, "mla_kv", plan=parsed.model.layer_plans[layer_id], phase="decode")
            assert fmt.row_parts(576) == (640, 16, 0)
        if expert_dtype == "mxfp4":
            abi = routed.precision_abi.value
            assert (abi.weight_scale_dtype, abi.weight_scale_bytes, abi.act_group_size) == ("fp8_e8m0", 1, 32)
            assert parsed.model.kv_dtype.startswith("fp8")
            fmt = cache_format(parsed.model, "mla_kv", plan=parsed.model.layer_plans[0], phase="decode")
            assert fmt.row_parts(576) == (640, 8, 0)
            indexer = _op(ops, "s0.l0.index_quant_lightning")
            assert indexer.local_shape == (4, 32, 128)
            assert indexer.execution.lowering.native_kind.value.value in _available_abi_names("a5")

    adjacent = lookup_curated_checkpoint("Eco-Tech/GLM-5-w4a8-mtp-QuaRot")
    assert adjacent.provenance.origin == "verified_checkpoint_descriptor"
    assert adjacent.layer_exceptions


def test_a5_dt_tilelang_calibration():
    primitives = load_primitives(DT)
    for hardware in (DT, "Ascend950DT_9581"):
        table = load_tilelang_calibration(hardware)
        assert table.arch_preset == "npu_arch_3510"
        assert table.envelope_sha256 == table.ascendc_l0_envelope_sha256 == primitives.envelope_sha256
        assert table.aclgraph_supported and table.aclgraph_issue_us > 0
        assert 0 < table.cube_attainment("bf16") <= 1
        assert 0 < table.cube_attainment("mxfp8", blockscaled=True) <= 1


def test_arch22_rejects_mxfp4_and_fp8():
    for hardware in [A3, "Ascend910_9382", "Ascend910B4-1"]:
        for quant in ("w4a4_mxfp4", "fp8"):
            with TestCase().assertRaisesRegex(sim.ModelingError, "unsupported|incompatible|a5"):
                sim.compose_case("glm-5.1", hardware, quant=quant, tp=8, ep=8)


def test_graph_timeline_and_bound_conservation():
    case = sim.compose_case(LITE, DT, tp=2, quant="bf16", sp=False, graph_capture_mode="none")
    graphs = sim.target_graphs(case, phase="decode", tokens=1, context=4096, sequences=4, layer_limit=1)
    costs = sim.graph_costs(case, graphs, compact=True)
    assert not costs["unmodeled_features"]
    assert not costs["degraded_submodules"]
    step_ms = costs["duration_ms"]
    assert 0 < costs["bounds"]["combined_ms"] <= step_ms + 1e-9
    assert step_ms <= costs["isolated"]["operator_sum_ms"] + 1e-9
    assert isclose(sum(costs["exposed_breakdown_ms"].values()), step_ms, abs_tol=1e-9)
