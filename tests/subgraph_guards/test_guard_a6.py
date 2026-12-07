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

from collections import Counter
from math import isclose

from mindie_agent import sim
from mindie_agent.sim.catalog.ops import packed_weight_bytes
from mindie_agent.sim.compose import resolve_case_contracts
from mindie_agent.sim.optimization.dual_bound import compute_global_compulsory_lower_bound_ns
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.frontend.moe_transport_config import _transport_format
from mindie_agent.sim.prediction.frontend.mqsmla_abi_declaration import (
    KV_QUANT_FP8,
    KV_QUANT_MXFP8,
    KV_QUANT_ROW_BYTES,
)
from mindie_agent.sim.prediction.network.capacity_window import capacity_window
from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens
from mindie_agent.sim.primitives import load_primitives, load_tilelang_calibration
from mindie_agent.sim.rewrite.apply import resolve_scenario
from mindie_agent.sim.schema.scenario import resolve_layer_geometry
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.speculative import draft_invocation_count_for_method
from mindie_agent.sim.templates.dsl_catalog import (
    FLASH_KDA,
    build_flash_kda_problem_from_region,
    describe_dsl_kernel,
)

DT = "Ascend950DT_9582"
DT_TILELANG = "Ascend950DT_tilelang"
PR = "Ascend950PR_9579"
ARCH22 = ("Ascend910B4-1", "Ascend910_9362", "Ascend910_9382")
K2_W4 = "Eco-Tech/KIMI-k2-Instruct-0905-W4A8-QuaRot"
K3_W4 = "Eco-Tech/Kimi-K3-w4a8"
K31_W4 = "Eco-Tech/Kimi-K3.1-Pro-w4a8"
K31_MX = "Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp"


def test_a6_curated_checkpoints_and_skus():
    lanes = (
        (K2_W4, "kimi-k2", ARCH22[0], "w4a8", 61),
        ("Eco-Tech/KIMI-k2-Instruct-0905-W8A8-QuaRot", "kimi-k2", DT, "w8a8", 61),
        ("Eco-Tech/KIMI-k2-Thinking-W8A8-QuaRot", "kimi-k2-thinking", ARCH22[1], "w8a8", 61),
        ("Eco-Tech/Kimi-K2.5-w4a8", "kimi-k2.5", ARCH22[2], "w4a8", 61),
        ("Eco-Tech/Kimi-K2.6-w4a8", "kimi-k2.6", PR, "w4a8", 61),
        (K3_W4, "kimi-k3", ARCH22[2], "w4a8", 93),
        (K31_W4, "kimi-k3.1", DT, "w4a8", 93),
        (K31_MX, "kimi-k3.1", PR, "mx_fp4", 93),
    )
    for checkpoint, model, hardware, method, layers in lanes:
        case = sim.compose_case(checkpoint, hardware, dp=2, tp=2, ep=4, sp=False,
                                graph_capture_mode="none")
        parsed = sim.parse_case(case)
        assert (parsed.model.name, parsed.model.layers) == (model, layers), checkpoint
        plans = Counter(plan.attention for plan in parsed.model.layer_plans)
        assert plans == ({"kda": 69, "mla": 24} if layers == 93 else {"mla": 61}), checkpoint
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024,
                                   sequences=2, scope="model", layer_limit=4)
        experts = [op for op in ops if op.op_id.endswith(".expert_up")]
        assert experts and {op.precision_abi.value.linear_method for op in experts} == {method}, checkpoint
        if checkpoint in {K3_W4, K31_W4}:
            latent = [op for op in ops if op.recipe == "latent_projection"]
            assert latent and {op.precision_abi.value.linear_method for op in latent} == {"w8a8"}, checkpoint
        if method == "w8a8":
            abi = experts[0].precision_abi.value
            assert (abi.weight_quant.storage_scale_format.value, abi.weight_scale_dtype, abi.weight_scale_bytes) == (
                "fp32", "bf16", 2,
            ), checkpoint
        if hardware in ARCH22:
            assert not any(op.dtype in {"fp8_e4m3", "fp8_e5m2", "mxfp4", "mxfp8"} for op in ops), hardware
    for hardware in ARCH22:
        for model, options, reason in (
            (K31_MX, {}, "quant_unsupported_on_hardware"),
            (K2_W4, {"kv_cache_dtype": "fp8_e4m3"}, "kv_cache_dtype_unsupported_on_hardware"),
        ):
            try:
                sim.compose_case(model, hardware, tp=2, dp=2, ep=4, **options)
            except sim.ModelingError as error:
                assert reason in str(error), (hardware, model, error)
            else:
                raise AssertionError(f"{hardware} accepted {model} {options} as native")


def test_a6_forced_eplb_topologies():
    for model, dp, tp, ep, batch, experts, top_k in (
        (K2_W4, 8, 1, 8, 32, 384, 8),
        (K2_W4, 4, 2, 8, 32, 384, 8),
        (K2_W4, 2, 4, 8, 32, 384, 8),
        (K3_W4, 4, 8, 32, 56, 896, 16),
        (K31_MX, 4, 8, 32, 56, 896, 16),
    ):
        label = f"{model} DP{dp}/TP{tp}/EP{ep}"
        case = sim.compose_case(model, DT, dp=dp, tp=tp, ep=ep, sp=False,
                                graph_capture_mode="none", enable_fused_mc2=0)
        case["runtime"]["routing"] = {"policy": "balanced"}
        parsed = sim.parse_case(case)
        parallel = parsed.runtime.parallel
        assert (parallel.dp, parallel.tp, parallel.ep) == (dp, tp, ep), label
        layer = parsed.model.layer_plans[1]
        width = layer.expert_latent_size or parsed.model.hidden_size
        assert _transport_format(parsed, layer, width)["eplb_peak_to_avg"] == 1.0, label
        graphs = sim.target_graphs(case, phase="decode", tokens=1, context=1024,
                                   sequences=batch // dp, layer_limit=4)
        assert len(graphs) == dp, label
        for replica, ops in graphs.items():
            assert len(graphs.request_views[replica]) == batch // dp, label
            attention = [op for op in ops if op.op_id.endswith((".linear_reduce", ".output_reduce"))]
            assert bool(attention) == (tp > 1), label
            for op in attention:
                assert op.sharding.comm_axis.value.value == "tp", label
                assert isclose(op.link_bytes, 2 * (tp - 1) / tp * (batch // dp) * 7168 * 2), label
            if tp == 1:
                assert not any(op.family == "allreduce" for op in ops), label
            up = next(op for op in ops if op.op_id == "s0.l1.expert_up")
            routing = up.execution.moe.assignment_ledger.value
            assert routing.basis == "forced_balanced_integer_counts", label
            rows = routing.global_expert_rows
            assert len(rows) == experts and sum(rows) == batch * top_k, label
            assert max(rows) - min(rows) <= 1 and all(type(row) is int for row in rows), label
            assert tuple(routing.rank_assignment_rows) == (batch * top_k // ep,) * ep, label
            dispatch = next(op for op in ops if op.op_id == "s0.l1.dispatch")
            assert (dispatch.sharding.comm_axis.value.value, dispatch.sharding.comm_group_size.value) == ("ep", ep), label
            combine = next(op for op in ops if op.op_id in {"s0.l1.combine", "s0.l1.unpack"}
                           and (op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "ep")
            assert combine.sharding.comm_group_size.value == ep, label
            assert routing.communication_assumption == "uniform_peer_payload", label


def test_a6_kda_speculation_and_dspark_companions():
    for checkpoint, draft_kind in ((K3_W4, "gqa"), (K31_MX, "mla")):
        for proposals, accepted in ((3, 2), (7, 4)):
            label = f"{checkpoint} spec={proposals}->{accepted}"
            case = sim.compose_case(checkpoint, DT, dp=4, tp=8, ep=32, sp=False,
                                    graph_capture_mode="none", enable_fused_mc2=0,
                                    prompt_tokens=1024, output_tokens=8, concurrency=16,
                                    spec_method="dspark", mtp_proposal_tokens=proposals,
                                    mtp_acceptance_length=float(accepted), recover_ssm=True)
            parsed = sim.parse_case(case)
            assert parsed.model.auxiliary.dspark.attention_kind == draft_kind, label
            assert parsed.model.auxiliary.dspark.layers == 5, label
            _, quant, plan = resolve_case_contracts(parsed)
            assert plan.scheduling.speculative_proposal_count == proposals, label
            assert plan.scheduling.draft_invocation_count == 1, label
            assert {b.mechanism_id for b in plan.track_spec.active_bindings} >= {"kda_recoverssm_shipping"}, label
            commit, = plan.scheduling.post_accept_commits
            assert (commit.owner_count, commit.batched_kernel_launches) == (69, 1), label
            ring = [abi for abi in quant.recurrent_state_abi if abi.component_role == "recurrent_state"]
            assert len(ring) == 69, label
            width = proposals + 1
            graphs = sim.target_graphs(case, phase="decode", tokens=width, context=1024,
                                       sequences=4, layer_limit=4)
            assert {(v.q_len, v.draft_proposal_tokens, v.draft_advanced_tokens)
                    for v in graphs.request_views[0]} == {(1, proposals, accepted)}, label
            ops = {op.op_id: op for op in graphs[0]}
            scan = ops["s0.l0.recurrent_scan0"]
            assert scan.recipe == "vllm_ascend_recurrent_kda_arch35", label
            assert scan.local_shape == (4 * width, 12, 128, 128), label
            assert scan.execution.attention.sequence_tokens == (width,) * 4 and scan.execution.recurrent.recover_ssm.value, label
            assert scan.execution.recurrent.history_shape.value[1] == width, label
            assert ops["s0.l0.short_convolution"].local_shape[0] == 4 * width * 3 * 12 * 128, label
            commit = ops["s0.recover_ssm_commit"]
            assert (commit.execution.kernels.value.active_sequences.value, commit.execution.recurrent.state_rows.value) == (4, 4), label
            assert tuple(row.tokens for row in commit.execution.token_work.selected_tokens_by_request) == (accepted,) * 4, label
            assert ops["s0.l3.kv_store"].local_shape[0] == 4 * width, label
            draft_ops = [op for op in ops.values() if (op.capture.present and op.capture.value.draft_step.present)]
            assert {op.capture.value.draft_step.value for op in draft_ops} == {0}, label
            assert len({op.layer for op in draft_ops if op.family == "attention"}) == 5, label
            active = Memory(parsed).cache_pool_breakdown(1024, padded=True)
            assert active["query_tokens"] == width, label
            components = active["by_component"]
            assert components["recurrent_state"] == 69 * 12 * 128 * 128 * 4, label
            assert components["replay_records"] == 69 * width * 12 * 1024, label
            assert components["conv_state"] == sum(abi.planes[1].bytes_per_unit for abi in ring), label
            query, emitted = _resolve_speculative_tokens(parsed, tokens_per_seq=None, emitted_tokens_per_seq=None)
            assert (query, emitted) == (width, float(accepted)), label
            window = capacity_window(parsed, context=1024, tokens_per_seq=query,
                                     emitted_tokens_per_seq=emitted, output_budget=8)
            assert window["window"]["steps_per_wave"] == 8 // accepted, label
            for method in ("eagle3", "mtp"):
                assert draft_invocation_count_for_method(method, proposals) == proposals, label


def test_a6_dspark_standalone_and_context_prepare():
    for draft, kind, checkpoint in (
        ("kimi-k3-dspark", "gqa", K3_W4),
        ("kimi-k3-dspark-block5", "mla", K31_W4),
    ):
        case = sim.compose_case(draft, DT, dp=2, tp=2, ep=1)
        model = sim.parse_case(case).model
        assert model.is_standalone_draft and model.layers == 5, draft
        assert {plan.attention for plan in model.layer_plans} == {kind}, draft
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024, scope="model")
        assert {op.layer for op in ops if op.family == "attention"} == set(range(5)), draft
        assert not any(op.family in {"router", "grouped_gemm"} for op in ops), draft
        target = sim.compose_case(checkpoint, DT, dp=2, tp=4, ep=8, sp=False,
                                  graph_capture_mode="none", spec_method="dspark",
                                  mtp_proposal_tokens=3, mtp_acceptance_length=2.0)
        ops = sim.target_operators(target, phase="prefill", tokens=128, scope="model",
                                   draft_prepare=True, layer_limit=4)
        prep = [op for op in ops if op.op_id.startswith("draft_prefill.")]
        store = "draft_context_kv_scatter" if kind == "gqa" else "draft_context_mla_prolog_v3"
        assert sum(op.recipe == store for op in prep) == 5, draft
        assert not any(op.family in {"router", "grouped_gemm", "attention", "logits"}
                       or "logits_gather" in op.op_id for op in prep), draft


def test_a6_kda_pcp_and_mla_dcp_collectives():
    for degree in (1, 2):
        case = sim.compose_case(K31_MX, DT, tp=2, ep=2, dp=1, pcp=degree,
                                sp=False, graph_capture_mode="none")
        ops = sim.target_operators(case, phase="prefill", tokens=128, scope="model", layer_limit=4)
        by_id = {op.op_id: op for op in ops}
        scan = by_id["s0.l0.recurrent_scan0"]
        assert scan.local_shape == (128, 48 // degree, 128, 128), f"PCP{degree} KDA state shape"
        names = {op.recipe for op in ops if op.layer == 0 and op.recipe.startswith("kda_pcp_")}
        expected = {"kda_pcp_gather", "kda_pcp_restore", "kda_pcp_allreduce", "kda_pcp_scatter"}
        assert names == (expected if degree == 2 else set()), f"PCP{degree}: {names}"
        if degree == 2:
            assert by_id["s0.l0.kda_pcp_scatter"].local_shape == (64, 7168)
        assert any(op.family == "triangular_solve" and op.layer == 0 for op in ops), "chunk KDA vanished"

        case = sim.compose_case(K31_MX, DT, tp=2, ep=2, dp=1, dcp=degree,
                                sp=False, graph_capture_mode="none")
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024,
                                   sequences=2, scope="model", layer_limit=4)
        gather = [op for op in ops if op.recipe == "dcp_query_allgather"]
        assert len(gather) == degree - 1, f"DCP{degree} query gather count"
        if degree == 2:
            assert gather[0].local_shape == (2, 96, 576) and gather[0].sharding.comm_group_size.value == 2
            pack = next(op for op in ops if op.recipe == "dcp_query_pack")
            assert pack.local_shape == (2, 48, 576) and pack.op_id in gather[0].deps
        scan = next(op for op in ops if op.op_id == "s0.l0.recurrent_scan0")
        assert scan.recipe == "vllm_ascend_recurrent_kda_arch35", f"DCP{degree} KDA decode"


def test_a6_mxfp_precision_and_shared_expert_overlap():
    for track in ("shipping", "proposed"):
        case = sim.compose_case(K31_MX, DT, tp=8, dp=4, ep=32, feature_track=track,
                                enable_fused_mc2=0, multistream_overlap_shared_expert=True,
                                graph_capture_mode="none", sp=False)
        ops = {op.op_id: op for op in sim.target_operators(
            case, phase="decode", tokens=1, context=1024, sequences=4, scope="model", layer_limit=4,
        )}
        residual = [op for op in ops.values() if op.recipe == "attn_res_fwd"]
        assert residual and {op.dtype for op in residual} == {"bf16"}, track
        _, quant, _ = resolve_case_contracts(case)
        residual_ports = {role: abi.weight_dtype for (scope, layer, role), abi in quant.port_abis
                          if scope == "target" and layer in {0, 1} and role.endswith("res_proj")}
        assert residual_ports == dict.fromkeys(
            ("output_attn_res_proj", "self_attention_res_proj", "mlp_res_proj"), "bf16",
        ), track
        qkv, gate = ops["s0.l0.linear_qkv"], ops["s0.l0.linear_bfg"]
        assert qkv.local_shape == (4, 3 * 12 * 128, 7168), track
        assert (qkv.precision_abi.value.linear_method, gate.precision_abi.value.weight_dtype) == ("mx_fp8", "bf16"), track
        for suffix in ("latent_down", "latent_up"):
            assert ops[f"s0.l1.{suffix}"].precision_abi.value.linear_method == "mx_fp8", track
        abi = ops["s0.l1.expert_up"].precision_abi.value
        assert (abi.linear_method, abi.weight_dtype, abi.act_group_size) == ("mx_fp4", "mxfp4", 32), track
        assert (abi.weight_scale_dtype, abi.weight_scale_bytes) == ("fp8_e8m0", 1), track
        assert ops['s0.l1.expert_up'].quant.packed_weight_bytes.value == ops["s0.l1.expert_up"].quant.weight_payload_bytes.value * (1 + 2 / 32), track
        assert case["runtime"]["metadata"]["moe_route"]["effective_multistream_overlap_shared_expert"], track
        assert ops["s0.l1.shared.gate_up"].stream, f"{track} shared expert lost its stream"


def test_a6_aclgraph_sequence_parallel_and_mc2():
    for mode, sp, mc2 in (("full", True, 1), ("none", False, 0)):
        case = sim.compose_case(K31_W4, ARCH22[2], tp=2, dp=2, ep=4, sp=sp,
                                graph_capture_mode=mode, enable_fused_mc2=mc2)
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024,
                                   sequences=2, scope="model", layer_limit=2)
        assert any((op.capture.value.graph_captured.value_or(None) if op.capture.present else None) for op in ops) == (mode == "full"), mode
        assert any(op.op_id.endswith(".attention.sp_gather") for op in ops) == sp, mode
        if sp:
            gather = next(op for op in ops if op.op_id == "s0.l0.attention.sp_gather")
            assert gather.sharding.comm_group_size.value == 2 and gather.local_shape == (2, 7168)
        route = case["runtime"]["metadata"]["moe_route"]
        assert route["effective_enable_fused_mc2"] == mc2, mode
        assert route["effective_multistream_overlap_shared_expert"] == (mc2 == 0), mode
        assert any(op.recipe == "arch22_v2_caller_local" for op in ops), mode


def test_a6_mxfp4_megamoe_batch_12_cost():
    costs = {}
    for track in ("shipping", "target"):
        case = sim.compose_case(K31_MX, DT, tp=8, ep=8, sp=False,
                                graph_capture_mode="none", feature_track=track)
        case["runtime"]["routing"] = {"policy": "balanced"}
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024,
                                   sequences=12, scope="model", layer_limit=2)
        route = tuple(op for op in ops if op.op_id.startswith("s0.l1.")
                      and ("expert_" in op.op_id or op.op_id.endswith((".dispatch", ".unpack"))))
        if track == "target":
            fused, = route
            assert fused.recipe == "megamoe_arch35", track
        else:
            native = {op.execution.lowering.native_kind.value.value if op.execution.lowering.native_kind.present else None for op in route}
            assert {"MoeDistributeDispatchV3", "MoeDistributeCombineV3"} <= native, track
            assert {op.family for op in route} >= {"grouped_gemm", "mc2_protocol"}, track
        costs[track] = sim.operator_costs(case, route)["operator_sum_ms"]
    assert 0 < costs["shipping"] < costs["target"], costs


def test_a6_asymmetric_mooncake_handoff():
    options = dict(layers=4, prompt_tokens=16, output_tokens=2, concurrency=1,
                   sp=False, graph_capture_mode="none", enable_fused_mc2=0)
    prefill = sim.compose_case(K31_MX, DT, role="pd_prefill", ttft_slo_ms=1000,
                               dp=1, tp=8, ep=8, **options)
    decode = sim.compose_case(K31_MX, DT, role="pd_decode", tpot_slo_ms=100,
                              dp=2, tp=4, ep=8, **options)
    rate = 25_000_000_000
    case = {
        "model": prefill["model"], "workload": prefill["workload"], "slo": prefill["slo"],
        "pools": {
            "prefill": {key: prefill[key] for key in ("machine", "runtime")},
            "decode": {key: decode[key] for key in ("machine", "runtime")},
        },
        "connector": {"name": "MooncakeConnectorV2", "bytes_per_s": rate},
    }
    result = sim.predict_pd(case, event_limit=0)
    assert result["status"] == "modeled" and result["metrics"]["output_tokens"] == 2
    execution = result["execution"]
    handoff, = execution["pd_handoffs"]
    assert handoff["transport_binding"] == "actual_rank"
    assert len(handoff["source_ranks"]) == 8 and len(handoff["destination_ranks"]) == 4
    transfers = handoff["transfers"]
    assert {row["component"] for row in transfers} >= {"recurrent_state", "conv_state", "mla_kv"}
    total = sum(row["payload_bytes"] for row in transfers)
    assert total == execution["handoff_bytes"] > 0
    assert execution["connector"]["wire_bytes"] == total
    assert total / rate * 1000 <= handoff["complete_ms"] <= result["requests"][0]["e2e_ms"]


def test_a6_tilelang_and_native_fp8():
    tilelang = load_tilelang_calibration("npu_arch_3510")
    assert tilelang.cube_attainment("fp8_e4m3", blockscaled=True) > 0, DT_TILELANG
    for hardware in (DT, PR):
        case = sim.compose_case("kimi-k2", hardware, tp=2, dp=4, ep=8, graph_capture_mode="none")
        ops = sim.target_operators(case, phase="decode", tokens=1, context=1024,
                                   sequences=2, scope="model", layer_limit=2)
        assert any(op.precision_abi and op.precision_abi.value.linear_method == "fp8"
                   and op.precision_abi.value.compute_dtype == "fp8_e4m3" for op in ops), hardware
        matrix = next(op for op in ops if op.op_id == "s0.l1.expert_up")
        assert isclose(matrix.flops, 2 * matrix.local_shape[0] * matrix.local_shape[1] * matrix.local_shape[2])

    case = sim.compose_case(K31_MX, DT, tp=8, ep=8, sp=False,
                            graph_capture_mode="none", _stack_phase="prefill")
    case["runtime"]["kernels"]["lowerings"]["kda"] = {"implementation": "vllm_ascend_kda_chunk_prepare_state"}
    ops = sim.target_operators(case, phase="prefill", tokens=128, scope="model", layer_limit=1)
    assert any(op.recipe == "vllm_ascend_kda_fwd_h" for op in ops), "native chunk KDA prefill"
    assert KV_QUANT_ROW_BYTES[KV_QUANT_MXFP8] == 576 + 8
    assert KV_QUANT_ROW_BYTES[KV_QUANT_FP8] == 576 + 32


def test_a6_tilelang_flash_kda_template():
    case = sim.compose_case(K31_MX, DT, tp=8, ep=1, layers=1, sp=False,
                            graph_capture_mode="none", prompt_tokens=128, output_tokens=1, concurrency=1)
    request = StepRequest(phase="prefill", tokens=128, scope="body")
    scenario = resolve_scenario(case, request)
    region = next(region for region in scenario.semantic_regions if region.kind == "linear_attention")
    geometry = resolve_layer_geometry(scenario.case.model, scenario.case.runtime.parallel, 0)
    problem = build_flash_kda_problem_from_region(
        region, geometry, scenario.runtime_quant_plan, request,
        {op.op_id: op for op in scenario.atomic_ops[0].ops},
    )
    assert (problem.lengths, problem.value_heads, problem.query_heads) == ((128,), 12, 12)
    kernel, _ = describe_dsl_kernel(FLASH_KDA, problem, scenario.datapath)
    assert kernel.kernel_id == "dsl.flash_kda.persistent" and kernel.tile_shape == (64, 64, 128)
    assert (kernel.aic_budget, kernel.aiv_budget) == (32, 64) and kernel.workspace_bytes_total > 0


def test_a6_speculative_serving_commit_width():
    for proposals, accepted in ((3, 2), (7, 4)):
        case = sim.compose_case(K31_MX, DT, tp=8, ep=1, layers=1, sp=False,
                                graph_capture_mode="none", prompt_tokens=128, output_tokens=17,
                                concurrency=1, spec_method="dspark", mtp_proposal_tokens=proposals,
                                mtp_acceptance_length=float(accepted), recover_ssm=True)
        result = sim.predict(case, window={"req-0": {"computed": 128, "generated": 1}},
                             max_model_steps=1, trace_limit=1, event_limit=0, include_submission=False)
        request, = result["requests"]
        step, = result["traces"]
        assert step["valid_tokens"] == proposals + 1, proposals
        assert request["visible_context_tokens"] - 128 == accepted, proposals
        assert request["committed_tokens"] - 1 == accepted, proposals
        assert request["speculative"] == {"proposed_tokens": proposals, "accepted_tokens": accepted - 1,
                                          "rolled_back_tokens": proposals + 1 - accepted}, proposals
        span = result["execution"]["step_summary"]["total"]["duration_ms"]["sum"]
        assert isclose(span / accepted, step["duration_ms"] / (request["committed_tokens"] - 1)), proposals


def test_a6_wave2_kda_and_wave3_grouped_matmul_conservation():
    estimates = []
    # Wave 2, Ascend950DT, B=4, H=12, D=128, device kernel means in microseconds.
    for width, accepted, measured_us in ((1, 1, 12.804), (4, 2, 22.882), (8, 4, 36.881)):
        spec = (dict(spec_method="dspark", recover_ssm=True, mtp_proposal_tokens=width - 1,
                     mtp_acceptance_length=float(accepted)) if width > 1 else {})
        case = sim.compose_case(K31_MX, DT, tp=8, ep=8, sp=False, graph_capture_mode="none", **spec)
        scan = next(op for op in sim.target_operators(
            case, phase="decode", tokens=width, context=1024, sequences=4, scope="model", layer_limit=1,
        ) if op.op_id == "s0.l0.recurrent_scan0")
        assert scan.recipe == "vllm_ascend_recurrent_kda_arch35", width
        assert scan.local_shape == (4 * width, 12, 128, 128), width
        row, = sim.operator_costs(case, (scan,))["operators"]
        span_us = row["duration_ms"] * 1000
        assert 0 < span_us <= measured_us, (width, span_us, measured_us)
        estimates.append(span_us)
    assert estimates[0] < estimates[1] < estimates[2], estimates
    parsed = sim.parse_case(case)
    die = parsed.machine.dies[0]
    # Wave 2 cold MXFP8, K=5120 and N=4096. One-byte UE8M0 scale per 32 weights.
    cold_weight = packed_weight_bytes(parsed.model.quant, 4096, 5120, "linear", source=True)
    assert cold_weight == 4096 * 5120 * (1 + 1 / 32)
    assert 0 < cold_weight / dict(die.rates)["hbm"] * 1e6 <= 9.459

    # Wave 3A q=8: 192 rows per rank, E=384 / EP8, four rows per local expert.
    call = sim.build_call({"builder": "aclnn", "arguments": {
        "api": "aclnnGroupedMatmulV4", "m": 192, "n": 2304, "k": 5120,
        "groups": 48, "expert_rows": (4,) * 48, "dtype": "int8", "output_dtype": "bf16",
    }})
    op, = call.ops
    assert op.flops == 2 * 192 * 5120 * 2304, op.local_shape
    floor_us = max(op.hbm_bytes / dict(die.rates)["hbm"],
                   op.flops / dict(die.compute_peaks)["int8"]) * 1e6
    for topology, measured_us in (("DP8/TP1", 197.254), ("DP4/TP2", 198.059),
                                  ("DP2/TP4", 198.016), ("TP8+SP", 199.464)):
        assert 0 < floor_us <= measured_us, (topology, floor_us, measured_us)

    over_limit = sim.target_operators(case, phase="decode", tokens=9, context=1024,
                                     scope="model", layer_limit=1)
    scans = [op for op in over_limit if op.family == "recurrent_scan"]
    assert scans and all(op.local_shape[0] == 9 for op in scans), "q=9 was clamped"
    assert all(op.recipe != "vllm_ascend_recurrent_kda_arch35" for op in scans), "q=9 entered q<=8 kernel"


def test_a6_heldout_a3_decode_certified_lower_bound():
    sku = ARCH22[1]
    case = sim.compose_case(K3_W4, sku, tp=8, ep=8, layers=4, sp=False,
                            prompt_tokens=196608, output_tokens=384, concurrency=1)
    primitives = load_primitives(sku, require_calibrated=True)
    request = StepRequest(phase="decode", context=196608, scope="body")
    scenario = resolve_scenario(case, request, primitive_table=primitives)
    bound_ns = compute_global_compulsory_lower_bound_ns(scenario, primitive_table=primitives)
    measured_ms = 11.168130059015645  # kimik3_4l_tp8_ep8_decode_192k_c1 device step metric
    assert 0 < bound_ns <= measured_ms * 1e6, (bound_ns, measured_ms)


def test_a6_uneven_dp_pod_certifies_local_tp_and_global_ep():
    case = sim.compose_case(K31_MX, DT, tp=8, dp=4, ep=32, sp=False, layers=4,
                            prompt_tokens=65536, output_tokens=1, concurrency=1)
    primitives = load_primitives(DT, require_calibrated=True)
    request = StepRequest(phase="decode", context=65536, sequences=(1, 0, 0, 0), scope="body")
    scenario = resolve_scenario(case, request, primitive_table=primitives)
    assert len(scenario.atomic_ops) == 4
    local_tp_owners = {entry.replica for entry in scenario.atomic_ops
                       if any(op.op_id == "s0.l1.shared.tp" for op in entry.ops)}
    assert local_tp_owners == {0}, local_tp_owners
    bound_ns = compute_global_compulsory_lower_bound_ns(scenario, primitive_table=primitives)
    # Four-layer prefix on the same topology. The archived base workload runs all 93 layers.
    assert 0 < bound_ns <= 35.735e6, bound_ns
