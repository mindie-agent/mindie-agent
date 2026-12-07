# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU guards for the A5 hybrid GDN, GQA, and routed MoE production paths."""

from collections import Counter
from math import isclose

from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.speculative_state import speculative_state_plan
from mindie_agent.sim.compose.runtime import resolve_case_contracts
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.stacks.vllm_ascend.adapter import _GDN_A5_MAX_QUERY_TOKENS
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    A2_GDN_STRIDED_RECURRENT_MIN_VERIFY_TOKENS,
    resolve_speculative_companion,
)
from mindie_agent.sim.templates.fuse_region import resolve_tilelang_profile

DT = "Ascend950DT_9582"
PR = "Ascend950PR_9579"
A2 = "Ascend910B4-1"
A3 = "Ascend910_9362"
A3_9382 = "Ascend910_9382"
QWEN35 = "Eco-Tech/Qwen3.5-35B-A3B-w8a8-mtp"
QWEN397 = "Eco-Tech/Qwen3.5-397B-A17B-w4a8c8-mxfp"
QWEN36_MX = "Eco-Tech/Qwen3.6-35B-A3B-w4a8-mxfp"
QWEN24T = "Eco-Tech/Qwen3.8-2.4T-A95B-w4a8"

# Each row keeps the full production layer schedule; only the graph probe is sliced.
MODELS = (
    ("qwen3-next-80b-a3b", 48, 512, 10, ("Eco-Tech/Qwen3-Next-80B-A3B-Instruct-w8a8-mtp",)),
    ("qwen3.5-35b-a3b", 40, 256, 8, (QWEN35,)),
    ("qwen3.5-122b-a10b", 48, 256, 8, ("Eco-Tech/Qwen3.5-122B-A10B-w8a8-mtp",)),
    ("qwen3.5-397b-a17b", 60, 512, 10, (
        "Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp", QWEN397, "Eco-Tech/Qwen3.5-397B-A17B-w8a8-mtp",
    )),
    ("qwen3.5-moe", 64, 128, 8, ()),
    ("qwen3.6-35b-a3b", 40, 256, 8, (QWEN36_MX, "Eco-Tech/Qwen3.6-35B-A3B-w8a8")),
    ("qwen3.8-flash-next", 48, 512, 10, (
        "Eco-Tech/Qwen3.8-Flash-Next-w4a8", "Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp",
        "Eco-Tech/Qwen3.8-Flash-Next-w8a8-mtp",
    )),
    ("qwen3.8-2.4t-a95b", 92, 512, 10, (QWEN24T,)),
)


def balanced_case(model=QWEN35, hardware=DT, *, dp=4, tp=1, ep=4, **options):
    case = sim.compose_case(model, hardware, dp=dp, tp=tp, ep=ep, va_recommended=False, **options)
    case["runtime"]["routing"] = {"policy": "balanced"}
    return case


def layer_graph(case, *, query=1, batch=16, phase="decode", layers=4):
    dp = case["runtime"]["parallel"]["dp"]
    assert batch % dp == 0, (batch, dp)
    return sim.target_graphs(case, phase=phase, tokens=query, context=1024,
                             sequences=[batch // dp] * dp, layer_limit=layers)


def test_a5_production_checkpoints_and_hybrid_cache():
    for model, depth, experts, top_k, checkpoints in MODELS:
        for name in checkpoints or (model,):
            raw = balanced_case(name)
            case = sim.parse_case(raw)
            plans = case.model.layer_plans
            assert (case.model.name, len(plans), case.model.num_experts, case.model.top_k) == (
                model, depth, experts, top_k,
            ), name
            assert [p.attention for p in plans] == ["gdn", "gdn", "gdn", "gqa"] * (depth // 4), name
            if checkpoints:
                provenance = raw["runtime"]["metadata"]["single_spine"]
                assert provenance["checkpoint_id"] == name, provenance["checkpoint_id"]
                assert provenance["checkpoint_origin"] == "verified_checkpoint_descriptor", name
            for plan in plans:
                short, long = (
                    layer_cache_components(case.model, plan, case.runtime.parallel, tokens,
                                           runtime=case.runtime, capacity_padded=False)
                    for tokens in (128, 256)
                )
                if plan.attention == "gdn":
                    expected = {"recurrent_state", "conv_state"} | (
                        {"ple_conv_state"} if model == "qwen3.8-flash-next" and plan.engram else set()
                    )
                    assert set(short) == expected, (name, plan.index, short)
                    assert short == long and min(short.values()) > 0, (name, plan.index, short, long)
                else:
                    expected = {"gqa_kv"} | (
                        {"index_k", "index_pool_tail"} if model == "qwen3.8-flash-next" and plan.indexer else set()
                    )
                    assert set(short) == expected, (name, plan.index, short)
                    assert long["gqa_kv"] == 2 * short["gqa_kv"] > 0, (name, plan.index, short, long)
            ops = {op.op_id: op for op in layer_graph(raw)[0]}
            gate = ops["s0.l0.linear_beta_alpha"]
            # The Qwen3.6 descriptor explicitly packs A/B weights with W4A8_MXFP.
            # Its standalone recurrence gate still consumes BF16, as do all other cases.
            assert gate.quant.weight_dtype.value == ("mxfp4" if name == QWEN36_MX else "bf16"), name
            assert ops["s0.l0.delta_gates"].dtype == "bf16", name
            assert gate.op_id != ops["s0.l0.linear_qkvz"].op_id, name
            expert = ops["s0.l0.expert_up"]
            expected = ("mxfp4" if name.endswith("mxfp") else "int4" if "-w4a8" in name
                        else "int8" if checkpoints else "bf16")
            assert expert.quant.weight_dtype.value == expected, (name, expected)
            if name == QWEN397:
                assert expert.quant.weight_scale_format.value == "fp8_e8m0", name
                for plane in ("key", "value"):
                    fmt = ops[f's0.l3.cache_{plane}'].execution.attention.cache_format.value
                    assert (fmt.dtype.value, fmt.scale_dtype.value.value, fmt.group_size.value) == (
                        "fp8_e4m3", "fp8_e8m0", 32,
                    ), (name, plane, fmt)
                _, quant, _ = resolve_case_contracts(raw)
                kv = [entry for entry in quant.kv_cache_abi if entry.scope == "target"]
                assert [entry.native_layer for entry in kv] == list(range(3, depth, 4)), name
                planes = {plane.plane_id: plane for plane in kv[0].planes}
                assert planes["k_scale"].logical_shape == (2, 128, 8), name
                assert planes["v_scale"].logical_shape == (2, 256, 4), name
                assert planes["v_scale"].write_trigger == "page_reassign", name
                assert sum(plane.exact_bytes() for plane in planes.values()) == 135168, name


def test_a5_sku_quant_isa_and_tilelang_calibration():
    for sku, family in ((A2, "A2"), (A3, "A3"), (A3_9382, "A3"), (DT, "A5"), (PR, "A5")):
        raw = balanced_case(hardware=sku)
        machine = sim.parse_case(raw).machine
        assert (machine.sku, machine.arch_family) == (sku, family), (sku, machine)
        assert machine.dies[0].compute_arch.preset == (
            "npu_arch_3510" if family == "A5" else "npu_arch_2201"
        ), sku
        assert layer_graph(raw, layers=1)[0], sku
        peaks = dict(machine.compute_peaks)
        if family == "A5":
            assert all(peaks[dtype] > 0 for dtype in ("mxfp8", "mxfp4", "fp8_e4m3")), sku
            mx = balanced_case(QWEN397, sku)
            by_id = {op.op_id: op for op in layer_graph(mx)[0]}
            assert by_id["s0.l0.expert_up"].quant.weight_dtype.value == "mxfp4", sku
            qkv = by_id["s0.l3.qkv"]
            assert qkv.matrix_flops[0][0] == "fp8_e4m3", (sku, qkv.matrix_flops)
            assert qkv.quant.weight_scale_format.value == "fp8_e8m0", sku
        else:
            assert not {"mxfp8", "mxfp4", "fp8_e4m3"} & peaks.keys(), (sku, peaks)
            try:
                balanced_case(QWEN397, sku)
            except sim.ModelingError as exc:
                assert str(exc).startswith(f"quant_unsupported_on_hardware:{sku}:"), (sku, exc)
            else:
                raise AssertionError(f"{sku} accepted the native MXFP checkpoint")
            try:
                balanced_case(hardware=sku, kv_cache_dtype="fp8_e4m3")
            except sim.ModelingError as exc:
                assert "unsupported_on_hardware" in str(exc) or "hw_isa_incompatible" in str(exc), (sku, exc)
            else:
                raise AssertionError(f"{sku} accepted a native FP8 cache")
    dt = sim.parse_case(balanced_case(hardware=DT)).machine.dies[0]
    lowering, calibration_slot = resolve_tilelang_profile(datapath_for_die(dt), calibration_source=SEALED_TILELANG_CALIBRATION, backend="tilelang_simd")
    assert calibration_slot.present
    calibration = calibration_slot.value
    assert lowering.api_tier == "tilelang_simd" and lowering.ub_ceiling_bytes > 0, lowering
    assert calibration.arch_preset == "npu_arch_3510", "Ascend950DT_tilelang architecture"
    assert lowering.calibration_sha256 == calibration.envelope_sha256, "Ascend950DT_tilelang provenance"
    assert 0 < calibration.cube_attainment("bf16") <= 1, "Ascend950DT_tilelang BF16 calibration"


def test_a5_dp_tp_ep_forced_lb_and_state_sharding():
    geometries = ((QWEN35, 256, 8, 32, 32, 8192), (QWEN397, 512, 10, 64, 64, 12288))
    for model, experts, top_k, batch, heads, conv_width in geometries:
        for dp, tp, ep in ((4, 1, 4), (8, 1, 8), (2, 2, 4), (4, 2, 8)):
            label = (model, dp, tp, ep)
            raw = balanced_case(model, dp=dp, tp=tp, ep=ep)
            graphs = layer_graph(raw, batch=batch)
            assert set(graphs) == set(range(dp)), label
            ops = {op.op_id: op for op in graphs[0]}
            recurrence = ops["s0.l0.decode_recurrent_scan"]
            assert recurrence.local_shape == (batch // dp, heads // tp, 128, 128), label
            assert ops["s0.l3.attention"].local_shape[0] == batch // dp, (label, "GQA query batch")
            reductions = [op for op in ops.values() if op.family == "allreduce"
                          and op.execution.lowering.structure_block.value_or(None) == "attention"]
            assert bool(reductions) == (tp > 1), (label, reductions)
            if tp > 1:
                assert ops["s0.l3.tp_attn"].sharding.comm_group_size.value == tp, label
                assert all(op.sharding.group_axis.value.value == "tp" for op in reductions), label
            for name in ("dispatch", "combine"):
                assert (ops[f's0.l0.{name}'].sharding.group_axis.value.value, ops[f's0.l0.{name}'].sharding.comm_group_size.value) == ("ep", ep), (label, name)
            routing = ops["s0.l0.pack"].execution.moe.assignment_ledger.value
            assert routing.basis == "forced_balanced_integer_counts", label
            rows = routing.global_expert_rows
            rank_rows = routing.rank_assignment_rows
            assert routing.global_tokens == batch and len(rows) == experts, label
            assert all(type(row) is int and row >= 0 for row in rows), label
            assert sum(rows) == sum(rank_rows) == batch * top_k, (label, sum(rows), sum(rank_rows))
            eplb_peak_to_avg = max(rank_rows) / (sum(rank_rows) / ep)
            assert len(rank_rows) == ep and eplb_peak_to_avg == 1.0, (label, rank_rows)
            case = sim.parse_case(raw)
            layer = case.model.layer_plans[0]
            state = speculative_state_plan(case.model, layer, case.runtime.parallel, query_tokens=8,
                                          recover_ssm=True, capacity_padded=False)
            local_batch = len(graphs.request_views[0])
            assert dp * tp * local_batch * state.recurrent_bytes == batch * heads * 128 * 128 * 4, label
            assert dp * tp * local_batch * state.conv_bytes == batch * 10 * conv_width * 2, label
            assert dp * tp * local_batch * state.replay_bytes == batch * 8 * heads * (128 + 128 + 1) * 4, label


def test_a5_speculative_verify_and_recover_ssm_boundary():
    assert _GDN_A5_MAX_QUERY_TOKENS == 8, "A5 native GDN verify ceiling"
    assert A2_GDN_STRIDED_RECURRENT_MIN_VERIFY_TOKENS == 9, "A2 strided recurrent threshold"
    regimes = ((3, 2), (7, 4))
    for sku in (A2, A3, DT):
        sku_regimes = (*regimes, (8, 4)) if sku == DT else regimes
        for proposals, accepted in sku_regimes:
            query = proposals + 1
            label = (sku, proposals, accepted)
            raw = balanced_case(hardware=sku, mtp_proposal_tokens=proposals, mtp_acceptance_length=accepted,
                                feature_track="proposed", recover_ssm=True)
            graphs = layer_graph(raw, query=query, batch=8)
            ops = {op.op_id: op for op in graphs[0]}
            rec = next(op for op in ops.values() if op.layer == 0 and op.op_id.startswith("s0.l0.")
                       and op.family == "recurrent_vector")
            native = "arch35_fp32" in rec.recipe
            assert native == (sku == DT and query <= 8), (label, rec.recipe)
            if query == 9:
                assert rec.recipe == "recurrent_scan0", (label, rec.recipe)
            view = graphs.request_views[0]
            assert [(v.q_len + v.draft_proposal_tokens, v.draft_accepted_tokens + 1) for v in view] == [
                (query, accepted), (query, accepted),
            ], label
            assert sum(op.local_shape[0] for op in ops.values() if op.layer == 0
                       and op.op_id.startswith("s0.l0.") and op.family == "recurrent_vector") == 2 * query, label
            assert ops["s0.l3.cache"].local_shape[0] == 2 * query, (label, "transient KV writes")
            draft_steps = {key.split(".")[0] for key in ops if key.startswith("draft")}
            assert draft_steps == {f"draft{i}" for i in range(proposals)}, (label, draft_steps)
            commit_op = ops["s0.recover_ssm_commit"]
            accepted_counts = tuple(row.tokens for row in commit_op.execution.token_work.selected_tokens_by_request)
            assert accepted_counts == (accepted, accepted), (label, accepted_counts)
            covered_layers = tuple(
                op.layer for op in ops.values()
                if commit_op.op_id in op.deps and op.execution.recurrent.state_contract.value_or("") == "state_publish"
            )
            assert covered_layers == (0, 1, 2), (label, covered_layers)
            case = sim.parse_case(raw)
            plan = case.model.layer_plans[0]
            state = speculative_state_plan(case.model, plan, case.runtime.parallel, query_tokens=query,
                                           recover_ssm=True, capacity_padded=False, runtime=case.runtime)
            assert (state.state_slots, state.query_tokens) == (1, query), (label, state)
            assert state.replay_bytes == query * 32 * (128 + 128 + 1) * 4, (label, state)
            snapshot = speculative_state_plan(case.model, plan, case.runtime.parallel, query_tokens=query,
                                              recover_ssm=False, capacity_padded=False, runtime=case.runtime)
            assert snapshot.state_slots == query and snapshot.recurrent_bytes == query * state.recurrent_bytes, label
            _, quant, _ = resolve_case_contracts(raw)
            abi = quant.recurrent_state_abi[0]
            records = next(plane for plane in abi.planes if plane.plane_id == "replay_records")
            assert records.logical_shape == (query, 32 * (128 + 128 + 1) * 4), (label, records)
            assert records.exact_bytes() == state.replay_bytes, (label, records)
    for proposed in (3, 7, 8):
        companion = resolve_speculative_companion("qwen3.5-35b-a3b", hw_family="a2",
                                                  method="mtp", num_speculative_tokens=proposed)
        assert companion.num_speculative_tokens == proposed, companion
        strided = any("a2_gdn_strided_recurrent_workaround" in note for note in companion.warnings)
        assert strided == (proposed == 8), (proposed, companion.warnings)


def test_a5_effective_tpot_uses_committed_tokens():
    for proposed, accepted in ((3, 2.0), (7, 4.0)):
        raw = balanced_case(hardware=A3, dp=1, tp=2, ep=2, layers=1, mtp_proposal_tokens=proposed,
                            mtp_acceptance_length=accepted, feature_track="proposed", recover_ssm=True)
        result = sim.solve_sla_sizing(raw, sla_ms=100, context=128, max_sequences_per_dp=1,
                                      output_budget=16, sensitivity="baseline")
        assert (result["tokens_per_seq"], result["emitted_tokens_per_seq"]) == (proposed + 1, accepted), result
        baseline, = result["scenarios"]
        step_ms, tokens_per_second = baseline["step_ms_at_b1"], baseline["tps_at_b1"]
        assert step_ms > 0 and tokens_per_second > 0, (proposed, step_ms, tokens_per_second)
        assert isclose(1000 / tokens_per_second, step_ms / accepted), (proposed, step_ms, tokens_per_second)


def test_a5_sp_mc2_megamoe_and_aclgraph_switches():
    for sp in (False, True):
        raw = balanced_case(dp=1, tp=4, ep=4, sp=sp)
        ops = {op.op_id: op for op in layer_graph(raw, phase="prefill", query=64, batch=4)[0]}
        for layer, reduction in ((0, "linear_reduce"), (3, "tp_attn")):
            prefix = f"s0.l{layer}"
            gather = f"{prefix}.attention.sp_gather"
            scatter = f"{prefix}.{reduction}.reduce_scatter"
            assert (gather in ops, scatter in ops) == (sp, sp), (sp, prefix)
            if sp:
                assert (ops[gather].family, ops[scatter].family) == ("allgather", "reduce_scatter"), prefix
                assert all(ops[key].sharding.comm_group_size.value == 4 for key in (gather, scatter)), prefix
            else:
                assert ops[f"{prefix}.{reduction}"].family == "allreduce", prefix
    alltoall = layer_graph(balanced_case(QWEN24T), layers=1)[0]
    assert any(op.family == "alltoall" and op.op_id == "s0.l0.dispatch" for op in alltoall), QWEN24T
    for checkpoint, mega_expected in ((QWEN397, True), (QWEN24T, False)):
        for level in (1, 3):
            raw = balanced_case(checkpoint, enable_fused_mc2=level)
            ops = {op.op_id: op for op in layer_graph(raw, layers=1)[0]}
            mega = level == 3 and mega_expected
            assert (ops["s0.l0.unpack"].recipe == "megamoe_arch35") == mega, (checkpoint, level)
            if mega:
                assert "s0.l0.expert_up" not in ops and "s0.l0.dispatch" not in ops, checkpoint
            else:
                assert ops["s0.l0.dispatch"].family == "mc2_protocol", (checkpoint, level)
                assert ops["s0.l0.expert_up"].family == "grouped_gemm", (checkpoint, level)
    for mode, bucket in (("none", None), ("full", 4)):
        raw = balanced_case(graph_capture_mode=mode)
        work = layer_graph(raw, layers=1).program(0).work
        assert work.graph_bucket == bucket, (mode, work.graph_bucket)
        assert bool(raw["runtime"]["graph_capture_keys"]) == (mode == "full"), mode


def test_a5_gdn_prefill_and_decode_fusion_switches():
    enabled = balanced_case()
    for phase, query, feature, recipe in (
        ("prefill", 128, "gdn_chunk64_prefill", "chunk_fwd_h"),
        ("decode", 1, "recurrent_decode_native_kernels", "ascend_recurrent_gdn_fp32_state"),
    ):
        disabled = balanced_case(exclude_optimizations=(feature,))
        for on, raw in ((True, enabled), (False, disabled)):
            ops = layer_graph(raw, phase=phase, query=query, layers=1)[0]
            recipes = {op.recipe for op in ops if op.op_id.startswith("s0.l0.")}
            assert (recipe in recipes) == on, (feature, on, recipes)
            if phase == "decode":
                conv = next(op for op in ops if op.op_id == "s0.l0.short_convolution")
                assert conv.execution.recurrent.state_layout.value == "slots_history_channels", phase


def test_a5_asymmetric_pd_conserves_kv_and_recurrent_state():
    options = dict(hardware=A3, ep=2, layers=4, mtp_proposal_tokens=0,
                   prompt_tokens=4, output_tokens=2, concurrency=1)
    prefill = balanced_case(dp=1, tp=2, **options)
    decode = balanced_case(dp=2, tp=1, **options)
    connector = {"bytes_per_s": 25e9, "latency_us": 10, "chunk_bytes": 1 << 20,
                 "receive_capacity_bytes": 8 << 20, "hop_startup_us": 2}
    result = sim.predict_pd({**prefill, "pools": {"prefill": {"runtime": prefill["runtime"]},
                                                 "decode": {"runtime": decode["runtime"]}},
                             "connector": connector}, trace_limit=4, event_limit=0)
    assert result["status"] == "modeled" and result["metrics"]["output_tokens"] == 2, result["metrics"]
    execution = result["execution"]
    handoff, = execution["pd_handoffs"]
    assert handoff["source_ranks"] == [0, 1] and handoff["destination_ranks"] == [2], handoff
    amounts = Counter()
    for shard in handoff["transfers"]:
        amounts[shard["component"]] += shard["payload_bytes"]
    assert amounts == {"gqa_kv": 4 * 2 * 2 * 256 * 2, "conv_state": 3 * 3 * 8192 * 2,
                       "recurrent_state": 3 * 32 * 128 * 128 * 4}, amounts
    assert sum(amounts.values()) == execution["handoff_bytes"] == execution["connector"]["wire_bytes"], amounts
    prefill_end = result["requests"][0]["first_token_abs_ms"]
    serialization_ms = 1e3 * execution["handoff_bytes"] / connector["bytes_per_s"]
    assert handoff["complete_ms"] - prefill_end >= serialization_ms, (handoff["complete_ms"], prefill_end)
    assert all(trace["start_ms"] >= handoff["complete_ms"] for trace in result["traces"]
               if trace["mode"] == "decode"), result["traces"]


def test_a5_silicon_recurrent_hbm_floor():
    # Wave-1C/2 bound packet: B=4, Hv=12, Dk=Dv=128 on 950DT, FP32 state.
    # The depthwise Conv1d capture measured 12.188 us at C=2560, W=4.
    flash = "Eco-Tech/Qwen3.8-Flash-Next-w8a8-mtp"
    registry = default_abi_registry()
    for family in ("A2", "A3", "A5"):
        for abi in ("aclnnRecurrentGatedDeltaRule", "aclnnCausalConv1d"):
            assert registry.is_shipping_available(abi, family), (family, abi)
    for query, measured_us in ((1, 5.945), (4, 9.455), (8, 14.028)):
        raw = balanced_case(flash, dp=1, tp=4, ep=4, mtp_proposal_tokens=query - 1)
        case = sim.parse_case(raw)
        ops = {op.op_id: op for op in layer_graph(raw, query=query, batch=4, layers=1)[0]}
        rec = ops["s0.l0.decode_recurrent_scan"]
        assert rec.local_shape == (4 * query, 12, 128, 128), (query, rec.local_shape)
        assert rec.recipe == "ascend_recurrent_gdn_fp32_state", (query, rec.recipe)
        plan = case.model.layer_plans[0]
        state = speculative_state_plan(case.model, plan, case.runtime.parallel, query_tokens=1,
                                       recover_ssm=False, capacity_padded=False)
        hbm = dict(case.machine.dies[0].rates)["hbm"]
        state_floor_us = 1e6 * 2 * 4 * state.recurrent_bytes / hbm
        assert 0 < state_floor_us <= measured_us, (query, state_floor_us, measured_us)
        conv = ops["s0.l0.short_convolution"]
        assert conv.local_shape == (4 * query, 2560), (query, conv.local_shape)
        if query == 1:
            assert 0 < 1e6 * conv.hbm_bytes / hbm <= 12.188, conv


def test_a5_wave2_paged_gqa_physical_floor():
    raw = balanced_case("qwen3.5-moe", mtp_proposal_tokens=0)
    die = sim.parse_case(raw).machine.dies[0]
    hbm = dict(die.rates)["hbm"]
    cube = die.peak("bf16")
    captures = ((4096, (19.936, 19.626, 20.385)), (32768, (139.098, 140.897, 525.174)))
    for context, durations in captures:
        for query, measured in zip((1, 4, 8), durations, strict=True):
            graph = sim.target_graphs(raw, phase="decode", tokens=query, context=context,
                                      sequences=[4, 4, 4, 4], layer_limit=4, scope="body")
            gqa = next(op for op in graph[0] if op.op_id == "s0.l3.attention")
            assert gqa.local_shape == (4 * query, 4 * (context + query), 32, 128), (context, query, gqa.local_shape)
            floor = max(gqa.hbm_bytes / hbm, gqa.flops / cube) * 1e6
            assert 0 < floor <= measured, (context, query, floor, measured)
