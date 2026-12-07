# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A7 text-backbone, checkpoint, and serving contracts on the real simulator."""

from collections import Counter
from dataclasses import asdict
from itertools import pairwise
from math import isclose

import mindie_agent.sim as sim
from mindie_agent.sim.backends.abi_registry import load_abi_snapshots
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.npu_checkpoints import classify_weight_tensor_quant
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.frontend.moe_transport_config import _transport_format
from mindie_agent.sim.prediction.scheduler.batching import Scheduler
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.templates.fuse_region import resolve_tilelang_profile

DT = "Ascend950DT_9582"
M3 = "minimax-m3"
FLASH = "minimax-m3.1-flash"
STEP = "step-5-preview"
M3_INT8 = "Eco-Tech/MiniMax-M3-w8a8-0626"
FLASH_INT8 = "Eco-Tech/MiniMax-M3.1-Flash-w8a8"
M3_MX = "MiniMax/MiniMax-M3-MXFP8"
FLASH_MX = "Eco-Tech/MiniMax-M3.1-Flash-w8a8-mxfp8"
STEP_MX = "Eco-Tech/Step-5-Preview-w8a8-mxfp8"
STEP_FP8 = "stepfun-ai/Step-5-Preview"
PRODUCTION_CHECKPOINTS = (
    (M3_INT8, M3, "W8A8_DYNAMIC"),
    (FLASH_INT8, FLASH, "W8A8_DYNAMIC"),
    (M3_MX, M3, "MXFP8"),
    (FLASH_MX, FLASH, "W8A8_MXFP8"),
    (STEP_MX, STEP, "W8A8_MXFP8"),
    (STEP_FP8, STEP, "FP8_DYNAMIC"),
)
FAMILY_CHECKPOINTS = (
    ("Eco-Tech/MiniMax-M2.5-w8a8-QuaRot", "W8A8_DYNAMIC"),
    ("Eco-Tech/MiniMax-M2.7-w8a8-QuaRot", "W8A8_DYNAMIC"),
    ("Eco-Tech/Step-3.5-Flash-w8a8-mtp", "W8A8_DYNAMIC"),
    ("Eco-Tech/Step-3.7-Flash-w8a8-mtp", "W8A8_DYNAMIC"),
    ("Eco-Tech/Step-3.7-Flash-w8a8-mxfp8", "W8A8_MXFP8"),
)
ARCH22 = ("Ascend910B4-1", "Ascend910_9362", "Ascend910_9382")


def _case(model=M3, hardware=DT, *, balanced=True, **overrides):
    options = {
        "tp": 4, "dp": 2, "ep": 8, "sp": False,
        "runtime_stack": "vllm_ascend", "graph_capture_mode": "none",
        "prompt_tokens": 32, "output_tokens": 16, "concurrency": 1,
    }
    case = sim.compose_case(model, hardware, **(options | overrides))
    if balanced:
        case["runtime"]["routing"] = {"policy": "balanced"}
    return case


def _graphs(case, *, phase="decode", tokens=1, context=1024, sequences=4, **geometry):
    return sim.target_graphs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences,
        scope="model", layer_limit=4, apply_body_defaults=False, **geometry,
    )


def test_a7_sku_quantization_and_cann_abi():
    for hardware in ARCH22:
        for model in (M3_INT8, FLASH_INT8):
            case = _case(model, hardware)
            parsed = sim.parse_case(case)
            assert parsed.machine.sku == hardware, f"{hardware}: wrong device profile"
            assert parsed.machine.dies[0].compute_arch.preset == "npu_arch_2201", hardware
            ops = _graphs(case, selected_replica=0)[0]
            matrix_dtypes = {dtype for op in ops for dtype, _ in op.matrix_flops}
            assert "int8" in matrix_dtypes and matrix_dtypes <= {"int8", "bf16", "fp16"}, (
                hardware, model, matrix_dtypes,
            )
        for model in (M3_MX, FLASH_MX, STEP_MX, STEP_FP8):
            try:
                _case(model, hardware)
            except sim.ModelingError as exc:
                prefix = (
                    "hw_isa_incompatible:a3:linear_method=fp8:tag=FP8_DYNAMIC:"
                    if model == STEP_FP8 and hardware in ARCH22[1:]
                    else f"quant_unsupported_on_hardware:{hardware}:"
                )
                assert str(exc).startswith(prefix), str(exc)
            else:
                raise AssertionError(f"{hardware}: accepted Arch35 checkpoint {model}")

    for hardware, cores in ((DT, 32), ("Ascend950PR_9579", 28)):
        for checkpoint, scale in ((M3_MX, "fp8_e8m0"), (STEP_FP8, "fp32")):
            case = _case(checkpoint, hardware)
            device = sim.parse_case(case).machine.dies[0]
            assert (device.sku, device.compute_arch.preset, device.aic_count) == (
                hardware, "npu_arch_3510", cores,
            ), f"{hardware}: wrong Arch35 geometry"
            ops = _graphs(case, selected_replica=0)[0]
            gmm = next(op for op in ops if op.op_id == "s0.l3.expert_up")
            assert {dtype for dtype, flops in gmm.matrix_flops if flops > 0} == {"fp8_e4m3"}, checkpoint
            assert (gmm.quant.activation_scale_format.value, gmm.quant.weight_scale_format.value) == (scale, scale), (
                f"{hardware}/{checkpoint}: wrong activation/weight scale ABI"
            )
            assert gmm.quant.activation_scale_bytes.value > 0 and not gmm.execution.matrix.value.mx_quant.value.dequant_before_compute, checkpoint
    dt = sim.parse_case(_case()).machine.dies[0]
    tilelang, overlay_slot = resolve_tilelang_profile(datapath_for_die(dt), calibration_source=SEALED_TILELANG_CALIBRATION, backend="tilelang_simd", blockscaled=True)
    assert overlay_slot.present
    overlay = overlay_slot.value
    assert overlay.observed_silicon == DT, "Ascend950DT_tilelang lost its DT calibration"
    assert tilelang.api_tier == "tilelang_simd" and tilelang.ub_ceiling_bytes > 0, "TileLang lowering profile"
    assert 0 < overlay.cube_attainment("mxfp8", blockscaled=True) <= 1, "invalid TileLang MXFP8 attainment"
    assert 0 < overlay.cube_attainment("fp8_e4m3") <= 1, "invalid TileLang FP8 attainment"

    snapshots = load_abi_snapshots()
    assert set(snapshots) == {"A2", "A3", "A5"}, "missing CANN 9.3 ABI snapshots"
    for arch, abi in snapshots.items():
        matmul, = (entry for entry in abi.entries
                   if entry.available_on_device and entry.symbol_or_kernel == "aclnnQuantMatmulV5")
        assert any("per_channel_int8" in arg for inputs in matmul.dtype_tuple for arg in inputs), arch
        assert any("mx_fp8:32:fp8_e8m0" in arg for inputs in matmul.dtype_tuple for arg in inputs) == (arch == "A5"), (
            f"{arch}: wrong native MXFP8 ABI exposure"
        )


def test_a7_checkpoint_residency_and_auxiliary_scales():
    declared = [(checkpoint, quant) for checkpoint, _, quant in PRODUCTION_CHECKPOINTS]
    for checkpoint, quant in (*declared, *FAMILY_CHECKPOINTS):
        mapping = lookup_curated_checkpoint(checkpoint)
        assert mapping is not None and mapping.checkpoint_id == checkpoint, checkpoint
        assert mapping.model_quant_type == quant and mapping.rules, (checkpoint, quant)
        assert "deq_scale" not in mapping.auxiliary_buffers, f"{checkpoint}: unexpected separate deq_scale"
        weight = classify_weight_tensor_quant("routed_expert", mapping)
        representation = quant_spec_from_checkpoint_map(mapping)
        payload = representation.matrix_payload_bytes(64, 128, "routed_expert", source=True)
        resident = representation.matrix_bytes(64, 128, "routed_expert", source=True)
        assert payload == 8192, f"{checkpoint}: one payload byte per weight"
        if quant == "W8A8_DYNAMIC":
            assert (weight.ledger_format, weight.scale_format) == ("W8A8", "fp32"), checkpoint
            assert {"weight_scale", "weight_offset"} <= set(mapping.auxiliary_buffers), checkpoint
            assert resident - payload == 512, f"{checkpoint}: per-channel W8A8 scale and offset"
        elif quant in {"MXFP8", "W8A8_MXFP8"}:
            assert (weight.ledger_format, weight.scale_format, weight.group_size) == (
                "MXFP8", "fp8_e8m0", 32,
            ), checkpoint
            if quant == "W8A8_MXFP8":
                assert "weight_scale" in mapping.auxiliary_buffers, checkpoint
            assert resident - payload == 256, f"{checkpoint}: one UE8M0 byte per 32 elements"
        else:
            assert (weight.ledger_format, weight.scale_format, weight.group_size) == (
                "FP8", "fp32", 128,
            ), checkpoint
            assert resident - payload == 4, f"{checkpoint}: one FP32 scale per 128×128 tile"
    for checkpoint, model, quant in PRODUCTION_CHECKPOINTS:
        parsed = sim.parse_case(_case(checkpoint))
        assert (parsed.model.name, parsed.model.quant.name) == (model, quant), checkpoint
        memory = Memory(parsed)
        total, = memory.weights
        payload, = memory.weights_payload
        metadata, = memory.weights_quant_metadata
        assert 0 < metadata < payload and total == payload + metadata, (
            f"{checkpoint}: HBM total={total}, payload={payload}, scales={metadata}"
        )


def test_a7_full_sparse_and_sliding_kv_residency():
    for model, expected in (
        (M3, {(0, False): 3, (0, True): 57}),
        (FLASH, {(0, True): 60}),
        (STEP, {(512, False): 69, (0, True): 23}),
    ):
        case = sim.parse_case(_case(model))
        plans = case.model.layer_plans
        assert Counter((plan.window, plan.indexer) for plan in plans) == expected, model
        for plan in {(layer.window, layer.indexer): layer for layer in plans}.values():
            components = layer_cache_components(
                case.model, plan, case.runtime.parallel, 4096,
                runtime=case.runtime, capacity_padded=False,
            )
            # TP4 owns one K and one V head. Both store BF16 regardless of weight format.
            assert components["gqa_kv"] == min(4096, plan.window or 4096) * 4 * plan.head_dim, (
                model, plan.index, components,
            )
            if plan.indexer:
                assert components["index_k"] == (4096 // plan.index_kpool) * plan.index_dim * 2, (
                    f"{model}: independent sparse index cache must be charged once", components,
                )
            else:
                assert "index_k" not in components, (model, plan.index, components)
    graph = _graphs(_case(STEP), context=4096, selected_replica=0)[0]
    sw = next(op for op in graph if op.op_id == "s0.l0.attention")
    full = next(op for op in graph if op.op_id == "s0.l3.attention")
    assert sw.execution.attention.kv_sweeps.value < full.execution.attention.kv_sweeps.value, (
        "Step-5 SWA should read fewer KV rows than its indexed full layer"
    )


def test_a7_dp_tp_ep_and_forced_routing():
    global_batch = 32
    for dp, tp, ep in ((4, 1, 4), (8, 1, 8), (2, 4, 8)):
        raw = _case(tp=tp, dp=dp, ep=ep)
        case = sim.parse_case(raw)
        layer = case.model.layer_plans[3]
        assert _transport_format(case, layer, case.model.hidden_size)["eplb_peak_to_avg"] == 1.0
        per_rank = global_batch // dp
        graphs = _graphs(raw, sequences=(per_rank,) * dp)
        assert tuple(graphs) == tuple(range(dp)), f"DP{dp}: incomplete replica cohort"
        for ops in graphs.values():
            attention = next(op for op in ops if op.op_id == "s0.l3.attention")
            assert tuple(row.shape for row in attention.ports.request_shapes) == ((1, 1024),) * per_rank, (
                f"DP{dp}/TP{tp}: attention must only see local requests"
            )
            tp_ops = [op for op in ops if op.family == "allreduce" and ".tp_attn" in op.op_id]
            assert [op.sharding.comm_group_size.value for op in tp_ops] == (
                [tp] * 4 if tp > 1 else []
            ), f"DP{dp}/TP{tp}: wrong attention AllReduce group"
            exchanges = [op for op in ops if op.family == "alltoall"]
            assert [(op.sharding.group_axis.value.value, op.sharding.comm_group_size.value)
                    for op in exchanges] == [("ep", ep)] * 2, (
                f"DP{dp}/TP{tp}/EP{ep}: wrong dispatch/combine group"
            )
            gmm = next(op for op in ops if op.op_id == "s0.l3.expert_up")
            routing = gmm.execution.moe.assignment_ledger.value
            expert_rows = routing.global_expert_rows
            assignments = global_batch * layer.top_k
            assert routing.basis == "forced_balanced_integer_counts", routing.basis
            assert routing.global_tokens == global_batch and sum(expert_rows) == assignments, (
                f"DP{dp}/EP{ep}: assignments must conserve global tokens × top_k"
            )
            assert all(type(rows) is int for rows in expert_rows), "routing counts must be integral"
            assert routing.rank_assignment_rows == (assignments // ep,) * ep, (
                f"DP{dp}/EP{ep}: ranks did not receive equal integer assignments"
            )

    skew = _case(tp=1, dp=4, ep=4, balanced=False)
    model = sim.parse_case(skew).model
    skew["model"]["expert_routing"] = [1 / model.top_k] * model.top_k + [0] * (model.num_experts - model.top_k)
    hot = next(op for op in _graphs(skew, sequences=8, selected_replica=0)[0]
               if op.op_id == "s0.l3.expert_up")
    assert hot.local_shape[0] > global_batch * model.top_k // 4, "skew must increase peak GMM rows"


def test_a7_sp_mc2_aclgraph_and_context_parallel():
    plain = _graphs(_case(max_num_seqs=4, enable_fused_mc2=0), sequences=32, selected_replica=0)[0]
    sharded = _graphs(_case(sp=True), selected_replica=0)[0]
    sp_ops = [op for op in sharded if (op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "tp_sp"]
    assert {op.family for op in sp_ops} == {"reduce_scatter", "allgather"}, "SP activation sharding pair"
    assert all(op.sharding.comm_group_size.value == 4 for op in sp_ops), "SP must use the TP group"
    assert not any((op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "tp_sp" for op in plain), "eager TP emitted SP"
    assert sum(op.family == "alltoall" for op in plain) == 2, "A5 AllToAll dispatch/combine pair"
    mc2 = _graphs(_case(max_num_seqs=4, enable_fused_mc2=2), sequences=32, selected_replica=0)[0]
    protocols = [op for op in mc2 if op.family == "mc2_protocol"]
    assert [op.execution.lowering.native_kind.value.value for op in protocols] == ["MoeDistributeDispatchV3", "MoeDistributeCombineV3"]
    assert all(op.execution.transport.value.mc2_phase.value.ep.value == 8 for op in protocols), "MC2 lost the EP cohort"
    assert not any(op.family == "alltoall" for op in mc2), "MC2 and AllToAll both charged"

    for mode in ("full", "none"):
        ops = _graphs(_case(graph_capture_mode=mode), selected_replica=0)[0]
        scopes = {op.capture.value.graph_replay_scope.value for op in ops
                  if (op.capture.present and op.capture.value.graph_replay_scope.present)}
        assert scopes == {mode}, f"ACLGraph {mode}: realized replay scopes {scopes}"
    pcp = _graphs(_case(pcp=2), phase="prefill", tokens=16, context=0, selected_replica=0)[0]
    assert {op.op_id for op in pcp if op.family == "allgather"} >= {
        "s0.l0.kv_gather", "s0.l3.pcp_index_gather", "pcp_hidden_gather",
    }, "PCP must gather KV, sparse index and the final hidden rows"
    dcp = _graphs(_case(dp=1, tp=8, dcp=2), selected_replica=0)[0]
    ops = [(op.family, op.sharding.comm_group_size.value) for op in dcp
           if op.layer == 0 and (op.sharding.comm_axis.value.value if op.sharding.comm_axis.present else None) == "dcp"]
    assert ops == [("allgather", 2), ("alltoall", 2)], f"DCP replicated-KV group: {ops}"


def test_a7_speculative_verify_and_draft_topologies():
    for model, method, layers in ((M3, "mtp", 7), (FLASH, "dspark", 5), (STEP, "mtp", 3)):
        for proposals, accepted in ((3, 2), (7, 4)):
            raw = _case(model, dp=1, ep=4, mtp_proposal_tokens=proposals,
                        mtp_acceptance_length=accepted, spec_method=method)
            tag = f"{model} K={proposals} accepted={accepted}"
            case = sim.parse_case(raw)
            auxiliary = case.model.auxiliary
            draft = auxiliary.dspark if method == "dspark" else auxiliary.mtp
            assert (draft.kind, draft.layers, draft.is_synthetic) == (method, layers, False), tag
            assert (auxiliary.dspark is not None) == (method == "dspark"), tag

            width = 1 + proposals
            ops = _graphs(raw, tokens=width, sequences=1)[0]
            verify = next(op for op in ops if op.op_id == "s0.l0.attention")
            write = next(op for op in ops if op.op_id == "s0.l0.cache")
            assert tuple(row.shape for row in verify.ports.request_shapes) == ((width, 1024),), f"{tag}: verify Q"
            assert next(port.shape.value for port in write.ports.tensor_outputs if port.port.value == "slot_mapping") == (width,), f"{tag}: transient KV slots"
            assert sum(op.family == "acceptance" for op in ops) == 1, f"{tag}: acceptance boundary"
            attentions = [op for op in ops if op.family == "attention" and op.phase == "draft"]
            occurrences = [(op.capture.value.draft_step.value, op.layer) for op in attentions]
            if method == "dspark":
                assert occurrences == [(0, layer) for layer in range(layers)], f"{tag}: DSpark block topology"
                assert all(tuple(row.shape for row in op.ports.request_shapes) == ((proposals, 1024),)
                           for op in attentions), f"{tag}: DSpark non-causal query width"
                prepare = [op for op in ops if op.op_id.startswith("draft0.context_kv")]
                assert sum(op.family == "cache_store" for op in prepare) == layers, f"{tag}: DSpark context KV"
                assert not any(op.family in {"attention", "grouped_gemm"} for op in prepare), tag
            else:
                assert occurrences == [(step, step % layers) for step in range(proposals)], f"{tag}: serial NextN"
                expected_shapes = [((width, 1024),)] + [
                    ((1, 1024 + accepted + step - 1),) for step in range(1, proposals)
                ]
                assert [tuple(row.shape for row in op.ports.request_shapes) for op in attentions] == expected_shapes, (
                    f"{tag}: draft0 verify-width sync and serial draft rows"
                )
                draft0_cache = next(op for op in ops if op.op_id == "draft0.s0.l0.cache")
                assert next(port.shape.value for port in draft0_cache.ports.tensor_outputs if port.port.value == "slot_mapping") == (width,), (
                    f"{tag}: draft0 KV sync slot width"
                )


def test_a7_speculative_commit_and_effective_tpot():
    for proposals, accepted in ((3, 2), (7, 4)):
        raw = _case(dp=1, tp=1, ep=1, layers=1, mtp_proposal_tokens=proposals,
                    mtp_acceptance_length=accepted, spec_method="mtp")
        case = sim.parse_case(raw)
        scheduler = Scheduler(case, list(case.workload.requests), Memory(case))
        assert scheduler.schedule(0).requests[0].phase == "prefill"
        scheduler.commit(1)
        state, = scheduler.states
        context = state.computed
        view, = scheduler.schedule(1).requests
        assert (view.q_len, view.draft_proposal_tokens, view.draft_advanced_tokens) == (1, proposals, accepted)
        assert state.pending_context - context == 1 + proposals, "scheduler lost transient verify capacity"
        ops = _graphs(raw, tokens=1 + proposals, context=context, sequences=1, requests=(view,))[0]
        cost = sim.graph_costs(raw, ops, isolated=False, fast_span_only=True)
        step_ms = cost["duration_ms"]
        assert step_ms > 0, "speculative verify and draft must execute real work"
        scheduler.commit(1 + step_ms)
        progress = state.to_dict()
        assert progress["visible_context_tokens"] - context == accepted, "committed KV advance"
        assert progress["speculative"]["rolled_back_tokens"] == 1 + proposals - accepted, "rejected KV slots"
        assert progress["itl"]["count"] == accepted, "effective TPOT divisor"
        assert isclose(progress["itl"]["mean_ms"], step_ms / accepted), "TPOT must use committed tokens"


def test_a7_pd_destination_shards_and_link_conservation():
    options = {"layers": 1, "ep": 1, "prompt_tokens": 8, "output_tokens": 2}
    prefill = _case(FLASH_MX, role="pd_prefill", ttft_slo_ms=100, **options)
    decode = _case(FLASH_MX, dp=4, tp=1, role="pd_decode", tpot_slo_ms=25, **options)
    link = sim.Link("a7_kv", 25_000_000, (0, 1), latency_us=35)
    pools = {name: {key: case[key] for key in ("machine", "runtime")}
             for name, case in (("prefill", prefill), ("decode", decode))}
    result = sim.predict_pd({**prefill, "pools": pools, "connector": {"link": asdict(link)}},
                            trace_limit=2, event_limit=0)
    assert result["status"] == "modeled" and result["metrics"]["output_tokens"] == 2, result["metrics"]
    execution = result["execution"]
    handoff, = execution["pd_handoffs"]
    assert handoff["source_ranks"] == [0, 1, 2, 3] and handoff["destination_ranks"] == [8], (
        "PD must reshape a four-way TP cache into the destination DP rank"
    )
    # Eight tokens of K/V with four heads and one independently stored index plane.
    expected = 8 * 4 * 128 * 2 * 2 + 8 * 128 * 2
    payload = sum(edge["payload_bytes"] for edge in handoff["transfers"])
    assert payload == expected == execution["handoff_bytes"] == execution["connector"]["wire_bytes"], (
        "PD payload, ledger and wire bytes must conserve the destination cache"
    )
    intervals = sorted(edge["destination_byte_range"] for edge in handoff["transfers"])
    assert intervals[0][0] == 0 and intervals[-1][1] == expected
    assert all(left[1] == right[0] for left, right in pairwise(intervals)), "PD destination gap or overlap"
    request, = result["requests"]
    elapsed = handoff["complete_ms"] - request["first_token_abs_ms"]
    expected_ms = link.latency_us / 1000 + payload / link.capacity_bytes_per_ms
    assert isclose(elapsed, expected_ms), f"PD handoff {elapsed} ms must equal {expected_ms} ms"
    assert request["finish_ms"] >= handoff["complete_ms"], "decode completed before handoff"


def test_a7_preserved_a5_resource_floors():
    case = sim.parse_case(_case(dp=8, tp=2, ep=16, ranks_per_node=8))
    die = case.machine.dies[0]
    hbm_bytes_per_s = dict(die.rates)["hbm"]

    # Wave-2 ring320MB cold MXFP8 GEMM, one-byte weights and UE8M0 groups.
    m, k, n = 8, 5120, 4096
    weight_bytes = k * n + k * n // 32
    cold_us = max(2 * m * k * n / die.peak("mxfp8"), weight_bytes / hbm_bytes_per_s) * 1e6
    assert 0 < cold_us <= 9.58, f"cold MXFP8 floor {cold_us} us exceeds captured kernel"

    # Wave-1 forced-LB W8A8 GMM, 512 assignments visiting all 64 experts.
    gmm_us = max(2 * 512 * 5120 * 2304 / die.peak("int8"),
                 64 * 5120 * 2304 / hbm_bytes_per_s) * 1e6
    assert 0 < gmm_us <= 248.655, f"forced-LB GMM floor {gmm_us} us exceeds captured kernel"

    # Preserved 16-rank MC2 dispatch/combine at 20,643,840 bytes of peer traffic per rank.
    intra = next(link for link in case.machine.links if link.name.startswith("d2d_intra_node"))
    inter = next(link for link in case.machine.links if link.name.startswith("d2d_inter_node"))
    peer_bytes_per_ms = 7 * intra.effective_peak_capacity_bytes_per_ms + inter.capacity_bytes_per_ms
    mc2_us = 1000 * 20_643_840 / peer_bytes_per_ms
    for operation, measured_us in (("dispatch", 99.704), ("combine", 88.495)):
        assert 0 < mc2_us <= measured_us, f"2N MC2 {operation}: floor {mc2_us} us exceeds {measured_us} us"
