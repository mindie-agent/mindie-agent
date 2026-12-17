# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A7 text-backbone, checkpoint, and serving contracts on the clean-sheet simulator."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import isclose

import pytest
from mindie_agent.sim.backends.abi_registry import load_abi_snapshots
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.npu_checkpoints import classify_weight_tensor_quant
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.scheduler.batching import Scheduler
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.schema.common import ModelingError, UnsupportedDcpError
from mindie_agent.sim.schema.datapath import datapath_for_die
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
    compile_clean_step,
    find_op,
    find_op_suffix,
    pd_handoff_plan,
    rank_nodes,
    resolve_contracts,
)

DT = SKU_A5_DT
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
ARCH22 = (SKU_A2, SKU_A3_9362, SKU_A3_9382)


def test_a7_sku_quantization_and_cann_abi() -> None:
    for hardware in ARCH22:
        for model in (M3_INT8, FLASH_INT8):
            spec = build_spec(model, hardware, tp=4, dp=2, ep=8, quant="w8a8", layers=4)
            parsed = resolve_contracts(spec).case
            assert parsed.machine.sku == hardware
            assert parsed.machine.dies[0].compute_arch.preset == "npu_arch_2201"
            nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=8, ctx=1024)).nodes_by_rank, 0)
            assert any(n.semantic_kind == "grouped_gemm" for n in nodes)
        for quant in ("mxfp8", "fp8"):
            with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
                resolve_contracts(build_spec(M3, hardware, tp=4, dp=2, ep=8, quant=quant))

    for hardware, cores in ((DT, 32), (SKU_A5_PR, 28)):
        for model, quant in ((M3, "mxfp8"), (STEP, "fp8")):
            spec = build_spec(model, hardware, tp=4, dp=2, ep=8, quant=quant, layers=4)
            device = resolve_contracts(spec).case.machine.dies[0]
            assert (device.sku, device.compute_arch.preset, device.aic_count) == (
                hardware, "npu_arch_3510", cores,
            )
            nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=8, ctx=1024)).nodes_by_rank, 0)
            assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 3 for n in nodes)

    dt = resolve_contracts(build_spec(M3, DT, tp=4, dp=2, ep=8)).case.machine.dies[0]
    overlay = load_tilelang_calibration(datapath_for_die(dt).arch_id)
    assert overlay.observed_silicon == dt.sku
    assert 0 < overlay.ub_ceiling_bytes(uses_simt=False) <= dict(dt.buffers)["ub"]
    assert 0 < overlay.cube_attainment("mxfp8", blockscaled=True) <= 1
    assert 0 < overlay.cube_attainment("fp8_e4m3") <= 1

    snapshots = load_abi_snapshots()
    assert set(snapshots) == {"A2", "A3", "A5"}
    for arch, abi in snapshots.items():
        matmul, = (
            entry for entry in abi.entries
            if entry.available_on_device and entry.entry_id == f"{arch.lower()}_cann_quant_matmul_v5"
        )
        assert any("per_channel_int8" in arg for inputs in matmul.dtype_tuple for arg in inputs), arch
        assert any("mx_fp8:32:fp8_e8m0" in arg for inputs in matmul.dtype_tuple for arg in inputs) == (arch == "A5"), arch


def test_a7_checkpoint_residency_and_auxiliary_scales() -> None:
    declared = [(checkpoint, quant) for checkpoint, _, quant in PRODUCTION_CHECKPOINTS]
    for checkpoint, quant in (*declared, *FAMILY_CHECKPOINTS):
        mapping = lookup_curated_checkpoint(checkpoint).value
        assert mapping.provenance.checkpoint_id == checkpoint
        assert mapping.model_quant_type == quant and mapping.rules
        assert "deq_scale" not in mapping.auxiliary_buffers
        weight = classify_weight_tensor_quant("routed_expert", mapping)
        representation = quant_spec_from_checkpoint_map(mapping)
        payload = representation.matrix_payload_bytes(64, 128, "routed_expert", source=True)
        resident = representation.matrix_bytes(64, 128, "routed_expert", source=True)
        assert payload == 8192
        if quant == "W8A8_DYNAMIC":
            assert (weight.ledger_format, weight.scale_format) == ("W8A8", "fp32"), checkpoint
            assert {"weight_scale", "weight_offset"} <= set(mapping.auxiliary_buffers), checkpoint
            assert resident - payload == 512
        elif quant in {"MXFP8", "W8A8_MXFP8"}:
            assert (weight.ledger_format, weight.scale_format, weight.group_size) == ("MXFP8", "fp8_e8m0", 32)
            if quant == "W8A8_MXFP8":
                assert "weight_scale" in mapping.auxiliary_buffers
            assert resident - payload == 256
        else:
            assert (weight.ledger_format, weight.scale_format, weight.group_size) == ("FP8", "fp32", 128)
            assert resident - payload == 4

    for checkpoint, model, quant in PRODUCTION_CHECKPOINTS:
        qspec = quant_spec_from_checkpoint_map(lookup_curated_checkpoint(checkpoint).value)
        base = resolve_contracts(build_spec(checkpoint, DT, tp=4, dp=2, ep=8)).case
        parsed = replace(base, model=replace(base.model, quant=Slot.of(qspec)))
        assert (parsed.model.name, parsed.model.quant.value.name) == (model, quant), checkpoint
        memory = Memory(parsed)
        total, = memory.weights
        payload, = memory.weights_payload
        metadata, = memory.weights_quant_metadata
        assert 0 < metadata < payload and total == payload + metadata


def test_a7_full_sparse_and_sliding_kv_residency() -> None:
    for model, expected in (
        (M3, {(0, False): 3, (0, True): 57}),
        (FLASH, {(0, True): 60}),
        (STEP, {(512, False): 69, (0, True): 23}),
    ):
        case = resolve_contracts(build_spec(model, DT, tp=4, dp=2, ep=8)).case
        plans = case.model.layer_plans
        assert Counter((plan.window, plan.indexer) for plan in plans) == expected, model
        for plan in {(layer.window, layer.indexer): layer for layer in plans}.values():
            components = layer_cache_components(
                case.model, plan, case.runtime.parallel, 4096,
                runtime=Slot.of(case.runtime), capacity_padded=False,
            )
            assert components["gqa_kv"] == min(4096, plan.window or 4096) * 4 * plan.head_dim
            if plan.indexer:
                assert components["index_k"] == (4096 // plan.index_kpool) * plan.index_dim * 2
            else:
                assert "index_k" not in components
    nodes = rank_nodes(
        build_clean_graph(build_spec(STEP, DT, tp=4, dp=2, ep=8, layers=4), DecodeRequest(bs=8, ctx=4096)).nodes_by_rank,
        0,
    )
    assert find_op(nodes, "s0.l0.attn").semantic_kind == "gqa"
    assert find_op(nodes, "s0.l3.attn").semantic_kind == "gqa"
    assert any(n.semantic_kind == "indexer" and n.layer_idx == 3 for n in nodes)


def test_a7_dp_tp_ep_and_forced_routing() -> None:
    global_batch = 32
    for dp, tp, ep in ((4, 1, 4), (8, 1, 8), (2, 4, 8)):
        spec = build_spec(M3, DT, tp=tp, dp=dp, ep=ep, sp=False, moe_comm_mode="alltoall", fused_mc2=0, layers=4)
        built = build_clean_graph(spec, DecodeRequest(bs=global_batch // dp, ctx=1024))
        assert len(built.nodes_by_rank) == dp
        per_rank = global_batch // dp
        for _replica, nodes in built.nodes_by_rank:
            assert find_op(nodes, "s0.l3.attn").logical_outputs[0].shape[0] == per_rank
            tp_ops = [n for n in nodes if n.semantic_kind == "allreduce" and n.op_id.endswith(".attn_allreduce")]
            assert len(tp_ops) == (4 if tp > 1 else 0)
            assert find_op_suffix(nodes, ".dispatch", layer=3).semantic_kind == "alltoall"
            assert find_op_suffix(nodes, ".combine", layer=3).semantic_kind == "alltoall"
        layer = built.deployment.contract.model.layer_plans[3]
        rows = balanced_expert_rows(global_batch * layer.top_k // ep, layer.num_experts // ep)
        assert sum(rows) * ep == global_batch * layer.top_k


def test_a7_sp_mc2_aclgraph_and_context_parallel() -> None:
    plain = rank_nodes(
        build_clean_graph(
            build_spec(M3, DT, tp=4, dp=2, ep=8, max_num_seqs=4, fused_mc2=0, moe_comm_mode="alltoall", layers=4),
            DecodeRequest(bs=64, ctx=1024),
        ).nodes_by_rank,
        0,
    )
    assert find_op_suffix(plain, ".dispatch", layer=3).semantic_kind == "alltoall"

    mc2 = rank_nodes(
        build_clean_graph(
            build_spec(M3, DT, tp=4, dp=2, ep=8, max_num_seqs=4, fused_mc2=2, moe_comm_mode="mc2", layers=4),
            DecodeRequest(bs=64, ctx=1024),
        ).nodes_by_rank,
        0,
    )
    assert find_op_suffix(mc2, ".dispatch", layer=3).semantic_kind == "mc2_protocol"
    assert find_op_suffix(mc2, ".unpack", layer=3).semantic_kind == "mc2_protocol"
    assert not any(n.semantic_kind == "alltoall" for n in mc2)

    for mode in ("full", "eager"):
        compiled = compile_clean_step(
            build_spec(M3, DT, tp=4, dp=2, ep=8, graph_capture=mode, layers=4),
            DecodeRequest(bs=8, ctx=1024),
            evaluate=True,
        )
        assert compiled.capture_audit.present
        assert compiled.capture_audit.value.effective_scope == ("full" if mode == "full" else "none")

    pcp_nodes = rank_nodes(
        build_clean_graph(build_spec(M3, DT, tp=4, dp=2, ep=8, pcp=2, layers=4), PrefillRequest(bs=8, prompt_len=16)).nodes_by_rank,
        0,
    )
    assert any(n.semantic_kind == "gqa" for n in pcp_nodes)

    # MiniMax M3 has no MLA/SFA DCP exchange. It must reject the request
    # before admitting an ordinary GQA graph with no exchange obligations.
    with pytest.raises(UnsupportedDcpError, match="dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp"):
        resolve_contracts(build_spec(M3, DT, dp=1, tp=8, ep=8, dcp=2, layers=4))
    # With PCP=1, a DCP subgroup smaller than TP needs the sharded SFA indexer.
    sparse = build_spec(
        "deepseek-v3.2", DT, dp=1, tp=8, ep=8, dcp=2, layers=1, quant="bf16",
        stack_pin="nightly", feature_track="proposed", sfa_dcp_sharded_indexer=False,
    )
    request = DecodeRequest(bs=4, ctx=1024)
    with pytest.raises(ModelingError, match="sfa_dcp_must_equal_tp"):
        build_clean_graph(sparse, request)
    sharded = build_clean_graph(sparse.with_opt(sfa_dcp_sharded_indexer=True), request)
    dcp_nodes = rank_nodes(sharded.nodes_by_rank, 0)
    assert any(n.semantic_kind == "indexer" for n in dcp_nodes)
    assert sum(n.semantic_kind == "attention_merge" for n in dcp_nodes) == 1


def test_a7_speculative_verify_and_draft_topologies() -> None:
    for model, method, layers in ((M3, "mtp", 7), (FLASH, "dspark", 5), (STEP, "mtp", 3)):
        for proposals, accepted in ((3, 2), (7, 4)):
            spec = build_spec(
                model, DT, dp=1, tp=4, ep=4, spec_method=method,
                proposal_tokens=proposals, acceptance_length=float(accepted),
            )
            case = resolve_contracts(spec).case
            assert case.model.auxiliary.present
            aux = case.model.auxiliary.value
            draft = aux.dspark.value if method == "dspark" else aux.mtp.value
            assert (draft.kind, draft.layers, draft.is_synthetic) == (method, layers, False)
            width = 1 + proposals
            built = build_clean_graph(
                build_spec(
                    model, DT, dp=1, tp=4, ep=4, spec_method=method,
                    proposal_tokens=proposals, acceptance_length=float(accepted), layers=4,
                ),
                VerifyRequest(bs=1, ctx=1024, proposal_tokens=proposals, accepted_tokens=accepted),
            )
            nodes = rank_nodes(built.nodes_by_rank, 0)
            assert find_op(nodes, "s0.l0.attn").logical_outputs[0].shape[0] == width
            assert sum(n.semantic_kind == "acceptance" for n in nodes) == 1


def test_a7_speculative_commit_and_effective_tpot() -> None:
    for proposals, accepted in ((3, 2), (7, 4)):
        spec = build_spec(
            M3, DT, dp=1, tp=1, ep=1, layers=1, prompt_tokens=32, output_tokens=16, concurrency=1,
            spec_method="mtp", proposal_tokens=proposals, acceptance_length=float(accepted),
        )
        case = resolve_contracts(spec).case
        scheduler = Scheduler(case, list(case.workload.requests), Memory(case))
        assert scheduler.schedule(0).requests[0].phase == "prefill"
        scheduler.commit(1)
        state, = scheduler.states
        context = state.computed
        view, = scheduler.schedule(1).requests
        expected_commit = accepted + 1
        assert view.q_len == 1
        assert (view.verify_query_len, view.draft_proposal_tokens, view.draft_advanced_tokens) == (
            1 + proposals, proposals, expected_commit,
        )
        assert state.pending_context - context == 1 + proposals
        compiled = compile_clean_step(
            spec,
            VerifyRequest(bs=1, ctx=context, proposal_tokens=proposals, accepted_tokens=accepted),
            evaluate=True,
        )
        step_ms = compiled.span_ms
        assert step_ms > 0
        scheduler.commit(1 + step_ms)
        progress = state.to_dict()
        assert progress["visible_context_tokens"] - context == expected_commit
        assert progress["speculative"]["rolled_back_tokens"] == 1 + proposals - expected_commit
        assert progress["itl"]["count"] == expected_commit
        assert isclose(progress["itl"]["mean_ms"], step_ms / expected_commit)


def test_a7_pd_destination_shards_and_link_conservation() -> None:
    pf = resolve_contracts(
        build_spec(FLASH, DT, tp=4, dp=2, ep=1, layers=1, prompt_tokens=8, output_tokens=2, role="pd_prefill", ttft_slo_ms=100.0),
    )
    dc = resolve_contracts(
        build_spec(FLASH, DT, dp=4, tp=1, ep=1, layers=1, prompt_tokens=8, output_tokens=2, role="pd_decode", tpot_slo_ms=25.0),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=8)
    expected = 8 * 4 * 128 * 2 * 2 + 8 * 128 * 2
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == expected
    assert len(plan["source_rank_bytes"]) == 4
    assert len(plan["destination_rank_bytes"]) == 1


def test_a7_preserved_a5_resource_floors() -> None:
    case = resolve_contracts(build_spec(M3, DT, dp=8, tp=2, ep=16, ranks_per_node=8)).case
    die = case.machine.dies[0]
    hbm_bytes_per_s = dict(die.rates)["hbm"]

    m, k, n = 8, 5120, 4096
    weight_bytes = k * n + k * n // 32
    cold_us = max(2 * m * k * n / die.peak("mxfp8"), weight_bytes / hbm_bytes_per_s) * 1e6
    assert 0 < cold_us <= 9.58

    gmm_us = max(
        2 * 512 * 5120 * 2304 / die.peak("int8"),
        64 * 5120 * 2304 / hbm_bytes_per_s,
    ) * 1e6
    assert 0 < gmm_us <= 248.655

    intra = next(link for link in case.machine.links if link.name.startswith("d2d_intra_node"))
    inter = next(link for link in case.machine.links if link.name.startswith("d2d_inter_node"))
    peer_bytes_per_ms = 7 * intra.effective_peak_capacity_bytes_per_ms + inter.capacity_bytes_per_ms
    mc2_us = 1000 * 20_643_840 / peer_bytes_per_ms
    for operation, measured_us in (("dispatch", 99.704), ("combine", 88.495)):
        assert 0 < mc2_us <= measured_us, (operation, mc2_us, measured_us)
