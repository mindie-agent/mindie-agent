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
from __future__ import annotations

import pytest
from mindie_agent import sim
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.cache import layer_cache_components
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.speculative_state import speculative_state_plan
from mindie_agent.sim.frontend.ffn_moe_comm import balanced_expert_rows
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.resolve.stack_solvers import mega_moe_model_eligible
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.stack_cache_abi import resolve_checkpoint_cache_abis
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
PR = SKU_A5_PR
A2 = SKU_A2
A3 = SKU_A3_9362
A3_9382 = SKU_A3_9382
QWEN35 = "Eco-Tech/Qwen3.5-35B-A3B-w8a8-mtp"
QWEN397 = "Eco-Tech/Qwen3.5-397B-A17B-w4a8c8-mxfp"
QWEN36_MX = "Eco-Tech/Qwen3.6-35B-A3B-w4a8-mxfp"
QWEN24T = "Eco-Tech/Qwen3.8-2.4T-A95B-w4a8"

MODELS = (
    ("qwen3-next-80b-a3b", 48, 512, 10, ("Eco-Tech/Qwen3-Next-80B-A3B-Instruct-w8a8-mtp",)),
    ("qwen3.5-35b-a3b", 40, 256, 8, (QWEN35,)),
    ("qwen3.5-122b-a10b", 48, 256, 8, ("Eco-Tech/Qwen3.5-122B-A10B-w8a8-mtp",)),
    (
        "qwen3.5-397b-a17b",
        60,
        512,
        10,
        ("Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp", QWEN397, "Eco-Tech/Qwen3.5-397B-A17B-w8a8-mtp"),
    ),
    ("qwen3.5-moe", 64, 128, 8, ()),
    ("qwen3.6-35b-a3b", 40, 256, 8, (QWEN36_MX, "Eco-Tech/Qwen3.6-35B-A3B-w8a8")),
    (
        "qwen3.8-flash-next",
        48,
        512,
        10,
        (
            "Eco-Tech/Qwen3.8-Flash-Next-w4a8",
            "Eco-Tech/Qwen3.8-Flash-Next-w4a8-mxfp",
            "Eco-Tech/Qwen3.8-Flash-Next-w8a8-mtp",
        ),
    ),
    ("qwen3.8-2.4t-a95b", 92, 512, 10, (QWEN24T,)),
)


def test_a5_production_checkpoints_and_hybrid_cache() -> None:
    for model, depth, experts, top_k, checkpoints in MODELS:
        for name in checkpoints or (model,):
            contracts = resolve_contracts(build_spec(name, DT, dp=4, tp=1, ep=4))
            case = contracts.case
            plans = case.model.layer_plans
            assert (case.model.name, len(plans), case.model.num_experts, case.model.top_k) == (
                model, depth, experts, top_k,
            ), name
            assert [p.attention for p in plans] == ["gdn", "gdn", "gdn", "gqa"] * (depth // 4), name
            if checkpoints:
                qmap = lookup_curated_checkpoint(name).value
                assert qmap.provenance.checkpoint_id == name
                assert qmap.provenance.origin == "verified_checkpoint_descriptor", name
                qspec = quant_spec_from_checkpoint_map(qmap)
                expected_w = "mxfp4" if name.endswith("mxfp") else "int4" if "-w4a8" in name else "int8"
                assert qspec.format_for("routed_expert") == expected_w, (name, expected_w)
                if name == QWEN397:
                    assert qspec.scale_format == "fp8_e8m0", name
                    kv, _idx, _rec = resolve_checkpoint_cache_abis(
                        plans, qmap, case.runtime.parallel, "bf16",
                        role="colocated", phase="decode", kv_block_size=128,
                    )
                    assert [entry.native_layer for entry in kv] == list(range(3, depth, 4)), name
                    planes = {plane.plane_id: plane for plane in kv[0].planes}
                    assert planes["k_scale"].logical_shape == (2, 128, 8), name
                    assert planes["v_scale"].logical_shape == (2, 256, 4), name
                    assert planes["v_scale"].write_trigger == "page_reassign", name
                    assert sum(plane.exact_bytes() for plane in planes.values()) == 135168, name
            for plan in plans:
                short, long = (
                    layer_cache_components(
                        case.model, plan, case.runtime.parallel, tokens,
                        runtime=Slot.of(case.runtime), capacity_padded=False,
                    )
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
            built = build_clean_graph(build_spec(name, DT, dp=4, tp=1, ep=4, layers=4), DecodeRequest(bs=16, ctx=1024))
            nodes = rank_nodes(built.nodes_by_rank, 0)
            assert any(n.semantic_kind == "gdn" and n.layer_idx == 0 for n in nodes), name
            assert any(n.semantic_kind == "gqa" and n.layer_idx == 3 for n in nodes), name
            assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 0 for n in nodes), name


def test_a5_sku_quant_isa_and_tilelang_calibration() -> None:
    for sku, family in ((A2, "A2"), (A3, "A3"), (A3_9382, "A3"), (DT, "A5"), (PR, "A5")):
        spec = build_spec("qwen3.5-35b-a3b", sku, dp=4, tp=1, ep=4, quant="w8a8", layers=1)
        machine = resolve_contracts(spec).case.machine
        assert (machine.sku, machine.arch_family) == (sku, family), (sku, machine)
        assert machine.dies[0].compute_arch.preset == (
            "npu_arch_3510" if family == "A5" else "npu_arch_2201"
        ), sku
        assert rank_nodes(build_clean_graph(spec, DecodeRequest(bs=16, ctx=1024)).nodes_by_rank, 0), sku
        peaks = dict(machine.compute_peaks)
        if family == "A5":
            assert all(peaks[dtype] > 0 for dtype in ("mxfp8", "mxfp4", "fp8_e4m3")), sku
            mx_spec = build_spec("qwen3.5-397b-a17b", sku, dp=4, tp=1, ep=4, quant="mxfp4", layers=4)
            mx_nodes = rank_nodes(build_clean_graph(mx_spec, DecodeRequest(bs=16, ctx=1024)).nodes_by_rank, 0)
            assert any(n.semantic_kind == "grouped_gemm" and n.layer_idx == 0 for n in mx_nodes), sku
        else:
            assert not {"mxfp8", "mxfp4", "fp8_e4m3"} & peaks.keys(), (sku, peaks)
            with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
                resolve_contracts(build_spec("qwen3.5-397b-a17b", sku, dp=4, tp=1, ep=4, quant="mxfp4"))
            with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED"):
                resolve_contracts(build_spec("qwen3.5-35b-a3b", sku, dp=4, tp=1, ep=4, kv_cache_dtype="fp8_e4m3"))

    dt = resolve_contracts(build_spec("qwen3.5-35b-a3b", DT, dp=4, tp=1, ep=4)).case.machine.dies[0]
    calibration = load_tilelang_calibration(datapath_for_die(dt).arch_id)
    assert calibration.observed_silicon == dt.sku
    assert 0 < calibration.ub_ceiling_bytes(uses_simt=False) <= dict(dt.buffers)["ub"]
    assert 0 < calibration.cube_attainment("bf16") <= 1


def test_a5_dp_tp_ep_forced_lb_and_state_sharding() -> None:
    geometries = (("qwen3.5-35b-a3b", 256, 8, 32, 32, 8192), ("qwen3.5-397b-a17b", 512, 10, 64, 64, 12288))
    for model, experts, top_k, batch, heads, conv_width in geometries:
        for dp, tp, ep in ((4, 1, 4), (8, 1, 8), (2, 2, 4), (4, 2, 8)):
            label = (model, dp, tp, ep)
            spec = build_spec(model, DT, dp=dp, tp=tp, ep=ep, moe_comm_mode="alltoall", fused_mc2=0, layers=4)
            built = build_clean_graph(spec, DecodeRequest(bs=batch // dp, ctx=1024))
            assert len(built.nodes_by_rank) == dp, label
            nodes = rank_nodes(built.nodes_by_rank, 0)
            gdn = find_op(nodes, "s0.l0.gdn")
            assert gdn.logical_outputs[0].shape[0] == batch // dp, label
            assert find_op(nodes, "s0.l3.attn").logical_outputs[0].shape[0] == batch // dp, label
            reductions = [
                n for n in nodes if (n.semantic_kind == "allreduce" and n.op_id.endswith(".attn_allreduce"))
                or (n.semantic_kind == "reduce_scatter" and n.op_id.endswith(".sp_post_attn_reduce_scatter"))
            ]
            assert [n.layer_idx for n in reductions] == (list(range(4)) if tp > 1 else []), label
            assert all(n.sharding.comm_group_size.value == tp for n in reductions), label
            for suffix in (".dispatch", ".combine"):
                assert find_op_suffix(nodes, suffix, layer=0).semantic_kind == "alltoall", (label, suffix)
            rows = balanced_expert_rows(batch * top_k // ep, experts // ep)
            assert sum(rows) * ep == batch * top_k, label
            case = built.deployment.as_case()
            layer = case.model.layer_plans[0]
            state = speculative_state_plan(
                Slot.of(case.model), layer, case.runtime.parallel, query_tokens=8,
                recover_ssm=True, capacity_padded=False,
            )
            local_batch = len(dict(built.request.requests_by_replica)[0])
            assert dp * tp * local_batch * state.recurrent_bytes == batch * heads * 128 * 128 * 4, label
            assert dp * tp * local_batch * state.conv_bytes == batch * 10 * conv_width * 2, label
            assert dp * tp * local_batch * state.replay_bytes == batch * 8 * heads * (128 + 128 + 1) * 4, label


@pytest.mark.parametrize("sku", [A2, A3, DT])
@pytest.mark.parametrize(("proposals", "accepted"), [(3, 2), (7, 4)])
def test_a5_speculative_verify_and_recover_ssm_boundary(sku: str, proposals: int, accepted: int) -> None:
    query = proposals + 1
    label = (sku, proposals, accepted)
    spec = build_spec(
        "qwen3.5-35b-a3b", sku, dp=4, tp=1, ep=4,
        spec_method="mtp", proposal_tokens=proposals, acceptance_length=float(accepted),
        feature_track="proposed", recover_ssm=True, layers=4, stack_pin="nightly",
    )
    req = VerifyRequest(bs=2, ctx=1024, proposal_tokens=proposals, accepted_tokens=accepted - 1)
    if sku == A2:
        built = build_clean_graph(spec, req)
        nodes = rank_nodes(built.nodes_by_rank, 0)
        views = dict(built.request.requests_by_replica)[0]
        case = built.deployment.as_case()
    else:
        compiled = compile_clean_step(spec, req, evaluate=True)
        assert compiled.span_ns > 0, label
        nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
        views = dict(compiled.build_result.request.requests_by_replica)[0]
        case = compiled.build_result.deployment.as_case()
    assert [(v.verify_query_len, v.draft_accepted_tokens + 1) for v in views] == [
        (query, accepted), (query, accepted),
    ], label
    assert find_op(nodes, "s0.l0.gdn").logical_outputs[0].shape[0] == 2 * query, label
    assert find_op(nodes, "s0.l3.kv_cache_store").logical_outputs[0].shape[0] == 2 * query, label
    assert sum(n.semantic_kind == "recover_ssm" for n in nodes) == 3, label
    plan = case.model.layer_plans[0]
    state = speculative_state_plan(
        Slot.of(case.model), plan, case.runtime.parallel, query_tokens=query,
        recover_ssm=True, capacity_padded=False, runtime=Slot.of(case.runtime),
    )
    assert (state.state_slots, state.query_tokens) == (1, query), (label, state)
    assert state.replay_bytes == query * 32 * (128 + 128 + 1) * 4, (label, state)
    snapshot = speculative_state_plan(
        Slot.of(case.model), plan, case.runtime.parallel, query_tokens=query,
        recover_ssm=False, capacity_padded=False, runtime=Slot.of(case.runtime),
    )
    assert snapshot.state_slots == query and snapshot.recurrent_bytes == query * state.recurrent_bytes, label


def test_a5_effective_tpot_uses_committed_tokens() -> None:
    for proposed, accepted in ((3, 2.0), (7, 4.0)):
        spec = build_spec(
            "qwen3.5-35b-a3b", A3, dp=1, tp=2, ep=2, layers=1,
            spec_method="mtp", proposal_tokens=proposed, acceptance_length=accepted,
            feature_track="proposed", recover_ssm=True, prompt_tokens=128, output_tokens=16, concurrency=1,
            stack_pin="nightly",
        )
        service = sim.predict(spec, mode="service")
        assert isinstance(service, sim.ServicePrediction)
        assert service.decode_step is not None and service.tpot_ms is not None
        assert service.tpot_ms == pytest.approx(service.decode_step.span_ms / accepted, rel=1e-9)


def test_a5_sp_mc2_megamoe_and_aclgraph_switches() -> None:
    for sp in (False, True):
        spec = build_spec("qwen3.5-35b-a3b", DT, dp=1, tp=4, ep=4, sp=sp, layers=4)
        built = build_clean_graph(spec, PrefillRequest(bs=4, prompt_len=64))
        assert built.step.scenario.parallel.sp is sp
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert any(n.semantic_kind == "gdn" and n.layer_idx == 0 for n in nodes)
        assert any(n.semantic_kind == "gqa" and n.layer_idx == 3 for n in nodes)

    a2a_nodes = rank_nodes(
        build_clean_graph(
            build_spec("qwen3.8-2.4t-a95b", DT, dp=4, tp=1, ep=4, moe_comm_mode="alltoall", fused_mc2=0, layers=1),
            DecodeRequest(bs=16, ctx=1024),
        ).nodes_by_rank,
        0,
    )
    assert find_op_suffix(a2a_nodes, ".dispatch", layer=0).semantic_kind == "alltoall"

    q397 = resolve_contracts(build_spec("qwen3.5-397b-a17b", DT, dp=4, tp=1, ep=4)).case.model
    q24t = resolve_contracts(build_spec("qwen3.8-2.4t-a95b", DT, dp=4, tp=1, ep=4)).case.model
    assert mega_moe_model_eligible(
        hidden_size=q397.hidden_size,
        moe_intermediate_size=q397.layer_plans[0].moe_intermediate_size,
        ep_world=4,
        num_experts=q397.num_experts,
        top_k=q397.top_k,
        quant_method="mxfp4",
    )
    assert not mega_moe_model_eligible(
        hidden_size=q24t.hidden_size,
        moe_intermediate_size=q24t.layer_plans[0].moe_intermediate_size,
        ep_world=4,
        num_experts=q24t.num_experts,
        top_k=q24t.top_k,
        quant_method="int4",
    )
    for mode in ("eager", "full"):
        spec = build_spec("qwen3.5-35b-a3b", DT, dp=4, tp=1, ep=4, graph_capture=mode, layers=1)
        compiled = compile_clean_step(spec, DecodeRequest(bs=16, ctx=1024), evaluate=True)
        assert compiled.capture_audit.present
        expected_scope = "none" if mode == "eager" else "full"
        assert compiled.capture_audit.value.effective_scope == expected_scope


def test_a5_gdn_prefill_and_decode_fusion_switches() -> None:
    spec = build_spec("qwen3.5-35b-a3b", DT, dp=4, tp=1, ep=4, layers=1)
    pf_nodes = rank_nodes(build_clean_graph(spec, PrefillRequest(bs=4, prompt_len=128)).nodes_by_rank, 0)
    dc_nodes = rank_nodes(build_clean_graph(spec, DecodeRequest(bs=16, ctx=1024)).nodes_by_rank, 0)
    assert any(n.semantic_kind == "gdn" for n in pf_nodes)
    assert any(n.semantic_kind == "gdn" for n in dc_nodes)
    assert any(n.semantic_kind == "short_convolution" for n in dc_nodes)


def test_a5_asymmetric_pd_conserves_kv_and_recurrent_state() -> None:
    pf = resolve_contracts(
        build_spec("qwen3.5-35b-a3b", A3, dp=1, tp=2, ep=2, layers=4, prompt_tokens=4, output_tokens=2, concurrency=1, role="pd_prefill"),
    )
    dc = resolve_contracts(
        build_spec("qwen3.5-35b-a3b", A3, dp=2, tp=1, ep=2, layers=4, prompt_tokens=4, output_tokens=2, concurrency=1, role="pd_decode"),
    )
    plan = pd_handoff_plan(pf.case, dc.case, tokens=4)
    expected_total = 4 * 2 * 2 * 256 * 2 + 3 * 3 * 8192 * 2 + 3 * 32 * 128 * 128 * 4
    assert plan["total_transfer_bytes"] == plan["unique_kv_bytes"] == expected_total
    assert len(plan["source_rank_bytes"]) == 2
    assert len(plan["destination_rank_bytes"]) == 1


def test_a5_silicon_recurrent_hbm_floor() -> None:
    flash = "Eco-Tech/Qwen3.8-Flash-Next-w8a8-mtp"
    registry = default_abi_registry()
    for family in ("A2", "A3", "A5"):
        for abi in ("aclnnRecurrentGatedDeltaRule", "aclnnCausalConv1d"):
            assert registry.is_shipping_available(abi, family), (family, abi)
    for query, measured_us in ((1, 5.945), (4, 9.455), (8, 14.028)):
        spec = build_spec(
            flash, DT, dp=1, tp=4, ep=4, layers=1,
            spec_method="mtp" if query > 1 else None,
            proposal_tokens=(query - 1) if query > 1 else None,
        )
        req = (
            DecodeRequest(bs=4, ctx=1024)
            if query == 1
            else VerifyRequest(bs=4, ctx=1024, proposal_tokens=query - 1, accepted_tokens=1)
        )
        built = build_clean_graph(spec, req)
        case = built.deployment.as_case()
        nodes = rank_nodes(built.nodes_by_rank, 0)
        assert find_op(nodes, "s0.l0.gdn").logical_outputs[0].shape[0] == 4 * query
        plan = case.model.layer_plans[0]
        state = speculative_state_plan(
            Slot.of(case.model), plan, case.runtime.parallel, query_tokens=1,
            recover_ssm=False, capacity_padded=False,
        )
        hbm = dict(case.machine.dies[0].rates)["hbm"]
        state_floor_us = 1e6 * 2 * 4 * state.recurrent_bytes / hbm
        assert 0 < state_floor_us <= measured_us, (query, state_floor_us, measured_us)
        conv = find_op(nodes, "s0.l0.short_convolution")
        assert conv.logical_outputs[0].shape[0] == 4 * query


def test_a5_wave2_paged_gqa_physical_floor() -> None:
    spec = build_spec("qwen3.5-moe", DT, dp=4, tp=1, ep=4, layers=4)
    die = resolve_contracts(spec).case.machine.dies[0]
    hbm = dict(die.rates)["hbm"]
    cube = die.peak("bf16")
    captures = ((4096, (19.936, 19.626, 20.385)), (32768, (139.098, 140.897, 525.174)))
    for context, durations in captures:
        for query, measured in zip((1, 4, 8), durations, strict=True):
            req = (
                DecodeRequest(bs=4, ctx=context)
                if query == 1
                else VerifyRequest(bs=4, ctx=context, proposal_tokens=query - 1, accepted_tokens=1)
            )
            nodes = rank_nodes(build_clean_graph(spec, req).nodes_by_rank, 0)
            gqa = find_op(nodes, "s0.l3.attn")
            assert gqa.logical_outputs[0].shape == (4 * query, 32, 128)
            kv_bytes = 4 * context * 2 * 4 * 128 * 2
            flops = 4 * 4 * query * context * 32 * 128
            floor = max(kv_bytes / hbm, flops / cube) * 1e6
            assert 0 < floor <= measured, (context, query, floor, measured)
