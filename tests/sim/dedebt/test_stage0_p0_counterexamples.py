# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 0 red-light regression tests locking P0 counterexamples B1-B6."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.agent.compare import FrontendCounterfactualEvaluator
from mindie_agent.sim.explain.diff_trace import kernel_trace_from_plan
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.frontend.driver import (
    assemble_multi_step_repeat,
    build_logical_graph,
)
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.conservation import admit_logical_graph
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    MatrixKernelSpec,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.tensor_geometry import paged_kv_four_layer_geometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
)
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    GBSA_ABI,
)
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
from mindie_agent.sim.spec import RequestView
from tests.sim._support.clean_step import readmit_capture_projection

pytestmark = pytest.mark.tier0

_HF_QWEN3_MOE_2L_K4: dict[str, object] = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "moe_intermediate_size": 768,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_experts": 128,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 2,
    "decoder_sparse_step": 1,
    "norm_topk_prob": True,
    "rms_norm_eps": 1e-6,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}


def _b2_scenario(pp: int):
    return sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8 * pp),
            parallel=sim.ParallelSpec(dp=2, tp=4, ep=8, pp=pp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(
                quant="bf16",
                graph_capture="eager",
                fused_mc2=0,
                force_eplb=False,
                prefill_mc2=False,
                moe_comm_mode="auto",
            ),
            workload=sim.WorkloadSpec(
                block_size=128,
                max_num_seqs=128,
                max_num_batched_tokens=4096,
            ),
            expert=sim.ExpertOverrides(layers=2),
            admission_tier="structural_probe",
        )
    )


def _b2_step_for(scenario, pair: tuple[int, ...], *, state_generation: int = 0):
    req = sim.PrefillRequest(bs=len(pair), prompt_len=max(pair), prompt_lens=pair)
    views = sim.resolve_step(scenario, req).request_views
    if state_generation:
        views = tuple(replace(v, state_generation=state_generation) for v in views)
    return sim.resolve_step(scenario, replace(req, request_views=views))


def _b2_summarize(built) -> tuple[tuple[int, ...], str]:
    tokens = tuple(
        sum(v.q_len for v in views if not v.padding)
        for views in dict(built.request.requests_by_replica).values()
    )
    dispatch = next(n for n in built.nodes_by_rank[0][1] if n.op_id.endswith(".dispatch"))
    return (tokens, dispatch.semantic_kind)


def _b3_assert_case(
    label: str,
    pp: int,
    pair: tuple[int, ...],
    *,
    tp: int = 4,
    balanced: bool = False,
    mode: str = "auto",
    force: bool = False,
    top_k_override: int | None = None,
) -> None:
    dp = len(pair)
    ep = dp * tp
    workload = sim.WorkloadSpec(block_size=128, max_num_seqs=128, max_num_batched_tokens=4096)
    if balanced:
        workload = replace(workload, moe_routing_assumption="continuous_balanced")
    expert = (
        sim.ExpertOverrides(layers=2, num_experts_per_tok=top_k_override)
        if top_k_override is not None
        else sim.ExpertOverrides(layers=2)
    )
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=dp * tp * pp),
        parallel=sim.ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="eager",
            fused_mc2=0,
            force_eplb=force,
            prefill_mc2=False,
            moe_comm_mode=mode,
        ),
        workload=workload,
        expert=expert,
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec)
    req = sim.PrefillRequest(bs=dp, prompt_len=max(pair), prompt_lens=pair)
    views = sim.resolve_step(scenario, req).request_views
    step = sim.resolve_step(scenario, replace(req, request_views=views))
    compiled = admit_and_compile_step(step, evaluate=False)
    actual = tuple(
        sum(v.q_len for v in dict(compiled.build_result.request.requests_by_replica)[i] if not v.padding)
        for i in range(dp)
    )
    assert actual == pair, f"{label}: actual={actual} != pair={pair}"
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    work = plan.verify_work_conservation()
    assert work.present and work.value.is_clean, f"{label}: work conservation failed"

    expected_k = scenario.model_spec.top_k
    total_valid = sum(actual)
    for rank, nodes in compiled.verified_program.graph.nodes_by_rank:
        up = next(n for n in nodes if n.op_id.endswith(".expert_up"))
        matches = [
            (die, ks, k)
            for die, ks in plan.kernels_by_rank
            for k in ks
            if k.occurrence_key[0] == rank
            and k.occurrence_key[-1] == up.op_id
            and isinstance(k.spec, MatrixKernelSpec)
        ]
        assert matches, f"{label} replica={rank}: missing physical expert_up GMM"
        logical = up.execution.moe.routing_realization
        for die, _kernels, op in matches:
            mat = op.spec
            assert isinstance(mat, MatrixKernelSpec)
            assert mat.grouped.present, f"{label} replica={rank} die={die}: missing grouped spec"
            group = mat.grouped.value
            physical = group.routing
            assert logical == physical, (
                f"{label} replica={rank} die={die}: logical routing != physical GMM group.routing"
            )
            if not logical.present:
                continue
            route = logical.value
            assert sum(group.group_rows) == mat.m == route.local_received_tokens, (
                f"{label} replica={rank}: group_rows sum {sum(group.group_rows)} "
                f"!= m={mat.m} or local_received={route.local_received_tokens}"
            )
            if route.drop_pad_mode == "dropless":
                assert route.top_k == expected_k, f"{label}: K={route.top_k} != {expected_k}"
                assert sum(route.source_valid_tokens) == total_valid, (
                    f"{label} replica={rank}: sum(source_valid)={sum(route.source_valid_tokens)} != {total_valid}"
                )
                assert sum(route.source_valid_tokens) * route.top_k == route.global_routed_tokens, (
                    f"{label} replica={rank}: sum(source_valid)*K="
                    f"{sum(route.source_valid_tokens) * route.top_k} != global={route.global_routed_tokens}"
                )
                expected_slots = tuple(x * route.top_k for x in route.source_valid_tokens)
                assert route.uniform_source_assignments == expected_slots, (
                    f"{label} replica={rank}: slots={route.uniform_source_assignments} != {expected_slots}"
                )
            if label == "AG-tail":
                assert route.uniform_source_assignments == (8, 8, 8, 0), (
                    f"AG-tail slots={route.uniform_source_assignments} != (8, 8, 8, 0)"
                )
            if balanced and not force:
                dest = [0] * ep
                for t in range(total_valid):
                    for j in range(route.top_k):
                        dest[(t * route.top_k + j) % ep] += 1
                ep_owner = (rank * (ep // dp)) % ep if (dp > 1 and ep > dp and ep % dp == 0) else rank % ep
                assert route.local_received_tokens == dest[ep_owner], (
                    f"{label} replica={rank} owner={ep_owner}: "
                    f"local_received={route.local_received_tokens} != expected {dest[ep_owner]}"
                )


def _make_gbsa_op(selection_lists: tuple[tuple[int, ...], ...]) -> PhysicalKernelOp:
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=2,
        query_tokens=2,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        v_head_dim=128,
        sequences=((1, 4), (1, 4)),
        kv_layout="PA_BBND",
        paged=Slot.of(PagedAttentionParams(page_size=128, selection_lists=selection_lists)),
    )
    abi = ResolvedAbiCapability(
        GBSA_GQA_IMPLEMENTATION,
        cann_symbols.BlockSparseAttention,
        True,
        EMPTY_SLOT,
        "aclnn",
        "caller",
        EMPTY_SLOT,
        abi_id=GBSA_ABI,
    )
    inputs = (
        TensorPortContract("query", "TND", DTypeCode.BF16, (2, 16, 128), (2, 16, 128), 8192, 8192),
        TensorPortContract("sparse_block_idx", "ND", DTypeCode.INT32, (2, 2, 1), (2, 2, 1), 16, 16),
    )
    outputs = (
        TensorPortContract("output", "TND", DTypeCode.BF16, (2, 16, 128), (2, 16, 128), 8192, 8192),
    )
    in_layouts = tuple(
        PhysicalTensorLayout(
            p.port_name, p.logical_shape, p.physical_shape, p.storage_format,
            p.dtype, p.payload_bytes, p.physical_bytes,
        )
        for p in inputs
    )
    out_layouts = tuple(
        PhysicalTensorLayout(
            p.port_name, p.logical_shape, p.physical_shape, p.storage_format,
            p.dtype, p.payload_bytes, p.physical_bytes,
        )
        for p in outputs
    )
    return PhysicalKernelOp(
        (0, 0, 0, "gbsa"),
        ("gbsa",),
        "attention",
        abi,
        in_layouts,
        out_layouts,
        spec,
        0,
        EMPTY_SLOT,
        0,
        "eager",
        (),
        (),
        input_ports=inputs,
        output_ports=outputs,
    )


def test_b1_diff_trace_rank_and_slice_hierarchy() -> None:
    """B1: missing rank must fail closed, 14 Slice device kernels must appear, and occurrence_key must disambiguate replicas."""
    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        opt=sim.OptimizationSpec(quant="w4a8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=512))
    compiled = sim.compile_step(step)
    plan = compiled.physical_plan
    plan.validate_executable_abis()

    rank, kernels = plan.kernels_by_rank[0]
    expansion = Counter(s for k in kernels for s in k.abi_binding.device_kernel_expansion)
    assert expansion["Slice"] == 14

    # Cross-replica full occurrence_key binding and order invariance on skewed prefill receipt.
    skew_req = sim.PrefillRequest(bs=2, prompt_len=64, prompt_lens=(64, 16))
    raw_views = sim.resolve_step(scenario, skew_req).request_views
    skew_views = (
        replace(raw_views[0], request_id="r0_a"),
        replace(raw_views[1], request_id="r1_b"),
    )
    skew_compiled = admit_and_compile_step(
        sim.resolve_step(scenario, replace(skew_req, request_views=skew_views)),
        evaluate=True,
    )
    skew_plan = skew_compiled.physical_plan
    receipt = skew_compiled.evaluated_origin.value
    r0, r1 = (r for r, _ in skew_plan.kernels_by_rank)
    trace_r0 = kernel_trace_from_plan(skew_plan, receipt, rank=r0)
    trace_r1 = kernel_trace_from_plan(skew_plan, receipt, rank=r1)
    shuffled_receipt = replace(receipt, kernels=tuple(reversed(receipt.kernels)))
    assert kernel_trace_from_plan(skew_plan, shuffled_receipt, rank=r0) == trace_r0
    assert kernel_trace_from_plan(skew_plan, shuffled_receipt, rank=r1) == trace_r1
    rec_by_occ = {kr.occurrence_key: kr for kr in receipt.kernels}
    single_child_ids = {
        k.occurrence_key[-1]
        for k in skew_plan.kernels_by_rank[0][1]
        if len(k.abi_binding.device_kernel_expansion) <= 1
    } & {
        k.occurrence_key[-1]
        for k in skew_plan.kernels_by_rank[1][1]
        if len(k.abi_binding.device_kernel_expansion) <= 1
    }
    ops_r0 = {k.occurrence_key[-1]: k for k in skew_plan.kernels_by_rank[0][1]}
    ops_r1 = {k.occurrence_key[-1]: k for k in skew_plan.kernels_by_rank[1][1]}
    dur_r0 = {e.logical_op_id: e.duration_ns for e in trace_r0 if e.logical_op_id in single_child_ids}
    dur_r1 = {e.logical_op_id: e.duration_ns for e in trace_r1 if e.logical_op_id in single_child_ids}
    divergent_ids = [
        oid
        for oid in sorted(single_child_ids)
        if rec_by_occ[ops_r0[oid].occurrence_key].duration_ns
        != rec_by_occ[ops_r1[oid].occurrence_key].duration_ns
    ]
    assert divergent_ids
    for oid in divergent_ids:
        assert dur_r0[oid] != dur_r1[oid]

    # (a) Non-existent rank must raise explicitly instead of falling back to rank 0.
    absent_rank = max(r for r, _ in plan.kernels_by_rank) + 1
    with pytest.raises((ModelingError, ValueError)):
        kernel_trace_from_plan(plan, rank=absent_rank)

    # (b) Device-kernel view must expose all 14 Slice kernels rather than masking them under aclnnContiguous.
    entries = kernel_trace_from_plan(plan, rank=rank)
    assert sum(1 for entry in entries if entry.symbol == "Slice") == 14


@pytest.mark.case_timeout(90)
def test_b2_step_identity_and_counterfactual_cache() -> None:
    """B2: resolved_digest and assembly/counterfactual caches must distinguish DP/padding/generation."""
    for pp in (1, 2):
        sc = _b2_scenario(pp)
        steps = {k: _b2_step_for(sc, pair) for k, pair in (("A", (128, 32)), ("B", (144, 16)))}
        assert steps["A"].resolved_digest != steps["B"].resolved_digest

        cold_builds = {k: build_logical_graph(v) for k, v in steps.items()}
        cold_summaries = {k: _b2_summarize(b) for k, b in cold_builds.items()}
        assert cold_summaries == {"A": ((128, 32), "mc2_protocol"), "B": ((144, 16), "routing")}

        for order in ("AB", "BA", "ABA", "BAB", "AAA"):
            plan = assemble_multi_step_repeat(tuple(steps[k] for k in order))
            expected_unique = 1 if len(set(order)) == 1 else 2
            assert plan.unique_built_steps == expected_unique
            for k, entry in zip(order, plan.entries, strict=True):
                assert entry.build_result.step == steps[k]
                assert _b2_summarize(entry.build_result) == cold_summaries[k]

        cold_compiled = {k: admit_and_compile_step(v, evaluate=True) for k, v in steps.items()}
        for order in ("AB", "BA"):
            evaluator = FrontendCounterfactualEvaluator()
            seen_shas: dict[str, str] = {}
            for k in order:
                step = steps[k]
                compiled, _ = evaluator._base_pair(step)
                assert compiled.build_result.step == step
                assert _b2_summarize(compiled.build_result) == cold_summaries[k]
                assert compiled.realized_execution_sha256 == cold_compiled[k].realized_execution_sha256
                seen_shas[k] = compiled.realized_execution_sha256
            assert seen_shas["A"] != seen_shas["B"]

    # Request ID rewrite (100, 60, 40, 20): ("a","b","c","d") vs ("r0_a","r1_b","r1_c","r0_d")
    sc1 = _b2_scenario(1)
    req4 = sim.PrefillRequest(bs=4, prompt_len=100, prompt_lens=(100, 60, 40, 20))
    raw4 = sim.resolve_step(sc1, req4).request_views
    id_steps = {}
    for label, ids in (
        ("implicit", ("a", "b", "c", "d")),
        ("explicit", ("r0_a", "r1_b", "r1_c", "r0_d")),
    ):
        views = tuple(replace(v, request_id=rid) for v, rid in zip(raw4, ids, strict=True))
        id_steps[label] = sim.resolve_step(sc1, replace(req4, request_views=views))
    assert id_steps["implicit"].resolved_digest != id_steps["explicit"].resolved_digest
    cold_id = {k: _b2_summarize(build_logical_graph(s)) for k, s in id_steps.items()}
    assert cold_id == {
        "implicit": ((140, 80), "routing"),
        "explicit": ((120, 100), "mc2_protocol"),
    }
    id_plan = assemble_multi_step_repeat((id_steps["implicit"], id_steps["explicit"]))
    assert id_plan.unique_built_steps == 2
    assert [_b2_summarize(e.build_result) for e in id_plan.entries] == [
        cold_id["implicit"],
        cold_id["explicit"],
    ]
    ev_id = FrontendCounterfactualEvaluator()
    comp_imp, _ = ev_id._base_pair(id_steps["implicit"])
    comp_exp, _ = ev_id._base_pair(id_steps["explicit"])
    assert comp_imp.build_result.step == id_steps["implicit"]
    assert comp_exp.build_result.step == id_steps["explicit"]
    assert _b2_summarize(comp_imp.build_result) == cold_id["implicit"]
    assert _b2_summarize(comp_exp.build_result) == cold_id["explicit"]

    # Same total tokens (160) + same max (128) + different DP placement: (128, 32) vs (32, 128)
    req2 = sim.PrefillRequest(bs=2, prompt_len=128, prompt_lens=(128, 32))
    raw2 = sim.resolve_step(sc1, req2).request_views
    dp_a = sim.resolve_step(
        sc1,
        replace(
            req2,
            request_views=(
                replace(raw2[0], request_id="r0_a"),
                replace(raw2[1], request_id="r1_b"),
            ),
        ),
    )
    dp_b = sim.resolve_step(
        sc1,
        replace(
            req2,
            request_views=(
                replace(raw2[0], request_id="r1_a"),
                replace(raw2[1], request_id="r0_b"),
            ),
        ),
    )
    assert dp_a.resolved_digest != dp_b.resolved_digest
    dp_plan = assemble_multi_step_repeat((dp_a, dp_b))
    assert dp_plan.unique_built_steps == 2
    assert _b2_summarize(dp_plan.entries[0].build_result) == _b2_summarize(build_logical_graph(dp_a))
    assert _b2_summarize(dp_plan.entries[1].build_result) == _b2_summarize(build_logical_graph(dp_b))
    ev_dp = FrontendCounterfactualEvaluator()
    for step in (dp_a, dp_b):
        comp, _ = ev_dp._base_pair(step)
        assert comp.build_result.step == step
        assert _b2_summarize(comp.build_result) == _b2_summarize(build_logical_graph(step))

    # Different padding placement & padded_q_len with identical active_tokens=160
    req3 = sim.PrefillRequest(bs=3, prompt_len=128, prompt_lens=(128, 32, 16))
    pad_r1 = sim.resolve_step(
        sc1,
        replace(
            req3,
            request_views=(
                RequestView.create("r0_a", 128, 0, True, "prefill"),
                RequestView.create("r1_b", 32, 0, True, "prefill"),
                RequestView.create("r1_pad", 16, 0, False, "prefill", padding=True),
            ),
        ),
    )
    pad_r0 = sim.resolve_step(
        sc1,
        replace(
            req3,
            request_views=(
                RequestView.create("r0_a", 128, 0, True, "prefill"),
                RequestView.create("r1_b", 32, 0, True, "prefill"),
                RequestView.create("r0_pad", 16, 0, False, "prefill", padding=True),
            ),
        ),
    )
    assert pad_r1.resolved_digest != pad_r0.resolved_digest
    pad_plan = assemble_multi_step_repeat((pad_r1, pad_r0))
    assert pad_plan.unique_built_steps == 2
    assert pad_plan.entries[0].build_result.step == pad_r1
    assert pad_plan.entries[1].build_result.step == pad_r0
    ev_pad = FrontendCounterfactualEvaluator()
    for step in (pad_r1, pad_r0):
        comp, _ = ev_pad._base_pair(step)
        assert comp.build_result.step == step

    pq_128 = sim.resolve_step(
        sc1,
        replace(
            req2,
            request_views=(
                RequestView.create("r0_a", 128, 0, True, "prefill", padded_q_len=128),
                RequestView.create("r1_b", 32, 0, True, "prefill", padded_q_len=32),
            ),
        ),
    )
    pq_160 = sim.resolve_step(
        sc1,
        replace(
            req2,
            request_views=(
                RequestView.create("r0_a", 128, 0, True, "prefill", padded_q_len=160),
                RequestView.create("r1_b", 32, 0, True, "prefill", padded_q_len=64),
            ),
        ),
    )
    assert pq_128.resolved_digest != pq_160.resolved_digest
    pq_plan = assemble_multi_step_repeat((pq_128, pq_160))
    assert pq_plan.unique_built_steps == 2
    ev_pq = FrontendCounterfactualEvaluator()
    for step in (pq_128, pq_160):
        comp, _ = ev_pq._base_pair(step)
        assert comp.build_result.step == step

    # Different state generation (RequestView.state_generation and step state_version)
    gen1 = _b2_step_for(sc1, (128, 32), state_generation=1)
    gen2 = _b2_step_for(sc1, (128, 32), state_generation=2)
    assert gen1.resolved_digest != gen2.resolved_digest
    gen_plan = assemble_multi_step_repeat((gen1, gen2))
    assert gen_plan.unique_built_steps == 2
    assert gen_plan.entries[0].build_result.step == gen1
    assert gen_plan.entries[1].build_result.step == gen2
    ev_gen = FrontendCounterfactualEvaluator()
    for step in (gen1, gen2):
        comp, _ = ev_gen._base_pair(step)
        assert comp.build_result.step == step
    sv1 = sim.resolve_step(sc1, replace(req2, request_views=raw2), state_version=1)
    sv2 = sim.resolve_step(sc1, replace(req2, request_views=raw2), state_version=2)
    assert sv1.resolved_digest != sv2.resolved_digest


@pytest.mark.case_timeout(120)
def test_b3_moe_global_valid_slots_conservation() -> None:
    """B3: MoE global valid slots, source assignments, AG-tail, continuous_balanced, and physical GMM parity."""
    for name, pp, pair in (
        ("A", 1, (128, 32)),
        ("B", 1, (144, 16)),
        ("C", 2, (128, 32)),
        ("D", 2, (144, 16)),
        ("E", 1, (144, 8, 4, 4)),
    ):
        _b3_assert_case(name, pp, pair)

    for label, pair in (
        ("MC2-control", (128, 32)),
        ("AG-skew", (144, 16)),
        ("AG-equal", (144, 144)),
        ("A2A-skew", (144, 8, 4, 4)),
    ):
        _b3_assert_case(label, 1, pair, balanced=True)

    _b3_assert_case("AG-tail", 1, (3,), mode="allgather", balanced=True)
    _b3_assert_case("AG-force", 1, (3,), mode="allgather", force=True)

    # 160 valid tokens with K=4 dropless across TP=2, DP in {2, 4}, PP in {1, 2}.
    for pp in (1, 2):
        for pair in ((128, 32), (144, 16), (144, 8, 4, 4)):
            for balanced in (False, True):
                _b3_assert_case(
                    f"K4-pp{pp}-dp{len(pair)}-bal{balanced}",
                    pp,
                    pair,
                    tp=2,
                    balanced=balanced,
                    top_k_override=4,
                )

    from mindie_agent.sim.prediction.collectives.moe_transport import resolve_ep_token_partition

    for ep_n, dp_n, tp_n, tok_n in ((2, 1, 1, 256), (4, 2, 1, 64), (8, 2, 2, 64)):
        part = resolve_ep_token_partition(ep=ep_n, dp=dp_n, tp=tp_n, replica=0, active_tokens=tok_n, capture_padded_tokens=tok_n)
        assert len(part.valid_rows_by_rank) == ep_n
        assert sum(part.valid_rows_by_rank) == part.global_valid_tokens


def test_b4_directed_bindings_and_kv_geometry() -> None:
    """B4: K/V binding & KV geometry counterexamples must fail; pool/ctx/dedup controls must hold."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="full_decode_only",
            fused_mc2=0,
            force_eplb=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec)

    def compile_case(context: int, blocks: int):
        step = sim.resolve_step(scenario, sim.DecodeRequest(bs=3, ctx=context))
        return admit_and_compile_step(step, evaluate=False, kv_pool_num_blocks=blocks)

    compiled = compile_case(256, 64)
    graph = compiled.verified_program.graph
    (rank, nodes), = graph.nodes_by_rank
    store_node = next(o for o in nodes if o.semantic_kind == "cache_store")
    attn = next(o for o in nodes if o.semantic_kind == "gqa")

    def measure_attn_read(plan) -> float:
        op = next(o for o in plan.kernels_by_rank[0][1] if o.occurrence_key[-1] == attn.op_id)
        registry = DefaultLeafFamilyRegistry()
        leaf_op = leaf_occurrence(op, registry)
        leaf = registry.lookup(leaf_op).kernel.build_program(leaf_op, compiled.environment.hardware)
        return leaf.total_work.hbm_read_bytes

    # Positive controls: pool 64 -> 256 keeps HBM reads at 401,024 B; ctx 256 -> 16 drops to 32,384 B.
    assert measure_attn_read(compiled.physical_plan) == 401_024.0
    assert measure_attn_read(compile_case(256, 256).physical_plan) == 401_024.0
    assert measure_attn_read(compile_case(16, 64).physical_plan) == 32_384.0

    # Positive controls: dual-query same-pool [0,1]/[0,1] vs [0,1]/[2,3] -> 2 vs 4 unique KV rows & reuse,
    # and distinct pools with identical offsets must NOT deduplicate across pools.
    hierarchy = MemoryHierarchySpec(4096, 1.0, 64, True)
    same_pool_shared = AttentionAccessSpec(
        (1, 1),
        (1, 1),
        row_bytes=64,
        block_size=1,
        sector_bytes=64,
        block_table=((0, 1), (0, 1)),
        selection_identities=(("pool_a", 0, 0, "step"), ("pool_a", 0, 0, "step")),
    )
    same_pool_disjoint = replace(same_pool_shared, block_table=((0, 1), (2, 3)))
    diff_pool_same_off = replace(
        same_pool_shared,
        selection_identities=(("pool_a", 0, 0, "step"), ("pool_b", 0, 0, "step")),
    )
    plan_shared = plan_attention_traffic(same_pool_shared, hierarchy, AttentionSchedule())
    plan_disjoint = plan_attention_traffic(same_pool_disjoint, hierarchy, AttentionSchedule())
    plan_diff_pool = plan_attention_traffic(diff_pool_same_off, hierarchy, AttentionSchedule())
    assert (plan_shared.working_set_bytes, plan_shared.hbm_read_bytes, plan_shared.l2_hit_bytes) == (
        128.0, 128.0, 128.0
    )
    assert (plan_disjoint.working_set_bytes, plan_disjoint.hbm_read_bytes, plan_disjoint.l2_hit_bytes) == (
        256.0, 256.0, 0.0
    )
    assert (plan_diff_pool.working_set_bytes, plan_diff_pool.hbm_read_bytes, plan_diff_pool.l2_hit_bytes) == (
        256.0, 256.0, 0.0
    )
    hw_a5 = resolve_hardware_env("Ascend950DT_9582")
    gbsa_shared = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_make_gbsa_op(((0, 1), (0, 1))), hw_a5)
    gbsa_disjoint = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(_make_gbsa_op(((0, 1), (2, 3))), hw_a5)
    assert gbsa_disjoint.total_work.hbm_read_bytes - gbsa_shared.total_work.hbm_read_bytes == 2048.0

    def assert_rejected(label: str, original, mutated) -> None:
        trial = replace(graph, nodes_by_rank=((rank, tuple(mutated if x is original else x for x in nodes)),))
        built_graph = compiled.build_result
        spine = CanonicalOriginSpine(
            built_graph.deployment,
            primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
            resource_fusion=True,
        )
        with pytest.raises((ModelingError, ValueError), match=r".+"):
            verified = admit_logical_graph(trial, compiled.source_ledger, materialized_boundary=True)
            plan = spine.compile_logical_program(
                verified,
                environment=compiled.environment,
                request=built_graph.request,
                request_views=dict(built_graph.request.requests_by_replica),
                resource_fusion=compiled.environment.feature_plan.fusions.resource_fusion,
            )
            plan.validate_executable_abis()
            plan.verify_work_conservation()
        assert label

    # All K/V binding swap / missing mapping / conflict counterexamples must be rejected.
    p0, p1 = store_node.input_producers
    swap = ((0, *p1[1:]), (1, *p0[1:]))
    crossed = replace(
        store_node,
        logical_inputs=store_node.logical_inputs[::-1],
        input_producers=swap,
        data_deps=store_node.data_deps[::-1],
    )
    t0, t1 = store_node.ports.tensor_inputs
    swapped_ports = replace(
        store_node.ports,
        input_bindings=Slot.of(store_node.ports.input_bindings.value[::-1]),
        tensor_inputs=(
            replace(t0, producer=t1.producer, producer_port=t1.producer_port),
            replace(t1, producer=t0.producer, producer_port=t0.producer_port),
        ),
    )
    for label, mutated_node in (
        ("swap producer refs only", replace(store_node, input_producers=swap)),
        ("swap logical refs+specs, keep typed ports", crossed),
        ("remove positional mapping", replace(store_node, input_producers=())),
        ("swap typed bindings only", replace(store_node, ports=swapped_ports)),
        ("cross both representations, keep consumer roles", replace(crossed, ports=swapped_ports)),
    ):
        assert_rejected(label, store_node, mutated_node)

    # All KV port_geometries / footprint / missing geometry counterexamples must be rejected.
    def shorter(item):
        if item.port.value not in ("kv_cache_k", "kv_cache_v"):
            return item
        pool = item.geometry.allocated_storage
        return replace(
            item,
            geometry=paged_kv_four_layer_geometry(
                seq_lens=(17, 17, 17),
                num_blocks=pool.num_blocks.value,
                block_size=pool.block_size.value,
                kv_heads=pool.pool_dims[2],
                head_dim=pool.pool_dims[3],
                dtype=pool.dtype,
                pool_id=pool.pool_id,
            ),
        )

    def only_footprint(item):
        target = shorter(item).geometry.step_access_footprint
        return replace(item, geometry=replace(item.geometry, step_access_footprint=target))

    for label, mutated_attn in (
        ("only footprint (17,17,17), old logical/storage/ABI", replace(attn, port_geometries=tuple(map(only_footprint, attn.port_geometries)))),
        ("KV port geometry (17,17,17) only", replace(attn, port_geometries=tuple(map(shorter, attn.port_geometries)))),
        ("missing KV geometry", replace(attn, port_geometries=())),
    ):
        assert_rejected(label, attn, mutated_attn)


def test_b5_capture_post_admission_integrity() -> None:
    """B5: SuperKernel capture annotation must preserve admitted payload/witness SHA and reject tampered programs."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="full_decode_only",
            npugraph_ex=True,
            enable_super_kernel=True,
            cudagraph_capture_sizes=(1, 2, 4, 8, 16, 32, 64),
            fused_mc2=0,
            force_eplb=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=3, ctx=256))
    compiled = admit_and_compile_step(step, evaluate=False, kv_pool_num_blocks=64)
    assert "enable_super_kernel" in compiled.environment.feature_plan.enabled_feature_ids

    before = compiled.verified_program
    assert before.graph.graph_payload_sha256 == before.graph_payload_sha256
    assert compiled.physical_plan.logical_graph_sha256 == before.graph.logical_graph_sha256

    after = readmit_capture_projection(compiled)
    assert before.graph != after.graph

    # Post-capture VerifiedLogicalProgram must retain exact payload and witness SHA parity.
    rechecked = admit_logical_graph(after.graph, after.ledger, materialized_boundary=True)
    assert after.graph.graph_payload_sha256 == after.graph_payload_sha256
    assert after.witness_sha256 == rechecked.witness_sha256

    # Substituting a mutated graph under a stale witness must be rejected explicitly before lowering.
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine(
        built_graph.deployment,
        primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
        resource_fusion=True,
    )
    with pytest.raises((ModelingError, ValueError)):
        tampered = replace(before, graph=after.graph)
        spine.compile_logical_program(
            tampered,
            environment=compiled.environment,
            request=built_graph.request,
            request_views=dict(built_graph.request.requests_by_replica),
            resource_fusion=compiled.environment.feature_plan.fusions.resource_fusion,
        )


def test_b6_unified_model_input_binding(tmp_path: Path) -> None:
    """B6: inline HF model_config / with_model(cfg) / path / ExpertOverrides must resolve layers=2, top_k=4."""
    base = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="structural_probe",
    )

    builtin_sc = sim.resolve_scenario(base)
    assert builtin_sc.model_spec.layers == 48
    assert builtin_sc.model_spec.top_k == 8

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(_HF_QWEN3_MOE_2L_K4), encoding="utf-8")

    entries = (
        ("with_model_config", base.with_model_config(_HF_QWEN3_MOE_2L_K4)),
        ("path", base.with_model(str(cfg_path))),
        ("expert_overrides", base.with_expert(layers=2, num_experts_per_tok=4)),
        ("with_model_dict", base.with_model(_HF_QWEN3_MOE_2L_K4)),
    )
    for label, spec in entries:
        sc = sim.resolve_scenario(spec)
        assert sc.model_spec.layers == 2, f"{label}: layers={sc.model_spec.layers} != 2"
        assert sc.model_spec.top_k == 4, f"{label}: top_k={sc.model_spec.top_k} != 4"
        assert len(sc.model_spec.layer_plans) == 2, f"{label}: layer_plans != 2"
        assert all(lp.top_k == 4 for lp in sc.model_spec.layer_plans), f"{label}: layer top_k != 4"
        compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=2, ctx=64)))
        assert compiled.physical_plan is not None
