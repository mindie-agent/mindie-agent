# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end Wave 0B vertical slice acceptance tests (Slices 1, 2, 3).

Exercises the complete clean-sheet public surface ``mindie_agent.sim`` from
``SimulationSpec`` -> ``resolve_scenario`` -> ``resolve_step`` ->
``compile_step`` / ``predict`` / ``analyze`` / ``explain`` / ``compare``
through the real L5 frontend, independent ``ir/conservation.py`` admission,
``hub/spine`` lowering, L3 operators, and ``prediction/runtime/Engine``.
"""

from __future__ import annotations

from typing import cast

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.ir.bindings import PortName, canonical_sha256
from mindie_agent.sim.ir.comparison import CounterfactualAdmissionTier
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, PortFourLayerGeometry
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE


def _collect_nodes(nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]) -> tuple[LogicalOpNode, ...]:
    return tuple(node for _, rank_nodes in nodes_by_rank for node in rank_nodes)


def _find_port_geometry(
    nodes: tuple[LogicalOpNode, ...],
    *,
    semantic_kind: str,
    port_name: str,
) -> PortFourLayerGeometry:
    target_port = PortName(port_name)
    for node in nodes:
        if node.semantic_kind != semantic_kind:
            continue
        for entry in node.port_geometries:
            if entry.port == target_port:
                return entry
    raise AssertionError(f"missing_port_geometry:{semantic_kind}:{port_name}")


@pytest.fixture(scope="module")
def dense_gqa_baseline() -> tuple[sim.SimulationSpec, sim.ResolvedStep, sim.StepPrediction]:
    """Share one live Engine prediction across the independent public API checks."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=True)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=1024))
    return spec, step, sim.predict(step)


@pytest.mark.case_timeout(60)
def test_slice1_dense_gqa_tp_aclgraph(
    dense_gqa_baseline: tuple[sim.SimulationSpec, sim.ResolvedStep, sim.StepPrediction],
) -> None:
    """Check an independent compilation against the dense TP4 ACLGraph prediction."""
    spec, step, pred = dense_gqa_baseline
    scenario = step.scenario
    mem = sim.compute_resident_memory(scenario)
    assert mem.is_oom is False
    assert mem.weights_bytes > 0

    compiled = sim.compile_step(step)
    assert compiled.physical_plan is not None
    assert compiled.verified_program is not None
    compiled_kernel_count = sum(len(ks) for _, ks in compiled.physical_plan.kernels_by_rank)
    assert compiled_kernel_count > 0

    assert isinstance(pred, sim.StepPrediction)
    assert pred.phase == "decode"
    assert pred.span_ns > 0
    assert pred.span_ms > 0.0
    assert pred.span_ms == pytest.approx(pred.span_ns / 1_000_000.0)
    assert pred.physical_plan is not None
    assert sum(len(ks) for _, ks in pred.physical_plan.kernels_by_rank) == compiled_kernel_count
    assert pred.evaluated_origin is not None
    assert len(pred.evaluated_origin.kernels) == compiled_kernel_count
    assert sum(ns for _, ns in pred.bottlenecks) == pred.span_ns
    assert pred.memory.fits_hbm is True
    assert pred.calibration.sku == "Ascend910_9362"
    assert pred.calibration.status == "partial_calibrated"
    assert pred.calibration.calibrated_primitives > 0
    assert pred.calibration.total_primitives >= pred.calibration.calibrated_primitives

    # Three-layer identity digests + dual primitive table SHAs.
    assert len(pred.spec_digest) == 64
    assert len(pred.resolved_digest) == 64
    assert len(pred.realized_execution_sha256) == 64
    assert pred.spec_digest == spec.spec_digest
    assert pred.resolved_digest == step.resolved_digest
    assert pred.realized_execution_sha256 == compiled.realized_execution_sha256
    assert pred.spec_digest != pred.resolved_digest
    assert pred.resolved_digest != pred.realized_execution_sha256
    assert len(pred.table_sha256) == 64
    assert len(pred.effective_table_sha256) == 64
    assert pred.table_sha256 == scenario.table_sha256
    assert pred.effective_table_sha256 == scenario.effective_table_sha256

    # Detached CausalExplainMap: bidirectional Spec -> Kernel -> Bottleneck tracing.
    emap = pred.explain_map
    assert emap is not None
    fwd_tp = emap.forward_from_spec("parallel.tp")
    assert len(fwd_tp.policy_decisions) >= 1
    assert len(fwd_tp.logical_ops) >= 1
    assert len(fwd_tp.physical_kernels) >= 1
    assert fwd_tp.total_affected_ns > 0

    fwd_cap = emap.forward_from_spec("opt.graph_capture")
    assert len(fwd_cap.physical_kernels) >= 1

    sample_kernel = fwd_tp.physical_kernels[0]
    back_kernel = emap.backward_from_kernel(sample_kernel.kernel_id)
    assert "parallel.tp" in {node.node_id for node in back_kernel.spec_fields}
    assert len(back_kernel.policy_decisions) >= 1
    assert len(back_kernel.logical_ops) >= 1
    assert len(back_kernel.causal_paths) >= 1

    back_bn = emap.backward_from_bottleneck(pred.dominant_bottleneck.value)
    assert len(back_bn.physical_kernels) >= 1
    assert len(back_bn.spec_fields) >= 1

    # IR hash purity: every LogicalOpNode keeps EMPTY_PROVENANCE and editing explain prose
    # never perturbs canonical IR or realized_execution_sha256.
    logical_nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    assert len(logical_nodes) > 0
    assert all(node.provenance == EMPTY_PROVENANCE for node in logical_nodes)

    plan_sha_before = canonical_sha256(pred.physical_plan)
    prog_sha_before = compiled.verified_program.graph_payload_sha256
    emap_rewritten = emap.with_updated_label(
        "spec_field", "parallel.tp", "Custom explanation prose for TP=4 sharding",
    )
    rewritten_node = emap_rewritten.get_node("spec_field", "parallel.tp")
    assert rewritten_node is not None
    assert rewritten_node.label == "Custom explanation prose for TP=4 sharding"
    assert canonical_sha256(pred.physical_plan) == plan_sha_before
    assert compiled.verified_program.graph_payload_sha256 == prog_sha_before
    assert pred.realized_execution_sha256 == compiled.realized_execution_sha256


@pytest.mark.case_timeout(60)
def test_slice1_dense_gqa_analysis_and_explain(
    dense_gqa_baseline: tuple[sim.SimulationSpec, sim.ResolvedStep, sim.StepPrediction],
) -> None:
    """Exercise recorded service analysis and the public forward explanation."""
    _, _, pred = dense_gqa_baseline
    analysis = sim.analyze(pred)
    assert analysis.prediction.span_ns == pred.span_ns
    assert "SKU:Ascend910_9362" in analysis.summary_text.splitlines()[0]
    assert len(analysis.top_bottlenecks) >= 1

    explained = sim.explain(pred, spec_field="parallel.tp")
    assert explained.forward_impact is not None
    assert explained.forward_impact.total_affected_ns > 0
    assert "Forward[parallel.tp]" in explained.rendered


@pytest.mark.case_timeout(60)
def test_slice1_dense_gqa_capture_counterfactuals(
    dense_gqa_baseline: tuple[sim.SimulationSpec, sim.ResolvedStep, sim.StepPrediction],
) -> None:
    """Replay the eager intervention and prove exact baseline deduplication."""
    _, _, pred = dense_gqa_baseline
    arm_eager = sim.intervene.config("eager_mode", {"opt.graph_capture": "eager"})
    arm_noop = sim.intervene.config("same_as_baseline", {"opt.graph_capture": "full_decode_only"})
    cmp_res = sim.compare(
        pred,
        target_reduction_pct=10,
        interventions=(arm_eager, arm_noop),
    )
    by_id = {arm.arm_id: arm for arm in cmp_res.counterfactual_arms}
    assert by_id["eager_mode"].status == "evaluated"
    assert by_id["eager_mode"].admission_tier == "counterfactual_hypothesis"
    assert by_id["same_as_baseline"].status == "deduplicated"
    assert by_id["same_as_baseline"].equivalent_to_arm_id == "baseline"
    assert by_id["same_as_baseline"].gain is not None
    assert by_id["same_as_baseline"].gain.arm_ns is None
    assert by_id["same_as_baseline"].gain.independent_delta_ns is None


def test_slice2_mla_dsa_paged_kv_four_layer_geometry() -> None:
    """Slice 2: MLA + DSA + 4D Paged KV preserves 4D ABI views and decouples pool size from step cost."""
    prod_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=sim.ParallelSpec(tp=8, dp=2, ep=16),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(kv_cache_dtype="bf16", fused_mc2=2, mlapo=True),
        workload=sim.WorkloadSpec(block_size=256, max_model_len=32768, max_num_seqs=128),
    )
    prod_scenario = sim.resolve_scenario(prod_spec, enforce_production_admission=True)
    assert prod_scenario.model_traits.has_mla is True
    assert prod_scenario.model_traits.has_dsa_indexer is True
    assert prod_scenario.block_geometry.allocator_block_size == 256
    assert prod_scenario.block_geometry.kernel_block_size == 128

    # Scoped 5-layer real-Engine slice (3 dense + 2 MoE MLA+DSA layers) keeps all 4 real Engine replays
    # (1x/2x/4x/large) well within the 30s per-case budget while covering both dense and MoE MLA+DSA paths.
    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=sim.ParallelSpec(tp=8, dp=2, ep=16),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(kv_cache_dtype="bf16", fused_mc2=2, mlapo=True),
        workload=sim.WorkloadSpec(block_size=256, max_model_len=32768, max_num_seqs=128),
        expert=sim.ExpertOverrides(layers=5),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    assert scenario.model_traits.has_mla is True
    assert scenario.model_traits.has_dsa_indexer is True
    assert scenario.block_geometry.allocator_block_size == 256
    assert scenario.block_geometry.kernel_block_size == 128
    assert len(scenario.model_spec.layer_plans) == 5
    assert any(lp.ffn == "dense" and lp.attention == "mla" for lp in scenario.model_spec.layer_plans)
    assert any(lp.ffn == "moe" and lp.attention == "mla" for lp in scenario.model_spec.layer_plans)

    # Active seq_len = 512 + 1 = 513 (< index_topk=2048), 2 requests per DP rank -> 1026 active KV tokens.
    step_small = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=512))

    # Compile & predict across 1x / 2x / 4x resident KV pool block counts with IDENTICAL active seq_lens.
    compiled_1x = sim.compile_step(step_small, kv_pool_num_blocks=256)
    compiled_2x = sim.compile_step(step_small, kv_pool_num_blocks=512)
    compiled_4x = sim.compile_step(step_small, kv_pool_num_blocks=1024)
    assert compiled_1x.verified_program is not None
    assert compiled_2x.verified_program is not None
    assert compiled_4x.verified_program is not None

    nodes_1x = _collect_nodes(compiled_1x.verified_program.graph.nodes_by_rank)
    nodes_2x = _collect_nodes(compiled_2x.verified_program.graph.nodes_by_rank)
    nodes_4x = _collect_nodes(compiled_4x.verified_program.graph.nodes_by_rank)

    # 1. Verify 4D sin/cos (T, 1, 1, D_rope) abi_physical_view retention.
    cos_geom = _find_port_geometry(nodes_1x, semantic_kind="rotary", port_name="cos").geometry
    sin_geom = _find_port_geometry(nodes_1x, semantic_kind="rotary", port_name="sin").geometry
    assert cos_geom.abi_physical_view.rank == 4
    assert sin_geom.abi_physical_view.rank == 4
    assert cos_geom.abi_physical_view.view_dims[1:3] == (1, 1)
    assert sin_geom.abi_physical_view.view_dims[1:3] == (1, 1)
    assert cos_geom.abi_physical_view.view_dims == sin_geom.abi_physical_view.view_dims

    # 2. Verify 4D paged kv_cache (num_blocks, block_size, 1, kv_lora + rope) abi_physical_view retention
    #    and strict invariance of step_access_footprint under 2x / 4x kv_pool_num_blocks growth.
    kv_1x = _find_port_geometry(nodes_1x, semantic_kind="mla", port_name="kv_cache").geometry
    kv_2x = _find_port_geometry(nodes_2x, semantic_kind="mla", port_name="kv_cache").geometry
    kv_4x = _find_port_geometry(nodes_4x, semantic_kind="mla", port_name="kv_cache").geometry

    assert kv_1x.abi_physical_view.rank == 4
    assert kv_2x.abi_physical_view.rank == 4
    assert kv_4x.abi_physical_view.rank == 4
    assert kv_1x.abi_physical_view.aliases_full_pool is True
    assert kv_1x.abi_physical_view.view_dims[0] == 256
    assert kv_2x.abi_physical_view.view_dims[0] == 512
    assert kv_4x.abi_physical_view.view_dims[0] == 1024
    assert kv_1x.abi_physical_view.view_dims[1:] == kv_2x.abi_physical_view.view_dims[1:]
    assert kv_2x.abi_physical_view.view_dims[1:] == kv_4x.abi_physical_view.view_dims[1:]
    assert kv_1x.allocated_storage.num_blocks.value == 256
    assert kv_2x.allocated_storage.num_blocks.value == 512
    assert kv_4x.allocated_storage.num_blocks.value == 1024

    assert kv_1x.step_access_footprint == kv_2x.step_access_footprint
    assert kv_2x.step_access_footprint == kv_4x.step_access_footprint

    # Real Engine replay duration stays strictly invariant as resident KV pool grows 1x -> 2x -> 4x.
    pred_1x = sim.predict(compiled_1x)
    pred_2x = sim.predict(compiled_2x)
    pred_4x = sim.predict(compiled_4x)
    assert pred_1x.span_ns > 0
    assert pred_2x.span_ns == pred_1x.span_ns
    assert pred_4x.span_ns == pred_1x.span_ns

    # 3. Increasing active seq_lens (ctx 512 -> 1536) strictly increases both step_access_footprint
    #    and real Engine latency while holding kv_pool_num_blocks fixed at 1024.
    step_large = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=1536))
    compiled_large = sim.compile_step(step_large, kv_pool_num_blocks=1024)
    assert compiled_large.verified_program is not None
    nodes_large = _collect_nodes(compiled_large.verified_program.graph.nodes_by_rank)
    kv_large = _find_port_geometry(nodes_large, semantic_kind="mla", port_name="kv_cache").geometry

    assert kv_large.step_access_footprint.active_tokens > kv_4x.step_access_footprint.active_tokens
    assert kv_large.step_access_footprint.accessed_elements > kv_4x.step_access_footprint.accessed_elements

    pred_large = sim.predict(compiled_large)
    assert pred_large.span_ns > pred_4x.span_ns


@pytest.mark.case_timeout(240)  # Counterfactual includes separate literal EP schedules.
def test_slice3_gdn_moe_mtp_mso_counterfactual_dedup() -> None:
    """Slice 3: GDN + MoE + MTP rollback + MSO events + real sim.compare SHA dedup & Delta conservation."""
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            graph_capture="eager",
            fused_mc2=0,
            multistream_shared_expert=True,
        ),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=True)
    assert scenario.model_traits.has_gdn is True
    assert scenario.model_traits.is_moe is True
    assert scenario.model_traits.has_gated_shared_expert is True
    assert scenario.moe_comm.multistream_shared_expert is True
    assert scenario.speculation.recover_ssm is True

    step = sim.resolve_step(
        scenario,
        sim.VerifyRequest(bs=4, ctx=1024, proposal_tokens=3, accepted_tokens=2),
    )
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    assert len(compiled.verified_program.witness_sha256) == 64
    assert compiled.physical_plan is not None

    # Verify independent ir/conservation.py admitted both MTP SSM rollback transactions
    # and MSO dual-stream record/wait cross-stream events.
    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    tx_actions = {tx.action for node in nodes for tx in node.state_transactions}
    assert "begin" in tx_actions
    assert "rollback" in tx_actions
    assert any(node.semantic_kind == "recover_ssm" for node in nodes)

    event_kinds = {ev.op_kind for node in nodes for ev in node.cross_stream_events}
    event_streams = {ev.stream_id.value for node in nodes for ev in node.cross_stream_events}
    assert "record_event" in event_kinds
    assert "wait_event" in event_kinds
    assert "main" in event_streams
    assert "shared_expert" in event_streams

    pred = sim.predict(compiled)
    assert pred.span_ns > 0
    assert pred.physical_plan is not None
    assert sum(len(ks) for _, ks in pred.physical_plan.kernels_by_rank) > 0

    # Real counterfactual comparison through default FrontendCounterfactualEvaluator (zero mock):
    # - mc2_2: fused_mc2=2 (MSO auto-disabled by MSO_MC2_MUTEX) -> evaluated on real Engine
    # - mc2_3: fused_mc2=3 (downgraded 3->2 on gated shared expert) -> identical realized_execution_sha256
    #          -> deduplicated to mc2_2 with 0 duplicate Engine replays!
    # - cap_full: graph_capture="full_decode_only" -> evaluated on real Engine
    # - combined: mc2_2 + cap_full -> verifies Delta_{A+B} == Delta_A + Delta_{B|A} conservation!
    arm_mc2_2 = sim.intervene.config("mc2_2", {"opt.fused_mc2": 2}, preconditions=("ep>=2",))
    arm_mc2_3 = sim.intervene.config("mc2_3", {"opt.fused_mc2": 3}, preconditions=("ep>=2",))
    arm_cap = sim.intervene.config("capture_full", {"opt.graph_capture": "full_decode_only"})
    arm_combined = sim.intervene.combine("mc2_2_plus_capture", (arm_mc2_2, arm_cap))

    comparison = sim.compare(
        pred,
        target_reduction_pct=10,
        interventions=(arm_mc2_2, arm_mc2_3, arm_cap, arm_combined),
    )
    assert comparison.table_sha256 == step.table_sha256
    assert comparison.effective_table_sha256 == step.effective_table_sha256

    by_id = {arm.arm_id: arm for arm in comparison.counterfactual_arms}

    # Every counterfactual arm is strictly quarantined to counterfactual_hypothesis.
    for arm_rec in comparison.counterfactual_arms:
        assert arm_rec.admission_tier == "counterfactual_hypothesis"

    # mc2_2 evaluated; mc2_3 automatically deduplicated to mc2_2 by realized_execution_sha256.
    rec_mc2_2 = by_id["mc2_2"]
    rec_mc2_3 = by_id["mc2_3"]
    assert rec_mc2_2.status == "evaluated"
    assert rec_mc2_2.gain is not None
    assert rec_mc2_2.gain.arm_ns is not None
    assert rec_mc2_2.gain.independent_delta_ns == comparison.baseline.span_ns - rec_mc2_2.gain.arm_ns

    assert rec_mc2_3.status == "deduplicated"
    assert rec_mc2_3.equivalent_to_arm_id == "mc2_2"
    assert rec_mc2_3.spec_digest != rec_mc2_2.spec_digest
    assert rec_mc2_3.realized_execution_sha256 == rec_mc2_2.realized_execution_sha256
    assert rec_mc2_3.gain is not None
    assert rec_mc2_3.gain.arm_ns is None
    assert rec_mc2_3.gain.independent_delta_ns is None

    # Combined arm satisfies exact conservation: Delta_{A+B} == Delta_A + Delta_{B|A}.
    rec_cap = by_id["capture_full"]
    rec_ab = by_id["mc2_2_plus_capture"]
    assert rec_cap.status == "evaluated"
    assert rec_ab.status == "evaluated"
    assert rec_ab.constituent_arm_ids == ("mc2_2", "capture_full")
    assert rec_ab.gain is not None
    assert rec_ab.gain.arm_ns is not None
    assert rec_ab.gain.independent_delta_ns == rec_mc2_2.gain.independent_delta_ns
    assert rec_ab.gain.combined_delta_ns == comparison.baseline.span_ns - rec_ab.gain.arm_ns
    assert rec_ab.gain.conditional_incremental_delta_ns == rec_mc2_2.gain.arm_ns - rec_ab.gain.arm_ns
    assert rec_ab.gain.independent_delta_ns is not None
    assert rec_ab.gain.conditional_incremental_delta_ns is not None
    assert rec_ab.gain.combined_delta_ns == (
        rec_ab.gain.independent_delta_ns + rec_ab.gain.conditional_incremental_delta_ns
    )

    assert len(comparison.incremental_matrix) == 1
    row = comparison.incremental_matrix[0]
    assert row.base_arm_id == "mc2_2"
    assert row.added_arm_id == "capture_full"
    assert row.combined_arm_id == "mc2_2_plus_capture"

    # Counterfactual isolation guard: attempting certified_shipping raises ValueError.
    spoof_tier = cast(CounterfactualAdmissionTier, "certified_shipping")
    with pytest.raises(ValueError, match="counterfactual_admission_tier_forbidden"):
        sim.intervene.config("spoof_shipping", {"opt.fused_mc2": 2}, admission_tier=spoof_tier)
