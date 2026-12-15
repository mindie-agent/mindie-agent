# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent import sim
from mindie_agent.sim.catalog.cache_components import layer_cache_components
from mindie_agent.sim.catalog.cache_ownership import derive_cache_ownership_spec
from mindie_agent.sim.catalog.cache_pages import KVPageAllocation
from mindie_agent.sim.catalog.engram import (
    _lower_engram_logical,
    engram_lookup_traffic,
    engram_table_parameter_id,
)
from mindie_agent.sim.catalog.media import _lower_media_logical
from mindie_agent.sim.catalog.projection_placement import build_parameter_placement_table
from mindie_agent.sim.catalog.projection_roles import LinearRole, projection_role
from mindie_agent.sim.catalog.weight_terms import WeightTerm, placed_weight_shape
from mindie_agent.sim.catalog.weights import stage_parameter_placement_table, stage_weight_terms
from mindie_agent.sim.frontend import ffn_moe
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    ParameterShardingRule,
    PerLinearShardingPolicy,
    QuantFormatSpec,
    TransformSpec,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.workload_distribution import CacheOwnershipSpec
from mindie_agent.sim.model_catalog import customize_model_spec, load_model
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.schema.model_types import EngramSpec, EngramTableSpec, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(("model_name", "include"), [
    ("qwen3-32b", {"dense_mlp.gate", "dense_mlp.up", "dense_mlp.down", "gqa.q_proj", "embedding", "lm_head"}),
    ("glm-5.3-flash", {"mhc.projection", "mla.q_a", "mla.q_b", "mla.kv_a", "mla.kv_b", "mla.o",
                       "indexer.projection", "moe.router", "moe.expert.up", "moe.shared.up"}),
    ("kimi-k3.1", {"kda.q", "mla.q_b", "draft.projection.input_proj", "draft.lm_head",
                   "moe.latent.down", "vision.patch_embed", "vision.projector"}),
    ("qwen3.8-flash-next", {"gdn.qkvz", "gdn.beta_alpha", "gdn.o", "gqa.o_proj", "indexer.projection", "embedding"}),
    ("hunyuan-video-dit", {"dit.modulation", "dit.self_attention", "dit.mlp", "dit.final"}),
])
def test_catalog_roles_survive_placement(model_name: str, include: set[str]) -> None:
    model = load_model(model_name)
    parallel = ParallelSpec()
    terms, = stage_weight_terms(model, parallel, include_vision=Slot.of(True), include_draft=True)
    assert include <= {term.linear_role for term in terms}
    assert len({term.parameter_id for term in terms}) == len(terms)
    table = stage_parameter_placement_table(model, parallel, include_vision=Slot.of(True), include_draft=True)
    assert table.hbm_bytes_on_rank(0) > 0
    assert {entry.parameter_id for entry in table.entries} <= {term.parameter_id for term in terms}
    if model_name == "glm-5.3-flash":
        assert any(plan.hyper_connections and plan.index_kpool == 4 for plan in model.layer_plans)
    if model_name == "kimi-k3.1":
        assert model.auxiliary.value.dspark.present
        assert any(plan.expert_latent_norm_position == "post" for plan in model.layer_plans)
    if model_name == "qwen3.8-flash-next":
        assert model.engram.present
        assert {"gdn", "gqa"} == {plan.attention for plan in model.layer_plans}


def test_dit_roles_include_patch_embedding_and_cross_attention() -> None:
    assert projection_role(EMPTY_SLOT, "dit.patch_embed", scope="diffusion") == LinearRole.DIT_PATCH
    assert projection_role(EMPTY_SLOT, "dit.cross_attn.q_proj", scope="diffusion") == LinearRole.DIT_CROSS_ATTENTION


def test_dense_and_routed_ops_have_ids_before_fusion() -> None:
    dense_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    dense_step = sim.resolve_step(sim.resolve_scenario(dense_spec), sim.PrefillRequest(bs=1, prompt_len=2))
    dense_ops = build_logical_graph(dense_step).nodes_by_rank[0][1]
    dense_roles = {
        op.execution.lowering.linear_role.value.value
        for op in dense_ops
        if op.execution.lowering.linear_role.present
    }
    assert {"dense_mlp.gate_up", "dense_mlp.down"} <= dense_roles

    moe_spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    moe_step = sim.resolve_step(sim.resolve_scenario(moe_spec), sim.PrefillRequest(bs=1, prompt_len=2))
    moe_ops = build_logical_graph(moe_step).nodes_by_rank[0][1]
    grouped_roles = {
        op.execution.lowering.linear_role.value.value
        for op in moe_ops
        if op.semantic_kind == "grouped_gemm" and op.execution.lowering.linear_role.present
    }
    assert {"moe.expert.up", "moe.expert.down"} <= grouped_roles
    assert any(op.op_id.endswith(".router") and op.semantic_kind == "router" for op in moe_ops)


def test_mxfp4_shards_pack_after_k_placement() -> None:
    parallel = ParallelSpec(tp=4)
    quant = QuantSpec("bf16")
    term = WeightTerm("dense_down", 16, 128, "dense_mlp.down")
    fmt = QuantFormatSpec(
        "MXFP4", 4, 4, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8,
        group_shape=(1, 32), scale_pack_multiple=2, fractal_c0_elements=64,
        storage_layout="FRACTAL_NZ",
    )
    rule = ParameterShardingRule(term.parameter_selector, (AxisPartition(1, "tp", 4),), quant_format_id="MXFP4")
    policy = PerLinearShardingPolicy((rule,))
    assert fmt.physical_bytes((16, 32)) == (256, 32, 0)
    table = build_parameter_placement_table(
        (term,), quant, parallel, policy=Slot.of(policy), quant_formats=Slot.of({"MXFP4": fmt}),
    )
    assert len(table.entries) == len(table.backing_allocs) == 4
    for rank, entry in enumerate(table.entries):
        assert placed_weight_shape(term, parallel, 1, policy=Slot.of(policy), rank=rank) == (16, 32, 1)
        assert entry.logical_shape == (16, 128)
        assert entry.physical_shape == (16, 64)
        assert (entry.storage_bytes, entry.scale_bytes, entry.alignment_padding_bytes) == (256, 32, 256)
        assert table.hbm_bytes_on_rank(rank) == entry.backing_extent_bytes == 544


@pytest.mark.parametrize(("dtype", "bits", "c0"), [("BF16", 16, 16), ("INT8", 8, 32), ("INT4", 4, 64)])
def test_fractal_nz_rounds_local_rows_and_k(dtype: str, bits: int, c0: int) -> None:
    term = WeightTerm("dense_up", 36, 19, "dense_mlp.up", "out_tp",
                      quant_format=Slot.of(QuantFormatSpec(dtype, bits, bits, storage_layout="FRACTAL_NZ")))
    table = build_parameter_placement_table((term,), QuantSpec("bf16"), ParallelSpec(tp=4))
    for entry in table.entries:
        assert entry.physical_shape == (16, max(32, c0))
        assert entry.storage_bytes == (9 * 19 * bits + 7) // 8
        assert entry.alignment_padding_bytes == 16 * max(32, c0) * bits // 8 - entry.storage_bytes


def test_flatquant_and_backing_alias_charge_once() -> None:
    fmt = QuantFormatSpec("BF16", 16, 16, transform=TransformSpec(
        op="flatquant_kronecker", kronecker_factor_shapes=((64, 64), (80, 80)), transform_dtype=DTypeCode.BF16,
    ))
    term = WeightTerm("rotated", 64, 80, "dense", quant_format=Slot.of(fmt), backing_alloc_id="rotated_backing")
    table = build_parameter_placement_table((term, replace(term, name="alias")), QuantSpec("bf16"), ParallelSpec())
    assert len(table.entries) == 2
    assert all(entry.transform_bytes == 20_992 for entry in table.entries)
    assert len(table.backing_allocs) == 1
    assert table.hbm_bytes_on_rank(0) == 64 * 80 * 2 + 20_992


def test_hybrid_cache_ownership_and_rank_page_lease() -> None:
    model = customize_model_spec(load_model("qwen3.8-flash-next"), layers=4)
    parallel = ParallelSpec(tp=2, dp=2, pcp=2, cp=Slot.of(2))
    spec = derive_cache_ownership_spec(
        model, parallel, rank=7, page_size_tokens=128, capacity_pages_per_rank=4,
        max_recurrent_snapshots_per_rank=2,
    )
    assert isinstance(spec, CacheOwnershipSpec)
    assert (spec.dp_replica, spec.producer_ranks, spec.head_range, spec.token_ownership_axis) == (1, (5, 7), (1, 2), "dcp")
    state = sum(layer_cache_components(model, plan, parallel, 0)[component]
                for plan in model.layer_plans if plan.attention == "gdn"
                for component in ("recurrent_state", "conv_state"))
    assert state > 0
    assert (spec.max_recurrent_snapshots_per_rank, spec.recurrent_snapshot_hbm_bytes) == (2, 2 * state)
    allocation = KVPageAllocation((1, 129), 128)
    lease = allocation.rank_lease(spec, rank=7, physical_page_ids=(4, 7, 9), shared_page_count=1)
    assert allocation.pages == 3
    assert (lease.shared_page_count, lease.private_page_count) == (1, 2)
    assert lease.total_hbm_bytes == 3 * lease.bytes_per_page == allocation.total_allocation_bytes


@pytest.mark.parametrize(("model_name", "patch_kind"), [("kimi-k3.1", "conv2d"), ("qwen3.8-flash-next", "conv3d")])
def test_dynamic_vision_grids_keep_per_image_attention(model_name: str, patch_kind: str) -> None:
    model = load_model(model_name)
    model = replace(model, vision=Slot.of(replace(model.vision.value, layers=1, patch_size=16,
                                          deepstack_visual_indexes=(), deepstack=False)))
    large_pos, large_patch, _, large_ops, _, _ = _lower_media_logical(
        model=model, runtime=Software(), parallel=ParallelSpec(), quant=model.quant.value,
        mode="prefill", views=(), image_grid_thw=Slot.of(((1, 32, 32),) * 2),
    )
    small_pos, small_patch, _, small_ops, _, _ = _lower_media_logical(
        model=model, runtime=Software(), parallel=ParallelSpec(), quant=model.quant.value,
        mode="prefill", views=(), image_grid_thw=Slot.of(((1, 16, 16),) * 8),
    )
    assert large_patch == small_patch == 2_048
    assert large_pos == small_pos
    large_qk, = [op for op in large_ops if op.semantic_kind == "attention_qk"]
    small_qk, = [op for op in small_ops if op.semantic_kind == "attention_qk"]
    assert large_qk.execution.attention.attention_score_pairs.value == 4 * small_qk.execution.attention.attention_score_pairs.value
    patch, = [op for op in large_ops if op.semantic_kind == "vision_patch_embed"]
    assert patch.execution.token_work.patch_embed_kind.value == patch_kind
    assert patch.execution.lowering.linear_role.value.value == LinearRole.VISION_PATCH
    vision_roles = {
        op.execution.lowering.linear_role.value.value for op in large_ops
        if op.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category.present
    }
    assert {LinearRole.VISION_ENCODER, LinearRole.MULTIMODAL_PROJECTOR} <= vision_roles
    assert all(
        op.execution.token_work.parameter_id.value.value
        for op in large_ops if op.execution.lowering.linear_role.present
    )


def test_engram_duplicates_and_host_numa_ownership() -> None:
    model = customize_model_spec(load_model("qwen3-32b"), layers=1)
    engram = EngramSpec((EngramTableSpec(0, 0, 64, 32),), 4, 1, 32)
    model = replace(model, engram=Slot.of(engram))
    runtime = Software()
    ops, _ = _lower_engram_logical(
        prefix="l0", plan=model.layer_plans[0], stage=0, deps="input", model=model,
        parallel=ParallelSpec(), quant=model.quant.value, mode="prefill", padded_tokens=1, views=(), runtime=runtime,
        lookup_ids_by_table={0: (1, 1, 2)}, cache_line_bytes=128,
    )
    gather, = [op for op in ops if op.semantic_kind == "engram_gather"]
    assert gather.execution.token_work.charged_lookups.value == 3
    assert gather.execution.memory.random_row_cache_line_bytes.value == 384
    assert engram_lookup_traffic(64, (1, 1, 2), no_dedup=False, cache_line_bytes=128) == (2, 256)
    cpu_runtime = Software(engram_cpu_offload=True)
    table = stage_parameter_placement_table(model, ParallelSpec(dp=8), 8, runtime=Slot.of(cpu_runtime))
    host_entries = [entry for entry in table.entries if entry.tier == "host_ddr"]
    assert len(host_entries) == 8
    assert {entry.backing_alloc_id for entry in host_entries} == {engram_table_parameter_id(0)}
    assert table.host_ddr_bytes_total() == host_entries[0].backing_extent_bytes == 64 * 32 * 2


def test_feedforward_has_no_vendor_route_config_reads() -> None:
    for module in (feedforward, ffn_moe):
        module_path = module.__file__
        assert module_path is not None
        source = Path(module_path).read_text(encoding="utf-8")
        assert "additional_config" not in source
        assert "vllm_ascend" not in source


def test_policy_expert_sharding_does_not_double_shard_by_ep() -> None:
    from mindie_agent.sim.catalog.weight_terms import WeightTerm, placed_weight_shape
    from mindie_agent.sim.ir.linear_sharding import (
        AxisPartition,
        ParameterNodeSelector,
        ParameterShardingRule,
        PerLinearShardingPolicy,
        WidthExpr,
    )
    from mindie_agent.sim.schema.parallel import ParallelSpec

    term = WeightTerm(
        "expert_gate_up", 4096, 2048, "routed_expert", "expert_gate_up",
        count=64, parameter_instance="l0",
    )
    sel = ParameterNodeSelector("moe.expert.gate_up", scope="body", param_kind="grouped_linear")
    ep_policy = PerLinearShardingPolicy(
        rules=(
            ParameterShardingRule(
                selector=sel,
                weight_partitions=(
                    AxisPartition(
                        dim=Slot.of(2), tensor_dim="expert", mesh_axis="ep",
                        shard_width=WidthExpr(kind="axis", axis=Slot.of("ep")),
                    ),
                ),
                require_exact_divisibility=True,
            ),
        )
    )
    rep_policy = PerLinearShardingPolicy(
        rules=(
            ParameterShardingRule(
                selector=sel,
                weight_partitions=(
                    AxisPartition(
                        dim=Slot.of(2), tensor_dim="expert", mesh_axis="replicated",
                        shard_width=1,
                    ),
                ),
            ),
        )
    )
    assert placed_weight_shape(term, ParallelSpec(tp=1, ep=8), 8, policy=Slot.of(ep_policy)) == (4096, 2048, 8)
    assert placed_weight_shape(term, ParallelSpec(tp=1, ep=16), 16, policy=Slot.of(ep_policy)) == (4096, 2048, 4)
    assert placed_weight_shape(term, ParallelSpec(tp=1, ep=8), 8, policy=Slot.of(rep_policy)) == (4096, 2048, 64)
