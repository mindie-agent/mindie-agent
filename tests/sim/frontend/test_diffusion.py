# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end tests for the independent L5 DiT & Multimodal Vision frontend domain.

Covers DiT single-card (dual/single stream + 3D RoPE + AdaLN-Zero + patchify/unpatchify),
Ulysses SP (AllToAll), Ring SP (Ring AllGather), CFG 2x batch geometry & CFG parallel,
Wan/Flux Cross-Attention + multi-stage timestep scheduling (`high_noise`/`low_noise`,
`step_cache`, `teacache`) + sparse block attention, standalone Multimodal Vision Encoders
(ViT / Vision Tower / PatchMerge / Projector), detached `FrontendExplainTrace` +
`EMPTY_PROVENANCE` purity, independent `ir/conservation.py` admission, and real
`CanonicalOriginSpine` + `prediction/runtime/Engine` replay.
"""
from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend.diffusion import (
    build_diffusion_graph,
    compile_diffusion_step,
    plan_denoiser_schedule,
    resolve_vision_geometry,
)
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import AuxiliaryModelSemantics, RotaryPositionalSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve.deployment import Deployment, resolve_deployment
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec.requests import DenoiseRequest, PrefillRequest


def _flat_nodes(nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]) -> tuple[LogicalOpNode, ...]:
    return tuple(node for _, rank_nodes in nodes_by_rank for node in rank_nodes)


def _make_dit_step(
    *,
    num_devices: int = 1,
    tp: int = 1,
    pcp: int = 1,
    dual_layers: int = 2,
    single_layers: int = 2,
    latent_tokens: int = 256,
    cfg_scale_factor: int = 2,
    step_index: int = 0,
    total_steps: int = 20,
    providers: frozenset[str] = frozenset(),
    diffusion_options: tuple[tuple[str, str], ...] = (),
) -> tuple[ResolvedStep, Deployment]:
    total_layers = dual_layers + single_layers
    spec = sim.SimulationSpec(
        model="hunyuan-video-dit",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=num_devices),
        parallel=sim.ParallelSpec(tp=tp, pcp=pcp),
        env=sim.RuntimeEnv(installed_providers=providers) if providers else sim.RuntimeEnv(),
        expert=sim.ExpertOverrides(layers=total_layers, diffusion_options=diffusion_options),
    )
    scenario = sim.resolve_scenario(spec)
    step = sim.resolve_step(
        scenario,
        DenoiseRequest(
            bs=1,
            latent_tokens=latent_tokens,
            step_index=step_index,
            total_steps=total_steps,
            cfg_scale_factor=cfg_scale_factor,
        ),
    )
    deployment = resolve_deployment(step.scenario)
    dit = deployment.contract.model.lowering_hints.dit_config.value
    scoped_dit = replace(dit, double_stream_layers=dual_layers, single_stream_layers=single_layers)
    scoped_model = replace(
        deployment.contract.model,
        lowering_hints=replace(deployment.contract.model.lowering_hints, dit_config=Slot.of(scoped_dit)),
    )
    cleared_adm = replace(
        deployment.runtime.admission,
        model_checkpoint_fingerprint="",
        effective_quant_class="",
    )
    scoped_bridge = replace(
        deployment,
        contract=replace(deployment.contract, model=scoped_model),
        runtime=replace(deployment.runtime, admission=cleared_adm),
    )
    return step, scoped_bridge


def _make_vision_step(
    model_name: str,
    *,
    num_devices: int = 1,
    tp: int = 1,
    prompt_len: int = 64,
    quant: str | None = None,
) -> tuple[ResolvedStep, Deployment]:
    spec = sim.SimulationSpec(
        model=model_name,
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=num_devices),
        parallel=sim.ParallelSpec(tp=tp),
        opt=sim.OptimizationSpec(quant=quant) if quant is not None else sim.OptimizationSpec(),
    )
    scenario = sim.resolve_scenario(spec)
    step = sim.resolve_step(scenario, PrefillRequest(bs=1, prompt_len=prompt_len))
    return step, resolve_deployment(step.scenario)


def test_dit_single_card_mmdit_e2e_and_conservation() -> None:
    """MMDiT dual+single stream passes independent conservation and real Engine replay with 0 KV cache."""
    step, deployment = _make_dit_step(dual_layers=2, single_layers=2, latent_tokens=256, cfg_scale_factor=2)
    built = build_diffusion_graph(step, deployment, resolve_step_request(step))
    assert built.kv_pool_num_blocks == 0
    nodes = _flat_nodes(built.nodes_by_rank)
    op_ids = {n.op_id for n in nodes}
    assert "dit.patchify" in op_ids
    assert "dit.text_embed" in op_ids
    assert "dit.l0.dual.image.adaln_attention" in op_ids
    assert "dit.l0.dual.rope_3d" in op_ids
    assert "dit.l2.adaln_attention" in op_ids
    assert "dit.final.adaln_projection" in op_ids
    assert "dit.noise_prediction" in op_ids
    assert "dit.cfg_guidance" in op_ids

    adaln_nodes = [
        n for n in nodes
        if n.semantics.present and isinstance(n.semantics.value, AuxiliaryModelSemantics)
        and n.semantics.value.aux_kind == "dit_adaln"
    ]
    assert len(adaln_nodes) >= 7
    rope_nodes = [
        n for n in nodes
        if n.semantics.present and isinstance(n.semantics.value, RotaryPositionalSemantics)
        and n.semantics.value.rope_variant == "mrope_3d"
    ]
    assert len(rope_nodes) == 4

    compiled = compile_diffusion_step(step, deployment, evaluate=True)
    assert compiled.source_ledger.state_transitions == ()
    assert compiled.evaluated_origin.present
    assert compiled.span_ns > 0
    assert len(compiled.realized_execution_sha256) == 64
    kernel_count = sum(len(ks) for _, ks in compiled.physical_plan.kernels_by_rank)
    assert kernel_count > 40

    # Deterministic execution digest across identical replays.
    compiled_again = compile_diffusion_step(step, deployment, evaluate=False)
    assert compiled_again.realized_execution_sha256 == compiled.realized_execution_sha256


def test_dit_ulysses_sp_and_ring_sp_collectives_e2e() -> None:
    """Ulysses SP (AllToAll) and Ring SP (Ring AllGather) lower and execute end-to-end on real Engine."""
    step_1d, br_1d = _make_dit_step(
        num_devices=1,
        pcp=1,
        dual_layers=2,
        single_layers=2,
        latent_tokens=384,
        providers=frozenset({"mindie_sd"}),
    )
    base = compile_diffusion_step(step_1d, br_1d, evaluate=True)

    step_uly, br_uly = _make_dit_step(
        num_devices=2,
        pcp=2,
        dual_layers=2,
        single_layers=2,
        latent_tokens=384,
        providers=frozenset({"mindie_sd"}),
        diffusion_options=(("ulysses_degree", "2"),),
    )
    uly = compile_diffusion_step(step_uly, br_uly, evaluate=True)
    uly_nodes = _flat_nodes(uly.build_result.nodes_by_rank)
    uly_a2a = [n for n in uly_nodes if n.sharding.collective == Slot.of("alltoall")]
    assert len(uly_a2a) == 8  # 4 layers * (ulysses_qkv + ulysses_output)
    assert all(n.sharding.group_axis == Slot.of(AxisName("ulysses")) for n in uly_a2a)
    assert any(n.op_id == "dit.sp_unpatchify_gather" and n.sharding.collective == Slot.of("allgather") for n in uly_nodes)
    assert any(n.op_id == "dit.l0.dual.qk_norm_rope" for n in uly_nodes)
    assert uly.span_ns > 0
    assert uly.span_ns < base.span_ns

    step_ring, br_ring = _make_dit_step(
        num_devices=2,
        pcp=2,
        dual_layers=2,
        single_layers=2,
        latent_tokens=384,
        providers=frozenset({"mindie_sd"}),
        diffusion_options=(("ring_degree", "2"),),
    )
    ring = compile_diffusion_step(step_ring, br_ring, evaluate=True)
    ring_nodes = _flat_nodes(ring.build_result.nodes_by_rank)
    ring_kv = [n for n in ring_nodes if n.op_id.endswith((".ring_key", ".ring_value"))]
    assert len(ring_kv) == 8
    for comm in ring_kv:
        assert comm.sharding.collective == Slot.of("allgather")
        proto = comm.execution.transport.value.collective.value.protocol.value
        assert proto.algorithm == "ring"
    assert ring.span_ns > 0
    assert ring.span_ns < base.span_ns


def test_dit_cfg_2x_batch_geometry_and_cfg_parallel_e2e() -> None:
    """CFG=2 doubles active batch geometry and span vs CFG=1; CFG-parallel=2 shards across ranks."""
    step_cfg1, br_cfg1 = _make_dit_step(dual_layers=1, single_layers=1, latent_tokens=256, cfg_scale_factor=1)
    step_cfg2, br_cfg2 = _make_dit_step(dual_layers=1, single_layers=1, latent_tokens=256, cfg_scale_factor=2)
    plan1 = plan_denoiser_schedule(step_cfg1, br_cfg1)
    plan2 = plan_denoiser_schedule(step_cfg2, br_cfg2)
    assert plan1.local_batch == 1
    assert plan2.local_batch == 2

    res1 = compile_diffusion_step(step_cfg1, br_cfg1, evaluate=True)
    res2 = compile_diffusion_step(step_cfg2, br_cfg2, evaluate=True)
    ops1 = {n.op_id for n in _flat_nodes(res1.build_result.nodes_by_rank)}
    ops2 = {n.op_id: n for n in _flat_nodes(res2.build_result.nodes_by_rank)}
    assert "dit.cfg_guidance" not in ops1
    assert "dit.cfg_guidance" in ops2
    assert ops2["dit.cfg_guidance"].is_component_exit is True
    assert ops2["dit.patchify"].ports.tensor_outputs[0].shape.value[0] == 512
    assert res2.span_ns > res1.span_ns

    step_cfgp, br_cfgp = _make_dit_step(
        num_devices=2,
        pcp=2,
        dual_layers=1,
        single_layers=1,
        latent_tokens=256,
        cfg_scale_factor=2,
        diffusion_options=(("cfg_parallel", "2"), ("cfg_branches", "2")),
    )
    res_cfgp = compile_diffusion_step(step_cfgp, br_cfgp, evaluate=True)
    cfgp_ops = {n.op_id: n for n in _flat_nodes(res_cfgp.build_result.nodes_by_rank)}
    assert "dit.cfg_gather" in cfgp_ops
    assert cfgp_ops["dit.cfg_gather"].sharding.group_axis == Slot.of(AxisName("cfg"))
    assert cfgp_ops["dit.cfg_gather"].sharding.collective == Slot.of("allgather")
    assert cfgp_ops["dit.patchify"].ports.tensor_outputs[0].shape.value[0] == 256
    assert res_cfgp.span_ns > 0
    assert res_cfgp.span_ns < res2.span_ns


@pytest.mark.parametrize("cfg", [1, 2])
def test_dit_dp_replicates_implicit_request_once_and_publishes_only_noise(cfg: int) -> None:
    spec = sim.SimulationSpec(
        model="hunyuan-video-dit",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(dp=2),
        expert=sim.ExpertOverrides(layers=1),
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), DenoiseRequest(bs=2, latent_tokens=128, cfg_scale_factor=cfg))
    compiled = compile_diffusion_step(step)
    assert len(compiled.build_result.nodes_by_rank) == 2
    for replica, nodes in compiled.build_result.nodes_by_rank:
        assert len(dict(step.requests_by_replica)[replica]) == 2 * cfg
        assert nodes[0].logical_outputs[0].shape[0] == 2 * cfg * 128
        (noise,) = (node for node in nodes if node.is_component_exit)
        assert noise.logical_outputs[0].shape[0] == 2 * 128


def test_dit_cross_attention_multistage_schedule_and_sparse_e2e() -> None:
    """Single-stream Wan Cross-Attention, high/low-noise switching, step/TeaCache, and sparse attention."""
    step_wan, br_wan = _make_dit_step(
        dual_layers=0,
        single_layers=2,
        latent_tokens=256,
        step_index=12,
        total_steps=20,
        cfg_scale_factor=2,
        providers=frozenset({"mindie_sd"}),
        diffusion_options=(
            ("cross_attention", "true"),
            ("wan22_weight_switch_step", "10"),
            ("dit_cache_method", "step_cache"),
            ("step_cache_warmup", "2"),
            ("step_cache_interval", "2"),
            ("sparse_attention_op", "block_sparse"),
            ("block_size", "64"),
            ("sparse_keep_blocks", "1"),
        ),
    )
    plan = plan_denoiser_schedule(step_wan, br_wan)
    assert plan.cross_attention is True
    assert plan.active_weight_set == "low_noise"
    assert len(plan.stages) == 2
    assert plan.stages[0].weight_set == "high_noise"
    assert plan.stages[0].computed_steps == (0, 1, 2, 4, 6, 8, 9)
    assert plan.stages[1].weight_set == "low_noise"
    assert plan.stages[1].computed_steps == (10, 11, 12, 14, 16, 18, 19)

    compiled_sparse = compile_diffusion_step(step_wan, br_wan, evaluate=True)
    nodes = _flat_nodes(compiled_sparse.build_result.nodes_by_rank)
    xattn_nodes = [n for n in nodes if n.op_id.endswith(".cross_attention")]
    assert len(xattn_nodes) == 2
    attn0 = next(n for n in nodes if n.op_id == "dit.l0.attention.0")
    assert attn0.execution.attention.local_pairs == Slot.of(2 * 256 * 64)
    assert compiled_sparse.span_ns > 0

    # TeaCache schedule with explicit rescaled rel-L1 distances.
    step_tea, br_tea = _make_dit_step(
        dual_layers=1,
        single_layers=1,
        latent_tokens=128,
        step_index=3,
        total_steps=6,
        diffusion_options=(
            ("dit_cache_method", "teacache"),
            ("teacache_warmup_steps", "2"),
            ("teacache_rel_l1_thresh", "0.2"),
        ),
    )
    tea_plan = plan_denoiser_schedule(step_tea, br_tea, teacache_distances=(0.05, 0.12, 0.11, 0.08, 0.25))
    assert tea_plan.computed_steps == (0, 1, 3, 5)


@pytest.mark.parametrize(
    ("model_name", "expected_proj_op", "expected_tpool", "quant"),
    [
        ("qwen2.5-vl-72b", "merger", False, None),
        ("qwen3.5-27b", "merger", False, None),
        ("kimi-k2.5", "merger", True, "bf16"),
        ("kimi-k3", "projector_w0", True, None),
    ],
)
def test_vision_encoder_multimodal_architectures_e2e(
    model_name: str,
    expected_proj_op: str,
    expected_tpool: bool,
    quant: str | None,
) -> None:
    """Standalone Vision Encoder architectures pass ir/conservation.py and real Engine replay."""
    step, deployment = _make_vision_step(model_name, prompt_len=64, quant=quant)
    geom = resolve_vision_geometry(step, deployment, resolve_step_request(step))
    assert geom.uses_tpool is expected_tpool
    assert geom.patch_tokens >= 64
    assert geom.text_positions > 0

    compiled = compile_diffusion_step(step, deployment, evaluate=True)
    assert compiled.build_result.kv_pool_num_blocks == 0
    assert compiled.source_ledger.state_transitions == ()
    op_ids = {n.op_id for n in _flat_nodes(compiled.build_result.nodes_by_rank)}
    assert "vision_patch" in op_ids
    assert "s0.l0.vision_attn" in op_ids
    assert "vision_patch_merge" in op_ids
    assert expected_proj_op in op_ids
    assert "image_newline" in op_ids
    assert compiled.evaluated_origin.present
    assert compiled.span_ns > 0


def test_vision_encoder_explicit_grid_thw_and_tp2_e2e() -> None:
    """Explicit image_grid_thw geometry and vision TP=2 sharding execute cleanly end-to-end."""
    step, deployment = _make_vision_step("qwen2.5-vl-72b", num_devices=2, tp=2, prompt_len=64)
    geom = resolve_vision_geometry(step, deployment, resolve_step_request(step), image_grid_thw=((1, 16, 16),))
    assert geom.patch_tokens == 256
    assert geom.text_positions == 64
    assert geom.vision_tp == 2
    assert geom.grid_thw == ((1, 16, 16),)

    compiled = compile_diffusion_step(step, deployment, image_grid_thw=((1, 16, 16),), evaluate=True)
    nodes = _flat_nodes(compiled.build_result.nodes_by_rank)
    assert any(n.op_id == "s0.l0.vision_wo_allreduce" for n in nodes)
    assert any(n.op_id == "merger_allreduce" for n in nodes)
    assert compiled.span_ns > 0


def test_detached_explain_trace_provenance_purity_and_error_guards() -> None:
    """All LogicalOpNodes keep EMPTY_PROVENANCE; explain trace holds full causality; invalid specs fail explicitly."""
    dit_step, dit_bridge = _make_dit_step(num_devices=2, pcp=2, dual_layers=1, single_layers=1, diffusion_options=(("ulysses_degree", "2"),))
    dit_res = build_diffusion_graph(dit_step, dit_bridge, resolve_step_request(dit_step))
    assert all(n.provenance == EMPTY_PROVENANCE for n in _flat_nodes(dit_res.nodes_by_rank))
    dit_node_ids = {n.node_id for n in dit_res.explain_trace.nodes}
    assert "spec:diffusion.cfg" in dit_node_ids
    assert "policy:dit_parallel" in dit_node_ids
    assert "op:dit.patchify" in dit_node_ids
    assert "op:dit.cfg_guidance" in dit_node_ids
    assert any(link.relation == "emits_ulysses_exchange" for link in dit_res.explain_trace.links)

    vis_step, vis_bridge = _make_vision_step("qwen2.5-vl-72b")
    vis_res = build_diffusion_graph(vis_step, vis_bridge, resolve_step_request(vis_step))
    assert all(n.provenance == EMPTY_PROVENANCE for n in _flat_nodes(vis_res.nodes_by_rank))
    vis_node_ids = {n.node_id for n in vis_res.explain_trace.nodes}
    assert "spec:vision.geometry" in vis_node_ids
    assert "policy:vision_domain" in vis_node_ids
    assert "op:vision_patch" in vis_node_ids
    assert "op:vision_patch_merge" in vis_node_ids

    # Text-only LLM without DiT or Vision config is explicitly rejected.
    llm_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1),
    )
    llm_step = sim.resolve_step(sim.resolve_scenario(llm_spec), PrefillRequest(bs=1, prompt_len=64))
    with pytest.raises(ModelingError, match="diffusion_frontend_requires_dit_or_vision_model"):
        build_diffusion_graph(llm_step, resolve_deployment(llm_step.scenario), resolve_step_request(llm_step))

    # Mismatched ulysses * ring * cfg_parallel vs pcp raises an explicit ModelingError.
    bad_step, bad_bridge = _make_dit_step(num_devices=2, pcp=2, diffusion_options=(("ulysses_degree", "1"),))
    with pytest.raises(ModelingError, match="dit_pcp_requires_ulysses_times_ring_times_cfg"):
        plan_denoiser_schedule(bad_step, bad_bridge)
