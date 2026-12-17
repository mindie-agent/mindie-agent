# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static HunyuanVideo DiT physics guards using the clean-sheet diffusion APIs."""
from __future__ import annotations

import json
from dataclasses import replace
from math import isfinite
from time import perf_counter

import pytest
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.weights import stage_weight_bytes, stage_weight_decomposition
from mindie_agent.sim.frontend.diffusion import plan_denoiser_schedule
from mindie_agent.sim.ir.op_semantics import AuxiliaryModelSemantics, RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CONFIG_DIR, build_model_spec
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from tests.subgraph_guards._helpers import (
    SKU_A2,
    SKU_A3_9362,
    SKU_A3_9382,
    SKU_A5_DT,
    SKU_A5_PR,
    DenoiseRequest,
    assert_conserved_report,
    build_clean_graph,
    build_spec,
    compile_clean_step,
    evaluate_clean_modeling,
    flat_kernels,
    rank_nodes,
    resolve_contracts,
)

MODEL = "hunyuan-video-dit"
STACKS = ("diffusion_native", "ideal_target")
SKUS = (
    ("Ascend910_9362", SKU_A3_9362, "A3"),
    ("Ascend910_9382", SKU_A3_9382, "A3"),
    ("Ascend950DT", SKU_A5_DT, "A5"),
    ("Ascend950PR", SKU_A5_PR, "A5"),
    ("Ascend910B4", SKU_A2, "A2"),
)
IMAGE, TEXT, HIDDEN, HEADS, DIM, INNER = 512, 256, 3072, 24, 128, 12288


def _dit_spec(
    profile: str,
    stack: str = "diffusion_native",
    quant: str = "bf16",
    *,
    tp: int = 1,
    dp: int = 1,
    pcp: int = 1,
    layers: int | None = None,
    options: tuple[tuple[str, str], ...] = (),
):
    return build_spec(
        MODEL,
        profile,
        stack=stack,
        quant=quant,
        tp=tp,
        dp=dp,
        pcp=pcp,
        layers=layers,
        prompt_tokens=IMAGE,
        output_tokens=1,
        concurrency=1,
        diffusion_options=options if options else None,
    )


def test_a8_stack_domain_and_zero_kv() -> None:
    for sku, profile, arch in SKUS:
        for stack in STACKS:
            spec = _dit_spec(profile, stack, layers=4)
            contracts = resolve_contracts(spec)
            case = contracts.case
            assert (case.machine.sku, case.machine.arch_family) == (profile, arch), sku
            if stack == "diffusion_native":
                assert (
                    contracts.scenario_contract.workload_domain,
                    contracts.scenario_contract.work_unit_kind,
                ) == ("diffusion", "denoise_timestep"), sku
            else:
                assert case.model.lowering_hints.dit_config.present, sku
            assert (
                contracts.quant_plan.kv_cache_abi,
                contracts.quant_plan.index_cache_abi,
                contracts.quant_plan.recurrent_state_abi,
            ) == ((), (), ()), sku
            assert all(
                p.noncausal_attention and p.cache_kind == "none" and not p.owns_long_kv
                for p in case.model.layer_plans
            ), (sku, stack)
            built = build_clean_graph(spec, DenoiseRequest(bs=1, latent_tokens=IMAGE))
            assert built.kv_pool_num_blocks == 0
            nodes = rank_nodes(built.nodes_by_rank, 0)
            assert all(n.op_id.startswith("dit.") for n in nodes), (sku, stack)
            assert not {
                "cache_store", "kv_cache_write", "embedding", "lm_head", "swiglu",
                "sampling", "token_commit", "indexer", "grouped_gemm",
            } & {n.semantic_kind for n in nodes}, (sku, stack)


def test_a8_dit_config_is_structural() -> None:
    path = CONFIG_DIR / ARCHITECTURE_PRESET_CATALOG[MODEL]
    config = json.loads(path.read_text(encoding="utf-8"))
    renamed = build_model_spec("renamed_denoiser", {**config, "model_type": "renamed_denoiser"})
    assert renamed.coverage.status == "complete"
    assert renamed.lowering_hints.dit_config.present
    dit = renamed.lowering_hints.dit_config.value
    assert (dit.double_stream_layers, dit.single_stream_layers) == (20, 40)
    assert all(plan.noncausal_attention and plan.cache_kind == "none" for plan in renamed.layer_plans)
    incomplete = build_model_spec(MODEL, {**config, "dit_config": {"infer_steps": 50}})
    assert not incomplete.lowering_hints.dit_config.present
    assert "custom_submodule:dit_config" in incomplete.coverage.unmodeled_features


def test_a8_dual_single_stream_geometry_and_full_attention() -> None:
    for sku, profile, _ in SKUS:
        for stack in STACKS:
            full_case = resolve_contracts(_dit_spec(profile, stack)).case
            model = full_case.model
            assert (
                model.layers, model.hidden_size, model.num_heads, model.head_dim, model.intermediate_size,
            ) == (60, HIDDEN, HEADS, DIM, INNER), (sku, stack)
            built = build_clean_graph(_dit_spec(profile, stack, layers=22), DenoiseRequest(bs=1, latent_tokens=IMAGE))
            nodes = rank_nodes(built.nodes_by_rank, 0)
            attn_nodes = [n for n in nodes if n.semantic_kind == "attention"]
            assert len(attn_nodes) == 22, (sku, stack)
            rope_nodes = [
                n for n in nodes
                if n.semantics.present and isinstance(n.semantics.value, RotaryPositionalSemantics)
            ]
            assert len(rope_nodes) == 22
            assert all(n.semantics.value.rope_variant == "mrope_3d" for n in rope_nodes)  # type: ignore[union-attr]
            adaln_nodes = [
                n for n in nodes
                if n.semantics.present and isinstance(n.semantics.value, AuxiliaryModelSemantics)
                and n.semantics.value.aux_kind == "dit_adaln"
            ]
            assert len(adaln_nodes) >= 22


@pytest.mark.parametrize("quant", ("bf16", "w8a8", "mxfp8"))
@pytest.mark.parametrize("tp", (1, 2))
def test_a8_resident_weights_match_denoiser_matrices(quant: str, tp: int) -> None:
    case = resolve_contracts(_dit_spec(SKU_A5_DT, "diffusion_native", quant, tp=tp)).case
    if quant == "w8a8":
        w8a8_q = QuantSpec(
            name="w8a8",
            weight_format="int8",
            activation_format="int8",
            expert_weight_format="int8",
            scale_format="fp32",
        )
        case = replace(case, model=replace(case.model, quant=Slot.of(w8a8_q)))
    parallel = case.runtime.parallel
    stage, = stage_weight_bytes(case.model, parallel)
    resident, = Memory(case).to_dict()["weights_bytes_per_stage_rank"]
    decomposition, = stage_weight_decomposition(case.model, parallel)

    elements = (960 // tp + 362) * HIDDEN**2 + 64 * HIDDEN
    payload = elements * (2 if quant == "bf16" else 1)
    sharded_channels = (3 * HIDDEN + INNER) // tp
    channels = 40 * (8 * HIDDEN + sharded_channels) + 40 * (4 * HIDDEN + sharded_channels) + 2 * HIDDEN + 64
    metadata = {"bf16": 0, "w8a8": 8 * channels, "mxfp8": elements // 32}[quant]
    assert stage == resident == payload + metadata
    assert decomposition == {
        "total_bytes": stage,
        "payload_bytes": payload,
        "quant_metadata_bytes": metadata,
    }


def test_a8_ulysses_and_ring_conserve_rank_traffic() -> None:
    for ulysses, ring in ((2, 1), (4, 1), (1, 2), (2, 2)):
        pcp = ulysses * ring
        spec = _dit_spec(
            SKU_A5_DT, "diffusion_native", pcp=pcp, layers=4,
            options=(("ulysses_degree", str(ulysses)), ("ring_degree", str(ring))),
        )
        compiled = compile_clean_step(spec, DenoiseRequest(bs=1, latent_tokens=IMAGE), evaluate=True)
        assert compiled.span_ns > 0
        nodes = rank_nodes(compiled.verified_program.graph.nodes_by_rank, 0)
        if ulysses > 1:
            assert any(n.semantic_kind == "alltoall" for n in nodes), (ulysses, ring)
        if ring > 1:
            assert any(n.semantic_kind in {"allgather", "p2p_send_recv"} for n in nodes), (ulysses, ring)


def test_a8_ulysses_collectives_price_end_to_end() -> None:
    configurations = (
        (1, 1, 2, 1),
        (1, 1, 4, 1),
        (1, 1, 2, 2),
        (2, 1, 2, 1),
        (2, 2, 2, 1),
    )
    for profile in (SKU_A5_DT, SKU_A5_PR):
        for dp, tp, ulysses, ring in configurations:
            spec = _dit_spec(
                profile, "diffusion_native", dp=dp, tp=tp, pcp=ulysses * ring, layers=2,
                options=(("ulysses_degree", str(ulysses)), ("ring_degree", str(ring))),
            )
            compiled, receipt, report = evaluate_clean_modeling(spec, DenoiseRequest(bs=dp, latent_tokens=IMAGE))
            assert isfinite(compiled.span_ms) and report.t_sim_ns > 0
            assert_conserved_report(receipt, report)


def test_a8_cfg_dp_and_tp_keep_independent_axes() -> None:
    base_spec = _dit_spec(SKU_A5_DT, "ideal_target", layers=4)
    base_nodes = rank_nodes(build_clean_graph(base_spec, DenoiseRequest(bs=1, latent_tokens=IMAGE, cfg_scale_factor=2)).nodes_by_rank, 0)
    assert any(n.op_id == "dit.cfg_guidance" for n in base_nodes)

    cfg_spec = _dit_spec(SKU_A5_DT, "ideal_target", pcp=2, layers=4, options=(("cfg_parallel", "2"),))
    cfg_nodes = rank_nodes(build_clean_graph(cfg_spec, DenoiseRequest(bs=1, latent_tokens=IMAGE, cfg_scale_factor=2)).nodes_by_rank, 0)
    assert any(n.semantic_kind == "allgather" for n in cfg_nodes)

    dp_spec = _dit_spec(SKU_A5_DT, "ideal_target", dp=2, layers=4)
    dp_built = build_clean_graph(dp_spec, DenoiseRequest(bs=2, latent_tokens=IMAGE))
    assert len(dp_built.nodes_by_rank) == 2

    tp_spec = _dit_spec(SKU_A5_DT, "ideal_target", tp=2, dp=2, layers=4)
    tp_built = build_clean_graph(tp_spec, DenoiseRequest(bs=2, latent_tokens=IMAGE))
    assert len(tp_built.nodes_by_rank) == 2
    assert any(n.semantic_kind == "allreduce" for n in rank_nodes(tp_built.nodes_by_rank, 0))


def test_a8_shipping_abi_and_precision_on_every_profile() -> None:
    registry = default_abi_registry()
    for sku, profile, arch in SKUS:
        if arch != "A5":
            with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"):
                resolve_contracts(_dit_spec(profile, "diffusion_native", "mxfp8"))
        else:
            overlay = load_tilelang_calibration("npu_arch_3510")
            assert overlay.arch_preset == "npu_arch_3510" and overlay.eta_cube_bf16_fixpipe > 0, sku
        for quant in (("bf16", "w8a8", "mxfp8") if arch == "A5" else ("bf16", "w8a8")):
            compiled = compile_clean_step(
                _dit_spec(profile, "diffusion_native", quant, layers=2),
                DenoiseRequest(bs=1, latent_tokens=IMAGE),
                evaluate=True,
            )
            assert compiled.span_ns > 0
            kernels = flat_kernels(compiled.physical_plan)
            assert kernels and all(k.abi_binding.aclnn_symbol for k in kernels)
            assert registry.get_snapshot(arch).entries


def test_a8_teacache_sparse_and_denoise_step_cost() -> None:
    cache_opts = (
        ("dit_cache_method", "teacache"),
        ("teacache_rel_l1_thresh", "0.07"),
        ("teacache_warmup_steps", "2"),
    )
    sparse_opts = (
        ("sparse_attention_method", "block_sparse"),
        ("sparse_attention_block_size", "128"),
        ("sparse_attention_keep_blocks", "3"),
    )
    for sku, profile, _ in SKUS:
        base_spec = _dit_spec(profile, "diffusion_native", layers=2)
        base_res = compile_clean_step(base_spec, DenoiseRequest(bs=1, latent_tokens=IMAGE), evaluate=True)
        assert isfinite(base_res.span_ms) and base_res.span_ms > 0, sku

        base_sched = plan_denoiser_schedule(base_res.build_result.step, base_res.build_result.deployment)
        assert base_sched.infer_steps >= 1

        cache_res = compile_clean_step(
            _dit_spec(profile, "diffusion_native", layers=2, options=cache_opts),
            DenoiseRequest(bs=1, latent_tokens=IMAGE),
            evaluate=True,
        )
        assert cache_res.span_ns > 0, sku

        sp_res = compile_clean_step(
            _dit_spec(profile, "diffusion_native", layers=2, options=sparse_opts),
            DenoiseRequest(bs=1, latent_tokens=IMAGE),
            evaluate=True,
        )
        assert sp_res.span_ns > 0, sku


def test_a8_ideal_target_4096_token_cost_regression() -> None:
    spec = _dit_spec(SKU_A5_DT, "ideal_target", layers=4)
    start = perf_counter()
    compiled, receipt, report = evaluate_clean_modeling(spec, DenoiseRequest(bs=1, latent_tokens=4096))
    elapsed = perf_counter() - start
    assert elapsed < 10.0, f"A8 ideal-target lowering and costing took {elapsed:.2f}s"
    assert compiled.span_ns > 0
    assert_conserved_report(receipt, report)
