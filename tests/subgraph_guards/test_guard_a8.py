# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static HunyuanVideo DiT physics guards using the production simulation APIs."""

import json
from collections import Counter
from functools import lru_cache
from math import isclose, isfinite
from time import perf_counter

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.weights import stage_weight_bytes, stage_weight_decomposition
from mindie_agent.sim.compose import resolve_case_contracts
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CONFIG_DIR, build_model_spec
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.primitives import load_tilelang_calibration
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

MODEL = "hunyuan-video-dit"
STACKS = ("diffusion-native", "ideal-target")
SKUS = (
    ("Ascend910_9362", "Ascend910_9362", "A3"),
    ("Ascend910_9382", "Ascend910_9382", "A3"),
    ("Ascend950DT", "Ascend950DT_9582", "A5"),
    ("Ascend950DT_tilelang", "Ascend950DT_9582", "A5"),
    ("Ascend950PR", "Ascend950PR_9579", "A5"),
    ("Ascend910B4/Ascend910B4-1", "Ascend910B4-1", "A2"),
)
IMAGE, TEXT, HIDDEN, HEADS, DIM, INNER = 512, 256, 3072, 24, 128, 12288
SEQ = IMAGE + TEXT
PHASE = "denoise_step"


@lru_cache
def _case(profile, stack, quant="bf16", *, tp=1, dp=1, options=()):
    return sim.parse_case(sim.compose_case(
        MODEL, profile, runtime_stack=stack, quant=quant, tp=tp, dp=dp,
        prompt_tokens=IMAGE, output_tokens=1, concurrency=1, diffusion_options=dict(options),
    ))


def _ops(case, **geometry):
    return sim.target_operators(case, phase=PHASE, tokens=IMAGE, scope="body", **geometry)


def _matrix_weights(ops):
    return sum(op.quant.packed_weight_bytes.value for op in ops if op.family == "gemm")


def _attention_flops(ops):
    return sum(op.flops for op in ops if op.family == "attention")


def _assert_modeling_error(prefix, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except sim.ModelingError as error:
        assert str(error).startswith(prefix), f"Expected {prefix}, received {error}"
    else:
        raise AssertionError(f"{operation.__name__} should raise {prefix}")


def test_a8_stack_domain_and_zero_kv():
    for sku, profile, arch in SKUS:
        for spelling in ("vllm-ascend", "vllm_ascend"):
            _assert_modeling_error("stack_domain_mismatch:", sim.compose_case, MODEL, profile,
                                   runtime_stack=spelling)
        for stack in STACKS:
            case = _case(profile, stack)
            scenario, quant, lowering = resolve_case_contracts(case)
            assert (case.machine.sku, case.machine.arch_family) == (profile, arch), sku
            assert (scenario.workload_domain, scenario.work_unit_kind) == ("diffusion", "denoise_timestep"), sku
            assert (quant.kv_cache_abi, quant.index_cache_abi, quant.recurrent_state_abi) == ((), (), ()), sku
            assert lowering.scheduling.speculative_proposal_count == 0, sku
            assert all(p.noncausal_attention and p.cache_kind == "none" and not p.owns_long_kv
                       for p in case.model.layer_plans), f"{sku} {stack} allocated sequence state"
            for phase in ("prefill", "decode"):
                _assert_modeling_error("diffusion_requires_denoise_step_without_context:",
                                       sim.target_graphs, case, phase=phase, tokens=IMAGE)
            ops = _ops(case)
            assert all(op.phase == PHASE and op.op_id.startswith("dit.") for op in ops), (sku, stack)
            assert not {"cache_store", "kv_cache_write", "embedding", "lm_head", "swiglu",
                        "sampling", "token_commit", "indexer", "grouped_gemm"} & {op.family for op in ops}, (sku, stack)


def test_a8_dit_config_is_structural():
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


def test_a8_dual_single_stream_geometry_and_full_attention():
    dual_weights = 36 * HIDDEN**2 * 2
    single_weights = 15 * HIDDEN**2 * 2
    for sku, profile, _ in SKUS:
        for stack in STACKS:
            case = _case(profile, stack)
            model = case.model
            assert (model.layers, model.hidden_size, model.num_heads, model.head_dim,
                    model.intermediate_size) == (60, HIDDEN, HEADS, DIM, INNER), (sku, stack)
            ops = _ops(case)
            scores = [op for op in ops if op.family == "attention"]
            assert [op.layer for op in scores] == list(range(60)), f"{sku} {stack} missing joint attention layers"
            assert Counter(op.op_id.split(".")[2] for op in scores) == {"dual": 20, "single": 40}, (sku, stack)
            for op in scores:
                assert op.local_shape == (SEQ, SEQ, HEADS, DIM), op.op_id
                assert op.execution.attention.noncausal.value, op.op_id
                assert op.flops == 4 * 2 * SEQ**2 * HIDDEN, f"{sku} {op.op_id} lost full square or CFG batch"
            for layer in range(60):
                block = [op for op in ops if op.layer == layer]
                dual = layer < 20
                assert _matrix_weights(block) == (dual_weights if dual else single_weights), (sku, layer)
                modules = [op.local_shape for op in block if op.op_id.endswith(".adaln_projection")]
                assert modules == ([(2, 6 * HIDDEN, HIDDEN)] * 2 if dual else [(2, 3 * HIDDEN, HIDDEN)]), (sku, layer)
                rope, = [op for op in block if op.family == "rotary"]
                semantics = rope.semantics.value
                assert isinstance(semantics, RotaryPositionalSemantics)
                assert semantics.section_dims == (16, 56, 56), rope.op_id
                assert rope.execution.attention.rotated_tokens.value == IMAGE, rope.op_id
                assert rope.vector_ops == 5 * 2 * 2 * SEQ * HIDDEN + 6 * 2 * IMAGE * HIDDEN, rope.op_id
                for op in (op for op in block if op.family == "gemm"):
                    m, n, k = op.local_shape
                    assert op.flops == 2 * m * n * k, op.op_id
                    assert op.hbm_bytes == 2 * (m * k + k * n + m * n), op.op_id
                matmuls = {op.op_id: op.local_shape for op in block if op.family == "gemm"}
                prefix = f"dit.l{layer}."
                if dual:
                    assert matmuls[prefix + "dual.image.qkv"] == (2 * IMAGE, 3 * HIDDEN, HIDDEN), (sku, layer)
                    assert matmuls[prefix + "dual.text.fc1"] == (2 * TEXT, INNER, HIDDEN), (sku, layer)
                else:
                    assert matmuls[prefix + "single.linear1"] == (2 * SEQ, 3 * HIDDEN + INNER, HIDDEN), (sku, layer)
                    assert matmuls[prefix + "single.linear2"] == (2 * SEQ, HIDDEN, HIDDEN + INNER), (sku, layer)


@pytest.mark.parametrize("quant", ("bf16", "w8a8", "mxfp8"))
@pytest.mark.parametrize("tp", (1, 2))
def test_a8_resident_weights_match_denoiser_matrices(quant, tp):
    case = _case("Ascend950DT_9582", "diffusion-native", quant, tp=tp)
    graphs = sim.target_graphs(case, phase=PHASE, tokens=IMAGE, scope="model")
    cost = sim.graph_costs(case, graphs, compact=True, isolated=False)
    lowered = cost["denoising"]["matrix_weight_bytes_per_rank"]
    parallel = case.runtime.parallel
    stage, = stage_weight_bytes(case.model, parallel)
    resident, = Memory(case).to_dict()["weights_bytes_per_stage_rank"]
    decomposition, = stage_weight_decomposition(case.model, parallel)

    # 960 H² sharded, 362 H² replicated by AdaLN, plus the 64 × H noise head.
    elements = (960 // tp + 362) * HIDDEN**2 + 64 * HIDDEN
    payload = elements * (2 if quant == "bf16" else 1)
    # Runtime W8A8 stores one FP32 scale per output channel.
    sharded_channels = (3 * HIDDEN + INNER) // tp
    channels = 40 * (8 * HIDDEN + sharded_channels) + 40 * (4 * HIDDEN + sharded_channels) + 2 * HIDDEN + 64
    metadata = {"bf16": 0, "w8a8": 4 * channels, "mxfp8": elements // 32}[quant]
    assert stage == resident == lowered[0] == payload + metadata
    assert decomposition == {
        "total_bytes": stage, "payload_bytes": payload, "quant_metadata_bytes": metadata,
    }


def test_a8_ulysses_and_ring_conserve_rank_traffic():
    registry = default_abi_registry()
    for sku, profile, arch in SKUS:
        for ulysses, ring in ((2, 1), (4, 1), (1, 2), (1, 4), (2, 2)):
            case = _case(profile, "diffusion-native", options=(("ulysses_degree", ulysses), ("ring_degree", ring)))
            ops = _ops(case, layer_limit=21)
            assert _attention_flops(ops) * ulysses * ring == 21 * 4 * 2 * SEQ**2 * HIDDEN, (sku, ulysses, ring)
            links = [op for op in ops if op.link_bytes]
            assert Counter(op.family for op in links) == Counter({
                "alltoall": 42 * (ulysses > 1), "p2p_send_recv": 21 * (ring - 1),
            }), (sku, ulysses, ring)
            assert sum(op.family == "attention_merge" for op in ops) == 21 * (ring - 1), (sku, ring)
            topology = Topology(case.machine, case.runtime.parallel)
            for op in (op for op in links if op.layer == 0):
                flows = tuple(topology.messages(op, 0, op.link_bytes))
                assert sum(flow.useful_bytes for flow, _ in flows) == (
                    op.link_bytes * ulysses * ring
                ), f"{sku} {op.op_id} traffic lost bytes at dispatch"
                if op.family == "alltoall":
                    planes = 3 if op.op_id.endswith("qkv") else 1
                    payload = planes * 2 * SEQ // (ulysses * ring) * HIDDEN * 2
                    assert op.link_bytes == payload // ulysses * (ulysses - 1), op.op_id
                    protocol = op.execution.transport.value.collective.value.protocol.value
                    assert protocol.payload_bytes == payload, op.op_id
                    assert registry.is_shipping_available(op.execution.lowering.abi_id.value, arch, dtype_tuple=("bf16",)), op.op_id
                else:
                    assert op.link_bytes == 2 * 2 * SEQ // (ulysses * ring) * HIDDEN * 2, op.op_id
                    assert all(rounds == 1 for _, rounds in flows), op.op_id
                    groups = topology.groups("ring", 0, 0, sharding=op.sharding)
                    expected_peers = {rank: group[(i + 1) % ring] for group in groups for i, rank in enumerate(group)}
                    assert {flow.source: flow.destination for flow, _ in flows} == expected_peers, op.op_id
            if ring > 1:
                merge = next(op for op in ops if op.family == "attention_merge")
                assert registry.is_shipping_available(
                    merge.execution.lowering.abi_id.value, arch, dtype_tuple=("bf16", "fp32", "fp32") * 2,
                ), (sku, merge.op_id)


def test_a8_ulysses_collectives_price_end_to_end():
    configurations = (
        (1, 1, 2, 1, 1), (1, 1, 4, 1, 1), (1, 1, 2, 2, 1),
        (2, 1, 2, 1, 1), (2, 2, 2, 1, 1), (2, 1, 2, 1, 2),
    )
    for profile in ("Ascend950DT_9582", "Ascend950PR_9579"):
        for dp, tp, ulysses, ring, cfg in configurations:
            options = (("ulysses_degree", ulysses), ("ring_degree", ring), ("cfg_parallel", cfg))
            case = _case(profile, "diffusion-native", tp=tp, dp=dp, options=options)
            graphs = sim.target_graphs(case, phase=PHASE, tokens=IMAGE, layer_limit=2)
            isolated = sim.operator_costs(case, graphs)
            default_cost = sim.graph_costs(case, graphs)
            compact_cost = sim.graph_costs(case, graphs, compact=True, isolated=False)
            geometry = (profile, dp, tp, ulysses, ring, cfg)
            assert isfinite(default_cost["duration_ms"]) and default_cost["duration_ms"] > 0, geometry
            assert isclose(default_cost["duration_ms"], compact_cost["duration_ms"], rel_tol=1e-9), geometry
            assert default_cost["duration_ms"] <= isolated["operator_sum_ms"] * 1.001, geometry
            assert set(graphs) == set(range(dp)), geometry
            for ops in graphs.values():
                assert sum(op.family == "alltoall" and op.link_bytes > 0 for op in ops) == 4, geometry
                assert all(op.hbm_bytes == 0 for op in ops if op.link_bytes), geometry


def test_a8_cfg_dp_and_tp_keep_independent_axes():
    registry = default_abi_registry()
    geometry = {"phase": PHASE, "tokens": IMAGE, "layer_limit": 21}
    for sku, profile, arch in SKUS:
        base = _case(profile, "ideal-target")
        baseline = _ops(base, layer_limit=21)
        branch = _case(profile, "ideal-target", options=(("cfg_parallel", 2),))
        graph = sim.target_graphs(branch, **geometry)
        assert _attention_flops(graph[0]) * 2 == _attention_flops(baseline), sku
        gather, = [op for op in graph[0] if op.link_bytes]
        assert (gather.op_id, gather.family, gather.link_bytes) == (
            "dit.cfg_gather", "allgather", IMAGE * 64 * 2,
        ), sku
        assert gather.hbm_bytes == 0, sku
        assert registry.is_shipping_available(gather.execution.lowering.abi_id.value, arch, dtype_tuple=(gather.dtype,)), sku
        guide, = [op for op in graph[0] if op.op_id == "dit.cfg_guidance"]
        assert guide.deps == (gather.op_id,), sku
        assert all(not op.link_bytes for op in sim.target_graphs(base, **geometry)[0]), sku

        dp = _case(profile, "ideal-target", dp=2)
        replicas = sim.target_graphs(dp, **geometry, sequences=(1, 2), scope="body")
        assert set(replicas) == {0, 1}, sku
        assert _attention_flops(replicas[1]) == 2 * _attention_flops(replicas[0]), sku
        assert _matrix_weights(replicas[1]) == _matrix_weights(replicas[0]), sku
        assert not any(op.link_bytes for ops in replicas.values() for op in ops), f"{sku} DP attention communicated"

        tp = _case(profile, "ideal-target", tp=2, dp=2)
        tp_graphs = sim.target_graphs(tp, **geometry, scope="body")
        for replica, ops in tp_graphs.items():
            assert _attention_flops(ops) * 2 == _attention_flops(baseline), sku
            assert _matrix_weights(ops) == (20 * 24 + 9) * HIDDEN**2 * 2, sku
            reductions = [op for op in ops if op.link_bytes]
            assert Counter(op.family for op in reductions) == {"allreduce": 81}, sku
            assert registry.is_shipping_available(
                reductions[0].execution.lowering.abi_id.value, arch, dtype_tuple=("bf16",),
            ), sku
            for op in reductions:
                assert op.sharding.group_ranks == (2 * replica, 2 * replica + 1), op.op_id
                assert op.link_bytes == op.local_shape[0] * HIDDEN * 2, op.op_id


def _matmul_query(case, op, version):
    abi = op.precision_abi.value
    m, n, k = op.local_shape
    dtype = "fp8_e4m3fn" if abi.linear_method == "mx_fp8" else abi.input_dtype
    scale_a, scale_w = abi.act_scale_dtype or "none", abi.weight_scale_dtype or "none"
    quant = {
        "dense": ("dense", "dense", (), ()),
        "w8a8": ("per_token_int8", "per_channel_int8", (), ()),
        "mx_fp8": ("mx_fp8", "mx_fp8", (abi.act_group_size,), abi.weight_block[-1:]),
    }[abi.linear_method]
    return AbiQueryKey.create(
        soc_arch=case.machine.arch_family, sku_id=case.machine.sku,
        abi_id=op.execution.lowering.abi_id.value, graph_motif="denoiser_linear", model_scope="target",
        draft_quant_mode="none", pr_track="shipping",
        operands=(OperandPortSig.create("x1", dtype, "ND", False, (m, k), quant[0], quant[2], scale_a, ()),
                  OperandPortSig.create("x2", dtype, abi.weight_layout if quant[1] != "dense" else "ND",
                                 False, (k, n), quant[1], quant[3], scale_w, ())),
        outputs=(OperandPortSig.create("y", abi.output_dtype, "ND", False, (m, n), "dense", (), "none", ()),),
        rank_placement="local", world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False, has_active_mask=False,
        dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0, moe_expert_num=0, qk_rope_head_dim=0,
        mla_variant="none", sfa_dcp_active=False, pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False,
        dcp_size=1, is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version=version,
    )


def test_a8_shipping_abi_and_precision_on_every_profile():
    registry = default_abi_registry()
    for sku, profile, arch in SKUS:
        quantizations = ("bf16", "fp16", "w8a8", "mxfp8") if arch == "A5" else ("bf16", "fp16", "w8a8")
        if arch != "A5":
            _assert_modeling_error("quant_unsupported_on_hardware:", _case, profile, "diffusion-native", "mxfp8")
        if sku == "Ascend950DT_tilelang":
            arch_id = _case(profile, STACKS[0]).machine.dies[0].compute_arch.preset
            overlay = load_tilelang_calibration(arch_id)
            assert overlay.arch_preset == "npu_arch_3510" and overlay.eta_cube_bf16_fixpipe > 0, sku
        version = registry.get_snapshot(arch).stack_or_cann_version
        for stack in STACKS:
            for quant in quantizations:
                case = _case(profile, stack, quant)
                ops = _ops(case, layer_limit=21)
                checked = set()
                for op in ops:
                    if op.layer not in {0, 20}:
                        continue
                    labels = f"{op.op_id} {op.recipe} {op.execution.lowering.abi_id.value_or('')}".lower()
                    assert not any(s in labels for s in ("cuda", "cublas", "nccl", "triton", "aiv/ccu")), labels
                    if not op.execution.lowering.abi_id.present:
                        continue
                    if op.family == "gemm":
                        query = _matmul_query(case, op, version)
                        if query not in checked:
                            verdict = registry.verify(query)
                            assert verdict.status == "admitted_shipping", (sku, quant, op.op_id, verdict.rejection_reason)
                            checked.add(query)
                        matrix = op.precision_abi
                        method = {"bf16": "dense", "fp16": "dense", "w8a8": "w8a8", "mxfp8": "mx_fp8"}[quant]
                        assert matrix.linear_method == method, (sku, quant, op.op_id)
                        if quant == "mxfp8":
                            assert (matrix.compute_dtype, matrix.act_group_size, matrix.weight_scale_dtype) == (
                                "mxfp8", 32, "fp8_e8m0",
                            ), op.op_id
                    else:
                        assert registry.is_shipping_available(
                            op.execution.lowering.abi_id.value, arch, dtype_tuple=(op.dtype,) * 3,
                        ), (sku, quant, op.op_id)


def test_a8_teacache_sparse_and_denoise_step_cost():
    cache = (("dit_cache_method", "teacache"), ("teacache_rel_l1_distances", (0.04,) * 49))
    sparse = (("sparse_attention_method", "block_sparse"), ("sparse_attention_block_size", 128),
              ("sparse_attention_keep_blocks", 3))
    for sku, profile, _ in SKUS:
        base = _case(profile, "diffusion-native")
        params = {"phase": PHASE, "tokens": IMAGE, "layer_limit": 1}
        dense = sim.target_graphs(base, **params)
        assert dense.plan.computed_steps == tuple(range(50)), sku
        cached_case = _case(profile, "diffusion-native", options=cache)
        cached = sim.target_graphs(cached_case, **params)
        assert cached.plan.computed_steps == (0, 1, *range(5, 48, 4), 49), sku
        stricter = sim.target_graphs(_case(
            profile, "diffusion-native", options=(*cache, ("teacache_rel_l1_thresh", 0.07)),
        ), **params)
        assert len(stricter.plan.computed_steps) == 26, sku
        warmed = sim.target_graphs(_case(
            profile, "diffusion-native", options=(*cache, ("teacache_warmup_steps", 5)),
        ), **params)
        assert warmed.plan.computed_steps == (*range(5), *range(8, 49, 4), 49), sku
        sp_case = _case(profile, "diffusion-native", options=sparse)
        sp = sim.target_graphs(sp_case, **params)
        assert _attention_flops(sp[0]) * 2 == _attention_flops(dense[0]), sku
        score, = [op for op in sp[0] if op.family == "attention"]
        assert default_abi_registry().is_shipping_available(
            score.execution.lowering.abi_id.value, base.machine.arch_family, dtype_tuple=("bf16",) * 3,
        ), sku
        assert _matrix_weights(sp[0]) == _matrix_weights(dense[0]), sku
        cost = sim.graph_costs(cached_case, cached, compact=True, isolated=False)
        assert isfinite(cost["duration_ms"]) and cost["duration_ms"] > 0, sku
        calibration, source = (
            ("none", None) if profile in {"Ascend950PR_9579", "Ascend910B4-1"}
            else ("calibrated_primitive_table", profile)
        )
        assert cost["parameters"]["calibration"] == calibration, sku
        assert cost["parameters"]["primitive_provenance"]["primitive_table_sku"] == source, sku
        denoising = cost["denoising"]
        assert denoising["kv_bytes"] == 0 and denoising["infer_steps"] == 50, sku
        assert denoising["dit_forward_ms"] == cost["duration_ms"] * 14, sku
        assert not cost["unmodeled_features"] and not cost["degraded_submodules"], sku


def test_a8_ideal_target_4096_token_cost_regression():
    case = _case("Ascend950DT_9582", "ideal-target")
    start = perf_counter()
    graphs = sim.target_graphs(case, phase=PHASE, tokens=4096)
    isolated = sim.operator_costs(case, graphs)
    cost = sim.graph_costs(case, graphs, compact=True, isolated=False)
    elapsed = perf_counter() - start
    assert elapsed < 10, f"A8 ideal-target lowering and costing took {elapsed:.2f}s for 4096 latent tokens"
    assert 0 < cost["duration_ms"] <= isolated["operator_sum_ms"] * 1.001, "Denoiser span exceeds the serial operator sum"
    assert isclose(sum(cost["exposed_breakdown_ms"].values()), cost["duration_ms"], rel_tol=0.01)
    assert cost["denoising"]["dit_forward_ms"] == cost["duration_ms"] * 50
    assert cost["denoising"]["matrix_weight_bytes_per_rank"][0] == (
        (20 * 36 + 40 * 15 + 2) * HIDDEN**2 + 64 * HIDDEN
    ) * 2
