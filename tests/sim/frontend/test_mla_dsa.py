# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end tests for the L5 MLA / DSA / MQSMLA / TurboQuant frontend capsule.

Covers:
  * ``MlaPreprocess`` (A3 MLAPO) 4D ``sin/cos/sin_2/cos_2`` and 4D ``kv_cache`` /
    ``kv_cache_out`` / ``kr_cache_out`` ABI geometry (Prefill + Decode);
  * 2x/4x KV pool expansion invariance for ``step_access_footprint`` and real
    ``Engine`` latency (``span_ns``) on both MLAPO and TurboQuant;
  * Policy-driven A3/A5 & RC1/Nightly selection (``MlaPreprocess`` vs
    ``MlaPrologV3WeightNz`` vs ``MlaPrologV4WeightNz`` vs decomposed W8A8/FP8/BF16);
  * DSA Lightning Indexer ``index_topk`` truncation, ``paired_sfa`` dual block
    geometry (256 allocator vs 128 kernel), and ``sfa_dcp_sharded_indexer``;
  * TurboQuant multi-plane compressed KV + scale heterogeneous multi-output;
  * MQSMLA dual-bank window + compressed KV + compressor + factorized ``wo_a``/``wo_b``;
  * KDA-MLA hybrid MLA layer (``mla_do_rope=False``, ``mla_output_gate=True``),
    direct-Q MLA (``q_lora_rank=0``), independent ``ir/conservation.py`` admission,
    and pure SSA write-back state aliases.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import prod

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.agent.api import CompiledStep
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.frontend.attn_mla import build_mla_attention_layer
from mindie_agent.sim.frontend.attn_mla_indexer import resolve_mla_quant_profile
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_step_capture_intent,
    emit_embedding_node,
)
from mindie_agent.sim.frontend.driver import (
    _build_parallel_topology,
    _make_replica_context,
    build_logical_graph,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, PortName
from mindie_agent.sim.ir.conservation import StepBoundary
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    PortFourLayerGeometry,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request


def _rank0_nodes(nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]) -> tuple[LogicalOpNode, ...]:
    return nodes_by_rank[0][1]


def _find_node(nodes: tuple[LogicalOpNode, ...], suffix: str) -> LogicalOpNode:
    for node in nodes:
        if node.op_id.endswith(suffix):
            return node
    raise AssertionError(f"missing_node:{suffix}")


def _find_geom(node: LogicalOpNode, port_name: str) -> PortFourLayerGeometry:
    target = PortName(port_name)
    for entry in node.port_geometries:
        if entry.port == target:
            return entry
    raise AssertionError(f"missing_port_geometry:{node.op_id}:{port_name}")


def _native_kind_str(node: LogicalOpNode) -> str:
    nk = node.execution.lowering.native_kind
    return nk.value.value if nk.present else ""


def _make_dsv32_step(
    *,
    sku: str,
    stack_pin: str,
    quant: str,
    mlapo: bool,
    kv_cache_dtype: str = "bf16",
    block_size: int = 128,
    sfa_dcp_sharded_indexer: bool | None = None,
    parallel: sim.ParallelSpec | None = None,
    req: sim.DecodeRequest | sim.PrefillRequest | None = None,
    layers: int = 1,
) -> sim.ResolvedStep:
    opt = sim.OptimizationSpec(
        quant=quant,
        mlapo=mlapo,
        kv_cache_dtype=kv_cache_dtype,
        sfa_dcp_sharded_indexer=sim.UNSET if sfa_dcp_sharded_indexer is None else sfa_dcp_sharded_indexer,
    )
    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku=sku, num_devices=16),
        parallel=parallel or sim.ParallelSpec(tp=1, dp=16, ep=16),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=stack_pin),
        opt=opt,
        workload=sim.WorkloadSpec(block_size=block_size, max_model_len=16384, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=layers),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    return sim.resolve_step(scenario, req or sim.DecodeRequest(bs=16, ctx=4096))


@pytest.mark.parametrize("sku", ["Ascend910_9362", "Ascend950DT_9582"])
@pytest.mark.parametrize("packed", [False, True], ids=["split", "packed"])
def test_mla_static_quant_ports_follow_layer_and_shared_consumers(sku: str, packed: bool) -> None:
    """Split checkpoint scales apply to the two GEMMs. A packed GEMM needs its own scale."""
    spec = sim.SimulationSpec(
        model="deepseek-v3", hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", mlapo=False, kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=1024))
    step_request = resolve_step_request(step)
    rctx = _make_replica_context(
        step, resolve_deployment(step.scenario), step_request, 0, dict(step_request.requests_by_replica)[0], kv_pool_num_blocks=64, capture_intent=build_step_capture_intent(step),
    )
    rctx = replace(rctx, static_quant_ports=frozenset({
        (0, "self_attn.q_a_proj"), (1, "mla.q_a_proj"), (1, "self_attn.kv_a_proj_with_mqa"),
        (1, "mla.q_b_proj"), (-1, "mla.o_proj"),
    }))
    explain = ExplainAccumulator()
    _, hidden = emit_embedding_node(rctx, explain)
    for layer in (0, 1):
        plan = replace(rctx.model.layer_plans[layer], packed_input_projection=packed)
        ctx = LayerBuildContext(rctx, layer, plan, 0, f"s0.l{layer}")
        nodes, _ = build_mla_attention_layer(ctx, hidden, explain)
        qkv_consumers = ("qkv_a",) if packed else ("q_a", "kv_a")
        for stem, consumers in (("qkv", qkv_consumers), ("q_b", ("q_b",)), ("o_proj", ("o_proj",))):
            quant = _find_node(nodes, f".{stem}_act_quant")
            static = sku == "Ascend910_9362" and (stem == "o_proj" or (layer == 1 and (stem == "q_b" or not packed)))
            assert _native_kind_str(quant) == ("AscendQuantV2" if static else "DynamicQuant")
            assert quant.ports.primary_output.value == PortName("payload")
            assert quant.logical_outputs[0].dtype == DTypeCode.INT8
            if static:
                assert tuple(t.name for t in quant.logical_outputs) == ("payload",)
                assert tuple(p.port.value for p in quant.ports.tensor_outputs) == ("payload",)
                assert not quant.quant.activation_scale_shape.present
                assert not quant.quant.activation_scale_bytes.present
            else:
                assert tuple(t.name for t in quant.logical_outputs) == ("payload", "activation_scales")
                assert quant.logical_outputs[1].dtype == DTypeCode.FP32
                assert quant.quant.activation_scale_bytes.value == 8
            for name in consumers:
                gemm = _find_node(nodes, f".{name}")
                (x,) = gemm.ports.tensor_inputs
                assert (x.producer.value.value, x.producer_port.value.value) == (quant.op_id, "payload")
                assert (x.dtype.value, x.shape.value) == (DTypeCode.INT8, quant.logical_outputs[0].shape)
                assert gemm.quant.weight_scale_format.value == DTypeCode.FP32
                if static:
                    assert gemm.quant.activation_quant_mode.value == "static_per_tensor"
                    assert not gemm.quant.activation_scale_format.present
                else:
                    assert gemm.quant.activation_scale_format.value == DTypeCode.FP32


@pytest.mark.parametrize(
    ("phase_label", "req", "expected_tokens"),
    (
        pytest.param("decode", sim.DecodeRequest(bs=16, ctx=4096), 16, marks=pytest.mark.case_timeout(60)),
        pytest.param("prefill", sim.PrefillRequest(bs=2, prompt_len=256), 512, marks=pytest.mark.case_timeout(75)),
    )
)
def test_mlapo_4d_abi_geometry_decode_and_prefill(
    phase_label: str, req: sim.DecodeRequest | sim.PrefillRequest, expected_tokens: int,
) -> None:
    """MlaPreprocess (A3 MLAPO) enforces strict 4D sin/cos & 4D kv_cache ports in Decode and Prefill."""
    step = _make_dsv32_step(
        sku="Ascend910_9362",
        stack_pin="rc1",
        quant="w8a8_static",
        mlapo=True,
        block_size=128,
        req=req,
    )
    compiled = sim.compile_step(step, kv_pool_num_blocks=1024)
    assert compiled.verified_program is not None, phase_label
    nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)
    assert all(node.provenance == EMPTY_PROVENANCE for node in nodes)

    prolog = _find_node(nodes, ".l0.mla_prolog.native")
    assert prolog.semantic_kind == "mla_prolog"
    assert _native_kind_str(prolog) == "MlaPreprocess"
    assert prolog.execution.lowering.native_call.present

    # 1. Verify 4D sin/cos/sin_2/cos_2 on BOTH native_call and PortFourLayerGeometry.
    nc = prolog.execution.lowering.native_call.value
    in_shapes = {p.port.value: p.shape.value for p in nc.inputs if p.shape.present}
    out_shapes = {p.port.value: p.shape.value for p in nc.outputs if p.shape.present}
    for rope_port in ("sin", "cos", "sin_2", "cos_2"):
        assert in_shapes[rope_port] == (expected_tokens, 1, 1, 64), (phase_label, rope_port)
        geom = _find_geom(prolog, rope_port).geometry
        assert geom.logical.dims == (expected_tokens, 64)
        assert geom.abi_physical_view.rank == 4
        assert geom.abi_physical_view.view_dims == (expected_tokens, 1, 1, 64)

    # Verify 4D paged kv_cache / kv_cache_out / kr_cache_out (root-cause fix for 172 mismatches).
    assert in_shapes["kv_cache"] == (1024, 128, 1, 512)
    assert out_shapes["kv_cache_out"] == (1024, 128, 1, 512)
    assert out_shapes["kr_cache_out"] == (1024, 128, 1, 64)
    for kv_port, dim in (("kv_cache", 512), ("kv_cache_out", 512), ("kr_cache_out", 64)):
        g = _find_geom(prolog, kv_port).geometry
        assert g.allocated_storage.pool_dims == (1024, 128, 1, dim)
        assert g.abi_physical_view.rank == 4
        assert g.abi_physical_view.view_dims == (1024, 128, 1, dim)
        assert g.step_access_footprint.active_tokens == expected_tokens

    # Verify KV write-back expressed exclusively via SSA state_aliases.
    assert len(prolog.state_aliases) == 1
    alias = prolog.state_aliases[0]
    assert alias.input_state.state_id.value.endswith(".kv_latent")
    assert alias.output_state.version == alias.input_state.version + 1

    # 4. Real Engine execution passes with positive latency.
    pred = sim.predict(compiled)
    assert pred.span_ns > 0


# All three full engine evaluations are needed for a single span comparison.
@pytest.mark.case_timeout(105)
@pytest.mark.parametrize(
    ("label", "quant", "mlapo", "kv_dt"),
    [
        ("mlapo_a3", "w8a8_static", True, "bf16"),
        ("turboquant_a3", "hf_fp8_block", False, "int4"),
    ],
)
def test_kv_pool_2x_4x_invariance_for_mlapo_and_turboquant(
    label: str, quant: str, mlapo: bool, kv_dt: str,
) -> None:
    """2x/4x resident KV pool growth scales storage/ABI views but keeps footprint and Engine span_ns invariant."""
    step = _make_dsv32_step(
        sku="Ascend910_9362",
        stack_pin="rc1" if mlapo else "nightly",
        quant=quant,
        mlapo=mlapo,
        kv_cache_dtype=kv_dt,
        block_size=128,
        req=sim.DecodeRequest(bs=16, ctx=4096),
    )
    c1 = sim.compile_step(step, kv_pool_num_blocks=1024)
    c2 = sim.compile_step(step, kv_pool_num_blocks=2048)
    c4 = sim.compile_step(step, kv_pool_num_blocks=4096)
    assert c1.verified_program is not None and c2.verified_program is not None and c4.verified_program is not None

    a1 = _find_node(_rank0_nodes(c1.verified_program.graph.nodes_by_rank), ".l0.attn")
    a2 = _find_node(_rank0_nodes(c2.verified_program.graph.nodes_by_rank), ".l0.attn")
    a4 = _find_node(_rank0_nodes(c4.verified_program.graph.nodes_by_rank), ".l0.attn")
    g1 = _find_geom(a1, "kv_cache").geometry
    g2 = _find_geom(a2, "kv_cache").geometry
    g4 = _find_geom(a4, "kv_cache").geometry

    assert g1.allocated_storage.num_blocks.value == 1024, label
    assert g2.allocated_storage.num_blocks.value == 2048, label
    assert g4.allocated_storage.num_blocks.value == 4096, label
    assert g1.abi_physical_view.view_dims[0] == 1024
    assert g2.abi_physical_view.view_dims[0] == 2048
    assert g4.abi_physical_view.view_dims[0] == 4096
    assert g2.allocated_storage.allocated_elements == 2 * g1.allocated_storage.allocated_elements
    assert g4.allocated_storage.allocated_elements == 4 * g1.allocated_storage.allocated_elements

    # Step access footprint strictly decoupled from resident pool size.
    assert g1.step_access_footprint == g2.step_access_footprint == g4.step_access_footprint, label
    assert g1.step_access_footprint.accessed_elements < g1.allocated_storage.allocated_elements

    # Real Engine latency strictly invariant across 1x / 2x / 4x pool expansion.
    p1 = sim.predict(c1)
    p2 = sim.predict(c2)
    p4 = sim.predict(c4)
    assert p1.span_ns > 0
    assert p1.span_ns == p2.span_ns == p4.span_ns, (label, p1.span_ns, p2.span_ns, p4.span_ns)


@pytest.mark.parametrize(
    ("case_id", "stack_pin", "quant", "mlapo", "kv_dt"),
    [
        ("prolog_v3_bf16_rc1", "rc1", "bf16", True, "bf16"),
        pytest.param("prolog_v4_mxfp8_nightly", "nightly", "mxfp8_w8a8", True, "bf16", marks=pytest.mark.case_timeout(60)),
        ("decomposed_w8a8_dynamic", "nightly", "w8a8_dynamic", False, "bf16"),
        ("decomposed_fp8_kv", "nightly", "hf_fp8_block", False, "fp8"),
    ],
)
def test_prolog_policy_and_quant_matrix_a3_a5_rc1_nightly(
    case_id: str, stack_pin: str, quant: str, mlapo: bool, kv_dt: str,
) -> None:
    """ResolvedStep policy selects MlaPrologV3, MlaPrologV4, and decomposed W8A8/FP8 variants end-to-end."""
    step = _make_dsv32_step(
        sku="Ascend950DT_9582", stack_pin=stack_pin, quant=quant, mlapo=mlapo, kv_cache_dtype=kv_dt,
    )
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None, case_id
    nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)
    if case_id == "prolog_v3_bf16_rc1":
        prolog = _find_node(nodes, ".l0.mla_prolog.native")
        assert _native_kind_str(prolog) == "aclnnMlaPrologV3WeightNz"
        assert _find_geom(prolog, "rope_cos").geometry.abi_physical_view.rank == 4
        assert _find_geom(prolog, "kv_cache_ref").geometry.abi_physical_view.rank == 4
    elif case_id == "prolog_v4_mxfp8_nightly":
        prolog = _find_node(nodes, ".l0.mla_prolog.native")
        assert _native_kind_str(prolog) == "aclnnMlaPrologV4WeightNz"
    elif case_id == "decomposed_w8a8_dynamic":
        assert any(n.semantic_kind == "quantize" for n in nodes)
        assert _find_geom(_find_node(nodes, ".l0.rope"), "cos").geometry.abi_physical_view.rank == 4
    else:
        attn = _find_node(nodes, ".l0.attn")
        assert attn.logical_attrs.fa_quant_mode.text_or("") == "fp8"
        assert attn.logical_attrs.kv_dtype.value == DTypeCode.FP8_E4M3
    assert sim.predict(compiled).span_ns > 0


def test_dsa_topk_truncation_paired_sfa_and_dcp_sharded_indexer() -> None:
    """DSA truncates MLA KV footprint at index_topk, applies paired_sfa dual blocks, and shards DCP indexer."""
    # 1. DSA index_topk truncation (512 < 2048 < 8192) + paired_sfa (256 allocator / 128 kernel).
    step_512 = _make_dsv32_step(
        sku="Ascend950DT_9582", stack_pin="nightly", quant="hf_fp8_block", mlapo=False,
        block_size=256, req=sim.DecodeRequest(bs=16, ctx=512),
    )
    step_8192 = _make_dsv32_step(
        sku="Ascend950DT_9582", stack_pin="nightly", quant="hf_fp8_block", mlapo=False,
        block_size=256, req=sim.DecodeRequest(bs=16, ctx=8192),
    )
    assert step_512.scenario.block_geometry.allocator_block_size == 256
    assert step_512.scenario.block_geometry.kernel_block_size == 128

    c_512 = sim.compile_step(step_512, kv_pool_num_blocks=1024)
    c_8192 = sim.compile_step(step_8192, kv_pool_num_blocks=1024)
    assert c_512.verified_program is not None and c_8192.verified_program is not None

    n_512 = _rank0_nodes(c_512.verified_program.graph.nodes_by_rank)
    n_8192 = _rank0_nodes(c_8192.verified_program.graph.nodes_by_rank)
    kv_512 = _find_geom(_find_node(n_512, ".l0.attn"), "kv_cache").geometry
    kv_8192 = _find_geom(_find_node(n_8192, ".l0.attn"), "kv_cache").geometry
    idx_512 = _find_geom(_find_node(n_512, ".l0.indexer"), "index_cache").geometry
    idx_8192 = _find_geom(_find_node(n_8192, ".l0.indexer"), "index_cache").geometry

    # paired_sfa: kv_cache uses (1024, 256, 1, 576), index_cache uses (2048, 128, 1, 128).
    assert kv_512.abi_physical_view.view_dims == (1024, 256, 1, 576)
    assert idx_512.abi_physical_view.view_dims == (2048, 128, 1, 128)
    # Below topk: active tokens = 16 * (512 + 1) = 8208. Above topk: MLA clamps at 16 * 2048 while indexer scans 16 * 8193!
    assert kv_512.step_access_footprint.active_tokens == 16 * 513
    assert kv_8192.step_access_footprint.active_tokens == 16 * 2048
    assert idx_512.step_access_footprint.active_tokens == 16 * 513
    assert idx_8192.step_access_footprint.active_tokens == 16 * 8193

    # 2. sfa_dcp_sharded_indexer on Nightly with dcp=2 vs unsharded on RC1.
    step_dcp = _make_dsv32_step(
        sku="Ascend950DT_9582", stack_pin="nightly", quant="hf_fp8_block", mlapo=False,
        sfa_dcp_sharded_indexer=True,
        parallel=sim.ParallelSpec(tp=2, dp=8, ep=16, dcp=2),
        req=sim.DecodeRequest(bs=16, ctx=4096),
    )
    step_rc1 = _make_dsv32_step(
        sku="Ascend950DT_9582", stack_pin="rc1", quant="hf_fp8_block", mlapo=False,
        sfa_dcp_sharded_indexer=True,
        parallel=sim.ParallelSpec(tp=2, dp=8, ep=16, dcp=2),
        req=sim.DecodeRequest(bs=16, ctx=4096),
    )
    assert step_dcp.scenario.moe_comm.sfa_dcp_sharded_indexer is True
    assert step_rc1.scenario.moe_comm.sfa_dcp_sharded_indexer is False

    comp_dcp = sim.compile_step(step_dcp)
    assert comp_dcp.verified_program is not None
    nodes_dcp = _rank0_nodes(comp_dcp.verified_program.graph.nodes_by_rank)
    dcp_ops = {n.op_id.split(".")[-1] for n in nodes_dcp}
    assert {"indexer", "candidate_pack", "candidate_gather", "candidate_merge"} <= dcp_ops
    assert _find_node(nodes_dcp, ".l0.candidate_gather").semantic_kind == "allgather"
    assert sim.predict(comp_dcp).span_ns > 0

    rc1_ops = {n.op_id.split(".")[-1] for n in _rank0_nodes(build_logical_graph(step_rc1).nodes_by_rank)}
    assert "candidate_gather" not in rc1_ops


@pytest.mark.parametrize(
    ("sku", "quant", "index_dtype", "degree", "score_dtype", "cast_indices"),
    (
        ("Ascend910_9362", "bf16", "bf16", 2, DTypeCode.FP32, True),
        ("Ascend910_9362", "bf16", "int8", 2, DTypeCode.BF16, True),
        ("Ascend950DT_9582", "hf_fp8_block", "fp8_e4m3", 2, DTypeCode.BF16, False),
        ("Ascend950DT_9582", "hf_fp8_block", "fp8_e4m3", 8, DTypeCode.BF16, False),
    ),
)
def test_dcp_candidate_ssa_geometry(
    sku: str, quant: str, index_dtype: str, degree: int, score_dtype: DTypeCode, cast_indices: bool,
) -> None:
    """Two decode requests each select 2048 IDs. The sort permutation is independent of the values."""
    tp = max(4, degree)
    spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku=sku, num_devices=tp),
        parallel=sim.ParallelSpec(tp=tp, ep=tp, dcp=degree),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant=quant, mlapo=False, indexer_kv_dtype=index_dtype, sfa_dcp_sharded_indexer=True,
        ),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=4096))
    nodes = {n.op_id.removeprefix("s0.l0."): n for n in _rank0_nodes(build_logical_graph(step).nodes_by_rank)}
    indexer = nodes["indexer"]
    # DCP port selection belongs to the step's physical ABI. The frontend
    # still supplies the complete, independently checked logical inputs.
    assert not indexer.logical_attrs.abi.present
    compiled = sim.compile_step(step)
    assert compiled.physical_plan is not None
    kernels = dict(compiled.physical_plan.kernels_by_rank)[0]
    lowered = next(k for k in kernels if k.occurrence_key[-1] == indexer.op_id)
    if index_dtype == "int8":
        assert lowered.logical_attrs.abi.value.dcp_int8_indexer_ports.value is True
        assert {
            g.port.value: (g.producer.value.value, g.producer_port.value.value, g.dtype.value, g.shape.value)
            for g in indexer.ports.tensor_inputs
        } == {
            "q": ("s0.l0.index_query_quantize", "payload", DTypeCode.INT8, (2, 64, 128)),
            "q_descale": ("s0.l0.index_query_quantize", "activation_scales", DTypeCode.FP16, (2, 64, 1)),
            "w": ("s0.l0.index_weights_fp16", "y", DTypeCode.FP16, (2, 64)),
            "k": ("s0.l0.index_cache_store", "key_cache", DTypeCode.INT8, (2, 1, 128)),
            "k_descale": ("s0.l0.index_cache_store", "scale_cache", DTypeCode.FP16, (2, 1, 1)),
        }
    elif index_dtype == "fp8_e4m3":
        assert not lowered.logical_attrs.abi.value.dcp_int8_indexer_ports.present
        key = next(g for g in indexer.ports.tensor_inputs if g.port.value == "k")
        assert (key.producer_port.value.value, key.shape.value) == ("cache", (2, 128))
        abi = indexer.execution.lowering.native_implementation.value
        assert next(g.shape.value for g in abi.inputs if g.port.value == "k") == (2, 132)
    indices_port = "sparse_indices" if index_dtype == "fp8_e4m3" else "output"
    tile, packed = (2, 2048), (2, 2048, 2)
    f32, i32, i64 = DTypeCode.FP32, DTypeCode.INT32, DTypeCode.INT64
    width = {DTypeCode.BF16: 2, f32: 4, i32: 4, i64: 8}
    outputs: dict[str, tuple[tuple[str, DTypeCode, tuple[int, ...]], ...]] = {
        "indexer": ((indices_port, i32, tile), ("candidate_scores", score_dtype, tile)),
        "candidate_pack": (("output", i32, packed),),
        "candidate_gather": (("output", i32, (degree, *packed)),),
        "candidate_merge": (("output", i32, tile),),
    }
    edges: dict[str, tuple[tuple[str, str, str], ...]] = {
        "candidate_gather": (("x", "candidate_pack", "output"),),
        "candidate_merge": (("x", "candidate_gather", "output"),),
    }
    candidates = (("output", "indexer", indices_port), ("candidate_scores", "indexer", "candidate_scores"))
    if degree == 8:
        assert "candidate_sort_prepare" not in nodes
        assert _native_kind_str(nodes["candidate_pack"]) == "_pack_sorted_candidates"
        edges["candidate_pack"] = candidates
    else:
        outputs["candidate_sort_prepare"] = (("keys", f32, tile), ("values", f32, tile))
        edges["candidate_sort_prepare"] = candidates
        edges["candidate_sort_ids"] = (("x", "candidate_sort_prepare", "keys"),)
        edges["candidate_sort_scores"] = (("x", "candidate_gather_scores", "output"),)
        for sort, cast, gather, source in (
            ("candidate_sort_ids", "candidate_sort_cast", "candidate_gather_scores", "candidate_sort_prepare"),
            ("candidate_sort_scores", "candidate_sort_cast_scores", "candidate_gather_ids", "candidate_sort_ids"),
        ):
            outputs[sort] = (("values", f32, tile), ("indices", i64, tile))
            if cast_indices:
                edges[cast] = (("x", sort, "indices"),)
                outputs[cast] = (("indices", i32, tile),)
            else:
                assert cast not in nodes
            edges[gather] = (("x", source, "values"), ("index", cast if cast_indices else sort, "indices"))
            outputs[gather] = (("output", f32, tile),)
        edges["candidate_pack"] = (("x", "candidate_gather_ids", "output"), ("scores", "candidate_sort_scores", "values"))

    for name, declared in outputs.items():
        node = nodes[name]
        assert tuple((t.name, t.dtype, t.shape) for t in node.logical_outputs) == declared, name
        assert tuple((g.port.value, g.dtype.value, g.shape.value) for g in node.ports.tensor_outputs) == declared, name
        for tensor, geom in zip(node.logical_outputs, node.ports.tensor_outputs, strict=True):
            assert tensor.logical_bytes == prod(tensor.shape) * width[tensor.dtype]
            assert (geom.producer.value.value, geom.producer_port.value.value) == (node.op_id, tensor.name)
            layout = geom.layout.value
            assert layout.shape.value == layout.storage_shape.value == tensor.shape
            assert layout.offset == 0
            assert layout.strides == tuple(prod(tensor.shape[i + 1:]) for i in range(len(tensor.shape)))
    for name, incoming in edges.items():
        node = nodes[name]
        expected = tuple((nodes[src].op_id, output) for _, src, output in incoming)
        assert node.input_producers == tuple((i, op, port) for i, (op, port) in enumerate(expected)), name
        assert tuple((b.producer.value, b.port.value) for b in node.ports.input_bindings.value) == expected, name
        for (port, src, output), tensor, geom in zip(incoming, node.logical_inputs, node.ports.tensor_inputs, strict=True):
            dtype, storage = next((dt, shape) for p, dt, shape in outputs[src] if p == output)
            view = (1, *storage) if name == "candidate_gather" else storage
            assert (tensor.name, tensor.dtype, tensor.shape) == (output, dtype, view), name
            assert (geom.port.value, geom.dtype.value, geom.shape.value) == (port, dtype, view), name
            assert (geom.producer.value.value, geom.producer_port.value.value) == (nodes[src].op_id, output), name
            assert geom.layout.value.shape.value == view
            assert geom.layout.value.storage_shape.value == storage
            assert geom.layout.value.strides == tuple(prod(view[i + 1:]) for i in range(len(view)))
    selection = next(g for g in nodes["attn"].ports.tensor_inputs if g.port.value == "topk_indices")
    assert (selection.producer.value.value, selection.producer_port.value.value) == (nodes["candidate_merge"].op_id, "output")
    assert (selection.dtype.value, selection.shape.value) == (i32, tile)


def test_dcp_tiled_candidate_output_writes_one_buffer_and_publishes_all_rows() -> None:
    """Eight peers × 2048 candidates × 8 bytes fit 2048 rows per 256 MiB gather."""
    rows, width = 4099, 2048
    spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8, dcp=8, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="hf_fp8_block", mlapo=False, indexer_kv_dtype="fp8_e4m3", sfa_dcp_sharded_indexer=True,
        ),
        workload=sim.WorkloadSpec(max_model_len=8192, max_num_batched_tokens=8192),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.PrefillRequest(bs=1, prompt_len=rows))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None and compiled.physical_plan is not None
    compiled.physical_plan.validate_executable_abis()
    assert compiled.frontend_compiled is not None
    built_graph = compiled.frontend_compiled.build_result
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    kernels = {op.occurrence_key[-1]: op for op in compiled.physical_plan.kernels_by_rank[0][1]}
    nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)
    merges = tuple(n for n in nodes if n.execution.kernels.present and n.execution.kernels.value.candidate_merge.present)
    assert len(merges) == 3
    full = (rows, 1, width)
    allocation = _find_geom(merges[0], "output").geometry.allocated_storage
    assert allocation.pool_id.present and allocation.pool_dims == full
    assert allocation.storage_scope == "transient_activation"
    total_writes = 0
    for i, (merge, start, count) in enumerate(zip(merges, (0, 2048, 4096), (2048, 2048, 3), strict=True)):
        tile, end = (count, 1, width), start + count
        assert merge.execution.kernels.value.candidate_merge.value.tile_rows == count
        assert merge.ports.materialized.value is True
        assert not merge.ports.alias_of.present
        assert len(merge.logical_inputs) == 1
        (result,) = merge.logical_outputs
        assert (result.name, result.shape, result.dtype) == ("output", (end, width), DTypeCode.INT32)
        (version,) = merge.ports.tensor_outputs
        assert version.data_version.value == i + 1
        (target,) = merge.execution.lowering.native_implementation.value.outputs
        assert target == merge.ports.output_port_aliases[0]
        assert target.shape.value == tile and target.layout == merge.ports.target_layout
        assert target.layout.value.storage_shape.value == full
        assert target.layout.value.offset == start * width
        geom = _find_geom(merge, "output").geometry
        assert geom.allocated_storage == allocation
        assert geom.abi_physical_view.view_dims == tile
        assert geom.abi_physical_view.element_offset == start * width
        assert geom.step_access_footprint.accessed_dims == tile
        assert geom.step_access_footprint.access_mode == "write"
        (value,) = produced_values_logical(merge)
        assert value.storage == allocation.pool_id.value.value
        assert (value.alias_of or value.value_id) == allocation.pool_id.value.value
        assert value.state_version.value == i + 1
        assert value.storage_bytes == rows * width * 4
        assert value.bytes == end * width * 4
        assert value.write_bytes.value == count * width * 4
        kernel = kernels[merge.op_id]
        (published,) = kernel.output_ports
        assert (published.logical_shape, published.dtype) == ((end, width), DTypeCode.INT32)
        assert published.payload_bytes == end * width * 4
        (readable,) = kernel.output_address_runs
        assert sum(run.rows * run.row_bytes for run in readable.runs) == end * width * 4
        program = spine.lower_kernel(kernel, compiled.physical_plan.hardware_env).source
        assert sum(
            repeat * access.logical_bytes for stage, repeat in program.stage_runs()
            for access in stage.hbm_accesses if access.direction == "write"
        ) == count * width * 4
        total_writes += geom.step_access_footprint.accessed_elements
        if i:
            previous = merges[i - 1]
            assert value.alias_of == allocation.pool_id.value.value
            assert previous.op_id in merge.control_deps
            (prior,) = merge.ports.input_port_versions
            assert (prior.producer.value.value, prior.producer_port.value.value, prior.data_version.value) == (previous.op_id, "output", i)
        else:
            assert not merge.ports.input_port_versions
    assert total_writes == rows * width
    attn = _find_node(nodes, ".l0.attn")
    selected = next(g for g in attn.ports.tensor_inputs if g.port.value == "topk_indices")
    assert (selected.producer.value.value, selected.producer_port.value.value) == (merges[-1].op_id, "output")
    assert (selected.dtype.value, selected.shape.value) == (DTypeCode.INT32, (rows, width))
    read = _find_geom(attn, "topk_indices").geometry
    assert read.allocated_storage == allocation and read.abi_physical_view.view_dims == full
    assert read.step_access_footprint.accessed_elements == rows * width
    (indices,) = tuple(p for p in kernels[attn.op_id].input_ports if p.producer_op_id == merges[-1].op_id)
    assert indices.dtype == DTypeCode.INT32 and prod(indices.logical_shape) == rows * width


def test_turboquant_multi_plane_heterogeneous_outputs_and_conservation() -> None:
    """TurboQuant emits heterogeneous multi-plane compressed_kv + kv_scales + k_rope and runs real Engine."""
    step = _make_dsv32_step(
        sku="Ascend910_9362",
        stack_pin="nightly",
        quant="hf_fp8_block",
        mlapo=False,
        kv_cache_dtype="int4",
        block_size=128,
        req=sim.DecodeRequest(bs=16, ctx=4096),
    )
    compiled = sim.compile_step(step, kv_pool_num_blocks=1024)
    assert compiled.verified_program is not None
    nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)

    store = _find_node(nodes, ".l0.kv_cache_store")
    assert store.semantic_kind == "kv_compress"
    out_ports = {p.port.value: p.dtype.value for p in store.ports.tensor_outputs}
    assert out_ports == {"compressed_kv": DTypeCode.INT4, "kv_scales": DTypeCode.BF16, "k_rope": DTypeCode.BF16}
    assert _find_geom(store, "kv_cache").geometry.abi_physical_view.view_dims == (1024, 128, 1, 512)
    assert _find_geom(store, "kv_scales").geometry.abi_physical_view.view_dims == (1024, 128, 1, 16)
    assert _find_geom(store, "kr_cache").geometry.abi_physical_view.view_dims == (1024, 128, 1, 64)
    assert len(store.state_aliases) == 1
    assert store.state_aliases[0].input_state.state_id.value.endswith(".kv_latent")
    assert store.state_aliases[0].output_state.version == store.state_aliases[0].input_state.version + 1

    attn = _find_node(nodes, ".l0.attn")
    assert attn.logical_attrs.fa_quant_mode.text_or("") == "turboquant_sfa"
    assert attn.logical_attrs.kv_dtype.value == DTypeCode.INT4
    assert _find_geom(attn, "kv_cache").geometry.step_access_footprint.active_tokens == 16 * 2048
    assert _find_geom(attn, "kv_scales").geometry.step_access_footprint.active_tokens == 16 * 2048

    pred = sim.predict(compiled)
    assert pred.span_ns > 0
    assert compiled.physical_plan is not None
    attn_kernels = [
        k for _, ks in compiled.physical_plan.kernels_by_rank for k in ks
        if any(src.endswith(".l0.attn") for src in k.source_logical_ids)
    ]
    assert attn_kernels and attn_kernels[0].abi_binding.aclnn_symbol == "aclnnKvQuantSparseFlashAttention"

    # Also verify turboquant_4bit_nc tag resolves identically in resolve_mla_quant_profile.
    built = build_logical_graph(step)
    scen_nc = replace(step.scenario, quant=replace(step.scenario.quant, kv_cache_dtype="turboquant_4bit_nc"))
    rctx_nc = ReplicaBuildContext(
        scenario=scen_nc,
        step=step,
        runtime=built.deployment.runtime, machine=built.deployment.contract.hardware,
        request_views=dict(built.request.requests_by_replica),
        model=scen_nc.model_spec,
        replica=0,
        stage=0,
        role="decode",
        views=(),
        request_ids=(),
        active_tokens=1,
        padded_tokens=1,
        logit_rows=1,
        q_lens=(1,),
        context_lens=(4096,),
        seq_lens=(4097,),
        sequence_pairs=(SequenceLengthPair(1, 4097),),
        act_dtype=DTypeCode.BF16,
        kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16,
        block_size=128,
        kernel_block_size=128,
        kv_pool_num_blocks=256,
        capture_intent=built.capture_intent,
        capture_decl=EMPTY_SLOT,
    )
    prof_nc = resolve_mla_quant_profile(rctx_nc, scen_nc.model_spec.layer_plans[0])
    assert prof_nc.is_turboquant is True
    assert prof_nc.fa_quant_mode == "turboquant_sfa"
    assert prof_nc.kv_layout == "TURBOQUANT_SFA"
    assert prof_nc.kv_dtype == DTypeCode.INT4


def _check_layer_mla_obligations_bound(
    model_name: str,
    *,
    layers: int | None,
    target_layers: tuple[int, ...],
    ignored_non_mla_roles: frozenset[str],
) -> tuple[tuple[LogicalOpNode, ...], dict[int, list[str]]]:
    spec = sim.SimulationSpec(
        model=model_name,
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=1, dp=8, ep=8),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", mlapo=False, kv_cache_dtype="bf16"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=layers) if layers is not None else sim.ExpertOverrides(),
        admission_tier="counterfactual_hypothesis",
    )
    scen = sim.resolve_scenario(spec)
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=8, ctx=4096))
    build_res = build_logical_graph(step)
    nodes0 = _rank0_nodes(build_res.nodes_by_rank)
    assert all(len(n.source_bindings) == 0 for n in nodes0)

    built_graph = build_res
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    req = built_graph.request
    count = req.sequences if isinstance(req.sequences, int) else sum(req.sequences)
    batch = sum(len(g) for g in dict(built_graph.request.requests_by_replica).values()) or count
    raw_graph = LogicalModelGraph(
        model_id=built_graph.deployment.contract.model.name,
        checkpoint_quant=env.checkpoint_quant,
        parallel=_build_parallel_topology(built_graph.deployment, env),
        phase="decode",
        role="pd_decode",
        batch_size=batch,
        prompt_tokens=req.tokens,
        context_tokens=req.context,
        speculative=SpeculativeContract(method="none", num_speculative_tokens=0, accepted_tokens_expected=0.0),
        nodes_by_rank=build_res.nodes_by_rank,
    )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, count, req.scope)
    src_ctx = replace(
        ObligationDerivationContext.from_runtime(built_graph.deployment.runtime),
        folded_mqsmla=env.feature_plan.fusions.mqsmla_dsl_544_320,
        sample_prefill_logits=True,
    )
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(dict(built_graph.request.requests_by_replica).items())))
    ledger = derive_source_ledger(built_graph.deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary)
    bound = bind_logical_boundary(raw_graph, built_graph.deployment.contract.model, src_ctx, ledger_req, src_boundary)
    extracted = [a.binding for _, ns in bound.nodes_by_rank for n in ns for a in n.source_bindings]
    miss = Counter(ledger.input_bindings) - Counter(extracted)
    missing_by_layer: dict[int, list[str]] = {}
    for lidx in target_layers:
        missing_by_layer[lidx] = [
            b.consumer_role
            for b in miss
            if b.consumer_replica == 0
            and b.consumer_layer_exec_idx.value_or(-1) == lidx
            and b.consumer_role not in ignored_non_mla_roles
        ]
    return nodes0, missing_by_layer


def test_mqsmla_dual_bank_compressor_shared_indexer_and_factorized_output() -> None:
    """MQSMLA layers emit dual window/compressed banks, conv compressor, shared indexer, and wo_a/wo_b."""
    non_mla = frozenset({
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "engram_table_0", "engram_gate_wkv", "engram_q", "engram_k",
    })
    nodes, missing = _check_layer_mla_obligations_bound(
        "deepseek-v4.1-flash", layers=None, target_layers=(0, 2, 3), ignored_non_mla_roles=non_mla,
    )
    assert missing == {0: [], 2: [], 3: []}

    # L0: sliding-window ori_kv + factorized wo_a/wo_b (no compressor).
    l0_store = _find_node(nodes, ".l0.kv_cache_store")
    assert l0_store.state_aliases[0].input_state.state_id.value.endswith(".local_window_kv")
    assert _find_geom(l0_store, "ori_kv").geometry.abi_physical_view.rank == 4
    _find_node(nodes, ".l0.wo_a")
    _find_node(nodes, ".l0.wo_b")

    # L2: owns long KV + conv compressor + compressed multi-output bank + DSA indexer.
    _find_node(nodes, ".l2.compress_pool")
    l2_ring = _find_node(nodes, ".l2.compress_ring_cache_update")
    assert l2_ring.state_aliases[0].input_state.state_id.value.endswith(".conv")
    l2_cmp = _find_node(nodes, ".l2.compressed_cache_store")
    assert l2_cmp.semantic_kind == "cache_store"
    assert {p.port.value for p in l2_cmp.ports.tensor_outputs} == {"var"}
    assert l2_cmp.state_aliases[0].input_state.state_id.value.endswith(".kv_latent")
    assert _find_geom(l2_cmp, "cmp_kv").geometry.abi_physical_view.rank == 4
    _find_node(nodes, ".l2.indexer")

    # L3 consumes L2's selected IDs and lengths without rescanning the index cache.
    assert not any(n.op_id.endswith(".l3.indexer") for n in nodes)
    owner = _find_node(nodes, ".l2.prepare_indexer_indices")
    l3_attn = _find_node(nodes, ".l3.attn")
    assert owner.op_id in l3_attn.data_deps
    assert all(g.port != PortName("index_cache") for g in l3_attn.port_geometries)
    inputs = {port.port.value: port for port in l3_attn.ports.tensor_inputs}
    rows, topk = inputs["topk_indices"].shape.value
    assert rows > 0 and topk == 512
    assert inputs["topk_lengths"].shape.value == (rows, 1)
    assert inputs["topk_indices"].dtype.value == inputs["topk_lengths"].dtype.value == DTypeCode.INT32
    assert l3_attn.logical_attrs.selection_index_read_bytes.value == rows * topk * 4


def test_kda_mla_hybrid_and_direct_q_mla_e2e() -> None:
    """KDA-MLA hybrid MLA layer emits mla_g without RoPE; direct-Q MLA passes Prefill + Decode E2E."""
    # 1. KDA-MLA hybrid (kimi-k3 L3): mla_do_rope=False, mla_output_gate=True.
    non_mla = frozenset({
        "attn_res_norm", "attn_res_proj", "mlp_res_norm", "mlp_res_proj",
        "latent_down", "latent_norm", "latent_up",
    })
    nodes_k3, missing_k3 = _check_layer_mla_obligations_bound(
        "kimi-k3", layers=4, target_layers=(3,), ignored_non_mla_roles=non_mla,
    )
    assert missing_k3 == {3: []}
    l3_ops = {n.op_id.split(".")[-1] for n in nodes_k3 if n.layer_idx == 3}
    assert "rope" not in l3_ops
    assert {"mla_g", "gated_output", "o_proj"} <= l3_ops
    assert _native_kind_str(_find_node(nodes_k3, ".l3.gated_output")) == "_flash_attention_gate_kernel"

    # 2. Direct-Q MLA (deepseek-v2-lite, q_lora_rank=0): Prefill + Decode end-to-end through real Engine.
    for req in (sim.DecodeRequest(bs=16, ctx=2048), sim.PrefillRequest(bs=2, prompt_len=512)):
        spec = sim.SimulationSpec(
            model="deepseek-v2-lite",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
            parallel=sim.ParallelSpec(tp=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", mlapo=False, kv_cache_dtype="bf16"),
            workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=1),
            admission_tier="counterfactual_hypothesis",
        )
        step = sim.resolve_step(sim.resolve_scenario(spec), req)
        compiled = sim.compile_step(step)
        assert compiled.verified_program is not None
        nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)
        ops = {n.op_id.split(".")[-1] for n in nodes}
        assert "q_proj" in ops and "q_a" not in ops
        assert _find_geom(_find_node(nodes, ".l0.rope"), "cos").geometry.abi_physical_view.rank == 4
        assert _find_geom(_find_node(nodes, ".l0.attn"), "kv_cache").geometry.abi_physical_view.rank == 4
        assert sim.predict(compiled).span_ns > 0


def test_truncated_layer_obligations_and_mqsmla_keypool_bindings() -> None:
    """Truncated layers avoid obligation_deriver IndexError; MQSMLA/keypool MLA roles bind 1:1."""
    non_mla = frozenset({
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "hc_head_fn", "hc_head_base", "hc_head_scale",
        "engram_table_0", "engram_gate_wkv", "engram_q", "engram_k",
    })
    nodes_v41, miss_v41 = _check_layer_mla_obligations_bound(
        "deepseek-v4.1-flash", layers=4, target_layers=(0, 2, 3), ignored_non_mla_roles=non_mla,
    )
    assert miss_v41 == {0: [], 2: [], 3: []}
    _find_node(nodes_v41, ".l2.compress_pool")

    nodes_v4f, miss_v4f = _check_layer_mla_obligations_bound(
        "deepseek-v4-flash", layers=4, target_layers=(0, 2, 3), ignored_non_mla_roles=non_mla,
    )
    assert miss_v4f == {0: [], 2: [], 3: []}
    _find_node(nodes_v4f, ".l2.index_compress_values")
    _find_node(nodes_v4f, ".l2.index_compress_gates")

    nodes_g53f, miss_g53f = _check_layer_mla_obligations_bound(
        "glm-5.3-flash", layers=4, target_layers=(3,), ignored_non_mla_roles=non_mla,
    )
    assert miss_g53f == {3: []}
    l3_pool = _find_node(nodes_g53f, ".l3.cann_key_pool")
    assert l3_pool.state_aliases[0].input_state.state_id.value.endswith(".conv")


def test_int8_index_cache_store_binds_prior_state_and_publishes_both_planes() -> None:
    """Two slots update the rank-local key and scale buffers in a single scatter."""
    spec = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        opt=sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="int8", indexer_kv_dtype="int8"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    compiled = sim.compile_step(sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=512)))
    assert compiled.verified_program is not None and compiled.physical_plan is not None
    store = _find_node(_rank0_nodes(compiled.verified_program.graph.nodes_by_rank), ".l0.index_cache_store")
    (alias,) = store.state_aliases
    assert alias.alias_kind == "paged_slot_scatter" and alias.indexed_by_port.value == PortName("slots")
    assert alias.backing_pool_id == _find_geom(store, "index_cache").geometry.allocated_storage.pool_id
    assert (alias.input_state.version, alias.output_state.version) == (0, 1)
    native = store.execution.lowering.native_implementation.value
    assert native.abi_id.value == "_indexer_quant_cache_int8_kernel"
    assert native.inputs == store.ports.tensor_inputs and native.outputs == store.ports.tensor_outputs
    assert tuple(g.port.value for g in native.inputs) == ("x", "slots", "key_cache", "scale_cache")
    assert tuple(g.port.value for g in native.outputs) == ("key_cache", "scale_cache")
    expected = {"key_cache": (DTypeCode.INT8, (2, 128)), "scale_cache": (DTypeCode.FP16, (2, 1))}
    for target, result in zip(native.inputs[2:], native.outputs, strict=True):
        assert (target.port, target.dtype, target.shape, target.layout) == (result.port, result.dtype, result.shape, result.layout)
        assert (target.dtype.value, target.shape.value) == expected[target.port.value]
        assert not target.producer.present and not target.producer_port.present
        assert (result.producer.value.value, result.producer_port.value) == (store.op_id, result.port)
        assert (target.data_version.value, result.data_version.value) == (0, 1)
    assert {v.output: v.state_version.value for v in produced_values_logical(store)} == {"key_cache": 1, "scale_cache": 1}
    with pytest.raises(ModelingError, match="state_alias_non_monotonic_version"):
        replace(alias, output_state=alias.input_state)

    plan = compiled.physical_plan
    plan.validate_executable_abis()
    for rank, kernels in plan.kernels_by_rank:
        writer = next(op for op in kernels if op.occurrence_key[-1] == store.op_id)
        targets = {p.port_name: p for p in writer.input_ports if p.port_name in expected}
        assert {name: (p.dtype, p.logical_shape) for name, p in targets.items()} == expected
        assert {name: (p.producer_kind, p.producer_rank, p.producer_op_id) for name, p in targets.items()} == {
            "key_cache": ("persistent_buffer", rank, f"r{rank}:index.l0.key_cache"),
            "scale_cache": ("persistent_buffer", rank, f"r{rank}:index.scale.l0.scale_cache"),
        }
    rank, kernels = plan.kernels_by_rank[0]
    writer = next(op for op in kernels if op.occurrence_key[-1] == store.op_id)
    loop = replace(writer, input_ports=tuple(
        replace(p, producer_op_id=store.op_id, producer_kind="op", producer_rank=-1) if p.port_name == "key_cache" else p
        for p in writer.input_ports
    ))
    tampered = replace(plan, kernels_by_rank=(
        (rank, tuple(loop if op is writer else op for op in kernels)), *plan.kernels_by_rank[1:],
    ))
    with pytest.raises(ModelingError, match=r"dangling_input_port_producer:0:s0\.l0\.index_cache_store:key_cache:s0\.l0\.index_cache_store"):
        tampered.validate_executable_abis()


def test_a3_c8kv_prolog_v3_and_quant_lightning_indexer_v2_abi() -> None:
    """A3 C8KV routes prolog_v3 + KvQuantSparseFlashAttention + optional INT8 QuantLightningIndexerV2."""
    for idx_dt, expected_idx_sym in ((None, "aclnnLightningIndexer"), ("int8", "aclnnInnerQuantLightningIndexer")):
        opt = (
            sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="int8", indexer_kv_dtype=idx_dt)
            if idx_dt is not None
            else sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="int8")
        )
        spec = sim.SimulationSpec(
            model="glm-5.2",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            opt=opt,
            expert=sim.ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        )
        step = sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=512))
        compiled = sim.compile_step(step)
        assert compiled.physical_plan is not None
        compiled.physical_plan.validate_executable_abis()
        assert sim.predict(compiled).span_ns > 0
        ops0 = compiled.physical_plan.kernels_by_rank[0][1]
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in ops0}
        assert by_id["s0.l0.mla_prolog.native"] == "aclnnMlaPrologV3WeightNz"
        assert by_id["s0.l0.index_query_rotary"] == "_triton_rope_siso"
        assert by_id["s0.l0.index_rotary"] == "_triton_rope_siso"
        assert by_id["s0.l0.indexer"] == expected_idx_sym
        assert by_id["s0.l0.attn"] == "aclnnKvQuantSparseFlashAttention"
        assert by_id["s0.l3.attn"] == "aclnnKvQuantSparseFlashAttention"
        assert by_id["s0.l0.v_expand"] == "torch_npu.npu_transpose_batchmatmul"
        idx_op = next(op for op in ops0 if op.occurrence_key[-1] == "s0.l0.indexer")
        assert idx_op.input_ports[0].logical_shape == (2, 32, 128)
        if idx_dt == "int8":
            assert "s0.l0.index_query_quantize" in by_id


@pytest.mark.case_timeout(60)
def test_w2b_mla_dsa_abi_and_structural_closure() -> None:
    """Verify Wave 2B ABI fixes (L3 FIA, A3 C8KV SFA, W4A8C8 prolog) & 3D indexer / siso / TBMM / MLAPO."""
    # 1. Shared-indexer L3 (glm-5.3 BF16 & glm-5.2 A5 FP8) + W4A8C8 MlaPrologV3.
    shared_cases = (
        ("glm-5.3", "Ascend910_9362", "rc1", "bf16", "bf16", sim.UNSET, sim.DecodeRequest(bs=4, ctx=1024), "aclnnSparseFlashAttentionVllm"),
        ("glm-5.2", "Ascend950DT_9582", "nightly", "hf_fp8_block", "fp8", sim.UNSET, sim.DecodeRequest(bs=4, ctx=1024), "aclnnKvQuantSparseFlashAttentionVllm"),
        ("glm-5.2", "Ascend910_9362", "rc1", "w4a8c8", "int8", sim.UNSET, sim.DecodeRequest(bs=4, ctx=1024), "aclnnKvQuantSparseFlashAttention"),
    )
    for model, sku, pin, quant, kv_dt, mlapo, req, l3_attn_sym in shared_cases:
        spec = sim.SimulationSpec(
            model=model, hardware=sim.HardwareTarget(sku=sku, num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_dt, mlapo=mlapo),
            expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), req))
        assert compiled.physical_plan is not None
        compiled.physical_plan.validate_executable_abis()
        assert sim.predict(compiled).span_ns > 0
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in compiled.physical_plan.kernels_by_rank[0][1]}
        assert by_id["s0.l3.attn"] == l3_attn_sym
        assert by_id["s0.l0.index_query_rotary"] == "_triton_rope_siso"
        assert by_id["s0.l0.v_expand"] == "torch_npu.npu_transpose_batchmatmul"

    # 2. A3 C8KV decomposed prefill & BF16-weight+C8KV degradation + 3D LightningIndexer [T, 64, 128].
    for quant, decomp_mlapo, decomp_req in (
        ("w8a8_dynamic", False, sim.PrefillRequest(bs=2, prompt_len=256)),
        ("bf16", sim.UNSET, sim.DecodeRequest(bs=4, ctx=1024)),
    ):
        spec = sim.SimulationSpec(
            model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype="int8", mlapo=decomp_mlapo),
            expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), decomp_req))
        assert compiled.physical_plan is not None
        compiled.physical_plan.validate_executable_abis()
        assert sim.predict(compiled).span_ns > 0
        ops0 = compiled.physical_plan.kernels_by_rank[0][1]
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in ops0}
        assert by_id["s0.l0.attn"] == "aclnnKvQuantSparseFlashAttention"
        assert by_id["s0.l0.q_absorb"] == "torch_npu.npu_transpose_batchmatmul"
        assert by_id["s0.l0.v_expand"] == "torch_npu.npu_transpose_batchmatmul"
        idx_op = next(op for op in ops0 if op.occurrence_key[-1] == "s0.l0.indexer")
        assert idx_op.input_ports[0].logical_shape[1:] == (64, 128)

    # 3. A3 dense MLA (deepseek-v3.1) explicit MLAPO emits MlaPreprocess; dynamic W8A8 on DS-V3.2 emits PrologV3.
    v31_spec = sim.SimulationSpec(
        model="deepseek-v3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16", mlapo=True),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    v31_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v31_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=1024)))
    assert v31_comp.physical_plan is not None
    v31_comp.physical_plan.validate_executable_abis()
    assert sim.predict(v31_comp).span_ns > 0
    v31_by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in v31_comp.physical_plan.kernels_by_rank[0][1]}
    assert v31_by_id["s0.l0.mla_prolog.native"] == "aclnnMlaPreprocess"
    assert v31_by_id["s0.l0.v_expand"] == "torch_npu.npu_transpose_batchmatmul"

    v32_dyn = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    v32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v32_dyn, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=1024)))
    assert v32_comp.physical_plan is not None
    v32_comp.physical_plan.validate_executable_abis()
    assert sim.predict(v32_comp).span_ns > 0
    v32_by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in v32_comp.physical_plan.kernels_by_rank[0][1]}
    assert v32_by_id["s0.l0.mla_prolog.native"] == "aclnnMlaPreprocess"
    assert v32_by_id["s0.l0.index_query_rotary"] == "_triton_rope_siso"


def test_dsv32_fused_qkv_and_k_weights_projections_preserve_4d_views() -> None:
    """Fused qkv_a_proj/k_weights_proj emit Slice/Cast affine glue while keeping 4D RoPE/KV views."""
    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        opt=sim.OptimizationSpec(quant="w4a8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512))
    compiled = sim.compile_step(step)
    assert compiled.physical_plan is not None
    assert compiled.verified_program is not None
    compiled.physical_plan.validate_executable_abis()
    by_id = {op.occurrence_key[-1]: op for op in compiled.physical_plan.kernels_by_rank[0][1]}
    assert by_id["s0.l0.qkv_a_proj"].abi_binding.aclnn_symbol == "aclnnMatmul"
    assert by_id["s0.l0.k_weights_proj"].abi_binding.aclnn_symbol == "aclnnMatmul"
    assert by_id["s0.l0.kv_norm.affine.before.output.0"].abi_binding.device_kernel_expansion == ("Slice",)
    assert by_id["s0.l0.index_norm.affine.before.output.0"].abi_binding.device_kernel_expansion == ("Slice",)
    assert by_id["s0.l0.index_norm.affine.before.output.1"].abi_binding.device_kernel_expansion == ("Cast",)
    nodes = _rank0_nodes(compiled.verified_program.graph.nodes_by_rank)
    assert _find_geom(_find_node(nodes, ".l0.rope"), "cos").geometry.abi_physical_view.rank == 4
    assert _find_geom(_find_node(nodes, ".l0.attn"), "kv_cache").geometry.abi_physical_view.rank == 4


def test_w2c_kimi_v_expand_v2b_alignment_and_mlapo() -> None:
    """Kimi-K3/K3.1 v_expand view has consistent rank; V2b aligns MLAPO, SFA, 3D indexer, and InterleaveRope."""
    for model, sku, pin, quant, kv_dt in (
        ("kimi-k3", "Ascend910_9362", "rc1", "bf16", "bf16"),
        ("kimi-k3.1", "Ascend950DT_9582", "nightly", "w4a8_mxfp", "fp8"),
    ):
        spec = sim.SimulationSpec(
            model=model, hardware=sim.HardwareTarget(sku=sku, num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_dt),
            expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
        assert compiled.physical_plan is not None
        compiled.physical_plan.validate_executable_abis()
        assert sim.predict(compiled).span_ns > 0

    # A3 dense MLA PD-decode emits MlaPreprocess under W8A8 and W4A8C8.
    for quant, kv_dt in (("w8a8_dynamic", "bf16"), ("w4a8c8", "int8")):
        spec = sim.SimulationSpec(
            model="deepseek-v3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_dt),
            workload=sim.WorkloadSpec(role="decode"),
            expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
        assert compiled.physical_plan is not None
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in compiled.physical_plan.kernels_by_rank[0][1]}
        assert by_id["s0.l0.mla_prolog.native"] == "aclnnMlaPreprocess"

    # DSA BF16/FP8 SparseFlashAttentionVllm & 3D LightningIndexer [T, 1, 2048] + A3 C8KV InterleaveRope.
    for sku, pin, quant, kv_dt in (
        ("Ascend910_9362", "rc1", "w4a8", "bf16"),
        ("Ascend950DT_9582", "nightly", "hf_fp8_block", "bf16"),
    ):
        spec = sim.SimulationSpec(
            model="deepseek-v3.2", hardware=sim.HardwareTarget(sku=sku, num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_dt),
            expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
        assert compiled.physical_plan is not None
        ops0 = compiled.physical_plan.kernels_by_rank[0][1]
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in ops0}
        assert by_id["s0.l0.attn"] == "aclnnSparseFlashAttentionVllm"
        idx_op = next(op for op in ops0 if op.occurrence_key[-1] == "s0.l0.indexer")
        assert idx_op.output_ports[0].logical_shape == (2, 1, 2048)

    c8_decomp = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="int8", mlapo=False),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    c8_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(c8_decomp, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
    assert c8_comp.physical_plan is not None
    c8_by_id = {op.occurrence_key[-1]: op.abi_binding.device_kernel_expansion for op in c8_comp.physical_plan.kernels_by_rank[0][1]}
    assert "InterleaveRope" in c8_by_id["s0.l0.rope"]


def test_w2c_mla_ngp_contracts() -> None:
    """Verify MLA NGP rejections (A3 colocated C8KV, DSv4 TQ4 indexer_kv_dtype, SFA DCP, NGP#19)."""
    cases: tuple[tuple[sim.SimulationSpec, str], ...] = (
        (
            sim.SimulationSpec(
                model="deepseek-v3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
                opt=sim.OptimizationSpec(quant="w4a8c8", kv_cache_dtype="int8"),
                workload=sim.WorkloadSpec(role="colocated"),
                expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
            ),
            "a3_colocated_mla_int8_kv_unsupported",
        ),
        (
            sim.SimulationSpec(
                model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
                opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="turboquant_4bit_nc"),
                expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
            ),
            "turboquant_dsv4_requires_explicit_int8_indexer_kv_dtype",
        ),
        (
            sim.SimulationSpec(
                model="glm-5.3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, dcp=2, sp=False),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
                opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
                expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
            ),
            "sfa_dcp_must_equal_tp",
        ),
        (
            sim.SimulationSpec(
                model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
                parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, dcp=2, sp=False),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="bf16"),
                expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
            ),
            "paired_sfa_dcp_requires_native_c8_or_fp8_kv",
        ),
    )
    for spec, pattern in cases:
        step = sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024))
        with pytest.raises(ModelingError, match=pattern):
            sim.compile_step(step)


def test_w2c_dsv4_mqsmla_partial_rotary_scatter_and_compressor() -> None:
    """DS-V4/V4.1 MQSMLA emits InplacePartialRotaryMul, ScatterNdUpdateSk/KvCompressEpilogV2, and aclnnCompressor."""
    spec_a3 = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=3), admission_tier="structural_probe",
    )
    step_a3 = sim.resolve_step(sim.resolve_scenario(spec_a3, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024))
    built_a3 = build_logical_graph(step_a3, kv_pool_num_blocks=64)
    nodes_a3 = {n.op_id: n for n in _rank0_nodes(built_a3.nodes_by_rank)}
    assert nodes_a3["s0.l0.kv_rotary"].logical_attrs.native_kind.value.value == "InplacePartialRotaryMul"
    assert nodes_a3["s0.l0.q_rotary"].logical_attrs.native_kind.value.value == "InplacePartialRotaryMul"
    assert nodes_a3["s0.l0.output_inverse_rotary"].logical_attrs.native_kind.value.value == "InplacePartialRotaryMul"
    assert nodes_a3["s0.l0.q_head_norm"].semantic_kind == "rmsnorm"
    assert nodes_a3["s0.l0.kv_a"].stream == "dsa_kv_stream"
    assert nodes_a3["s0.l0.kv_cache_store"].stream == "dsa_kv_stream"
    assert nodes_a3["s0.l0.kv_cache_store"].logical_attrs.native_kind.value.value == "ScatterNdUpdateSk"
    assert nodes_a3["s0.l2.compress_pool"].logical_attrs.native_kind.value.value == "aclnnCompressor"
    assert "s0.l2.compress_rotary" not in nodes_a3
    assert nodes_a3["s0.l2.compressed_cache_store"].logical_attrs.native_kind.value.value == "ScatterNdUpdateSk"

    spec_a5 = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="hf_fp8_block", kv_cache_dtype="fp8"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    step_a5 = sim.resolve_step(sim.resolve_scenario(spec_a5, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024))
    built_a5 = build_logical_graph(step_a5, kv_pool_num_blocks=64)
    nodes_a5 = {n.op_id: n for n in _rank0_nodes(built_a5.nodes_by_rank)}
    assert nodes_a5["s0.l0.kv_rotary"].logical_attrs.native_kind.value.value == "InplacePartialRotaryMul"
    assert nodes_a5["s0.l0.q_rotary"].logical_attrs.native_kind.value.value == "InplacePartialRotaryMul"
    assert nodes_a5["s0.l0.kv_cache_store"].logical_attrs.native_kind.value.value == "KvCompressEpilogV2"


def test_w2d_dsv41_pool_dsv4_rotary_view_glm53_sfa_and_v2b_order() -> None:
    """Verify Wave 2D fixes: DS-V4.1 _pool_kernel, DS-V4 input view, GLM-5.3-Flash SFA, k_weights_proj order."""
    # 1. DS-V4 InplacePartialRotaryMul binds valid 'input' attention view (not 'x').
    v4_spec = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    v4_nodes = _rank0_nodes(build_logical_graph(sim.resolve_step(sim.resolve_scenario(v4_spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024))).nodes_by_rank)
    assert _find_node(v4_nodes, ".l0.q_rotary").ports.native_tensor_view.value.port == PortName("input")
    assert _find_node(v4_nodes, ".l0.kv_rotary").ports.native_tensor_view.value.port == PortName("input")

    # 2. DS-V4.1 gated_ring emits FP32 compress_values/gates + _pool_kernel + _cache_update_kernel.
    v41_spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    v41_nodes = _rank0_nodes(build_logical_graph(sim.resolve_step(sim.resolve_scenario(v41_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512))).nodes_by_rank)
    assert _find_node(v41_nodes, ".l2.compress_values").logical_outputs[0].dtype == DTypeCode.FP32
    assert _find_node(v41_nodes, ".l2.compress_pool").execution.lowering.kernel.value.value == "_pool_kernel"
    assert _find_node(v41_nodes, ".l2.compress_ring_cache_update").execution.lowering.kernel.value.value == "_cache_update_kernel"

    # 3. GLM-5.3-Flash A5 MXFP8 PD bs=4 emits KvQuantSparseFlashAttentionVllm and passes conservation.
    g53_spec = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="mxfp8", kv_cache_dtype="int8"),
        workload=sim.WorkloadSpec(role="decode"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    g53_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g53_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert g53_comp.physical_plan is not None
    g53_comp.physical_plan.validate_executable_abis()
    g53_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in g53_comp.physical_plan.kernels_by_rank[0][1]}
    assert g53_syms["s0.l3.attn"] == "aclnnKvQuantSparseFlashAttentionVllm"

    # 4. DS-V3.2 A3 w8a8_dynamic emits k_weights_proj before index_q, MlaPreprocess, and AscendQuantV2.
    v32_spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    v32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v32_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert v32_comp.physical_plan is not None
    v32_ops = [op.occurrence_key[-1] for op in v32_comp.physical_plan.kernels_by_rank[0][1]]
    assert v32_ops.index("s0.l0.k_weights_proj") < v32_ops.index("s0.l0.index_q")
    v32_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in v32_comp.physical_plan.kernels_by_rank[0][1]}
    assert v32_syms["s0.l0.mla_prolog.native"] == "aclnnMlaPreprocess"
    assert v32_syms["s0.l0.o_proj_act_quant"] == "aclnnAscendQuantV3"
    v32_comp.physical_plan.validate_executable_abis()
    by_id = {op.occurrence_key[-1]: op for op in v32_comp.physical_plan.kernels_by_rank[0][1]}
    (payload,) = by_id["s0.l0.o_proj_act_quant"].output_ports
    assert (payload.dtype, payload.logical_shape) == (DTypeCode.INT8, (4, 4096))
    (activation,) = tuple(p for p in by_id["s0.l0.o_proj"].input_ports if p.producer_op_id == "s0.l0.o_proj_act_quant")
    assert (activation.producer_port_name, activation.dtype) == (payload.port_name, DTypeCode.INT8)


def test_w2e_mqsmla_tq4_dcp_pp2_mxfp8_and_aux_stream() -> None:
    """Verify Wave 2E fixes: MQSMLA cr==0 contract, TQ4 INT4/BF16 banks, DCP conservation, PP2 indexer, MXFP8, aux2."""
    # 1. DS-V4.1 MQSMLA cr==0 (l0) attaches PagedAttentionParams contract and compiles/predicts cleanly.
    v4_spec = sim.SimulationSpec(
        model="deepseek-v4.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    v4_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v4_spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
    assert v4_comp.physical_plan is not None
    v4_comp.physical_plan.validate_executable_abis()
    assert sim.predict(v4_comp).span_ns > 0

    # 2. DS-V4-Flash TurboQuant4: l0 BF16 window + l2 INT4 compressed bank + BF16 ori_kv pass ABI validation.
    tq4_spec = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="int4", indexer_kv_dtype="int8"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    tq4_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(tq4_spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024)))
    assert tq4_comp.physical_plan is not None
    tq4_comp.physical_plan.validate_executable_abis()
    packed = next(k for k in dict(tq4_comp.physical_plan.kernels_by_rank)[0] if k.occurrence_key[-1] == "s0.l2.attn")
    assert packed.logical_attrs.qk_rope_head_dim == Slot.of(64)

    # 3. GLM-5.2 DCP=2 passes post-lowering work conservation with DCP-sharded local_pairs.
    dcp_spec = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, dcp=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    dcp_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dcp_spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=2048)))
    assert dcp_comp.physical_plan is not None
    dcp_comp.physical_plan.validate_executable_abis()

    # 4. GLM-5.3 PP=2 resolves cross-stage shared topk producer + emits MlaPrologV4WeightNz under w8a8_mxfp8.
    pp2_spec = sim.SimulationSpec(
        model="glm-5.3", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, pp=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=8), admission_tier="structural_probe",
    )
    pp2_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(pp2_spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=1024)))
    assert pp2_comp.physical_plan is not None
    pp2_comp.physical_plan.validate_executable_abis()
    pp2_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in pp2_comp.physical_plan.kernels_by_rank[0][1]}
    assert pp2_syms["s0.l0.mla_prolog.native"] == "aclnnMlaPrologV4WeightNz"

    # 5. Kimi-K3.1 MSO C8KV routes index_q + Hadamard matmuls to stream 2 (dsa_indexer_aux).
    k31_spec = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="int8", indexer_kv_dtype="int8", multistream_shared_expert=True),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    k31_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(k31_spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024)))
    assert k31_comp.physical_plan is not None
    k31_comp.physical_plan.validate_executable_abis()
    aux2_ops = [op.occurrence_key[-1] for op in k31_comp.physical_plan.kernels_by_rank[0][1] if op.stream_id == 2]
    assert aux2_ops == ["s0.l3.index_q", "s0.l3.index_query_hadamard", "s0.l3.index_key_hadamard"]


def test_w2g_a5_iqc_fp8_dsv32_c8_qsa_store_and_kimi_dcp_parity() -> None:
    """Verify A5 FP8 IQC, Kimi-K3 dense DCP stream, DSv3.2 A3 w8a8c8 decomposed prolog, and QSA 4x row stores."""
    # 1. Kimi-K3.1 A5 W4A8MXFP DCP2 FP8 indexer -> IndexerQuantCache + QuantLightningIndexerV2 + KvQuantSparseFlashAttentionVllm.
    k31_fp8 = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, dp=1, ep=2, dcp=2, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="fp8_e4m3", indexer_kv_dtype="fp8_e4m3", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32, num_experts_per_tok=16),
        admission_tier="structural_probe",
    )
    k31_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(k31_fp8, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=528)))
    assert k31_comp.physical_plan is not None
    k31_comp.physical_plan.validate_executable_abis()
    assert sim.predict(k31_comp).span_ns > 0
    k31_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in k31_comp.physical_plan.kernels_by_rank[0][1]}
    assert k31_syms["s0.l3.index_cache_store"] == "aclnnIndexerQuantCache"
    # The A5 Kimi FP8 DCP2 trace uses the vLLM extension, including
    # candidate scores for the subsequent cross-rank merge.
    assert k31_syms["s0.l3.indexer"] == "aclnnVllmAscendQuantLightningIndexerV2"
    assert k31_syms["s0.l3.attn"] == "aclnnKvQuantSparseFlashAttentionVllm"

    # 2. Kimi-K3 dense MLA DCP2 keeps dcp_query_allgather on primary stream (stream_id == 0).
    k3_dcp = sim.SimulationSpec(
        model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, dp=1, ep=2, dcp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1"),
        opt=sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=16, num_experts_per_tok=16),
        admission_tier="structural_probe",
    )
    k3_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(k3_dcp, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=4108)))
    assert k3_comp.physical_plan is not None
    k3_ops = k3_comp.physical_plan.kernels_by_rank[0][1]
    dcp_ag = next(op for op in k3_ops if op.occurrence_key[-1] == "s0.l3.dcp_query_allgather")
    assert dcp_ag.stream_id == 0

    # 3. DeepSeek-V3.2 A3 w8a8c8 uses decomposed projections (no MlaPrologV3) with TBMM + ScatterNdUpdateSk.
    dsv32_c8 = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8c8", kv_cache_dtype="int8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    dsv32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dsv32_c8, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=332)))
    assert dsv32_comp.physical_plan is not None
    dsv32_comp.physical_plan.validate_executable_abis()
    dsv32_ops = dsv32_comp.physical_plan.kernels_by_rank[0][1]
    assert not any(op.abi_binding.aclnn_symbol == "aclnnMlaPrologV3WeightNz" for op in dsv32_ops)
    assert sum(1 for op in dsv32_ops if op.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul") == 8
    assert sum(1 for op in dsv32_ops if op.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_nd_update_sk") == 8

    # 4. Qwen3.8-Flash-Next QSA pooled layer splits KV and index stores into 4x _store_qsa_rows_kernel.
    qsa_spec = sim.SimulationSpec(
        model="qwen3.8-flash-next", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1"),
        opt=sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=128, num_experts_per_tok=10),
        admission_tier="structural_probe",
    )
    qsa_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(qsa_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=528)))
    assert qsa_comp.physical_plan is not None
    qsa_comp.physical_plan.validate_executable_abis()
    qsa_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in qsa_comp.physical_plan.kernels_by_rank[0][1]}
    for stem in ("kv_cache_store_k", "kv_cache_store", "index_cache_store_raw", "index_cache_store"):
        assert qsa_syms[f"s0.l3.{stem}"] == "_store_qsa_rows_kernel"


def test_w2h_dsv41_krope_glm53_pool_glm51_decomp_and_kv_scatter_xray() -> None:
    """Verify Wave 2H MLA X-Ray fixes: DSv4.1 1-head K-rope + MQSMLA, GLM5.3 PoolKeyIndexer, GLM5.1 decomposed C8KV, and KV scatter."""
    # 1. X-Ray #5 & #3: DS-V4.1 A5 W8A8 emits 1-head index_rotary (1,1,1,128) + 32-head index_query_rotary + MixedQuantSparseFlashMla (0 SparseFlashMla).
    v41_spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32),
        admission_tier="structural_probe",
    )
    v41_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v41_spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512)))
    assert v41_comp.physical_plan is not None
    v41_comp.physical_plan.validate_executable_abis()
    assert sim.predict(v41_comp).span_ns > 0
    v41_ops = {op.occurrence_key[-1]: op for op in v41_comp.physical_plan.kernels_by_rank[0][1]}
    assert v41_ops["s0.l2.index_query_rotary"].input_ports[0].logical_shape == (1, 1, 32, 128)
    assert v41_ops["s0.l2.index_rotary"].input_ports[0].logical_shape == (1, 1, 1, 128)
    assert v41_ops["s0.l2.attn"].abi_binding.aclnn_symbol == "aclnnMixedQuantSparseFlashMla"
    assert not any(op.abi_binding.aclnn_symbol == "aclnnSparseFlashMla" for op in v41_ops.values())

    # 2. X-Ray #6: GLM-5.3-Flash PoolKeyIndexer uses native_rows=T+1 and unpooled index_cols=topk+pool-1 (5,32,128 -> 5,2051).
    g53_spec = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=64),
        admission_tier="structural_probe",
    )
    g53_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g53_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert g53_comp.physical_plan is not None
    g53_comp.physical_plan.validate_executable_abis()
    assert sim.predict(g53_comp).span_ns > 0
    g53_kp = next(op for op in g53_comp.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l3.cann_pool_key_indexer")
    assert g53_kp.input_ports[0].logical_shape == (5, 32, 128)
    assert g53_kp.output_ports[0].logical_shape == (5, 2051)

    # 3. X-Ray #4b: GLM-5.1 A3 W8A8+C8KV takes decomposed path (0 MlaPrologV3, static AscendQuantV2, split Q/K InterleaveRope, ScatterNdUpdateSk).
    g51_spec = sim.SimulationSpec(
        model="glm-5.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="int8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=64),
        admission_tier="structural_probe",
    )
    g51_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g51_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert g51_comp.physical_plan is not None
    g51_comp.physical_plan.validate_executable_abis()
    assert sim.predict(g51_comp).span_ns > 0
    g51_ops = g51_comp.physical_plan.kernels_by_rank[0][1]
    g51_by_id = {op.occurrence_key[-1]: op for op in g51_ops}
    assert not any(op.abi_binding.aclnn_symbol == "aclnnMlaPrologV3WeightNz" for op in g51_ops)
    assert "InterleaveRope" in g51_by_id["s0.l0.rope"].abi_binding.device_kernel_expansion
    assert "InterleaveRope" in g51_by_id["s0.l0.q_rotary"].abi_binding.device_kernel_expansion
    assert g51_by_id["s0.l0.kv_cache_store"].abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_nd_update_sk"
    assert g51_by_id["s0.l0.o_proj_act_quant"].abi_binding.aclnn_symbol == "aclnnAscendQuantV3"
    assert g51_by_id["s0.l0.attn"].abi_binding.aclnn_symbol == "aclnnKvQuantSparseFlashAttention"

    # 4. X-Ray #3: GLM-5.2 decomposed BF16 emits ScatterNdUpdateSk (0 ScatterPaKvCache); DS-V4 A3 BF16 & Kimi-K3.1 A5 BF16 emit 0 SparseFlashMla.
    g52_spec = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_dynamic", kv_cache_dtype="bf16", indexer_kv_dtype="int8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=64),
        admission_tier="structural_probe",
    )
    g52_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g52_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert g52_comp.physical_plan is not None
    g52_comp.physical_plan.validate_executable_abis()
    g52_ops = g52_comp.physical_plan.kernels_by_rank[0][1]
    assert not any("ScatterPaKvCache" in op.abi_binding.device_kernel_expansion for op in g52_ops)
    assert any(op.occurrence_key[-1] == "s0.l0.kv_cache_store" and op.abi_binding.aclnn_symbol == "_C_ascend.npu_scatter_nd_update_sk" for op in g52_ops)

    v4_spec = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=3),
        admission_tier="structural_probe",
    )
    v4_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v4_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert v4_comp.physical_plan is not None
    v4_comp.physical_plan.validate_executable_abis()
    assert not any(op.abi_binding.aclnn_symbol == "aclnnSparseFlashMla" for op in v4_comp.physical_plan.kernels_by_rank[0][1])

    k31_spec = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32),
        admission_tier="structural_probe",
    )
    k31_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(k31_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert k31_comp.physical_plan is not None
    k31_comp.physical_plan.validate_executable_abis()
    k31_ops = {op.occurrence_key[-1]: op for op in k31_comp.physical_plan.kernels_by_rank[0][1]}
    assert k31_ops["s0.l3.attn"].abi_binding.aclnn_symbol == "aclnnSparseFlashAttentionVllm"
    assert not any(op.abi_binding.aclnn_symbol == "aclnnSparseFlashMla" for op in k31_ops.values())


def _compiled_kernel_counts(compiled: CompiledStep) -> Counter[str]:
    assert compiled.physical_plan is not None
    compiled.physical_plan.validate_executable_abis()
    wc = compiled.physical_plan.verify_work_conservation()
    assert wc.present and wc.value.is_clean
    return Counter(k for op in compiled.physical_plan.kernels_by_rank[0][1] for k in op.abi_binding.device_kernel_expansion)


def test_w2i_dsv4_v41_skiptopk_work_conservation_and_pcp_allgather() -> None:
    """Verify DS-V4 SKIPTOPK/MTP work conservation, PCP2 KV allgather (8,576), DS-V4.1 RmsNorm/SFA, and A3 TQ4 scatters."""
    # 1. DS-V4-Flash A3 MTP verify + prefill: clean work conservation + VllmAscendQuantLightningIndexerV2 + Mul + RmsNormDynamicQuant.
    v4f_spec = sim.SimulationSpec(
        model="deepseek-v4-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32), admission_tier="structural_probe",
    )
    v4f_sc = sim.resolve_scenario(v4f_spec, enforce_production_admission=False)
    for req in (sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=1), sim.PrefillRequest(bs=1, prompt_len=256)):
        kc = _compiled_kernel_counts(sim.compile_step(sim.resolve_step(v4f_sc, req)))
        assert kc["VllmAscendQuantLightningIndexerV2"] >= 1
        assert kc["QuantLightningIndexer"] == 0
        assert kc["RmsNormDynamicQuant"] >= 1
        assert kc["TransposeBatchMatMul"] >= 4
        assert kc["ScatterNdUpdateSk"] >= 4

    # 2. DS-V3.2 A3 PCP2-DCP2-TP2: prefill emits pcp_kv_allgather (4,576)->(8,576); decode omits it.
    pcp_spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=1, ep=4, pcp=2, dcp=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=32), admission_tier="structural_probe",
    )
    pcp_sc = sim.resolve_scenario(pcp_spec, enforce_production_admission=False)
    pcp_dec = sim.compile_step(sim.resolve_step(pcp_sc, sim.DecodeRequest(bs=4, ctx=1024)))
    _compiled_kernel_counts(pcp_dec)
    assert pcp_dec.physical_plan is not None
    assert not any(op.occurrence_key[-1].endswith(".pcp_kv_allgather") for op in pcp_dec.physical_plan.kernels_by_rank[0][1])

    pcp_pre = sim.compile_step(sim.resolve_step(pcp_sc, sim.PrefillRequest(bs=1, prompt_len=8)))
    _compiled_kernel_counts(pcp_pre)
    assert pcp_pre.physical_plan is not None
    ag_op = next(op for op in pcp_pre.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l0.pcp_kv_allgather")
    assert ag_op.input_ports[0].logical_shape == (8, 576)
    assert ag_op.output_ports[0].logical_shape == (16, 576)

    # 3. DS-V4.1-Flash A3 decode emits RmsNorm (0 LayerNormV3), all-layer SparseFlashMla (0 FIA), and TransposeBatchMatMul.
    v41_spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32), admission_tier="structural_probe",
    )
    v41_sc = sim.resolve_scenario(v41_spec, enforce_production_admission=False)
    v41_dec = sim.compile_step(sim.resolve_step(v41_sc, sim.DecodeRequest(bs=4, ctx=1024)))
    kc_dec = _compiled_kernel_counts(v41_dec)
    assert kc_dec["LayerNormV3"] == 0
    assert kc_dec["RmsNorm"] >= 16
    # The nightly adapter renames only the device kernel. The ABI remains SparseFlashMla.
    assert v41_dec.physical_plan is not None
    assert sum(op.abi_binding.abi_id == "SparseFlashMla" for op in v41_dec.physical_plan.kernels_by_rank[0][1]) == 4
    assert kc_dec["SparseFlashMlaVllm"] == 4
    assert kc_dec["FusedInferAttentionScore"] == 0
    assert kc_dec["TransposeBatchMatMul"] == 4
    kc_pre = _compiled_kernel_counts(sim.compile_step(sim.resolve_step(v41_sc, sim.PrefillRequest(bs=1, prompt_len=256))))
    assert kc_pre["LayerNormV3"] == 0
    assert kc_pre["FusedInferAttentionScore"] == 4


def test_w2i_glm53_keypool_and_kimi_k31_sharded_dcp_parity() -> None:
    """Verify GLM-5.3-Flash KeyPool/PoolKeyIndexer/pack_indices and Kimi-K3.1 sharded DCP Sort/Merge/KvRmsNormRopeCache."""
    # 1. GLM-5.3-Flash A3 BF16 + A5 FP8 emit full KeyPool pipeline + _pack_indices_kernel + GatherV3/GatherV2.
    for sku, quant, kv_dt, idx_dt, gather_kern in (
        ("Ascend910_9362", "w8a8_dynamic", "bf16", "bf16", "GatherV3"),
        ("Ascend950DT_9582", "w8a8_mxfp8", "fp8_e4m3", "fp8_e4m3", "GatherV2"),
    ):
        g53_spec = sim.SimulationSpec(
            model="glm-5.3-flash", hardware=sim.HardwareTarget(sku=sku, num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_dt, indexer_kv_dtype=idx_dt, graph_capture="full_decode_only"),
            expert=sim.ExpertOverrides(layers=4, n_routed_experts=32), admission_tier="structural_probe",
        )
        kc = _compiled_kernel_counts(sim.compile_step(sim.resolve_step(sim.resolve_scenario(g53_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=2048))))
        assert kc["_pack_indices_kernel"] >= 1
        assert kc["KeyPool"] >= 1
        assert kc["PoolKeyIndexer"] >= 1
        assert kc["_prepare_nonempty_keypool_inputs_kernel"] >= 1
        assert kc[gather_kern] >= 1

    # 2. Kimi-K3.1 A3 DCP4 default (no explicit opt flag) emits KvRmsNormRopeCache + sharded Sort/GatherElementsV2/_merge_owner_prefix.
    k31_a3 = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, dcp=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=16), admission_tier="structural_probe",
    )
    kc_k31 = _compiled_kernel_counts(sim.compile_step(sim.resolve_step(sim.resolve_scenario(k31_a3, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=4096))))
    assert kc_k31["KvRmsNormRopeCache"] >= 1
    assert kc_k31["_prepare_local_sort_inputs"] >= 1
    assert kc_k31["Sort"] >= 2
    assert kc_k31["GatherElementsV2"] >= 2
    assert kc_k31["_pack_candidates"] >= 1
    assert kc_k31["_merge_owner_prefix"] >= 1


def test_w2i_prim_shape_c8kv_views_and_a5_kv_compress_epilog_v2() -> None:
    """Verify 2D RmsNorm, 4D InterleaveRope, 2D ScatterNdUpdateSk on A3 C8KV and 2D KvCompressEpilogV2 out on A5 DS-V4.1."""
    # 1. GLM-5.2 A3 C8KV (bs=4): RmsNorm 2D (4,512) and InterleaveRope 4D (4,1,1,64) / (4,16,1,64).
    g52_c8 = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8c8", kv_cache_dtype="int8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=32), admission_tier="structural_probe",
    )
    g52_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g52_c8, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    _compiled_kernel_counts(g52_comp)
    assert g52_comp.physical_plan is not None
    g52_by_id = {op.occurrence_key[-1]: op for op in g52_comp.physical_plan.kernels_by_rank[0][1]}
    # W8A8C8 declares the same static mode for the two packed weight shards.
    # The physical activation quantizer only writes INT8, never row scales.
    for layer in (0, 1):
        qkv = g52_by_id[f"s0.l{layer}.qkv_act_quant"]
        assert qkv.abi_binding.device_kernel_expansion == ("AscendQuantV2",)
        assert len(qkv.output_ports) == 1 and qkv.output_ports[0].dtype == DTypeCode.INT8
    assert g52_by_id["s0.l0.kv_norm"].input_ports[0].logical_shape == (4, 512)
    assert g52_by_id["s0.l0.kv_norm"].output_ports[0].logical_shape == (4, 512)
    assert g52_by_id["s0.l0.rope"].input_ports[0].logical_shape == (4, 1, 1, 64)
    assert g52_by_id["s0.l0.q_rotary"].input_ports[0].logical_shape == (4, 16, 1, 64)

    # 2. DS-V3.2 A3 C8KV (bs=1): InterleaveRope 4D (1,1,1,64) & (1,128,1,64) (no 1,2112) and ScatterNdUpdateSk (1,656).
    dsv32_c8 = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8c8", kv_cache_dtype="int8", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=32), admission_tier="structural_probe",
    )
    v32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dsv32_c8, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=332)))
    _compiled_kernel_counts(v32_comp)
    assert v32_comp.physical_plan is not None
    v32_by_id = {op.occurrence_key[-1]: op for op in v32_comp.physical_plan.kernels_by_rank[0][1]}
    assert v32_by_id["s0.l0.rope"].input_ports[0].logical_shape == (1, 1, 1, 64)
    assert v32_by_id["s0.l0.q_rotary"].input_ports[0].logical_shape == (1, 128, 1, 64)
    assert v32_by_id["s0.l0.kv_cache_store"].input_ports[0].logical_shape == (1, 656)

    # 3. DS-V4.1-Flash A5 w8a8_mxfp8: TransposeQuantBatchMatMul 3D MX scale + KvCompressEpilogV2 out=(4,512).
    v41_a5 = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="fp8_e4m3", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32), admission_tier="structural_probe",
    )
    v41_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(v41_a5, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=1024)))
    kc_v41 = _compiled_kernel_counts(v41_comp)
    assert kc_v41["TransposeQuantBatchMatMul"] == 4
    assert kc_v41["KvCompressEpilogV2"] >= 4
    assert v41_comp.physical_plan is not None
    kvc_op = next(op for op in v41_comp.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l0.kv_cache_store")
    assert kvc_op.abi_binding.aclnn_symbol == "_C_ascend.kv_compress_epilog_v2"
    assert kvc_op.output_ports[0].logical_shape == (4, 512)


@pytest.mark.parametrize(
    ("model", "sku", "par", "opt", "pin", "spec_cfg", "req", "exp_var"),
    (
        ("deepseek-v4-flash", "Ascend910_9362", sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False), sim.OptimizationSpec(quant="bf16"), "rc1", None, sim.DecodeRequest(bs=2, ctx=1024), "mla_decode"),
        ("deepseek-v4-flash", "Ascend910_9362", sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False), sim.OptimizationSpec(quant="bf16"), "rc1", None, sim.PrefillRequest(bs=1, prompt_len=256), "mla_prefill"),
        ("deepseek-v4-flash", "Ascend910_9362", sim.ParallelSpec(tp=2, dp=2, ep=4, pp=2, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"), "nightly", sim.SpeculationSpec(method="mtp", proposal_tokens=1), sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=1), "mla_decode"),
        ("deepseek-v4-flash", "Ascend910_9362", sim.ParallelSpec(tp=1, dp=1, ep=2, pcp=2, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic"), "nightly", None, sim.PrefillRequest(bs=1, prompt_len=256), "mla_prefill"),
        ("deepseek-v4-flash-0731", "Ascend910_9362", sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic"), "nightly", None, sim.DecodeRequest(bs=2, ctx=1024), "mla_decode"),
        ("deepseek-v4.1-flash", "Ascend910_9362", sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic"), "nightly", None, sim.PrefillRequest(bs=1, prompt_len=256), "mla_prefill"),
    )
)
def test_w2j_dsv4_fia_predict(
    model: str, sku: str, par: sim.ParallelSpec, opt: sim.OptimizationSpec, pin: str,
    spec_cfg: sim.SpeculationSpec | None, req: sim.DecodeRequest | sim.VerifyRequest | sim.PrefillRequest,
    exp_var: str,
) -> None:
    tp_n = par.tp if isinstance(par.tp, int) else 1
    dp_n = par.dp if isinstance(par.dp, int) else 1
    pp_n = par.pp if isinstance(par.pp, int) else 1
    pcp_n = par.pcp if isinstance(par.pcp, int) else 1
    ep_n = par.ep if isinstance(par.ep, int) else 1
    s_v4 = sim.SimulationSpec(
        model=model, hardware=sim.HardwareTarget(sku=sku, num_devices=max(tp_n * dp_n * pp_n * pcp_n, ep_n)),
        parallel=par, env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin), opt=opt,
        speculation=spec_cfg if spec_cfg is not None else sim.SpeculationSpec(),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=32), admission_tier="structural_probe",
    )
    comp_v4 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(s_v4, enforce_production_admission=False), req))
    _compiled_kernel_counts(comp_v4)
    assert sim.predict(comp_v4).span_ns > 0
    assert comp_v4.physical_plan is not None
    attn0 = next(op for op in comp_v4.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l0.attn")
    assert attn0.abi_binding.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert isinstance(attn0.spec, AttentionKernelSpec) and attn0.spec.variant == exp_var


def test_w2j_qwen4_split_store() -> None:
    # Qwen4-35B-A3B MTP3 with torch_compile=False splits kv_cache_store_k/v without affine port collision.
    q4_spec = sim.SimulationSpec(
        model="qwen4-35b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="ascend-qwen4-preview"),
        opt=sim.OptimizationSpec(quant="w4a8_dynamic", graph_capture="full_decode_only", torch_compile=False),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    q4_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(q4_spec, enforce_production_admission=False), sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=3)))
    _compiled_kernel_counts(q4_comp)
    assert sim.predict(q4_comp).span_ns > 0


def test_w2j_kimi_dcp_forkjoin() -> None:
    # Kimi-K3.1 A5 DCP2 places candidate_gather on cp_comm_stream forked from _pack_candidates -> _merge_owner_prefix.
    k31_dcp = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, dp=1, ep=2, dcp=2, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="fp8_e4m3", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    k31_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(k31_dcp, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=4096)))
    _compiled_kernel_counts(k31_comp)
    assert sim.predict(k31_comp).span_ns > 0
    assert k31_comp.physical_plan is not None
    k31_ks = k31_comp.physical_plan.kernels_by_rank[0][1]
    k31_by_id = {op.occurrence_key[-1]: op for op in k31_ks}
    cg = k31_by_id["s0.l3.candidate_gather"]
    assert cg.stream_id != 0 and cg.stream_id == k31_by_id["s0.l3.dcp_query_allgather"].stream_id
    assert cg.stream_overlap.present
    # A5 AI_CPU enqueues the wait on the first launch of the two-part
    # collective. The actual gather publishes completion to the merge.
    launch = k31_by_id["s0.l3.candidate_gather.aicpu_comm"]
    assert launch.stream_id == cg.stream_id and launch.stream_overlap.present
    assert any(w.event_id.endswith(":s0.l3.candidate_pack") for w in launch.stream_overlap.value.wait_events)
    assert not cg.stream_overlap.value.wait_events
    assert any(s.event_id.endswith(":s0.l3.candidate_gather") for s in cg.stream_overlap.value.signal_events)
    cm = k31_by_id["s0.l3.candidate_merge"]
    assert cm.stream_overlap.present and any(w.event_id.endswith(":s0.l3.candidate_gather") for w in cm.stream_overlap.value.wait_events)
    k31_order = [op.occurrence_key[-1] for op in k31_ks]
    assert k31_order.index("s0.l3.dcp_query_pack") < k31_order.index("s0.l3.candidate_pack")


_SlicePair = tuple[tuple[int, ...], tuple[int, ...]]


@pytest.mark.parametrize(
    ("model", "sku", "par", "opt", "req", "first_pair", "second_pair"),
    (
        ("deepseek-v3.2", "Ascend910_9382", sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic"), sim.DecodeRequest(bs=16, ctx=4096), ((16, 192), (16, 128)), ((16, 192), (16, 64))),
        ("glm-5.2", "Ascend910_9382", sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False), sim.OptimizationSpec(quant="w8a8_dynamic"), sim.DecodeRequest(bs=4, ctx=4096), ((4, 160), (4, 128)), ((4, 160), (4, 32))),
        ("glm-5.3-flash", "Ascend950DT_9582", sim.ParallelSpec(tp=2, dp=2, ep=4, sp=True), sim.OptimizationSpec(quant="w8a8_mxfp8", flashcomm1=True), sim.DecodeRequest(bs=4, ctx=4096), ((4, 12576), (4, 12288)), ((4, 12576), (4, 32))),
    )
)
def test_w2j_adjacent_slice_order(
    model: str, sku: str, par: sim.ParallelSpec, opt: sim.OptimizationSpec, req: sim.DecodeRequest,
    first_pair: _SlicePair, second_pair: _SlicePair,
) -> None:
    s_sl = sim.SimulationSpec(
        model=model, hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=par, env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=opt, expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    c_sl = sim.compile_step(sim.resolve_step(sim.resolve_scenario(s_sl, enforce_production_admission=False), req))
    assert c_sl.physical_plan is not None
    l0_slices = [
        (op.input_ports[0].physical_shape, op.output_ports[0].physical_shape)
        for op in c_sl.physical_plan.kernels_by_rank[0][1]
        if op.occurrence_key[-1].startswith("s0.l0.") and op.abi_binding.device_kernel_expansion == ("Slice",)
    ]
    assert l0_slices.index(first_pair) < l0_slices.index(second_pair)
