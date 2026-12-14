# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-2 ContextParallel/Draft/DSpark/Replay SSA builders."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.draft_geometry import native_draft_layer_plans
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    FusionPassFeatureConfig,
    GraphCaptureFeatureConfig,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    ResolvedFeaturePlan,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    context_parallel_attention,
    context_parallel_geometry,
    context_parallel_ops,
    draft_builders,
    draft_gqa_builders,
    dspark_draft_builders,
    leaf_replay,
    matrix_replay,
)
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms
from mindie_agent.sim.prediction.program.stages import KernelProgram, ParallelProgram
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.primitives.loader import bind_primitive_table
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "ascend910_9392"
_A5 = "ascend950dt_9582"
_FRONTEND_DIR = (
    Path(__file__).resolve().parents[3]
    / "mindie_agent"
    / "sim"
    / "prediction"
    / "frontend"
)
_B3_CP_DRAFT_FILES = (
    "context_parallel_attention.py",
    "context_parallel_geometry.py",
    "context_parallel_ops.py",
    "draft_builders.py",
    "draft_gqa_builders.py",
    "dspark_draft_builders.py",
    "leaf_replay.py",
    "matrix_replay.py",
)
_MAX_LOC = 900
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op",
    "comm_op",
    "gemm_op",
    "vector_op",
    "cache_store_op",
})
_FORBIDDEN_PARALLEL_SHAPES = frozenset({
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "input_shape",
    "output_shape",
})
_FORBIDDEN_LEGACY_KWARGS = frozenset({
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "flops",
    "vector_ops",
    "hbm_bytes",
    "mte2_bytes",
    "mte3_bytes",
    "link_bytes",
    "recipe",
})


def test_b3_cp_draft_ast_lock_zero_bridge_and_pure_logical_cores() -> None:
    """All 8 leaves have 0 legacy bridge calls, 0 legacy op builders, <= 900 LOC, and pure *_logical cores."""
    for filename in _B3_CP_DRAFT_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        lines = source.splitlines()
        assert len(lines) <= _MAX_LOC, f"{filename} exceeds {_MAX_LOC} LOC ({len(lines)})"
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still calls legacy bridge {node.attr}")
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still references legacy bridge {node.id}")
            if isinstance(node, ast.Call):
                callee = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else ""
                )
                assert callee not in _FORBIDDEN_OP_BUILDERS, f"{filename}:{node.lineno} calls {callee}"
                for kw in node.keywords:
                    if kw.arg in _FORBIDDEN_PARALLEL_SHAPES and callee in {"replace", "OpPortContract"}:
                        raise AssertionError(
                            f"{filename}:{node.lineno} passes forbidden parallel shape kwarg {kw.arg}"
                        )
        logical_fns = [
            fn for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical")
        ]
        assert logical_fns, f"{filename} must define at least one *_logical core function"
        for fn in logical_fns:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                    raise AssertionError(f"{filename}:{sub.lineno} ({fn.name}) accesses .recipe")
                if isinstance(sub, ast.Call):
                    callee = sub.func.id if isinstance(sub.func, ast.Name) else (
                        sub.func.attr if isinstance(sub.func, ast.Attribute) else ""
                    )
                    for kw in sub.keywords:
                        if kw.arg in _FORBIDDEN_LEGACY_KWARGS and not (
                            kw.arg == "recipe" and callee == "NativeCallDeclaration"
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_context_parallel_geometry_quantized_allreduce_logical_invariants() -> None:
    """rewrite_quantized_allreduce_logical emits pure SSA quant/AR/dequant preserving sharded assembled_shape."""
    runtime = Software(parallel=ParallelSpec(tp=4))
    a2_machine = Hardware("Ascend910B4", (), (), arch_family="A2")
    feature_plan = ResolvedFeaturePlan(
        stack_id="vllm-ascend", feature_track="shipping", phase="decode", role="colocated",
        features=(), capture=GraphCaptureFeatureConfig(),
        parallel=ParallelShardingFeatureConfig(
            quantized_allreduce_dtype="int8", quantized_allreduce_min_numel=1,
        ),
        moe=MoeRoutingFeatureConfig(), fusions=FusionPassFeatureConfig(),
        speculative=SpeculativeRecurrentFeatureConfig(),
        serving=ServingAndOffloadFeatureConfig(), essence=EngineFeatureEssenceIR(),
    )
    builder = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    x = builder.input("x", (16, 128), DTypeCode.BF16)
    builder.collective(x, kind="allreduce", axis="tp", group_size=4, name="l0.tp_ar")
    (ar_node,) = builder.emit_logical_nodes()
    ar_node = replace(
        ar_node,
        sharding=replace(
            ar_node.sharding,
            group_axis=Slot.of(AxisName("tp")),
            comm_group_size=Slot.of(4),
            assembled_shape=Slot.of((16, 512)),
        ),
    )

    logical_out = context_parallel_geometry.rewrite_quantized_allreduce_logical(
        (ar_node,), runtime, DTypeCode.BF16, machine=a2_machine, feature_plan=feature_plan,
    )
    assert len(logical_out) == 5
    assert all(isinstance(n, LogicalOpNode) for n in logical_out)
    assert len({n.op_id for n in logical_out}) == 5
    assert all(n.data_deps for n in logical_out[1:])
    assert logical_out[2].semantic_kind == "quantize"
    assert logical_out[3].semantic_kind == "allreduce"
    assert all(n.sharding.quantized_allreduce == Slot.of(True) for n in logical_out)
    assert logical_out[4].sharding.assembled_shape == Slot.of((16, 512))
    assert logical_out[4].logical_outputs[0].shape == (16, 128)
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in logical_out)


def test_context_parallel_ops_logical_cores_invariants() -> None:
    """All context_parallel_ops *_logical builders emit pure SSA LogicalOpNodes with valid contracts."""
    views = (
        RequestView.create("req0", 4, 64, False, "decode", draft_verify=False, draft_prepare=False),
    )
    # 1. DCP query gather
    q_nodes, q_id, q_heads, q_rows = context_parallel_ops.emit_dcp_query_gather_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="decode",
        deps=("l0.q_nope",), rows=4, local_heads=16, head_width=192, act_dtype="bf16",
        tp_gather=2, dp_width=1, pack_inputs=True,
    )
    assert q_nodes and all(isinstance(n, LogicalOpNode) for n in q_nodes)
    assert q_id == q_nodes[-1].op_id
    assert q_heads == 32 and q_rows == 4
    assert any(n.semantic_kind == "allgather" for n in q_nodes)
    assert any("l0.q_nope" in n.data_deps for n in q_nodes)

    # 2. SFA index remap + prefill KV gather
    remap_node = context_parallel_ops.emit_sfa_index_remap_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="decode",
        topk_dep="l0.topk", rows=4, topk=2048, layer_dcp=2, interleave=64,
    )
    assert isinstance(remap_node, LogicalOpNode)
    assert remap_node.op_id.startswith("l0.") and "l0.topk" in remap_node.data_deps
    assert remap_node.logical_outputs[0].shape == (4, 2048)

    kv_node = context_parallel_ops.emit_sfa_prefill_kv_gather_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="prefill",
        store_dep="l0.kv_store", prefill_context_rows=64, kv_row_bytes=1152, layer_dcp=2, kv_dtype="bf16",
    )
    assert kv_node is not None and isinstance(kv_node, LogicalOpNode)
    assert kv_node.semantic_kind == "allgather" and "l0.kv_store" in kv_node.data_deps
    assert kv_node.sharding.comm_group_size == Slot.of(2)

    # 3. MTP current attention
    mtp_node = context_parallel_ops.emit_mtp_current_attention_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="decode",
        deps=("l0.q",), views=views, local_heads=16, qk_dim=192, v_dim=128, act_dtype="bf16",
    )
    assert isinstance(mtp_node, LogicalOpNode)
    assert mtp_node.semantic_kind == "attention" and "l0.q" in mtp_node.data_deps
    assert mtp_node.logical_outputs[0].shape == (4, 16, 128)

    # 4. DCP output exchange combine
    comb_nodes, comb_id = context_parallel_ops.emit_dcp_output_exchange_combine_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="decode",
        deps=("l0.attn",), rows=4, local_heads=16, v_dim=128, act_dtype="bf16",
        pcp_factor=1, tp_gather=2, dp_width=1,
    )
    assert comb_nodes and all(isinstance(n, LogicalOpNode) for n in comb_nodes)
    assert comb_id == comb_nodes[-1].op_id
    assert any("l0.attn" in n.data_deps for n in comb_nodes)
    assert any(n.semantic_kind == "alltoall" for n in comb_nodes)

    # 5. PCP v4.1 C2 ring gather/write, kv allgather, hidden gather/restore, o_proj weight AG
    prefill_views = (
        RequestView.create("req0", 256, 0, True, "prefill", draft_verify=False, draft_prepare=False),
    )
    rg_node = context_parallel_ops.emit_v41_pcp_c2_ring_gather_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="prefill",
        deps=("l0.kv",), views=prefill_views, pcp=2, compressor_width=576, head_dim=128,
    )
    assert rg_node is not None and isinstance(rg_node, LogicalOpNode)
    assert rg_node.semantic_kind == "allgather" and "l0.kv" in rg_node.data_deps

    rw_node = context_parallel_ops.emit_v41_pcp_c2_ring_write_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="prefill",
        deps=(rg_node.op_id,), views=prefill_views, compressor_width=576, head_dim=128, num_ring_rows=8,
    )
    assert rw_node is not None and isinstance(rw_node, LogicalOpNode)
    assert rg_node.op_id in rw_node.data_deps and rw_node.logical_outputs

    pcp_kv_node = context_parallel_ops.emit_pcp_kv_allgather_logical(
        op_id="l0.pcp_kv_ag", source="l0.kv_store", stage=0, layer=0,
        requests=("req0",), phase="prefill", rows=64, width=576, pcp=2, dtype="bf16",
    )
    assert isinstance(pcp_kv_node, LogicalOpNode)
    assert pcp_kv_node.op_id == "l0.pcp_kv_ag" and pcp_kv_node.semantic_kind == "allgather"
    assert pcp_kv_node.data_deps == ("l0.kv_store",)

    hg_nodes, hg_id = context_parallel_ops.emit_pcp_hidden_gather_restore_logical(
        prefix="l0", gather_name="pcp_ag", restore_name="pcp_restore",
        stage=0, layer=0, requests=("req0",), mode="prefill", dep="l0.in",
        local_rows=32, global_rows=64, hidden=1024, pcp=2, act_dtype="bf16",
    )
    assert len(hg_nodes) == 2 and hg_id == "l0.pcp_restore"
    assert all(isinstance(n, LogicalOpNode) for n in hg_nodes)
    assert hg_nodes[0].op_id == "l0.pcp_ag" and hg_nodes[1].data_deps == ("l0.pcp_ag",)

    w_node = context_parallel_ops.emit_pcp_o_proj_weight_allgather_logical(
        prefix="l0", stage=0, layer=0, requests=("req0",), mode="prefill",
        deps=("l0.attn",), weight_bytes=16 * 1024 * 1024, pcp=2, weight_dtype="bf16",
    )
    assert isinstance(w_node, LogicalOpNode)
    assert w_node.semantic_kind == "allgather" and "l0.attn" in w_node.data_deps


def test_context_parallel_attention_lse_expansion_and_paired_batch_logical_invariants() -> None:
    """expand_dcp_lse_eager_kernels_logical / expand_dcp_merge_call_logical emit pure SSA DAGs."""
    builder = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    x = builder.input("x", (8, 16, 128), DTypeCode.BF16)
    builder.native_vector(
        ((PortName("x"), x),), family=OpFamilyId("dcp_logsumexp_attention_update"),
        output_dtype=Slot.of(DTypeCode.BF16), extra_deps=(NodeId("l0.dcp_alltoall"),),
        name="l0.dcp_lse_merge",
    )
    (merge_node,) = builder.emit_logical_nodes()
    merge_node = replace(merge_node, sharding=replace(merge_node.sharding, cp=Slot.of(4)))

    eager_nodes = context_parallel_attention.expand_dcp_lse_eager_kernels_logical(
        merge_node, include_stack=True, local_ids=False,
    )
    assert eager_nodes and all(isinstance(n, LogicalOpNode) for n in eager_nodes)
    assert len({n.op_id for n in eager_nodes}) == len(eager_nodes)
    assert all(n.data_deps for n in eager_nodes[1:])
    assert eager_nodes[0].op_id == "l0.dcp_lse_merge.lse_stack"
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in eager_nodes)

    call_nodes = context_parallel_attention.expand_dcp_merge_call_logical(merge_node)
    assert call_nodes and all(isinstance(n, LogicalOpNode) for n in call_nodes)
    assert len({n.op_id for n in call_nodes}) == len(call_nodes)
    assert all(n.data_deps for n in call_nodes[1:])
    assert call_nodes[0].op_id == "amax" and call_nodes[-1].op_id == "cast16"

    # Also verify bind_float_sparse_attention_logical runs cleanly as a pure SSA no-op on non-matching nodes.
    case = api.compose_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1, "tp": 4})
    views = (RequestView.create("req0", 1, 64, False, "decode", draft_verify=False, draft_prepare=False),)
    bound_nodes = context_parallel_attention.bind_float_sparse_attention_logical(
        (merge_node,), [merge_node.op_id], model=case.model, plan=case.model.layer_plans[0],
        views=views, runtime=case.runtime,
    )
    assert len(bound_nodes) == 1 and isinstance(bound_nodes[0], LogicalOpNode)


def test_dspark_draft_builders_logical_cores_and_markov_sampling_invariants() -> None:
    """dspark_draft_builders *_logical cores emit pure SSA nodes with typed NativeCallDeclarations."""
    case = api.compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16",
        "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
    })
    spine = CanonicalOriginSpine(case)
    draft = spine.case.model.auxiliary.value.dspark.value
    layer_common = {"stage": 0, "layer": 0, "requests": ("req0",), "phase": "draft"}

    # 1. build_prolog_quant_logical
    q_node = dspark_draft_builders.build_prolog_quant_logical(
        name="draft0.s0.l0.prolog_quant", norm_id="draft0.s0.l0.norm1",
        draft=draft, rows=4, prolog_dtype="int8", layer_common=layer_common,
    )
    assert isinstance(q_node, LogicalOpNode)
    assert q_node.op_id == "draft0.s0.l0.prolog_quant.mla_prolog_v3.quantize"
    assert q_node.semantic_kind == "quantize"
    assert q_node.data_deps == ("draft0.s0.l0.norm1",)
    assert q_node.logical_outputs[0].dtype == DTypeCode.INT8

    # 2. build_prolog_head_adjustment_logical
    adj_nodes, qn_ready, qr_ready = dspark_draft_builders.build_prolog_head_adjustment_logical(
        layer_prefix="draft0.s0.l0", prolog_id="draft0.s0.l0.mla_prolog",
        rows=4, prepared_heads=16, local_heads=16, kv_lora_rank=draft.kv_lora_rank,
        qk_rope_head_dim=draft.qk_rope_head_dim, dtype="bf16", staging_scatter=True,
        layer_common=layer_common,
    )
    assert adj_nodes and all(isinstance(n, LogicalOpNode) for n in adj_nodes)
    assert qn_ready and qr_ready
    assert all("draft0.s0.l0.mla_prolog" in n.data_deps or n.data_deps for n in adj_nodes)

    # 3. build_markov_sampling_logical + expand_markov_sampling_op_groups_logical
    builder = LogicalGraphBuilder(layer_idx=-1, role="draft", stage=0, requests=("req0",))
    logits_in = builder.input("logits", (4, 1024), DTypeCode.BF16)
    builder.native_vector(
        ((PortName("x"), logits_in),), family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(DTypeCode.BF16), name="draft0.markov_bias_0",
    )
    (logits_node,) = builder.emit_logical_nodes()

    samp_nodes = dspark_draft_builders.build_markov_sampling_logical(
        logits_node=logits_node, step_index=0, prefix="draft0.", rows=4, vocab_size=1024,
        dtype="bf16", stage=0, requests=("req0",), phase="draft",
    )
    assert samp_nodes and all(isinstance(n, LogicalOpNode) for n in samp_nodes)
    assert len({n.op_id for n in samp_nodes}) == len(samp_nodes)
    assert all(n.data_deps for n in samp_nodes)
    assert samp_nodes[-1].semantic_kind == "sampling"
    assert all(
        n.execution.lowering.native_implementation.present
        and isinstance(n.execution.lowering.native_implementation.value, NativeCallDeclaration)
        for n in samp_nodes
    )

    exp_groups = dspark_draft_builders.expand_markov_sampling_op_groups_logical(
        (samp_nodes,), machine=spine.case.machine, runtime=spine.case.runtime,
    )
    assert len(exp_groups) == 1 and exp_groups[0]
    assert all(isinstance(n, LogicalOpNode) for grp in exp_groups for n in grp)


def test_draft_builders_and_draft_gqa_builders_logical_cores_and_barrier_ssa() -> None:
    """draft_builders and draft_gqa_builders emit native barrier and context LogicalOpNodes."""
    case = api.compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16",
        "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
    })
    spine = CanonicalOriginSpine(case)
    target = spine.case.model
    draft = target.auxiliary.value.dspark.value
    common = {"stage": 0, "layer": -1, "requests": ("req0",), "phase": "draft"}

    # 1. Native barrier LogicalOpNode when query_rows == 0
    bar_node, bar_id = draft_builders.emit_context_query_ready_logical(
        deps=("draft0.proj",), rows=8, query_rows=0, prefix="draft0.", draft=draft, common=common,
    )
    assert isinstance(bar_node, LogicalOpNode)
    assert bar_node.semantic_kind == "barrier"
    assert bar_node.quant_role == "barrier"
    assert bar_node.data_deps == ("draft0.proj",)
    assert bar_node.control_deps == ("draft0.proj",)
    assert bar_id == bar_node.op_id

    # 2. Embedding query ready path when query_rows > 0
    emb_node, emb_id = draft_builders.emit_context_query_ready_logical(
        deps=("draft0.proj",), rows=8, query_rows=4, prefix="draft0.", draft=draft, common=common,
    )
    assert isinstance(emb_node, LogicalOpNode) and emb_node.semantic_kind == "embedding" and emb_id == emb_node.op_id

    # 3. draft_builders.prepare_logical (shared_compressed_kv + MLA KV scatter + GQA fused_kv_bank)
    builder = LogicalGraphBuilder(layer_idx=-1, role="draft", stage=0, requests=("req0",))
    p_in = builder.input("x", (8, draft.hidden_size), DTypeCode.BF16)
    builder.native_vector(
        ((PortName("x"), p_in),), family=OpFamilyId("rmsnorm"),
        output_dtype=Slot.of(DTypeCode.BF16), name="draft0.main_norm",
    )
    (proj_node,) = builder.emit_logical_nodes()
    views = (RequestView.create("req0", 4, 64, False, "decode", draft_verify=True, draft_prepare=True),)

    mla_nodes, mla_ready = draft_builders.prepare_logical(
        projection=proj_node, model=target, draft=draft, rows=8, query_rows=4,
        prefix="draft0.", stage=0, requests=("req0",), parallel=spine.case.runtime.parallel,
        rows_by_view=None, views=views, contexts=None, block=None, use_prolog_v3=False,
        runtime=spine.case.runtime, machine=spine.case.machine,
    )
    assert mla_nodes and mla_ready
    assert all(isinstance(n, LogicalOpNode) for n in mla_nodes)
    assert len({n.op_id for n in mla_nodes}) == len(mla_nodes)
    assert any(n.semantic_kind == "cache_store" for n in mla_nodes)
    assert any(n.op_id == mla_ready for n in mla_nodes)

    # 4. draft_gqa_builders: fused_kv_bank + build_dspark_swa_indices_logical + emit_dspark_aux_attnres_taps_logical
    gqa_draft = replace(
        draft, layers=2, num_heads=32, num_kv_heads=8, head_dim=128,
        attention_kind="gqa", context_projection_mode="fused_kv_bank",
        sliding_window=2048, kv_dtype="bf16", independent_context=True,
    )
    gqa_nodes, gqa_ready = draft_gqa_builders.prepare_gqa_context_logical(
        projection=proj_node, model=target, draft=gqa_draft, rows=8, query_rows=4,
        prefix="draft0.", stage=0, requests=("req0",), parallel=spine.case.runtime.parallel,
        owned_scatter_rows_fn=draft_builders.owned_scatter_rows,
        rows_by_view=None, views=views, contexts=None, block=None,
    )
    assert gqa_nodes and gqa_ready
    assert all(isinstance(n, LogicalOpNode) for n in gqa_nodes)
    assert len({n.op_id for n in gqa_nodes}) == len(gqa_nodes)
    assert any(n.op_id == gqa_ready for n in gqa_nodes)
    gqa_bar_nodes, gqa_bar_ready = draft_gqa_builders.prepare_gqa_context_logical(
        projection=proj_node, model=target, draft=gqa_draft, rows=8, query_rows=0,
        prefix="draft0.", stage=0, requests=("req0",), parallel=spine.case.runtime.parallel,
        owned_scatter_rows_fn=draft_builders.owned_scatter_rows,
        rows_by_view=None, views=views, contexts=None, block=None,
    )
    assert gqa_bar_ready.endswith("context_query_ready")
    assert any(n.semantic_kind == "barrier" and n.quant_role == "barrier" for n in gqa_bar_nodes)

    swa_node = draft_gqa_builders.build_dspark_swa_indices_logical(
        gqa_draft, views, prefix="draft0.", stage=0, rows=4,
    )
    assert isinstance(swa_node, LogicalOpNode)
    assert swa_node.op_id.startswith("draft0.") and swa_node.logical_outputs

    # emit_dspark_aux_attnres_taps_logical on non-matching graph preserves pure SSA nodes
    draft_plans = native_draft_layer_plans(target, draft)
    draft_model = replace(target, layers=len(draft_plans), layer_plans=draft_plans)
    tap_nodes = draft_gqa_builders.emit_dspark_aux_attnres_taps_logical(
        mla_nodes, model=draft_model, runtime=spine.case.runtime, mode="draft",
    )
    assert all(isinstance(n, LogicalOpNode) for n in tap_nodes)


def test_leaf_replay_logical_core_typed_dispatch() -> None:
    """leaf_replay *_logical uses strongly-typed semantic_kind / ffn_role with 0 .recipe dispatch."""
    case = api.compose_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    programs = leaf_replay.LeafReplayPrograms(ExecutionPrograms(), case)
    views = (RequestView.create("req0", 1, 64, False, "decode", draft_verify=False, draft_prepare=False),)
    geometry = Geometry(case.machine.dies[0].aic_count, requests=views, rank=0)

    # 1. Sampling node -> declared_sampling via semantic_kind == "sampling"
    sb = LogicalGraphBuilder(layer_idx=-1, role="decode", stage=0, requests=("req0",))
    sb.native_vector(
        ((PortName("x"), sb.input("x", (1, 1024), DTypeCode.BF16)),),
        family=OpFamilyId("sampling"), output_dtype=Slot.of(DTypeCode.BF16), name="draft0.sample_0",
    )
    (samp_node,) = sb.emit_logical_nodes()
    iso_samp = leaf_replay.isolate_for_replay_logical(samp_node)
    assert iso_samp.data_deps == () and iso_samp.control_deps == ()
    phys_samp = programs.physical_logical(samp_node, geometry)
    assert phys_samp.abi_binding.implementation_id == "declared_sampling"
    spec_contract = leaf_replay.speculative_contract_logical(samp_node, views, runtime=case.runtime)
    assert spec_contract.num_speculative_tokens == 0
    assert leaf_replay.declared_kernel_logical(samp_node) is None

    # 2. route_normalize node -> route_normalize via execution.moe.ffn_role == Slot.of("route_normalize")
    rb = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    rb.native_vector(
        ((PortName("x"), rb.input("x", (4, 8), DTypeCode.FP32)),),
        family=OpFamilyId("vector"), output_dtype=Slot.of(DTypeCode.FP32), name="l0.route_norm",
    )
    (rn_node,) = rb.emit_logical_nodes()
    rn_node = replace(
        rn_node,
        execution=replace(
            rn_node.execution,
            moe=replace(rn_node.execution.moe, ffn_role=Slot.of("route_normalize")),
        ),
    )
    phys_rn = programs.physical_logical(rn_node, geometry)
    assert phys_rn.abi_binding.implementation_id == "route_normalize"
    assert phys_rn.occurrence_key == (0, 0, 0, "l0.route_norm")
    assert phys_rn.source_logical_ids == ("l0.route_norm",)


def test_matrix_replay_logical_core_dense_grouped_and_k_axis() -> None:
    """matrix_replay *_logical lowers dense, grouped, and k_axis SSA GEMM nodes natively."""
    case = api.compose_case("deepseek-v3.2", _A3, options={"admission_mode": _PROBE, "layers": 1, "tp": 1})
    die = case.machine.dies[0]
    dp = datapath_for_die(die)
    die_rates = dict(die.rates)
    res_names = {k: k for k in die_rates}
    rates = {k: float(v) / 1000.0 for k, v in die_rates.items()}

    # 1. Dense GEMM with padded_m via output_layout.storage_shape and NZ weight layout
    builder = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("req0",))
    a = builder.input("a", (8, 512), DTypeCode.BF16)
    builder.matmul(a, weight_shape=(256, 512), name="l0.dense_gemm")
    (dense_node,) = builder.emit_logical_nodes()
    dense_node = replace(
        dense_node,
        ports=replace(
            dense_node.ports,
            output_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of((8, 256)), storage_shape=Slot.of((16, 256)),
            )),
        ),
        quant=replace(dense_node.quant, weight_layout=Slot.of("NZ")),
    )
    dense_spec = matrix_replay.matrix_kernel_spec_logical(
        dense_node, dense_node.execution.matrix.value_or(MatrixExecutionDeclaration()),
    )
    assert isinstance(dense_spec, MatrixKernelSpec)
    assert (dense_spec.m, dense_spec.n, dense_spec.k, dense_spec.padded_m) == (8, 256, 512, 16)
    assert dense_spec.layout_b == "NZ"
    wport = matrix_replay.weight_port_logical(dense_node, dense_spec, 1)
    assert wport.port_name == "weight" and wport.logical_shape == (256, 512)

    ctx = RecipeContext(
        dense_node, {}, res_names, rates, die.aic_count,
        compute_peaks=dict(die.compute_peaks), datapath=dp,
        primitive_table=bind_primitive_table(dp.sku, mode="bundled", datapath=Slot.of(dp)),
    )
    recipe = matrix_replay.MatrixReplayRecipe()
    prog_logical = recipe.lower_logical(dense_node, ctx)
    assert isinstance(prog_logical, KernelProgram)
    assert [s.name for s in prog_logical.stages] == ["setup", "matrix"]
    assert prog_logical.stages[1].program.present

    # 2. Grouped MoE GEMM
    grouped_node = replace(
        dense_node,
        op_id="l0.grouped_gemm",
        semantic_kind="grouped_gemm",
        execution=replace(
            dense_node.execution,
            matrix=Slot.of(MatrixExecutionDeclaration()),
            lowering=replace(dense_node.execution.lowering, matrix_groups=Slot.of(4)),
        ),
    )
    grouped_spec = matrix_replay.matrix_kernel_spec_logical(
        grouped_node, grouped_node.execution.matrix.value,
    )
    assert grouped_spec.grouped.present and len(grouped_spec.grouped.value.group_rows) == 4
    prog_grouped = recipe.lower_logical(grouped_node, ctx)
    assert isinstance(prog_grouped, KernelProgram)

    # 3. K-axis split GEMM -> ParallelProgram over k-partitions
    k_axis_node = replace(
        dense_node,
        op_id="l0.k_axis_gemm",
        execution=replace(
            dense_node.execution,
            matrix=Slot.of(MatrixExecutionDeclaration(
                native_matrix_mode=Slot.of("k_axis"),
                group_list_values=Slot.of((256, 256)),
            )),
        ),
    )
    k_prog = recipe.lower_logical(k_axis_node, ctx)
    assert isinstance(k_prog, KernelProgram)
    assert [s.name for s in k_prog.stages] == ["setup", "groups"]
    assert isinstance(k_prog.stages[1].program.value, ParallelProgram)
    assert len(k_prog.stages[1].program.value.programs) == 2
