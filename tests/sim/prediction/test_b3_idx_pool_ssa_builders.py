# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-1B IndexPool / GQA-Indexer pure SSA builders."""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import CacheRepresentation
from mindie_agent.sim.ir.op_domain_contracts import (
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_semantics import (
    CollectiveSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    gqa_indexer_builders,
    gqa_indexer_scores,
    index_cache_builders,
    index_pool_builders,
    index_representation,
    indexer_call_builders,
    indexer_call_contracts,
    indexer_prefix_reads,
    native_index_pool_builders,
    native_index_pool_geometry,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackValue
from mindie_agent.sim.schema.workload import RequestView


@dataclass(frozen=True, slots=True)
class _BindingOptions:
    options: Mapping[str, StackValue]

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_IDX_POOL_FILES = (
    "gqa_indexer_builders.py",
    "gqa_indexer_scores.py",
    "index_cache_builders.py",
    "index_pool_builders.py",
    "index_representation.py",
    "indexer_call_builders.py",
    "indexer_call_contracts.py",
    "indexer_prefix_reads.py",
    "native_index_pool_builders.py",
    "native_index_pool_geometry.py",
)
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op",
    "comm_op",
    "gemm_op",
    "vector_op",
    "cache_store_op",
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
_MAX_FILE_LINES = 900


def test_b3_idx_pool_ast_zero_bridge_and_pure_logical_cores() -> None:
    """All 10 IndexPool/GQA-Indexer leaves have 0 legacy bridge calls, <=900 LOC, and pure *_logical cores."""
    for filename in _B3_IDX_POOL_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        assert len(source.splitlines()) <= _MAX_FILE_LINES, f"{filename} exceeds {_MAX_FILE_LINES} LOC"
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
        logical_fns = [
            fn for fn in tree.body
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
                            callee == "ResourceWorkTerms" and kw.arg == "mte3_bytes"
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_indexer_call_contracts_builders_and_prefix_reads_logical() -> None:
    """indexer_call_contracts, indexer_call_builders, and indexer_prefix_reads emit pure SSA LogicalOpNodes."""
    (li_node,) = indexer_call_builders.make_indexer_node_logical(
        op_id="s0.l0.index_scores", deps=("s0.l0.q", "s0.l0.k"), stage=0, layer=0,
        requests=("r0",), phase="decode", abi=indexer_call_contracts.LIGHTNING_ABI,
        query_tokens=2, scanned_rows=128, index_heads=16, index_dim=64, topk_items=64,
        query_dtype="bf16", cache_dtype="bf16", layout_query="TND",
        layout_key="TND", block_size=128, return_values=True, kv_lens=(128,),
    )
    assert isinstance(li_node, LogicalOpNode)
    assert not li_node.ports.input_shape.present and not li_node.ports.output_shape.present
    assert li_node.source_boundary == "kernel"
    assert len(li_node.logical_outputs) == 2
    assert li_node.execution.kernels.value.sparse_indexer.value.return_values is True

    (msa_node,) = indexer_call_builders.make_indexer_node_logical(
        op_id="s0.l0.msa_scores", deps=("s0.l0.q", "s0.l0.k"), stage=0, layer=0,
        requests=("r0",), phase="prefill", abi=indexer_call_contracts.MSA_ABI,
        query_tokens=4, scanned_rows=20, index_heads=4, index_dim=64, topk_items=16,
        query_dtype="bf16", cache_dtype="bf16", kv_lens=(20,),
    )
    assert msa_node.ports.output_layout.present
    assert msa_node.ports.output_layout.value.storage_shape.value[-1] == 32

    (msa_v2_node,) = indexer_call_builders.make_indexer_node_logical(
        op_id="s0.l0.msa_v2_scores", deps=("s0.l0.q", "s0.l0.k"), stage=0, layer=0,
        requests=("r0",), phase="decode", abi=indexer_call_contracts.MSA_V2_ABI,
        query_tokens=2, scanned_rows=64, index_heads=4, index_dim=64, topk_items=16,
        query_dtype="bf16", cache_dtype="bf16", return_choice=2, kv_lens=(64,),
    )
    assert tuple(out.name for out in msa_v2_node.logical_outputs) == ("sparse_indices", "values")

    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 1, "quant": "bf16",
        "prefix_cache_mode": "shared", "prefix_read_mode": "auto",
    })
    views = (
        RequestView("r0", 1, 256, True, "decode", prefix_tokens=128),
        RequestView("r1", 1, 256, True, "decode", prefix_tokens=128),
    )
    prefixed, plan = indexer_prefix_reads.apply_indexer_prefix_reads_logical(
        li_node, views=views, rows_by_view=(256, 256), shared_rows_by_view=(128, 128),
        row_bytes=66.0, layer_index=0, runtime=case.runtime, kernel_reuse="tile",
    )
    assert plan is not None and plan.read_reuse_applied
    assert prefixed.execution.attention.cert_kv_hbm_read_bytes == Slot.of(plan.unique_hbm_bytes)


def test_index_cache_builders_and_index_representation_logical() -> None:
    """emit_index_cache_write_logical (4 modes) and index_representation_logical emit typed SSA."""
    model = load_model("glm-5.3-flash")
    quant = replace(model.quant.value, index_dtype="int8", index_scale_dtype="fp16")
    plan = next(lp for lp in model.layer_plans if lp.index_kpool == 4)

    (scatter_node,) = index_cache_builders.emit_index_cache_write_logical(
        mode="scatter_pa_kv_cache", prefix="s0.l0", deps=("s0.l0.k", "s0.l0.v"),
        stage=0, layer=0, requests=("r0",), phase="decode", rows=4, dim=128, heads=1,
        input_dtype="bf16", cache_dtype="bf16", value_dim=128, value_heads=1,
    )
    assert scatter_node.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.ScatterPaKvCache))
    assert len(scatter_node.ports.kv_ports) == 2

    (qsa_node,) = index_cache_builders.emit_index_cache_write_logical(
        mode="qsa_dual_pages", prefix="s0.l0", deps=("s0.l0.k",), stage=0, layer=0,
        requests=("r0",), phase="prefill", rows=8, completed_rows=2, dim=64, heads=1,
        input_dtype="bf16", cache_dtype="int8", scale_dtype="fp32", compress_ratio=4,
    )
    assert qsa_node.execution.lowering.native_kind == Slot.of(SymbolName(index_cache_builders.QSA_STORE_ROWS_KERNEL))
    assert qsa_node.execution.attention.valid_store_rows == Slot.of(2)

    (reg_node,) = index_cache_builders.emit_index_cache_write_logical(
        mode="region_summary_update", prefix="s0.l0", deps=("s0.l0.k", "s0.l0.z"),
        stage=0, layer=0, requests=("r0",), phase="prefill", rows=16, completed_rows=2,
        dim=64, heads=1, input_dtype="bf16", cache_dtype="bf16", block_size=8,
    )
    assert reg_node.execution.attention.valid_store_rows == Slot.of(2)
    assert reg_node.execution.attention.tail_rows == Slot.of(8)
    assert reg_node.execution.lowering.native_source.present

    (c8_node,) = index_cache_builders.emit_index_cache_write_logical(
        mode="c8_indexer_quant_cache", prefix="s0.l0", deps=("s0.l0.k",), stage=0, layer=0,
        requests=("r0",), phase="decode", rows=4, dim=128, heads=1,
        input_dtype="bf16", cache_dtype="int8", scale_dtype="fp32",
    )
    assert c8_node.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.IndexerQuantCache))
    assert c8_node.quant.scale_dtype == Slot.of(DTypeCode.FP32)

    repr_nodes, out_id = index_representation.index_representation_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("r0",), phase="decode",
        name="index_key", value="s0.l0.pooled", rows=4, width=plan.index_dim,
        quant=quant, model=model, plan=plan, rotate_basis=True, matmul_quant=quant,
    )
    assert len(repr_nodes) == 3
    assert repr_nodes[0].semantic_kind == "gemm"
    assert repr_nodes[1].semantic_kind == "elementwise"
    assert repr_nodes[2].op_id == out_id and repr_nodes[2].semantic_kind == "quantize"

    payload = TensorGeometry(
        PortName("index_k"), Slot.of(DTypeCode.INT8), Slot.of((4, plan.index_dim)),
        producer=Slot.of(NodeId(out_id)), producer_port=Slot.of(PortName("payload")),
    )
    (store_node,) = index_representation.index_plane_store_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("r0",), phase="decode",
        name="index_store", payload=payload, cache=CacheRepresentation("index_pool", DTypeCode.INT8),
        kind="index_store", control="s0.l0.index_scale_store",
    )
    assert store_node.semantic_kind == "cache_store"
    assert store_node.control_deps == ("s0.l0.index_scale_store",)
    assert store_node.execution.attention.valid_store_rows == Slot.of(4)


def test_gqa_indexer_and_scores_logical_msa_pcp_and_variants() -> None:
    """lower_gqa_indexer_logical and build_index_score_and_topk_logical cover MSA, PCP, QSA, Region, and Dense."""
    case = api.compose_case("minimax-m3", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "pcp": 2, "quant": "bf16",
    })
    msa_plan = next(lp for lp in case.model.layer_plans if lp.indexer and lp.candidate_block_size > 1)
    prefill_views = (RequestView("r0", 64, 0, True, "prefill", global_q_len=128),)
    res = gqa_indexer_builders.lower_gqa_indexer_logical(
        prefix="s0.l0", plan=msa_plan, views=prefill_views, stage=0, deps="s0.l0.norm1",
        model=case.model, parallel=ParallelSpec(tp=1, pcp=2), quant=case.model.quant.value,
        mode="prefill", padded_tokens=64, valid=64, pcp_prefill=True,
        runtime=case.runtime, machine=case.machine,
    )
    assert res.prep_nodes and res.store_nodes and res.tail_nodes
    assert len(res.pcp_nodes) == 1
    pcp_node = res.pcp_nodes[0]
    assert pcp_node.semantic_kind == "allgather"
    assert pcp_node.semantics.present and isinstance(pcp_node.semantics.value, CollectiveSemantics)
    assert pcp_node.semantics.value.ordered_group_ranks == (0, 1)

    mixed_views = (
        RequestView("r0", 32, 0, True, "prefill"),
        RequestView("r1", 1, 256, True, "decode"),
    )
    mixed_nodes, _, mixed_topk, _, _ = gqa_indexer_scores.build_index_score_and_topk_logical(
        prefix="s0.l0", plan=msa_plan, views=mixed_views, stage=0, requests=("r0", "r1"),
        quant=case.model.quant.value, mode="mixed", valid=33, padded_tokens=33,
        idx_heads=msa_plan.index_heads, idx_dim=msa_plan.index_dim,
        row_bytes=float(msa_plan.index_dim * 2), rows_by_view=(1, 3), shared_idx_by_view=(0, 0),
        scored_rows=35, idx_wq_id="s0.l0.index_wq", idx_ready="s0.l0.index_store", idx_ratio=1,
        sel_topk=msa_plan.candidate_topk_blocks, user_pinned_idx=False, runtime=case.runtime,
    )
    assert any(n.semantic_kind == "tensor_view" and n.op_id == mixed_topk for n in mixed_nodes)

    dense_plan = replace(
        msa_plan, candidate_filter=False, candidate_topk_blocks=0,
        candidate_block_size=0, index_topk=64,
    )
    dense_nodes, score_id, topk_id, fused, _ = gqa_indexer_scores.build_index_score_and_topk_logical(
        prefix="s0.l0", plan=dense_plan, views=(RequestView("r0", 2, 128, True, "decode"),),
        stage=0, requests=("r0",), quant=case.model.quant.value, mode="decode", valid=2,
        padded_tokens=2, idx_heads=msa_plan.index_heads, idx_dim=msa_plan.index_dim,
        row_bytes=float(msa_plan.index_dim * 2), rows_by_view=(130,), shared_idx_by_view=(0,),
        scored_rows=260, idx_wq_id="s0.l0.index_wq", idx_ready="s0.l0.index_store", idx_ratio=1,
        sel_topk=64, user_pinned_idx=False, runtime=case.runtime,
    )
    assert not fused and len(dense_nodes) == 2
    assert dense_nodes[0].op_id == score_id and dense_nodes[1].op_id == topk_id


def test_index_pool_and_native_index_pool_logical_cores() -> None:
    """Analytical and native KeyPool *_logical cores + prefix reads + typed producer reorder."""
    case = api.compose_case("glm-5.3-flash", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "quant": "w8a8",
        "prefix_cache_mode": "shared", "prefix_read_mode": "auto",
    })
    model = case.model
    quant = replace(model.quant.value, index_dtype="int8", index_scale_dtype="fp16")
    plan = next(lp for lp in model.layer_plans if lp.index_kpool == 4)

    views_empty = (RequestView("r0", 1, 0, True, "decode"),)
    nodes_empty, stored_empty, _, _, _ = index_pool_builders.producer_logical(
        prefix="s0.l3", stage=0, layer=plan.index, requests=("r0",), phase="decode",
        source="s0.l3.norm1", views=views_empty, plan=plan, model=model, quant=quant,
        matmul_quant=quant, padded_tokens=1,
    )
    assert nodes_empty[-1].op_id == stored_empty and nodes_empty[-1].semantic_kind == "view"

    views_done = (RequestView("r0", 1, 3, True, "decode"),)
    nodes_done, stored_done, _, _, _ = index_pool_builders.producer_logical(
        prefix="s0.l3", stage=0, layer=plan.index, requests=("r0",), phase="decode",
        source="s0.l3.norm1", views=views_done, plan=plan, model=model, quant=quant,
        matmul_quant=quant, padded_tokens=1,
    )
    assert nodes_done[-1].op_id == stored_done and nodes_done[-1].semantic_kind == "cache_store"
    assert any(
        n.semantic_kind == "index_pool" and n.execution.kernels.value.compression_pool.present
        for n in nodes_done
    )

    sel_nodes, packed_id, _ = index_pool_builders.selection_logical(
        prefix="s0.l3", stage=0, layer=plan.index, requests=("r0",), phase="decode",
        query="s0.l3.index_q", weights="s0.l3.index_weights", cache=stored_done,
        prior_nodes=(), views=views_done, plan=plan, model=model, quant=quant,
        padded_tokens=1, score_mode="linear_weighted_query", runtime=case.runtime,
    )
    assert sel_nodes[-1].op_id == packed_id and sel_nodes[-1].semantic_kind == "topk"

    prepared_model = native_index_pool_builders.prepare_model(
        model, case.runtime, _BindingOptions({"tail_capacity": plan.index_kpool * 2}),
    )
    common: native_index_pool_builders._BuilderContext = {
        "phase": "prefill", "stage": 0, "layer": plan.index, "requests": ("r0", "r1"),
    }
    prefill_views = (
        RequestView("r0", 1024, 256, True, "prefill", prefix_tokens=128),
        RequestView("r1", 1024, 256, True, "prefill", prefix_tokens=128),
    )
    nat_prod, nat_stored, _, _, _, _, _ = native_index_pool_builders._producer_logical(
        prefix="s0.l3", common=common, model=prepared_model, builder_quant=prepared_model.quant.value,
        source="s0.l3.norm1", views=prefill_views, plan=plan, quant=prepared_model.quant.value,
        padded_tokens=2048,
    )
    assert nat_prod[-1].op_id == nat_stored
    rollback_cast = next(n for n in nat_prod if n.semantic_kind == "cast")
    assert rollback_cast.semantics.present and isinstance(rollback_cast.semantics.value, VectorSemantics)

    hierarchy = case.machine.dies[0].physical_mechanisms.memory_hierarchy
    nat_sel, nat_anchor, _, prefix_ext, *_ = native_index_pool_builders._selection_logical(
        prefix="s0.l3", common=common, model=prepared_model, builder_quant=prepared_model.quant.value,
        query="s0.l3.index_q", weights="s0.l3.index_weights", cache=nat_stored,
        views=prefill_views, plan=plan, quant=prepared_model.quant.value, padded_tokens=2048,
        hierarchy=hierarchy, runtime=case.runtime,
        shard_sizes=(1024, 1024), physical_rank=0, parallel=case.runtime.parallel, machine=case.machine,
    )
    assert nat_sel[-1].op_id == nat_anchor and prefix_ext is not None
    gather_wire = next(n for n in nat_sel if n.semantic_kind == "allgather")
    assert gather_wire.semantics.present and isinstance(gather_wire.semantics.value, CollectiveSemantics)

    # Verify native_index_pool_geometry._apply_pool_prefix_reads_logical directly and typed reorder.
    updated_idx, ext_b = native_index_pool_geometry._apply_pool_prefix_reads_logical(
        nat_sel[1], views=prefill_views, plan=plan, pool_row_bytes=128,
        runtime=case.runtime, hierarchy=hierarchy,
        kv_hbm_bytes=4096.0, kv_mte2_bytes=8192.0,
    )
    assert ext_b is not None and updated_idx.execution.attention.cert_kv_hbm_read_bytes.present

    tagged_prod = tuple(
        replace(
            n,
            execution=replace(
                n.execution,
                lowering=replace(
                    n.execution.lowering,
                    structure_subgraph_memberships=(StructureMembership("s0.l3.key_pool", Slot.of("key_pool")),),
                ),
            ),
        )
        for n in nat_prod
    )
    pcp_node = LogicalOpNode(
        op_id="s0.l3.pcp_gather", semantic_kind="allgather", layer_idx=plan.index, role="prefill",
        logical_inputs=(TensorSpec("x", (16, 128), DTypeCode.BF16, 4096),),
        logical_outputs=(TensorSpec("output", (32, 128), DTypeCode.BF16, 8192),),
        data_deps=(nat_stored,), control_deps=(), quant_role="collective",
        sharding=replace(gather_wire.sharding, group_axis=Slot.of(AxisName("pcp")), comm_axis=Slot.of(AxisName("pcp"))),
        execution=OpExecutionContract(lowering=OpLoweringContract()),
        stage=0, requests=("r0", "r1"),
    )
    reordered = native_index_pool_builders._restore_producer_order_logical(
        (*tagged_prod, pcp_node, nat_sel[0], nat_sel[1]),
        prefix="s0.l3", prepared=nat_sel[0].op_id, query="s0.l3.index_q", weights="s0.l3.index_weights",
    )
    order = [n.op_id for n in reordered]
    assert order.index(pcp_node.op_id) < order.index(nat_sel[0].op_id)
    state_gather = next(n for n in reordered if n.op_id == nat_prod[0].op_id)
    assert "s0.l3.index_q" in state_gather.data_deps and "s0.l3.index_weights" in state_gather.data_deps
