# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-1B MLA Indexer/Sparse/Offload SSA builders."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import AttentionIndexGeometry, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    indexed_mla_builders,
    mla_candidate_merge,
    mla_index_cache_builders,
    mla_index_operand_builders,
    mla_indexer_builders,
    mla_indexer_declaration,
    mla_indexer_selection,
    quant_indexer_builders,
    sparse_builders,
    sparse_mla_builders,
    sparse_offload_builders,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import MXFP4_INDEXER_NATIVE_KIND
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.frontend.sparse_offload_memory import SparseOffloadConfig
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype, node_primary_shape
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.case import RuntimeStackContext, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "ascend910_9392"
_A5 = "ascend950dt_9582"
_MAX_LOC = 900
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_IDX_MLA_FILES = (
    "indexed_mla_builders.py",
    "mla_candidate_merge.py",
    "mla_index_cache_builders.py",
    "mla_index_operand_builders.py",
    "mla_indexer_builders.py",
    "mla_indexer_declaration.py",
    "mla_indexer_selection.py",
    "quant_indexer_builders.py",
    "sparse_builders.py",
    "sparse_mla_builders.py",
    "sparse_offload_builders.py",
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


def test_b3_idx_mla_ast_zero_legacy_bridge_and_pure_logical_cores() -> None:
    """All 11 MLA Indexer/Sparse/Offload leaves have 0 legacy bridge calls, <=900 LOC, and pure *_logical cores."""
    for filename in _B3_IDX_MLA_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        loc = len(source.splitlines())
        assert loc <= _MAX_LOC, f"{filename} exceeds {_MAX_LOC} LOC ({loc})"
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
                            (kw.arg == "mte3_bytes" and callee in {"ResourceWorkTerms", "replace"})
                            or (kw.arg == "recipe" and callee == "NativeCallDeclaration")
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_indexed_sparse_and_sparse_mla_logical_builders() -> None:
    """indexed_mla_builders, sparse_builders, and sparse_mla_builders *_logical cores emit pure SSA."""
    case = api.compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 1, "quant": "bf16",
    })
    plan = replace(next(lp for lp in case.model.layer_plans if lp.indexer), compress_ratio=1)
    view0 = RequestView.create("req0", 1, 256, True, "decode")
    view1 = RequestView.create("req1", 1, 512, True, "decode")
    sel = select(
        {
            "indexed_attention": {
                "implementation": indexed_mla_builders.IMPLEMENTATION,
                "options": {"scratch_policy": "resident"},
            },
        },
        "indexed_attention",
    )
    assert sel is not None
    attn_geom = AttentionIndexGeometry(
        query_rows=Slot.of(1), logical_heads=Slot.of(plan.num_heads),
        physical_heads=Slot.of(plan.num_heads), head_dim=Slot.of(plan.kv_lora_rank + plan.qk_rope_head_dim),
        top_k=Slot.of(plan.index_topk), context_rows=Slot.of(256), kv_lengths=(257,),
    )
    attn0 = LogicalOpNode(
        op_id="s0.l0.latent_attention0", semantic_kind="attention", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("q", (1, plan.num_heads, 576), DTypeCode.BF16, 2 * plan.num_heads * 576),),
        logical_outputs=(TensorSpec("output", (1, plan.num_heads, 512), DTypeCode.BF16, 2 * plan.num_heads * 512),),
        data_deps=("s0.l0.q_absorb", "s0.l0.kv_store", "s0.l0.index_topk"), control_deps=(),
        quant_role="attention",
        execution=OpExecutionContract(attention=OpAttentionContract(
            indexed_attention_geometry=Slot.of(attn_geom),
            kv_lora_rank=Slot.of(plan.kv_lora_rank),
            compress_ratio=Slot.of(1),
        )),
        stage=0, requests=("req0",),
    )
    attn1 = replace(attn0, op_id="s0.l0.latent_attention1", requests=("req1",))
    with pytest.raises(ModelingError, match="indexed_attention_requires_single_contiguous_sequence"):
        indexed_mla_builders._lower_op_logical(
            attn0, selection=sel, view=view0, views=(view0, view1), plan=plan, parallel=ParallelSpec(),
        )
    bad_sel = select(
        {
            "indexed_attention": {
                "implementation": indexed_mla_builders.IMPLEMENTATION,
                "options": {"scratch_policy": "invalid"},
            },
        },
        "indexed_attention",
    )
    assert bad_sel is not None
    with pytest.raises(ModelingError, match="indexed_attention_scratch_policy_required"):
        indexed_mla_builders._lower_op_logical(
            attn0, selection=bad_sel, view=view0, views=(view0,), plan=plan, parallel=ParallelSpec(),
        )

    batch_rt = Software(kernels={"programs": {"indexed_attention": {"kind": "indexed_attention_pipeline"}}})
    batched_nodes, batched_outs = indexed_mla_builders.batch_analytic_ops_logical(
        (attn0, attn1), (attn0.op_id, attn1.op_id),
        runtime=batch_rt, views=(view0, view1), prefix="s0.l0",
    )
    assert batched_outs == ("s0.l0.latent_attention_batch",)
    assert len(batched_nodes) == 1 and batched_nodes[0].op_id == "s0.l0.latent_attention_batch"
    assert batched_nodes[0].execution.attention.attention_batch == Slot.of(2)

    bf16_idx = sparse_builders.make_bf16_lightning_node_logical(
        query_rows=4, context=512, op_id="s0.l0.bf16_idx", deps=("s0.l0.norm1",),
        stage=0, layer=0, requests=("req0",), phase="prefill",
        heads=16, head_dim=128, topk=256, compression=4, page_size=128,
    )
    assert bf16_idx.source_boundary == "kernel"
    assert bf16_idx.execution.lowering.implementation == Slot.of(sparse_builders.BF16_V2_IMPLEMENTATION)
    assert bf16_idx.execution.kernels.value.sparse_indexer.value.query_dtype == DTypeCode.BF16

    meta_build = LogicalOpNode(
        op_id="s0.l0.meta.build", semantic_kind="attention_metadata", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("metadata", (16,), DTypeCode.INT32, 64),),
        data_deps=("s0.l0.index_topk",), control_deps=(), quant_role="none",
        execution=OpExecutionContract(lowering=OpLoweringContract(
            implementation=Slot.of(sparse_mla_builders.IMPLEMENTATION),
            metadata_schedule=Slot.of("pre_forward"),
        )),
        stage=0, requests=("req0",),
    )
    meta_pub = LogicalOpNode(
        op_id="s0.l0.meta.publish", semantic_kind="copy", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("metadata", (16,), DTypeCode.INT32, 64),),
        logical_outputs=(TensorSpec("metadata", (16,), DTypeCode.INT32, 64),),
        data_deps=("s0.l0.meta.build",), control_deps=(), quant_role="none",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(metadata_schedule=Slot.of("pre_forward")),
            memory=OpMemoryContract(metadata_buffer_publication=Slot.of(True)),
        ),
        stage=0, requests=("req0",),
    )
    consumer = replace(attn0, data_deps=("s0.l0.ready",))
    reordered = sparse_builders.before_forward_logical((consumer, meta_build, meta_pub), "s0.l0.ready")
    assert reordered[0].op_id == "s0.l0.meta.build" and reordered[0].data_deps == ("s0.l0.ready",)
    assert "s0.l0.meta.publish" in reordered[-1].data_deps

    nope_plan = replace(plan, qk_rope_head_dim=0, kv_lora_rank=512, index_topk=128)
    nope_model = replace(
        case.model,
        layer_plans=tuple(nope_plan if lp.index == nope_plan.index else lp for lp in case.model.layer_plans),
    )
    meta_res = sparse_mla_builders._lower_metadata_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
        model=nope_model, views=(view0,), plan=nope_plan, parallel=ParallelSpec(),
        quant=QuantSpec(name="bf16", kv_dtype="bf16"), deps=("s0.l0.index_topk",),
        padded_tokens=1, stage_of=lambda _: 0, layer_groups=((nope_plan.index,),), schedule="pre_forward",
    )
    assert meta_res is not None
    meta_nodes, pub_id = meta_res
    assert len(meta_nodes) == 2 and pub_id.endswith(".publish")
    assert meta_nodes[0].execution.lowering.metadata_call.present
    assert not meta_nodes[0].ports.output_shape.present

    seqs = (SequenceLengthPair(1, 256),)
    req_shapes = (RequestShapeRecord("req0", (1, nope_plan.num_heads, 512)),)
    c8_bound = sparse_mla_builders.bind_nope_c8_attention_logical(
        attn0, model=case.model, plan=nope_plan, rows=1, heads=nope_plan.num_heads,
        topk=128, sequences=seqs, request_shapes=req_shapes,
    )
    assert c8_bound.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm))
    assert not c8_bound.ports.output_shape.present

    a5_meta, a5_attn = sparse_mla_builders.bind_nope_a5_sparse_mla_logical(
        attn0, plan=nope_plan, rows=1, heads=nope_plan.num_heads,
        topk=128, sequences=seqs, request_shapes=req_shapes,
    )
    assert a5_meta.execution.lowering.metadata_call.present
    assert a5_meta.op_id in a5_attn.data_deps


def test_indexer_declaration_and_candidate_merge_logical() -> None:
    """mla_indexer_declaration and mla_candidate_merge *_logical use typed contracts with 0 .recipe."""
    case = api.compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 2,
    })
    plan = replace(next(lp for lp in case.model.layer_plans if lp.indexer), compress_ratio=1)
    views = (RequestView.create("req0", 2, 1024, True, "decode"),)

    # Custom op_id with no magic name verifies pure typed shape/family weight_dtype resolution.
    w_node = LogicalOpNode(
        op_id="s0.l0.custom_head_proj", semantic_kind="gemm", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("x", (2, case.model.hidden_size), DTypeCode.BF16, 4 * case.model.hidden_size),),
        logical_outputs=(TensorSpec("output", (2, plan.index_heads), DTypeCode.FP32, 8 * plan.index_heads),),
        data_deps=("s0.l0.norm1",), control_deps=(), quant_role="activation",
        stage=0, requests=("req0",),
    )
    scores_shape = (2, plan.index_heads, plan.index_dim)
    scores_bytes = 4 * plan.index_heads * plan.index_dim
    scores_node = LogicalOpNode(
        op_id="s0.l0.idx_scores", semantic_kind="indexer", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("x", scores_shape, DTypeCode.BF16, scores_bytes),),
        logical_outputs=(TensorSpec("output", scores_shape, DTypeCode.BF16, scores_bytes),),
        data_deps=("s0.l0.idx_q", w_node.op_id, "s0.l0.idx_k"), control_deps=(), quant_role="none",
        stage=0, requests=("req0",),
    )
    topk_node = LogicalOpNode(
        op_id="s0.l0.idx_topk", semantic_kind="topk", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("scores", (2, plan.index_topk), DTypeCode.FP32, 8 * plan.index_topk),),
        logical_outputs=(TensorSpec("output", (2, plan.index_topk), DTypeCode.FP32, 8 * plan.index_topk),),
        data_deps=(scores_node.op_id,), control_deps=(), quant_role="none",
        stage=0, requests=("req0",),
    )
    decl = mla_indexer_declaration.resolve_indexer_declaration_logical(
        (w_node, scores_node, topk_node), prefix="s0.l0", plan=plan, parallel=ParallelSpec(),
        model=case.model, quant=QuantSpec(name="bf16", index_dtype="bf16", index_scale_dtype="none"),
        views=views, padded_tokens=2, scores=scores_node.op_id, topk=topk_node.op_id,
    )
    assert decl.view["weight_dtype"] == "fp32"
    assert decl.fusion_status == "unfused_decomposed"

    q_shape = (2, plan.index_heads, plan.index_dim)
    q_bytes = 2 * plan.index_heads * plan.index_dim
    q_int8 = LogicalOpNode(
        op_id="s0.l0.idx_q", semantic_kind="quantize", layer_idx=plan.index, role="decode",
        logical_inputs=(), logical_outputs=(
            TensorSpec("payload", q_shape, DTypeCode.INT8, q_bytes),
            TensorSpec("index_scales", (2, plan.index_heads), DTypeCode.FP16, 4 * plan.index_heads),
        ),
        data_deps=(), control_deps=(), quant_role="activation",
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("payload"), Slot.of(DTypeCode.INT8), Slot.of(q_shape)),
            TensorGeometry(PortName("index_scales"), Slot.of(DTypeCode.FP16), Slot.of((2, plan.index_heads))),
        )),
        stage=0, requests=("req0",),
    )
    k_scale = LogicalOpNode(
        op_id="s0.l0.scale_cache", semantic_kind="cache_store", layer_idx=plan.index, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (2, 2), DTypeCode.FP16, 8),),
        data_deps=(), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("index_scale_store"))),
        stage=0, requests=("req0",),
    )
    k_store = LogicalOpNode(
        op_id="s0.l0.idx_k", semantic_kind="cache_store", layer_idx=plan.index, role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (2, plan.index_dim), DTypeCode.INT8, 2 * plan.index_dim),),
        data_deps=("s0.l0.k_quant", k_scale.op_id), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("index_store"))),
        stage=0, requests=("req0",),
    )
    idx_out_spec = TensorSpec("sparse_indices", (2, plan.index_topk), DTypeCode.INT32, 8 * plan.index_topk)
    qli = LogicalOpNode(
        op_id="s0.l0.idx_select", semantic_kind="indexer", layer_idx=plan.index, role="decode",
        logical_inputs=(), logical_outputs=(idx_out_spec,),
        data_deps=(q_int8.op_id, w_node.op_id, k_store.op_id), control_deps=(), quant_role="none",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2))),
            kernels=Slot.of(KernelExecutionDeclarations(sparse_indexer=Slot.of(SparseIndexerKernelSpec(
                variant="lightning_indexer_fused_topk", batch_size=1, query_tokens=2, scanned_rows=1024,
                index_heads=plan.index_heads, index_dim=plan.index_dim, topk_items=plan.index_topk,
                query_dtype=DTypeCode.INT8, cache_dtype=DTypeCode.INT8, head_weight_dtype=DTypeCode.FP16,
                return_values=True,
            )))),
        ),
        stage=0, requests=("req0",),
    )
    assert mla_candidate_merge.sharded_indexer_key_scale_logical(
        (q_int8, k_scale, k_store), (q_int8.op_id, w_node.op_id, k_store.op_id),
    ) == k_scale.op_id
    bound_qli = mla_candidate_merge.bind_sharded_indexer_ports_logical((q_int8, k_scale, k_store, qli), qli)
    assert k_scale.op_id in bound_qli.data_deps

    mxfp4_cache = replace(
        k_store,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))),
        ),
    )
    mxfp4_updated = mla_candidate_merge.bind_mxfp4_indexer_ports_logical(
        (q_int8, mxfp4_cache, qli), qli.op_id, q_int8.op_id, mxfp4_cache.op_id, 2, plan.index_topk,
    )
    assert any(p.port.value == "output" for p in mxfp4_updated[-1].ports.tensor_outputs)
    assert len(mxfp4_updated[-1].ports.input_bindings.value) == 4

    qli_with_scores = replace(
        qli,
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((2, plan.index_topk))),
            TensorGeometry(PortName("candidate_scores"), Slot.of(DTypeCode.BF16), Slot.of((2, plan.index_topk))),
        )),
    )
    emitted, updated_topk, last_merge = mla_candidate_merge.emit_sharded_candidate_merge_logical(
        (q_int8, k_scale, k_store, qli_with_scores), qli_with_scores.op_id,
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        valid=2, index_topk=plan.index_topk, eff_dcp=2, runtime=case.runtime, machine=None,
    )
    assert updated_topk is not None and last_merge.endswith(".candidate_merge")
    gather_node = next(n for n in emitted if n.semantic_kind == "allgather")
    assert node_primary_shape(gather_node) == (2, 2, plan.index_topk, 2)
    merge_node = next(n for n in emitted if n.op_id == last_merge)
    assert merge_node.execution.kernels.value.candidate_merge.present
    assert all(not n.ports.output_shape.present for n in emitted)


def test_index_operand_cache_builders_and_selection_logical() -> None:
    """mla_index_operand/cache/indexer/selection *_logical cores emit pure SSA graphs."""
    case = api.compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 2, "quant": "w8a8",
    })
    plan = replace(next(lp for lp in case.model.layer_plans if lp.indexer), compress_ratio=1)
    quant = replace(case.model.quant.value or QuantSpec(name="w8a8"), index_dtype="int8", index_scale_dtype="fp16")
    views = (RequestView.create("req0", 2, 256, True, "decode"),)

    # mla_index_operand_builders: decomposed quant store, triton int8 fusion, packed mxfp4, hadamard fold, flash gate
    q_node = LogicalOpNode(
        op_id="s0.l0.index_k_quant", semantic_kind="quantize", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("x", (2, plan.index_dim), DTypeCode.BF16, 4 * plan.index_dim),),
        logical_outputs=(TensorSpec("output", (2, plan.index_dim), DTypeCode.INT8, 2 * plan.index_dim),),
        data_deps=("s0.l0.index_rotary",), control_deps=(), quant_role="activation",
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.INT8),
            scale_format=Slot.of(DTypeCode.FP16), scale_count=Slot.of(1),
        ),
        stage=0, requests=("req0",),
    )
    updated_q, store_nodes, store_id = mla_index_operand_builders.build_decomposed_index_quant_store_logical(
        q_node, prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        normalized=q_node.op_id, index_rows=2, index_store_rows=2,
        total_row_b=float(plan.index_dim + 2), quant=quant,
    )
    assert updated_q.quant.scale_dtype == Slot.of(DTypeCode.FP32)
    assert any(n.execution.attention.cache_kind == Slot.of("index_scale_store") for n in store_nodes)
    assert store_id == "s0.l0.index_store"

    fused_triton = mla_index_operand_builders.fuse_triton_int8_indexer_quant_cache_logical(
        (updated_q, *store_nodes), plan=plan, arch="A3", pcp=1, shipping_available=lambda _k, _a: True,
    )
    triton_kind = Slot.of(SymbolName(mla_index_operand_builders.TRITON_INDEXER_QUANT_CACHE_INT8))
    assert any(n.execution.lowering.native_kind == triton_kind for n in fused_triton)

    k_only_store = next(n for n in store_nodes if n.op_id == store_id)
    a5_q = replace(q_node, quant=OpQuantContract(
        input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP8_E4M3),
        scale_format=Slot.of(DTypeCode.FP32), scale_count=Slot.of(1),
    ))
    a5_fused, a5_id = mla_index_operand_builders.index_row_quantization_logical(
        (a5_q, replace(k_only_store, data_deps=(a5_q.op_id,))), store_id, a5_q.op_id,
        width=plan.index_dim, native=True, arch="A5", shipping_available=lambda _k, _a: True,
    )
    assert a5_id == store_id and len(a5_fused) == 1
    idx_qc_kind = Slot.of(SymbolName(mla_index_operand_builders.INDEXER_QUANT_CACHE))
    assert a5_fused[0].execution.lowering.native_kind == idx_qc_kind

    mxfp4_node = mla_index_operand_builders.build_packed_mxfp4_index_store_logical(
        q_node, prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        quant_rows=2, index_store_rows=2, width=plan.index_dim,
    )
    assert mxfp4_node.semantic_kind == "kv_cache_write"
    assert any(spec.name == "index_scales" for spec in mxfp4_node.logical_outputs)

    hadamard = LogicalOpNode(
        op_id="s0.l0.hadamard_scale", semantic_kind="elementwise", layer_idx=plan.index, role="decode",
        logical_inputs=(TensorSpec("x", (2, plan.index_dim), DTypeCode.BF16, 4 * plan.index_dim),),
        logical_outputs=(TensorSpec("output", (2, plan.index_dim), DTypeCode.BF16, 4 * plan.index_dim),),
        data_deps=("s0.l0.index_k",), control_deps=(), quant_role="none",
        execution=OpExecutionContract(
            attention=OpAttentionContract(basis=Slot.of("hadamard")),
            pointwise=OpPointwiseContract(normalization=Slot.of("inverse_sqrt_width")),
        ),
        stage=0, requests=("req0",),
    )
    after_hadamard = replace(q_node, data_deps=(hadamard.op_id,))
    folded = mla_index_operand_builders.fold_prescaled_hadamard_basis_logical((hadamard, after_hadamard))
    assert len(folded) == 1 and folded[0].data_deps == ("s0.l0.index_k",)

    gate_target = LogicalOpNode(
        op_id="s0.l0.flash_gate", semantic_kind="elementwise", layer_idx=plan.index, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (2, 512), DTypeCode.BF16, 2048),),
        data_deps=("s0.l0.attn", "s0.l0.gate_proj"), control_deps=(), quant_role="none",
        stage=0, requests=("req0",),
    )
    gated = mla_index_operand_builders.bind_flash_attention_gate_logical(
        gate_target, projected_id="s0.l0.attn", gate_id="s0.l0.gate_proj", rows=2, width=512, act_dtype="bf16",
    )
    assert gated.semantics.present
    gate_kind = Slot.of(SymbolName(mla_index_operand_builders.FLASH_ATTENTION_GATE_KERNEL))
    assert gated.execution.lowering.native_kind == gate_kind

    # mla_index_cache_builders
    empty_store = mla_index_cache_builders.build_empty_index_store_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        normalized="s0.l0.index_rotary", index_rows=0, width=plan.index_dim, cache_dtype="bf16",
    )
    assert empty_store.semantic_kind == "view"
    assert empty_store.execution.attention.valid_store_rows == Slot.of(0)
    upgraded = mla_index_cache_builders.upgrade_native_index_store_logical(k_only_store, rows=2)
    assert upgraded.semantic_kind == "kv_cache_write"
    k_proj = mla_index_cache_builders.build_index_k_proj_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        source_id="s0.l0.norm1", rows=2, index_dim=plan.index_dim, input_width=case.model.hidden_size,
        quant=quant, category="indexer.wk",
    )
    assert k_proj.semantic_kind == "gemm"
    k_rot = mla_index_cache_builders.build_index_rotary_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        source_id=k_proj.op_id, rows=2, index_dim=plan.index_dim, index_rope=64, act_dtype="bf16",
    )
    assert k_rot.semantic_kind == "rotary" and k_rot.execution.attention.rotary_dim == Slot.of(64)

    # mla_indexer_builders
    w_nodes, w_id = mla_indexer_builders.build_index_head_weights_logical(
        (), prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        builder_quant=quant, plan=plan, model=case.model, quant=quant, deps="s0.l0.norm1",
        pool_weights=None, tokens=2, active_tokens=2, native=True,
    )
    assert w_nodes and w_id.startswith("s0.l0.index_weights")
    folded_cache = mla_indexer_builders.fold_index_cache_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        index_store=store_id, rows=16,
    )
    assert folded_cache.ports.output_layout.value.format == "PA_BBND"
    pcp_gather = mla_indexer_builders.build_pcp_index_gather_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="prefill",
        index_store=store_id, per_peer_idx_rows=8, pcp_deg=2, wire_dtype="int8", wire_width=plan.index_dim,
    )
    assert pcp_gather.semantic_kind == "allgather" and node_primary_shape(pcp_gather) == (16, plan.index_dim)
    q_proj = mla_indexer_builders.build_index_q_proj_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        q_norm="s0.l0.q_norm", rows=2, index_heads=plan.index_heads, index_dim=plan.index_dim,
        q_lora_rank=plan.q_lora_rank, quant=quant, category="indexer.wq",
    )
    assert q_proj.semantic_kind == "gemm"
    q_rot = mla_indexer_builders.build_index_q_rotary_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        q_index=q_proj.op_id, valid=2, index_heads=plan.index_heads, index_dim=plan.index_dim,
        index_rope=64, act_dtype="bf16",
    )
    assert q_rot.semantic_kind == "rotary"
    cand_blocks = mla_indexer_builders.build_candidate_blocks_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        selection="s0.l0.index_topk", valid=2, candidate_topk_blocks=64,
    )
    assert any(spec.name == "candidate_lengths" for spec in cand_blocks.logical_outputs)

    # mla_indexer_selection
    q_sel_shape = (2, plan.index_heads, plan.index_dim)
    q_sel_bytes = 2 * plan.index_heads * plan.index_dim
    q_sel_in = LogicalOpNode(
        op_id="s0.l0.index_query", semantic_kind="quantize", layer_idx=plan.index, role="decode",
        logical_inputs=(), logical_outputs=(
            TensorSpec("payload", q_sel_shape, DTypeCode.INT8, q_sel_bytes),
        ),
        data_deps=(), control_deps=(), quant_role="activation",
        quant=OpQuantContract(output_format=Slot.of(DTypeCode.INT8), scale_format=Slot.of(DTypeCode.FP16)),
        stage=0, requests=("req0",),
    )
    sel_nodes, scores_id, topk_id, _ = mla_indexer_selection.build_semantic_index_selection_logical(
        (q_sel_in, *w_nodes, *store_nodes), prefix="s0.l0", stage=0, layer=plan.index,
        requests=("req0",), phase="decode", deps=(q_sel_in.op_id, w_id, store_id),
        views=views, plan=plan, model=case.model, quant=quant, parallel=ParallelSpec(),
        shard=1, runtime=Software(stack_context=RuntimeStackContext(target_arch="A3")), score_rows=256.0,
    )
    assert len(sel_nodes) == 1 and scores_id == topk_id
    assert sel_nodes[0].execution.kernels.value.sparse_indexer.present
    assert not sel_nodes[0].ports.output_shape.present


def test_quant_indexer_and_sparse_offload_logical() -> None:
    """quant_indexer_builders and sparse_offload_builders *_logical cores emit pure SSA nodes."""
    case = api.compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 1, "quant": "w8a8",
    })
    plan = replace(next(lp for lp in case.model.layer_plans if lp.indexer), compress_ratio=1)
    views = (RequestView.create("req0", 2, 256, True, "decode"),)
    int8_quant = replace(case.model.quant.value or QuantSpec(name="w8a8"), index_dtype="int8", index_scale_dtype="fp16")
    arch22_node = quant_indexer_builders._declare_logical(
        arch="A3", prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        model=case.model, deps=("s0.l0.index_query", "s0.l0.index_weights", "s0.l0.index_store"),
        views=views, plan=plan, quant=int8_quant, parallel=ParallelSpec(), block_size=128,
    )
    assert arch22_node.source_boundary == "kernel"
    assert arch22_node.execution.lowering.native_implementation.present
    assert arch22_node.execution.lowering.resource_work.present
    assert node_primary_dtype(arch22_node) == DTypeCode.INT8

    q_val = typed_value(
        producer="s0.l0.index_query", output="payload", dtype="int8",
        shape=(2, plan.index_heads, plan.index_dim), role="output", source="test",
    )
    q_scale = typed_value(
        producer="s0.l0.index_query", output="index_scales", dtype="fp16",
        shape=(2, plan.index_heads), role="output", source="test",
    )
    w_val = typed_value(
        producer="s0.l0.index_weights", output="output", dtype="fp16",
        shape=(2, plan.index_heads), role="output", source="test",
    )
    bound_operands = quant_indexer_builders.bind_indexer_v2_operands_logical(
        arch22_node, (q_val, w_val), {"s0.l0.index_query": (q_val, q_scale)}, rank=0,
    )
    assert tuple(item["consumer_field"] for item in bound_operands) == ("q", "k", "w", "q_descale", "k_descale")

    fp8_quant = replace(int8_quant, index_dtype="fp8_e4m3", index_scale_dtype="fp32")
    arch35_node = quant_indexer_builders._declare_arch35_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        model=case.model, deps=("s0.l0.index_query", "s0.l0.index_weights", "s0.l0.index_store"),
        views=views, plan=plan, quant=fp8_quant, parallel=ParallelSpec(),
    )
    assert arch35_node.execution.lowering.implementation == Slot.of(quant_indexer_builders.ARCH35_IMPLEMENTATION)
    assert node_primary_dtype(arch35_node) == DTypeCode.FP8_E4M3

    budget = SparseOffloadConfig({
        "options": {
            "layerwise_kv_offload": True, "use_fused_copy_sfa": True,
            "use_fused_overlap": False, "miss_rate": 0.25, "page_size": 128,
        },
        "offload_layers": (plan.index,),
        "block_size": 128,
        "kv_row_bytes": 1152,
        "kv_row_bytes_by_layer": {str(plan.index): 1152},
        "topk_buffer_size": 256,
        "topk_buffer_rows": 256,
        "tp": 1,
        "tp_groups": ((0,),),
        "d2h_effective_bw_gbps": 40.0,
        "h2d_effective_bw_gbps": 40.0,
        "hardware_support": {"copy_sfa_attention": "unsupported"},
    })
    prefill_views = (RequestView.create("req0", 256, 0, True, "prefill"),)
    pre_nodes, pre_id = sparse_offload_builders._lower_prefill_offload_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="prefill",
        kv_dtype="bf16", plan=plan, views=prefill_views, store_id="s0.l0.kv_store", budget=budget,
    )
    assert len(pre_nodes) == 1 and pre_id.endswith(".memfabric_kv_exchange_d2h")
    assert pre_nodes[0].stream == "offload" and pre_nodes[0].execution.memory.memfabric_call.present

    decode_views = (RequestView.create("req0", 1, 512, True, "decode"),)
    dec_nodes, fused_topk, h2d_id, lim_id, info = sparse_offload_builders._lower_decode_offload_logical(
        (arch22_node,), prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        kv_dtype="bf16", plan=plan, views=decode_views, store_id="s0.l0.kv_store",
        topk_id=arch22_node.op_id, budget=budget, physical_rank=0,
    )
    assert fused_topk is None and lim_id is not None and h2d_id.endswith(".memfabric_sparse_copy_h2d")
    assert {n.semantic_kind for n in dec_nodes} == {"kv_offload_d2h", "indexer_slot_manage", "kv_offload_h2d"}
    assert info["long_requests"] == 1

    lowered_offload, call_name = sparse_offload_builders._lower_op_logical(
        dec_nodes[0], offload_call="memfabric_sparse_copy_d2h", page_size=128,
    )
    assert call_name == "memfabric_sparse_copy_d2h"
    assert lowered_offload.execution.memory.sparse_kv_offload.value.enabled == Slot.of(True)
