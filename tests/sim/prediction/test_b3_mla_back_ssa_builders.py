# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-1A MLA-back pure SSA builders."""
from __future__ import annotations

import ast
from pathlib import Path

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    OpPortContract,
    OpQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import AttentionIndexGeometry, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    mla_builders,
    mla_cache_builders,
    mla_compression_builders,
    mla_epilog_builders,
    mla_window_dispatch,
    mqsmla_builders,
    paged_mla_builders,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.lowering import BuilderCoordinates
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "ascend910_9392"
_A5 = "ascend950dt_9582"
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_MLA_BACK_FILES = (
    "mla_builders.py",
    "mla_cache_builders.py",
    "mla_compression_builders.py",
    "mla_epilog_builders.py",
    "mla_window_dispatch.py",
    "mqsmla_builders.py",
    "paged_mla_builders.py",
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


def test_b3_mla_back_ast_zero_legacy_bridge_and_pure_logical_cores() -> None:
    """All 7 MLA-back leaves have 0 legacy bridge calls, 0 legacy op builders, and pure *_logical cores."""
    for filename in _B3_MLA_BACK_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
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
                            kw.arg == "recipe" and callee == "NativeCallDeclaration"
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_paired_mla_pool_writer_and_operands_logical_purity() -> None:
    """paired_mla_pool_writer_logical matches decode latent kv_store only and emits zero-byte pool barrier."""
    case = api.compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "graph_capture_mode": "none",
    })
    env = CanonicalOriginSpine(case).resolve_environment(
        StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE),
    )
    abi = next(item for item in env.cache_state_abis if item.component_role == "mla_latent")
    latent_writer = LogicalOpNode(
        op_id="s0.l0.kv_store", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 1152), DTypeCode.BF16, 4608),),
        logical_outputs=(TensorSpec("output", (2, 1152), DTypeCode.BF16, 4608),),
        data_deps=("s0.l0.kv_a",), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("latent"))),
        stage=0, requests=("req0",),
    )
    compressed_store = LogicalOpNode(
        op_id="s0.l0.compressed_store", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 576), DTypeCode.BF16, 2304),),
        logical_outputs=(TensorSpec("output", (2, 576), DTypeCode.BF16, 2304),),
        data_deps=("s0.l0.compress_rotary",), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("compressed_kv"))),
        stage=0, requests=("req0",),
    )
    index_store = LogicalOpNode(
        op_id="s0.l0.index_store", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 128), DTypeCode.INT8, 256),),
        logical_outputs=(TensorSpec("output", (2, 128), DTypeCode.INT8, 256),),
        data_deps=("s0.l0.index_k",), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(cache_kind=Slot.of("index"))),
        stage=0, requests=("req0",),
    )
    assert mla_cache_builders.paired_mla_pool_writer_logical(latent_writer)
    assert not mla_cache_builders.paired_mla_pool_writer_logical(compressed_store)
    assert not mla_cache_builders.paired_mla_pool_writer_logical(index_store)
    pool_node, bound_writer = mla_cache_builders.paired_mla_pool_operands_logical(
        latent_writer, abi, arch="A5", flat_slab=False, version=5,
    )
    assert isinstance(pool_node, LogicalOpNode) and isinstance(bound_writer, LogicalOpNode)
    assert pool_node.semantic_kind == "barrier"
    assert pool_node.logical_outputs[0].logical_bytes == 0
    assert pool_node.ports.alias_of.present
    assert pool_node.ports.tensor_outputs[0].data_version == Slot.of(5)
    assert bound_writer.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.KvRmsNormRopeCacheV2))
    assert tuple(r.port_name for r in bound_writer.ports.affine_realizations) == ("k_cache", "ckv_cache")


def test_compressor_and_pcp_c2_logical_builders_emit_typed_ssa() -> None:
    """build_compressor_nodes_logical and V4.1 PCP C2 helpers emit pure SSA LogicalOpNodes."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "quant": "w8a8",
    })
    plan = next(lp for lp in case.model.layer_plans if lp.compress_ratio > 1)
    common: BuilderCoordinates = {"stage": 0, "layer": plan.index, "requests": ("r0",), "phase": "prefill"}
    nodes, norm_id, rot_id, entries = mla_compression_builders.build_compressor_nodes_logical(
        prefix="s0.l0", stage=0, layer=plan.index, requests=("r0",), phase="prefill",
        quant=case.model.quant.value or QuantSpec(name="bf16"), name="compress", source="s0.l0.norm1",
        tokens=8, padded_tokens=8, valid_rows=4, width=plan.head_dim, plan=plan, model=case.model,
        arch="A5", tokens_by_view=(8,),
    )
    assert nodes and all(isinstance(n, LogicalOpNode) for n in nodes)
    assert norm_id == "s0.l0.compress_norm" and rot_id.startswith("s0.l0.compress_")
    assert entries == ("s0.l0.compress_input_cast",)
    for n in nodes:
        assert not n.ports.input_shape.present and not n.ports.output_shape.present
    pool_node = next(n for n in nodes if n.op_id == "s0.l0.compress_pool")
    assert pool_node.execution.kernels.present and pool_node.execution.kernels.value.compression_pool.present
    assert pool_node.execution.lowering.kernel == Slot.of(SymbolName("_pool_kernel"))
    cast_n, val_n, gate_n = mla_compression_builders.build_v41_pcp_c2_proj_nodes_logical(
        "s0.l0", common, plan.index, "prefill", deps="s0.l0.norm1",
        quant=case.model.quant.value or QuantSpec(name="bf16"),
        proj_tokens=8, hidden=case.model.hidden_size, expansion=plan.compressor_width,
        width=plan.head_dim, act_dtype=case.model.activation_dtype,
    )
    assert cast_n.semantic_kind == "cast" and val_n.semantic_kind == "gemm" and gate_n.semantic_kind == "gemm"
    pcp_pool = mla_compression_builders.build_v41_pcp_c2_pool_node_logical(
        "s0.l0", common, plan.index, "prefill", pool_deps=(val_n.op_id, gate_n.op_id),
        valid=8, width=plan.head_dim, expansion=plan.compressor_width,
        ratio=plan.compress_ratio, local_comp_rows=4, act_dtype=case.model.activation_dtype,
    )
    assert pcp_pool.execution.lowering.kernel == Slot.of(SymbolName("_pool_kernel"))
    rot_n = mla_compression_builders.build_compress_rotary_logical(
        "s0.l0", common, plan.index, "prefill", dep=pcp_pool.op_id,
        rotary_rows=8, width=plan.head_dim, act_dtype=case.model.activation_dtype,
    )
    assert rot_n.semantic_kind == "rotary"
    _, _, _, comp_dt, q_contract, _ = mla_compression_builders.resolve_quant_matmul_contracts_logical(
        case.model.quant.value or QuantSpec(name="w8a8"), "mla.q_a", 4, 1536, case.model.hidden_size,
        output_dtype="bf16", prequant_dtype="bf16",
    )
    assert comp_dt == DTypeCode.INT8
    assert q_contract.accum_dtype == Slot.of(DTypeCode.INT32)


def test_window_dispatch_epilog_and_builders_logical_passes() -> None:
    """mla_window_dispatch, mla_epilog_builders, and mla_builders *_logical passes operate purely on SSA."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "quant": "bf16",
    })
    plan = next(lp for lp in case.model.layer_plans if lp.compress_ratio > 0)
    views = (RequestView.create("req0", 2, 128, True, "decode"),)
    win_rep = CacheRepresentation("window", DTypeCode.BF16)
    cmp_rep = CacheRepresentation("compressed_kv", DTypeCode.BF16)
    row_bytes = 4 * plan.cache_row_elements
    store_node = LogicalOpNode(
        op_id="s0.l0.kv_store", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, plan.cache_row_elements), DTypeCode.BF16, row_bytes),),
        logical_outputs=(TensorSpec("output", (2, plan.cache_row_elements), DTypeCode.BF16, row_bytes),),
        data_deps=("s0.l0.kv_norm",), control_deps=(), quant_role="cache",
        execution=OpExecutionContract(attention=OpAttentionContract(
            cache_kind=Slot.of("latent"), cache_format=Slot.of(win_rep),
        )),
        stage=0, requests=("req0",),
    )
    transfer_node = LogicalOpNode(
        op_id="s0.l0.compressed_cache_transfer", semantic_kind="cache_transfer", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (256,), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("output", (256,), DTypeCode.BF16, 512),),
        data_deps=("s0.l0.compressed_store",), control_deps=(), quant_role="collective",
        stage=0, requests=("req0",),
    )
    topk_transfer = LogicalOpNode(
        op_id="s0.l0.topk_transfer", semantic_kind="cache_transfer", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 1, 64), DTypeCode.INT32, 512),),
        logical_outputs=(TensorSpec("output", (2, 1, 64), DTypeCode.INT32, 512),),
        data_deps=("s0.l0.indexer_topk",), control_deps=(), quant_role="collective",
        stage=0, requests=("req0",),
    )
    synth_inputs = mla_window_dispatch.synthesize_mqsmla_cache_inputs_logical(
        (store_node, transfer_node, topk_transfer),
        (store_node.op_id, transfer_node.op_id, topk_transfer.op_id),
        views, plan, (win_rep, cmp_rep), topk_present=True,
    )
    assert tuple(g.port.value for g in synth_inputs) == ("ori_kv", "cmp_kv", "cmp_sparse_indices")
    assert synth_inputs[1].producer == Slot.of(NodeId(transfer_node.op_id))
    assert synth_inputs[2].producer == Slot.of(NodeId(topk_transfer.op_id))

    fmt_int8 = CacheFormat(
        "int8", group_size=32, packed_elements=1, scale_dtype="fp32",
        suffix_elements=0, suffix_dtype="none",
    )
    epilog_node = mla_epilog_builders.kv_cache_epilog_logical(store_node, fmt_int8, "window", native=True, arch="A5")
    assert epilog_node.semantic_kind == mla_epilog_builders.KV_COMPRESS_EPILOG_FAMILY
    assert epilog_node.execution.lowering.native_kind == Slot.of(SymbolName(mla_epilog_builders.KV_COMPRESS_EPILOG_V2))

    gather_node = LogicalOpNode(
        op_id="s0.l0.dcp_query_allgather", semantic_kind="allgather", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 8, 576), DTypeCode.BF16, 4 * 8 * 576 * 2),),
        logical_outputs=(TensorSpec("output", (4, 8, 576), DTypeCode.BF16, 4 * 8 * 576 * 2),),
        data_deps=("s0.l0.q_b",), control_deps=(), quant_role="collective", stage=0, requests=("req0",),
    )
    restored = mla_epilog_builders.restore_sparse_decode_query_logical(gather_node)
    assert restored is not None
    updated_gather, token_major = restored
    assert updated_gather.ports.output_layout.present
    assert token_major.op_id == "s0.l0.dcp_query_allgather.token_major"
    assert token_major.ports.affine_realizations
    attn_consumer = LogicalOpNode(
        op_id="s0.l0.latent_attention", semantic_kind="attention", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("q", (4, 8, 576), DTypeCode.BF16, 4 * 8 * 576 * 2),),
        logical_outputs=(TensorSpec("output", (4, 8, 512), DTypeCode.BF16, 4 * 8 * 512 * 2),),
        data_deps=(token_major.op_id,), control_deps=(), quant_role="attention",
        execution=OpExecutionContract(attention=OpAttentionContract(
            indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                query_rows=Slot.of(4), logical_heads=Slot.of(8), physical_heads=Slot.of(8),
            )),
        )),
        stage=0, requests=("req0",),
    )
    bound_nodes = mla_epilog_builders.bind_restored_sparse_decode_logical(
        (updated_gather, token_major, attn_consumer), plan, views,
    )
    assert bound_nodes[-1].execution.kernels.value.paired_float_sfa == Slot.of(True)

    mm_node, idx_k, idx_w = mla_window_dispatch.build_fused_projection_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
        name="k_weights_proj", deps=("s0.l0.norm1",), hidden=case.model.hidden_size,
        left=("index_k", 2, 128), right=("index_weights", 2, 32),
        quant=QuantSpec(name="bf16", weight_format="bf16", activation_format="bf16", native_format="bf16"),
        category="indexer.wk", dtype="bf16",
    )
    idx_norm = LogicalOpNode(
        op_id="s0.l0.index_norm", semantic_kind="layernorm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 128), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("output", (2, 128), DTypeCode.BF16, 512),),
        data_deps=(idx_k.op_id,), control_deps=(), quant_role="norm", stage=0, requests=("req0",),
    )
    reordered = mla_builders.reorder_fused_index_slices_logical(
        (mm_node, idx_w, idx_k, idx_norm), prefix="s0.l0",
    )
    order = [n.op_id for n in reordered]
    assert order.index("s0.l0.index_norm") < order.index("s0.l0.index_weights")
    assert "s0.l0.index_norm" in reordered[-1].control_deps


def test_mqsmla_and_paged_mla_logical_attention_builders() -> None:
    """mqsmla_builders._lower_attention_logical and paged_mla_builders._lower_attention_logical emit pure SSA."""
    dsv41 = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "quant": "bf16",
    })
    dsv41_plan = next(lp for lp in dsv41.model.layer_plans if lp.cache_kind == "window_compressed")
    dsv41_views = (RequestView.create("req0", 1, 256, True, "decode"),)
    mqs_sel = select({"mqsmla_attention": mqsmla_builders.RECIPE}, "mqsmla_attention")
    assert mqs_sel is not None
    reps = (
        CacheRepresentation("window", DTypeCode.BF16),
        CacheRepresentation("compressed_kv", DTypeCode.BF16),
    )
    q_bytes = 2 * dsv41_plan.num_heads * 576
    out_bytes = 2 * dsv41_plan.num_heads * 512
    anchor_attn = LogicalOpNode(
        op_id="s0.l0.latent_attention0", semantic_kind="attention", layer_idx=dsv41_plan.index, role="decode",
        logical_inputs=(TensorSpec("q", (1, dsv41_plan.num_heads, 576), DTypeCode.BF16, q_bytes),),
        logical_outputs=(TensorSpec("output", (1, dsv41_plan.num_heads, 512), DTypeCode.BF16, out_bytes),),
        data_deps=("s0.l0.q_absorb", "s0.l0.kv_store", "s0.l0.compressed_store"), control_deps=(),
        quant_role="attention",
        ports=OpPortContract(tensor_inputs=(
            TensorGeometry(PortName("query"), Slot.of(DTypeCode.BF16), Slot.of((1, dsv41_plan.num_heads, 576))),
        )),
        quant=OpQuantContract(output_dtype=Slot.of(DTypeCode.BF16)),
        execution=OpExecutionContract(attention=OpAttentionContract(cache_representations=reps)),
        stage=0, requests=("req0",),
    )
    assert mqsmla_builders._declared_quant_mode_logical(anchor_attn) is not None
    mqs_nodes, mqs_id = mqsmla_builders._lower_attention_logical(
        (anchor_attn,), (anchor_attn.op_id,), selection=mqs_sel, views=dsv41_views,
        plan=dsv41_plan, topk_present=False, prefix="s0.l0",
        parallel=dsv41.runtime.parallel, runtime=dsv41.runtime,
    )
    assert len(mqs_nodes) == 1 and mqs_nodes[0].op_id == mqs_id
    assert mqs_nodes[0].execution.lowering.native_call.present
    assert not mqs_nodes[0].ports.input_shape.present and not mqs_nodes[0].ports.output_shape.present

    dsv32 = api.compose_case("deepseek-r1", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 4, "quant": "bf16",
    })
    dsv32_plan = dsv32.model.layer_plans[0]
    dsv32_views = (RequestView.create("req0", 1, 256, True, "decode"),)
    logical_heads = dsv32_plan.num_heads // dsv32.runtime.parallel.tp
    paged_nodes, attn_id = paged_mla_builders._lower_attention_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
        model=dsv32.model, quant=dsv32.model.quant.value or QuantSpec(name="bf16"),
        views=dsv32_views, plan=dsv32_plan, heads=logical_heads, runtime=dsv32.runtime,
        query="s0.l0.q_absorb", rotary="s0.l0.q_rotary", store="s0.l0.kv_store",
        query_layout="TND", cache_layout="PA_BBND", output_layout="TND",
    )
    assert attn_id == "s0.l0.paged_mla_decode"
    assert any(n.op_id == "s0.l0.paged_mla_query_concat_tnd" for n in paged_nodes)
    attn_node = next(n for n in paged_nodes if n.op_id == attn_id)
    assert attn_node.execution.attention.attention_contract.present
    assert attn_node.capture.present and attn_node.capture.value.requires_mutable_task_update == Slot.of(True)
    assert node_primary_shape(attn_node) == (1, 1 << (logical_heads - 1).bit_length(), dsv32_plan.kv_lora_rank)
    assert not attn_node.ports.input_shape.present and not attn_node.ports.output_shape.present
