# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit and lowering tests for Wave II-A3 SSA domain primitives and consumer retirements."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.subgraph_obligations import _attention_work, _source_vector_arithmetic
from mindie_agent.sim.hub.graph_rewrite import hc_down_logical_shape_logical
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CausalConvParams,
    GdnParams,
    KdaParams,
    MlaPrologParams,
    MoeRoutingKernelSpec,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    FusedExpertTransportGeometry,
    OpPortContract,
    OpQuantContract,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    MatrixEpilogueContract,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    CollectiveSemantics,
    LinearSemantics,
    QuantPlaneSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.grouped_int32_builders import (
    _rewrite_logical as rewrite_grouped_int32_logical,
)
from mindie_agent.sim.prediction.frontend.matrix_replay import matrix_kernel_spec_logical
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import MatrixEpilogue
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    NativeVectorParams,
    SsaShardingFactor,
)
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.tensors import TensorLayout


@pytest.mark.tier0
def test_ssa_attention_mla_prolog_and_consumer_retirements() -> None:
    g = LogicalGraphBuilder(prefix="l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    q = g.input("q", (4, 16, 192), DTypeCode.BF16, producer=NodeId("l0.q_proj"))
    k = g.input("k", (128, 1, 192), DTypeCode.BF16, producer=NodeId("l0.kv_cache"))
    v = g.input("v", (128, 1, 128), DTypeCode.BF16, producer=NodeId("l0.kv_cache"))
    plane = QuantPlaneSpec("unquantized", DTypeCode.BF16)
    red_tree = ReductionTreeSpec(
        (-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
        RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
    )
    sem = AttentionSemantics(
        "mla_absorbed_decode", 16, 1, 128, 64, 128, Slot.of(128), 0.125,
        red_tree, "causal", EMPTY_SLOT, False, "paged_slot_index", plane, plane, 0, EMPTY_SLOT,
    )
    out, lse = g.attention(
        q, k, v, kind="mla", return_lse=True, semantics=Slot.of(sem),
        global_kv_rows=Slot.of(256), physical_query_rows=Slot.of(8), physical_heads=Slot.of(32),
        physical_kv_rows=Slot.of(192), name="mla_dec",
    )
    assert out.layout.shape == (4, 16, 128)
    assert out.layout.storage_shape == (8, 32, 128)
    assert lse.layout.shape == (4, 16) and lse.dtype is DTypeCode.FP32

    # Omitting global_kv_rows falls back to k.layout.shape[0]; physical_kv_rows < k_rows fails closed
    g.attention(q, k, v, kind="mla", semantics=Slot.of(sem), name="mla_local_kv")
    with pytest.raises(ModelingError, match="ssa_attention_physical_kv_rows_below_logical"):
        g.attention(q, k, v, kind="mla", physical_kv_rows=Slot.of(64), name="mla_bad_kv")

    h = g.input("h", (4, 4096), DTypeCode.BF16, producer=NodeId("l0.norm"))
    prolog_geom = AttentionKernelSpec(
        variant="mla_prolog", phase="prefill", query_tokens=4, num_q_heads=16,
        head_dim=192, v_head_dim=512, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        prolog=Slot.of(MlaPrologParams(4096, 1536, 512, 128, 64, weight_quant_mode="bf16", do_rope=True)),
    )
    prolog_out = g.attention(
        h, kind="mla_prolog",
        attention_contract=Slot.of(NativeAttentionContract(SymbolName("MlaPrologV3WeightNz"), prolog_geom)),
        name="prolog",
    )
    assert prolog_out.layout.shape == (4, 1536 + 512 + 64)

    nodes = g.emit_logical_nodes(stage=0, requests=("r0",), phase="draft_prefill")
    by_id = {node.op_id: node for node in nodes}
    mla_node = by_id["l0.mla_dec"]
    assert mla_node.role == "draft"
    assert mla_node.stage == 0 and mla_node.requests == ("r0",)
    assert mla_node.logical_outputs[0].shape == (4, 16, 128)
    assert mla_node.logical_outputs[1].name == "lse" and mla_node.logical_outputs[1].dtype is DTypeCode.FP32
    assert mla_node.ports.output_layout.present
    assert mla_node.ports.output_layout.value.storage_shape == Slot.of((8, 32, 128))
    assert not mla_node.ports.input_shape.present and not mla_node.ports.output_shape.present
    assert mla_node.execution.attention.context_rows == Slot.of(256)
    k_geom = next(p for p in mla_node.ports.tensor_inputs if p.port.value == "k")
    assert k_geom.layout.present and k_geom.layout.value.storage_shape == Slot.of((192, 1, 192))
    assert by_id["l0.mla_local_kv"].execution.attention.context_rows == Slot.of(128)

    # Pure SSA AttentionSemantics, prolog contract, produced_values_logical, and _attention_work
    assert isinstance(mla_node.semantics.value, AttentionSemantics)
    assert (
        mla_node.semantics.value.q_heads_local,
        mla_node.semantics.value.qk_nope_dim,
        mla_node.semantics.value.qk_rope_dim,
        mla_node.semantics.value.v_head_dim,
    ) == (16, 128, 64, 128)
    prolog_node = by_id["l0.prolog"]
    assert prolog_node.execution.attention.attention_contract.present
    assert prolog_node.logical_outputs[0].shape == (4, 1536 + 512 + 64)
    vals = produced_values_logical(mla_node)
    assert tuple(vals[0]["logical_shape"]) == (4, 16, 128)
    assert tuple(vals[0]["storage_shape"]) == (8, 32, 128)
    _, heads_w, qk_w, pv_w = _attention_work(mla_node)
    assert (heads_w, qk_w, pv_w) == (16, 192, 128)


@pytest.mark.tier0
def test_ssa_sparse_indexer_metadata_and_cache_store() -> None:
    g = LogicalGraphBuilder(prefix="idx", layer_idx=1, role="decode", stage=0, requests=("r0",))
    q = g.input("q", (4, 8, 64), DTypeCode.BF16, producer=NodeId("idx.q"))
    k = g.input("k", (33, 1, 64), DTypeCode.BF16, producer=NodeId("idx.k"))
    msa_spec = SparseIndexerKernelSpec(
        variant="minimax_indexer", batch_size=1, query_tokens=4, scanned_rows=33,
        index_heads=8, index_dim=64, block_size=1, topk_items=16, fused_topk=False,
        query_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32,
    )
    msa_layout = replace(TensorLayout.contiguous((8, 4, 33)), storage_shape=(8, 4, 48))
    scores = g.sparse_indexer(
        q, k, kind="indexer", spec=msa_spec, output_layout=Slot.of(msa_layout),
        msa_head_major=True, name="msa_scores",
    )
    assert scores.layout.shape == (8, 4, 33) and scores.layout.storage_shape == (8, 4, 48)

    # Reject unvalidated shape passthrough on output_layout
    bad_layout = Slot.of(TensorLayout.contiguous((8, 4, 99)))
    with pytest.raises(ModelingError, match="ssa_sparse_indexer_output_layout_shape_mismatch"):
        g.sparse_indexer(q, k, kind="indexer", spec=msa_spec, output_layout=bad_layout, name="bad_msa")

    meta_out = TensorGeometry(
        PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((1024,)), storage_bytes=Slot.of(4096),
    )
    meta_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseFlashMlaMetadata), implementation=Slot.of("sparse_mla_meta"),
        batch=Slot.of(2), query_rows=Slot.of(4),
        inputs=(TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((3,))),),
        outputs=(meta_out,),
    )
    (meta_val,) = g.attention_metadata(
        (), metadata_call=meta_call, heads=16, head_dim=512, sel_topk=2048,
        sequences=(SequenceLengthPair(2, 64), SequenceLengthPair(2, 64)),
        batch_query_grid=True, extra_deps=(NodeId("idx.msa_scores"),), name="meta",
    )
    assert meta_val.layout.shape == (1024,)

    latent = g.input("latent", (4, 576), DTypeCode.BF16, producer=NodeId("idx.kv_a"))
    cache_rep = CacheRepresentation(
        "mla_latent", DTypeCode.FP8_E4M3, group_size=Slot.of(32), suffix_elements=Slot.of(64),
    )
    cached = g.cache_store(
        latent, kind="cache_store",
        cache_format=Slot.of(cache_rep),
        direct_cache_write=False, kv_plane_count=Slot.of(1), row_bytes=Slot.of(640), name="kv_write",
    )
    assert cached.layout.shape == (4, 576) and cached.dtype is DTypeCode.FP8_E4M3

    nodes = {node.op_id: node for node in g.emit_logical_nodes()}
    msa_node = nodes["idx.msa_scores"]
    assert isinstance(msa_node.semantics.value, SparseIndexerSemantics)
    assert msa_node.execution.kernels.value.sparse_indexer.value.index_heads == 8
    assert msa_node.logical_outputs[0].shape == (8, 4, 33)
    assert msa_node.ports.output_layout.value.storage_shape == Slot.of((8, 4, 48))
    assert not msa_node.ports.output_shape.present

    meta_node = nodes["idx.meta"]
    assert meta_node.source_boundary == "kernel"
    assert meta_node.data_deps == ("idx.msa_scores",)
    assert not meta_node.ports.output_shape.present and not meta_node.ports.input_shape.present
    assert meta_node.ports.tensor_outputs == (meta_out,)
    assert meta_node.execution.lowering.metadata_call.value.batch == Slot.of(2)
    assert meta_node.execution.lowering.metadata_call.value.query_rows == Slot.of(4)
    assert meta_node.execution.lowering.invocation_class == Slot.of("aicpu")

    kv_node = nodes["idx.kv_write"]
    assert kv_node.execution.memory.cache_row_bytes == Slot.of(640.0)
    assert kv_node.logical_outputs[0].dtype is DTypeCode.FP8_E4M3


@pytest.mark.tier0
def test_ssa_grouped_matmul_split_matrix_and_dense_leaf_epilogue() -> None:
    g = LogicalGraphBuilder(prefix="moe", layer_idx=2, role="decode")
    x = g.input("x", (12, 128), DTypeCode.INT8, producer=NodeId("moe.dispatch"))
    epilogue_contract = MatrixEpilogueContract(
        row_scale_bytes=48.0, column_scale_bytes=512.0, operations_per_output=4.0,
    )
    out = g.grouped_matmul(
        x, weight_shape=(4, 128, 64), group_rows=(3, 3, 3, 3), transpose_b=False,
        capacity_rows=Slot.of(32), weight_storage_shape=Slot.of((4, 8, 16, 64)),
        weight_dtype=Slot.of(DTypeCode.INT8), output_dtype=Slot.of(DTypeCode.BF16),
        accum_dtype=DTypeCode.INT32, epilogue=Slot.of(epilogue_contract), name="gmm",
    )
    assert out.layout.shape == (12, 64) and out.layout.storage_shape == (32, 64)

    # Row split + col split derive exact aligned padded shapes without legacy kwargs
    h = g.input("h", (20, 64), DTypeCode.BF16, producer=NodeId("moe.norm"))
    r0, r1 = g.split_matrix(
        h, weight_shape=(2, 64, 128), axis="row", cut=8,
        group_rows_parts=((4, 4), (6, 6)), transpose_b=False, name="up",
    )
    assert r0.layout.shape == (8, 128) and r1.layout.shape == (12, 128)
    c0, c1 = g.split_matrix(h, weight_shape=(128, 64), axis="col", cut=48, transpose_b=True, name="down")
    assert c0.layout.shape == (20, 48) and c1.layout.shape == (20, 80)

    # Dense matmul with semantic_n (body_spec hc_down_inject)
    hc_in = g.input("hc", (8, 256), DTypeCode.BF16, producer=NodeId("moe.hc_norm"))
    hc_down = g.matmul(hc_in, weight_shape=(64, 256), semantic_n=Slot.of(36), name="hc_down")
    assert hc_down.layout.shape == (8, 36) and hc_down.layout.storage_shape == (8, 64)

    nodes = {node.op_id: node for node in g.emit_logical_nodes()}
    gmm_node = nodes["moe.gmm"]
    assert isinstance(gmm_node.semantics.value, LinearSemantics) and gmm_node.semantics.value.group_mode == "grouped"
    assert gmm_node.logical_outputs[0].shape == (12, 64)
    assert gmm_node.ports.output_layout.value.storage_shape == Slot.of((32, 64))
    mat_spec = matrix_kernel_spec_logical(gmm_node, gmm_node.execution.matrix.value)
    assert mat_spec.padded_m == 32

    # MatrixEpilogue resolves dims natively from LogicalOpNode typed ports
    epi = MatrixEpilogue.from_op(gmm_node)
    assert epi.row_scale_bytes == 48.0 and epi.column_scale_bytes == 512.0
    act_b, w_b = epi.operands(gmm_node)
    assert act_b == 12 * 128 and w_b > 0

    up0, up1 = nodes["moe.up"], nodes["moe.up_overlap"]
    up0_spec = matrix_kernel_spec_logical(up0, up0.execution.matrix.value)
    up1_spec = matrix_kernel_spec_logical(up1, up1.execution.matrix.value)
    assert up0.logical_outputs[0].shape == (8, 128)
    assert (up0_spec.m, up0_spec.n, up0_spec.k) == (8, 128, 64)
    assert up0.execution.matrix.value.group_list_values == Slot.of((4, 4))
    assert up1.logical_outputs[0].shape == (12, 128)
    assert (up1_spec.m, up1_spec.n, up1_spec.k) == (12, 128, 64)
    assert up1.execution.matrix.value.group_list_values == Slot.of((6, 6))

    hc_node = nodes["moe.hc_down"]
    assert hc_node.logical_outputs[0].shape == (8, 36)
    assert hc_node.ports.tensor_outputs[0].shape == Slot.of((8, 36))
    assert hc_node.ports.tensor_outputs[0].layout.present
    assert hc_node.ports.tensor_outputs[0].layout.value.storage_shape == Slot.of((8, 64))
    assert hc_node.ports.output_layout.value.storage_shape == Slot.of((8, 64))
    assert hc_down_logical_shape_logical(hc_node) == (8, 36, 256)
    assert hc_down_logical_shape_logical(replace(hc_node, logical_attrs=LogicalOpAttributes())) == (8, 36, 256)


@pytest.mark.tier0
def test_ssa_kda_recurrent_scan_uses_value_heads_and_width() -> None:
    g = LogicalGraphBuilder(prefix="kda", layer_idx=0, role="prefill", requests=("r0", "r1"))
    qkv = g.input("qkv", (8, 4, 128), DTypeCode.BF16, producer=NodeId("kda.prepare"))
    spec = RecurrentKernelSpec(
        variant="kda_chunk_prefill", lengths=(3, 5),
        kda=Slot.of(KdaParams(heads=8, key_heads=4, dk=128, dv=64)),
    )
    (output,) = g.recurrent(qkv, kind="recurrent_scan", recurrent_spec=Slot.of(spec), name="kda_scan")
    assert output.layout.shape == (8, 8, 64)
    assert output.dtype is DTypeCode.BF16


@pytest.mark.tier0
def test_ssa_collective_alltoallv_moe_transport_routing_recurrent_and_native_vector() -> None:
    g = LogicalGraphBuilder(prefix="cp", layer_idx=-1, role="decode", stage=0, requests=("r0",))
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("cp.in"))
    a2a = g.collective(
        x, kind="alltoallv", axis="ep", group_size=4, dim=0,
        received_extent=Slot.of(12), padded_extent=Slot.of(16), name="a2av",
    )
    assert a2a.layout.shape == (12, 128) and a2a.layout.storage_shape == (16, 128)

    mega_base = MoeTransportGeometry(
        kind=Slot.of("fused_dispatch_ffn_combine"), logical_rows=Slot.of(8),
        width=Slot.of(128), top_k=Slot.of(2), world_size=Slot.of(1),
    )
    mega_geom = FusedExpertTransportGeometry(
        base=mega_base, intermediate=64, shared_intermediate=64,
        routed_rows=16.0, dispatch_link_bytes=0.0, combine_link_bytes=0.0,
    )
    (mega_out,) = g.moe_transport(
        x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), name="mega",
    )
    assert mega_out.layout.shape == (8, 128)
    g.moe_transport(
        x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), ungated=True, mode_one=True, name="mega_m1",
    )
    g.moe_transport(
        x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), ungated=True, mode_one=False, name="mega_m2",
    )

    counts = g.input("counts", (32,), DTypeCode.INT64, producer=NodeId("cp.pack"))
    (prefix_out,) = g.moe_routing(counts, kind="prefix_sum", name="glist_prefix")
    assert prefix_out.layout.shape == (32,)
    (eplb_out,) = g.moe_routing(counts, kind="routing", output_dtype=Slot.of(DTypeCode.INT32), name="eplb_map")
    assert eplb_out.layout.shape == (32,) and eplb_out.dtype is DTypeCode.INT32

    gate_in = g.input("gate", (4, 16), DTypeCode.FP32, producer=NodeId("cp.proj"))
    g_out, beta_out = g.recurrent(gate_in, kind="gdn_gating", name="gdn_gate")
    assert g_out.output == "g" and beta_out.output == "beta" and g_out.layout.shape == (4, 16)

    qkv = g.input("qkv", (8, 16, 128), DTypeCode.BF16, producer=NodeId("cp.conv"))
    scan_spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=(8,), gdn=Slot.of(GdnParams(4, 4, 16, 128, 128, chunk_size=64)),
    )
    scan_layout = replace(TensorLayout.contiguous((8, 16, 128)), storage_shape=(16, 16, 128))
    (scan_out,) = g.recurrent(
        qkv, kind="recurrent_scan", recurrent_spec=Slot.of(scan_spec),
        output_layout=Slot.of(scan_layout), name="gdn_scan",
    )
    assert scan_out.layout.shape == (8, 16, 128) and scan_out.layout.storage_shape == (16, 16, 128)

    conv_in = g.input("conv_in", (8, 256), DTypeCode.BF16, producer=NodeId("cp.in"))
    conv_spec = RecurrentKernelSpec(
        variant="causal_conv_prefill", lengths=(8,), causal_conv=Slot.of(CausalConvParams(256, 4)),
    )
    (conv_out,) = g.recurrent(conv_in, kind="conv1d", recurrent_spec=Slot.of(conv_spec), name="conv1d")
    assert conv_out.layout.shape == (8, 256)

    # Native vector fails closed on VectorSemantics and supports reduce_axes + TensorShardingSpec
    bad_vec = VectorSemantics((), (VectorTermBinding("y", "fill", "constant", (0,), (4,), DTypeCode.FP32),), ())
    with pytest.raises(ModelingError, match="ssa_native_vector_disallows_vector_semantics"):
        NativeVectorParams(OpFamilyId("vector"), semantics=Slot.of(bad_vec))

    (amax_out,) = g.native_vector(
        {PortName("x"): x}, family=OpFamilyId("vector"), output_dtype=Slot.of(DTypeCode.FP32),
        reduce_axes=(0,), sharding_spec=Slot.of(SsaShardingFactor(axis=0, factor=4)), name="amax",
    )
    assert amax_out.layout.shape == (128,) and amax_out.dtype is DTypeCode.FP32

    # 0-input Fill preserves extra_deps
    fill_val = g.vector_ssa(
        (VectorTermBinding("y", "fill", "constant", (8,), (1,), DTypeCode.INT64),), (),
        family=OpFamilyId("tensor_fill"), extra_deps=(NodeId("cp.in"),), name="glist_fill",
    )
    assert fill_val.layout.shape == (1,)

    nodes = {node.op_id: node for node in g.emit_logical_nodes()}
    assert nodes["cp.a2av"].logical_outputs[0].shape == (12, 128)
    assert nodes["cp.a2av"].ports.output_layout.value.storage_shape == Slot.of((16, 128))
    assert isinstance(nodes["cp.a2av"].semantics.value, CollectiveSemantics)
    assert nodes["cp.mega"].semantic_kind == "grouped_gemm"
    assert not nodes["cp.mega"].sharding.comm_axis.present
    assert nodes["cp.mega"].execution.moe.megamoe_geometry == Slot.of(mega_geom)
    m1_flops = float(mega_geom.projection_flops(128, ungated=True, mode_one=True))
    m2_flops = float(mega_geom.projection_flops(128, ungated=True, mode_one=False))
    assert m1_flops != m2_flops
    assert nodes["cp.mega_m1"].execution.moe.megamoe_geometry == Slot.of(mega_geom)
    assert nodes["cp.mega_m2"].execution.moe.megamoe_geometry == Slot.of(mega_geom)
    assert nodes["cp.glist_prefix"].semantic_kind == "prefix_sum" and not nodes["cp.glist_prefix"].semantics.present
    assert nodes["cp.eplb_map"].semantic_kind == "routing" and not nodes["cp.eplb_map"].semantics.present
    assert nodes["cp.gdn_scan"].ports.output_layout.value.storage_shape == Slot.of((16, 16, 128))
    assert nodes["cp.gdn_scan"].layer_idx == -1
    assert nodes["cp.amax"].logical_outputs[0].shape == (128,)
    assert nodes["cp.amax"].sharding.assembled_shape == Slot.of((512,))
    assert not nodes["cp.amax"].semantics.present
    assert nodes["cp.glist_fill"].data_deps == ("cp.in",) and nodes["cp.glist_fill"].logical_inputs == ()


@pytest.mark.tier0
def test_consumer_retirements_triton_guard_subgraph_obligations_and_grouped_int32() -> None:
    # 1. Pure SSA MoE routing node retains typed MoeRoutingKernelSpec without vector semantics
    g = LogicalGraphBuilder(prefix="t0", layer_idx=0, role="decode")
    x = g.input("x", (8, 64), DTypeCode.BF16, producer=NodeId("t0.in"))
    rt_kernel_spec = MoeRoutingKernelSpec(
        variant="moe_gating_topk", tokens=8, hidden_size=64, num_experts=8, top_k=2,
    )
    g.moe_routing(x, kind="routing", routing_spec=Slot.of(rt_kernel_spec), name="rt")
    (rt_node,) = g.emit_logical_nodes()
    assert rt_node.semantic_kind == "routing"
    assert rt_node.execution.kernels.present
    assert rt_node.execution.kernels.value.routing == Slot.of(rt_kernel_spec)
    assert not rt_node.semantics.present

    # 2. produced_values_logical derives shape from ports.tensor_outputs when logical_outputs is empty
    resized = replace(
        rt_node,
        semantic_kind="swiglu",
        logical_outputs=(),
        ports=replace(
            rt_node.ports,
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((12, 64))),),
        ),
    )
    resized_vals = produced_values_logical(resized)
    assert tuple(resized_vals[0]["logical_shape"]) == (12, 64)

    # 3. subgraph_obligations.py reads ports.tensor_inputs[0] directly on LogicalOpNode
    router_node = LogicalOpNode(
        op_id="r.topk", semantic_kind="topk", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 64), DTypeCode.FP32, 4 * 64 * 4),),
        logical_outputs=(TensorSpec("output", (4, 8), DTypeCode.FP32, 4 * 8 * 4),),
        data_deps=(), control_deps=(), quant_role="topk",
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.FP32), Slot.of((4, 64))),),
        ),
        execution=OpExecutionContract(moe=OpMoeContract(router_topk_mode=Slot.of("expert_topk"))),
    )
    work = _source_vector_arithmetic(router_node, "fp32")
    assert work is not None and work[3] > 0

    # 4. grouped_int32_builders._rewrite_logical reads activation.ports.tensor_outputs[0] on LogicalOpNode
    scale_quant = OpQuantContract(
        output_format=Slot.of(DTypeCode.INT8),
        activation_scale_format=Slot.of(DTypeCode.FP32),
        activation_scale_shape=Slot.of((4,)),
    )
    scale_node = LogicalOpNode(
        op_id="q0", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.BF16, 4 * 16 * 2),),
        logical_outputs=(
            TensorSpec("output", (4, 16), DTypeCode.INT8, 4 * 16),
            TensorSpec("activation_scales", (4,), DTypeCode.FP32, 4 * 4),
        ),
        data_deps=(), control_deps=(), quant_role="quantize",
        quant=scale_quant,
    )
    gate_node = LogicalOpNode(
        op_id="gate", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.INT8, 4 * 16),),
        logical_outputs=(TensorSpec("output", (4, 16), DTypeCode.BF16, 4 * 16 * 2),),
        data_deps=("q0",), control_deps=(), quant_role="grouped_gemm",
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of(DTypeCode.INT8),
            activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_shape=Slot.of((4,)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    act_node = LogicalOpNode(
        op_id="act", semantic_kind="swiglu", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (8, 16), DTypeCode.BF16, 8 * 16 * 2),),
        logical_outputs=(),
        data_deps=("gate",), control_deps=(), quant_role="swiglu",
        ports=OpPortContract(
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((4, 8))),),
        ),
    )
    q_mid_node = LogicalOpNode(
        op_id="q1", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 8), DTypeCode.BF16, 4 * 8 * 2),),
        logical_outputs=(
            TensorSpec("output", (4, 8), DTypeCode.INT8, 4 * 8),
            TensorSpec("activation_scales", (4,), DTypeCode.FP32, 4 * 4),
        ),
        data_deps=("act",), control_deps=(), quant_role="quantize",
        quant=scale_quant,
    )
    down_node = LogicalOpNode(
        op_id="down", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 8), DTypeCode.INT8, 4 * 8),),
        logical_outputs=(TensorSpec("output", (4, 16), DTypeCode.BF16, 4 * 16 * 2),),
        data_deps=("q1",), control_deps=(), quant_role="grouped_gemm",
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of(DTypeCode.INT8),
            activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_shape=Slot.of((4,)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    rewritten = rewrite_grouped_int32_logical(
        (scale_node, gate_node, act_node, q_mid_node, down_node), gate_node, capacity="valid_rows",
    )
    fused_act = next(node for node in rewritten if node.semantic_kind == "dequant_swiglu_quant")
    assert fused_act.logical_outputs[0].shape == (4, 8)
