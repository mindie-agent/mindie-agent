# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit and integration tests for SSA LogicalGraphBuilder and graph rewriter."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.graph_rewrite import (
    AffineLogicalRankRewrite,
    _producer_layout,
    executable_edges_logical,
    prepare_affine_ports_logical,
)
from mindie_agent.sim.hub.lowering.values import physical_layouts
from mindie_agent.sim.ir import affine_legalize
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AffinePortRealization,
    AffinePortReference,
    AliasZeroCopyWitness,
    LegalizationVerdict,
    MaterializeGlueOpWitness,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CacheStorageBinding,
    DirectedInputBinding,
    DTypeCode,
    LayerQuantBinding,
    LogicalSourceBinding,
    ModelingError,
    NodeId,
    PortName,
    ResolvedCheckpointQuant,
    canonical_sha256,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.conservation import (
    PublishedExitObligation,
    StepBoundary,
    admit_logical_graph,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef,
    build_def_use_index,
    replace_all_uses_with,
    replace_subgraph,
    replace_subgraph_nodes,
    rewire_port_contract,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalPublishedOutput,
    LogicalStateEffect,
    ParallelTopology,
    SpeculativeContract,
    TensorSpec,
    call_exit_id,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.execution.matrix_replay import matrix_kernel_spec_logical
from mindie_agent.sim.prediction.ssa_builder import (
    CollectiveParams,
    DynamicQuantParams,
    LogicalGraphBuilder,
    MatmulParams,
    NarrowParams,
    NormParams,
    NormResult,
    PermuteParams,
    QuantPair,
    ReshapeParams,
    SsaShardingFactor,
    build_affine_realization,
    emit_logical_nodes,
    infer_outputs,
)
from mindie_agent.sim.prediction.values import (
    produced_values_logical,
    producer_input_values_logical,
)
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue


def _legalize_ssa_edge(
    backing: TensorValue, realization: AffinePortRealization, *, consumer_op_id: NodeId,
) -> LegalizationVerdict:
    dtype = backing.dtype
    bits = int(round(BITS_PER_BYTE * dtype_bytes(dtype)))
    storage_shape = backing.layout.storage_shape if backing.layout.storage_shape else backing.layout.shape
    alloc_id = backing.producer if backing.producer else backing.binding_name
    producer_layout = affine_legalize.BitAffineLayout(
        alloc_id, math.prod(storage_shape) * bits, max(BITS_PER_BYTE, bits), backing.layout.offset * bits,
        backing.layout.shape, tuple(s * bits for s in backing.layout.strides), bits, dtype,
    )
    first, end = producer_layout.bounds()
    auth = affine_legalize.AuthorizedBitRegion(
        alloc_id, str(backing.output), backing.state_version.value_or(0), first, end,
    )
    req_dtype = realization.required_dtype if isinstance(realization.required_dtype, DTypeCode) else dtype
    consumer = affine_legalize.ConsumerPortContract(
        consumer_op_id.value, realization.port_name, req_dtype,
        realization.required_align_bits, accepts_strided=realization.accepts_strided,
        realization=Slot.of(realization),
    )
    return affine_legalize.legalize_affine_edge(
        producer_layout, auth, consumer, producer_layout=Slot.of(producer_layout),
    )


def _make_model_graph(
    nodes: tuple[LogicalOpNode, ...],
    *,
    rank: int = 0,
    published_outputs: tuple[LogicalPublishedOutput, ...] = (),
    state_effects: tuple[LogicalStateEffect, ...] = (),
) -> LogicalModelGraph:
    cache = CacheStorageBinding(
        main_kv_dtype=DTypeCode.BF16, prefill_kv_handoff_dtype=EMPTY_SLOT, index_cache_dtype=EMPTY_SLOT,
        mamba_ssm_state_dtype=DTypeCode.FP32, mamba_conv_state_dtype=DTypeCode.BF16,
        gdn_prefill_checkpoint_enabled=False, kv_layout="ND", fa_quant_mode="none",
    )
    quant = ResolvedCheckpointQuant(
        model_id="ssa-unit-model", curated_checkpoint_id=EMPTY_SLOT,
        layer_bindings=(LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default"),),
        cache_state_abi=cache,
    )
    return LogicalModelGraph(
        model_id="ssa-unit-model", checkpoint_quant=quant,
        parallel=ParallelTopology(tp=4, dp=1, ep=1, pp=1, sp=True),
        phase="decode", role="colocated", batch_size=8, prompt_tokens=0, context_tokens=128,
        speculative=SpeculativeContract("none", 0, 0.0), nodes_by_rank=((rank, nodes),),
        state_effects=state_effects, published_outputs=published_outputs,
    )


def _tensor(shape: tuple[int, ...], dtype: DTypeCode = DTypeCode.BF16, producer: str = "in0") -> TensorValue:
    return TensorValue(producer, dtype, TensorLayout.contiguous(shape), "output", layout_kind="ND")


# ---------------------------------------------------------------------------
# 1. Pure infer_outputs transfer rules & view edge-case validation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_infer_matmul_shapes_dtypes_and_validation() -> None:
    x2d = _tensor((8, 4096), DTypeCode.BF16)
    (out2d,) = infer_outputs((x2d,), MatmulParams(weight_shape=(1024, 4096), transpose_b=True))
    assert out2d.shape == (8, 1024)
    assert out2d.dtype is DTypeCode.BF16
    assert out2d.logical_bytes == 8 * 1024 * 2

    x3d = _tensor((2, 8, 4096), DTypeCode.FP8_E4M3)
    (out3d,) = infer_outputs(
        (x3d,),
        MatmulParams(weight_shape=(4096, 512), transpose_b=False, output_dtype=Slot.of(DTypeCode.BF16)),
    )
    assert out3d.shape == (2, 8, 512)
    assert out3d.dtype is DTypeCode.BF16

    with pytest.raises(ModelingError, match="ssa_matmul_k_dimension_mismatch"):
        infer_outputs((x2d,), MatmulParams(weight_shape=(1024, 2048), transpose_b=True))


@pytest.mark.tier0
def test_infer_collective_preserves_1d_2d_3d_ranks_and_validates_divisibility() -> None:
    (ag1d,) = infer_outputs((_tensor((8,), DTypeCode.FP32),), CollectiveParams("allgather", "ep", group_size=4, dim=0))
    assert ag1d.shape == (32,) and ag1d.dtype is DTypeCode.FP32

    (ag2d,) = infer_outputs(
        (_tensor((8, 32), DTypeCode.FP32),), CollectiveParams("allgather", "ep", group_size=4, dim=0),
    )
    assert ag2d.shape == (32, 32)

    s3d = _tensor((8, 64, 2), DTypeCode.FP8_E8M0)
    (ag3d,) = infer_outputs((s3d,), CollectiveParams("allgather", "ep", group_size=8, dim=0))
    assert ag3d.shape == (64, 64, 2) and ag3d.dtype is DTypeCode.FP8_E8M0

    (ag_neg,) = infer_outputs((_tensor((8, 128)),), CollectiveParams("allgather", "tp", group_size=2, dim=-1))
    assert ag_neg.shape == (8, 256)

    (rs,) = infer_outputs((_tensor((32, 4096)),), CollectiveParams("reduce_scatter", "tp", group_size=4, dim=0))
    assert rs.shape == (8, 4096)
    with pytest.raises(ModelingError, match="ssa_reduce_scatter_indivisible"):
        infer_outputs((_tensor((30, 4096)),), CollectiveParams("reduce_scatter", "tp", group_size=4, dim=0))

    (ar,) = infer_outputs((s3d,), CollectiveParams("allreduce", "tp", group_size=4))
    assert ar.shape == (8, 64, 2)


@pytest.mark.tier0
def test_infer_dynamic_quant_and_mx_quant_1d_2d_3d_scales() -> None:
    x = _tensor((16, 4096), DTypeCode.BF16)
    p1, s1 = infer_outputs((x,), DynamicQuantParams(DTypeCode.INT8, DTypeCode.FP32, group=0, pack=1))
    assert p1.port == PortName("payload") and p1.shape == (16, 4096) and p1.dtype is DTypeCode.INT8
    assert s1.port == PortName("activation_scales") and s1.shape == (16,) and s1.dtype is DTypeCode.FP32

    p2, s2 = infer_outputs((x,), DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP32, group=128, pack=1))
    assert p2.shape == (16, 4096) and s2.shape == (16, 32)

    p3, s3 = infer_outputs(
        (x,), DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True),
    )
    assert p3.shape == (16, 4096) and s3.shape == (16, 64, 2) and s3.dtype is DTypeCode.FP8_E8M0

    _, s4 = infer_outputs(
        (_tensor((2, 16, 4096)),),
        DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True),
    )
    assert s4.shape == (2, 16, 64, 2)


@pytest.mark.tier0
def test_infer_norm_and_residual_norm_validation() -> None:
    x = _tensor((8, 4096), DTypeCode.BF16, producer="h")
    r = _tensor((8, 4096), DTypeCode.BF16, producer="res")
    (n_only,) = infer_outputs((x,), NormParams("rmsnorm"))
    assert n_only.shape == (8, 4096) and n_only.port == PortName("output")

    n_out, r_out = infer_outputs((x, r), NormParams("add_rmsnorm", has_residual=True))
    assert n_out.shape == (8, 4096) and r_out.shape == (8, 4096) and r_out.port == PortName("residual")

    with pytest.raises(ModelingError, match="ssa_norm_residual_required"):
        infer_outputs((x,), NormParams("add_rmsnorm", has_residual=False))
    with pytest.raises(ModelingError, match="ssa_norm_residual_shape_mismatch"):
        infer_outputs((x, _tensor((4, 4096))), NormParams("add_rmsnorm", has_residual=True))


@pytest.mark.tier0
def test_infer_views_edge_cases_narrow_oob_negative_permute_zero_row() -> None:
    packed = _tensor((8, 2048), DTypeCode.BF16)
    (sliced,) = infer_outputs((packed,), NarrowParams(axis=-1, start=1024, length=1024))
    assert sliced.is_view is True and sliced.shape == (8, 1024) and sliced.layout.offset == 1024

    # 0-dim narrow, OOB narrow axis, and OOB start/length all fail closed with ModelingError
    scalar = _tensor((), DTypeCode.BF16)
    with pytest.raises(ModelingError, match="ssa_narrow_invalid_axis"):
        infer_outputs((scalar,), NarrowParams(axis=0, start=0, length=0))
    with pytest.raises(ModelingError, match="ssa_narrow_invalid_axis"):
        infer_outputs((packed,), NarrowParams(axis=2, start=0, length=1))
    with pytest.raises(ModelingError, match="ssa_narrow_invalid_axis"):
        infer_outputs((packed,), NarrowParams(axis=-3, start=0, length=1))
    with pytest.raises(ModelingError, match="ssa_narrow_out_of_bounds"):
        infer_outputs((packed,), NarrowParams(axis=1, start=1024, length=1025))
    with pytest.raises(ModelingError, match="ssa_narrow_out_of_bounds"):
        infer_outputs((packed,), NarrowParams(axis=1, start=-1, length=4))

    # Permute accepts negative axes and rejects invalid/duplicate axes
    (perm_neg,) = infer_outputs((_tensor((2, 4, 8)),), PermuteParams((0, -1, -2)))
    assert perm_neg.shape == (2, 8, 4) and perm_neg.layout.strides == (32, 1, 8)
    with pytest.raises(ModelingError, match="ssa_permute_duplicate_axis"):
        infer_outputs((packed,), PermuteParams((0, -2)))
    with pytest.raises(ModelingError, match="ssa_permute_invalid_axes"):
        infer_outputs((packed,), PermuteParams((0, 2)))

    # Reshape zero-copy vs materialized vs invalid shape fail-closed
    (zc_reshape,) = infer_outputs((packed,), ReshapeParams((4, 2, 2048)))
    assert zc_reshape.is_view is True and zc_reshape.requires_materialization is False
    strided_val = TensorValue("in0", DTypeCode.BF16, sliced.layout, "output", layout_kind="strided")
    (mat_reshape,) = infer_outputs((strided_val,), ReshapeParams((8 * 1024,)))
    assert mat_reshape.is_view is False and mat_reshape.requires_materialization is True
    with pytest.raises(ModelingError, match="ssa_reshape_invalid_shape"):
        infer_outputs((packed,), ReshapeParams((-1, 2048)))
    with pytest.raises(ModelingError, match="ssa_reshape_invalid_shape"):
        infer_outputs((packed,), ReshapeParams((7, 2048)))

    # Negative dims in builder.input fail closed
    g = LogicalGraphBuilder(prefix="edge")
    with pytest.raises(ModelingError, match="ssa_input_invalid_shape"):
        g.input("bad", (-1, 8), DTypeCode.BF16)

    # 0-row view preserves narrowed shape cleanly and emits no bogus empty-source realization
    zero_src = g.input("z", (4, 8), DTypeCode.BF16, producer=NodeId("entry"))
    zero_narrow = g.narrow(zero_src, axis=0, start=0, length=0)
    assert zero_narrow.layout.shape == (0, 8)
    zero_narrow_col = g.narrow(zero_narrow, axis=1, start=4, length=4)
    assert zero_narrow_col.layout.shape == (0, 4)
    zero_mm = g.matmul(zero_narrow_col, weight_shape=(16, 4), name="zero_mm")
    assert zero_mm.layout.shape == (0, 16)
    assert g.nodes[0].logical_inputs[0].shape == (0, 4)
    assert g.nodes[0].logical_attrs.source_views[0].shape == Slot.of((0, 4))
    assert g.realizations_for(NodeId("edge.zero_mm")) == ()


# ---------------------------------------------------------------------------
# 2. LogicalGraphBuilder, INV-CANONICAL-WIRE-BIJECTION, and Pure SSA Graph
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_builder_canonical_sha256_wire_bijection_parity() -> None:
    g = LogicalGraphBuilder(prefix="bi", layer_idx=0, role="decode")
    x = g.input("x", (4, 16), DTypeCode.BF16, producer=NodeId("entry"))
    y = g.norm(x, kind="rmsnorm", eps=Slot.of(1e-6), name="n0").normed
    node = g.nodes[0]

    # Upstream boundary input records input_producers AND typed DTypeCode dtypes
    assert node.input_producers == ((0, "entry", "output"),)
    assert node.logical_inputs[0].dtype is DTypeCode.BF16
    assert node.logical_outputs[0].dtype is DTypeCode.BF16

    hand_in = TensorSpec("output", (4, 16), DTypeCode.BF16, 4 * 16 * 2)
    hand_out = TensorSpec("output", (4, 16), DTypeCode.BF16, 4 * 16 * 2)
    assert canonical_sha256(node.logical_inputs[0]) == canonical_sha256(hand_in)
    assert canonical_sha256(node.logical_outputs[0]) == canonical_sha256(hand_out)

    hand_node = replace(node, logical_inputs=(hand_in,), logical_outputs=(hand_out,))
    assert canonical_sha256(node) == canonical_sha256(hand_node)

    # AffinePortRealization uses typed DTypeCode required_dtype and omits redundant operand_port
    narrowed = g.narrow(y, axis=1, start=0, length=8)
    real_same = build_affine_realization(narrowed, PortName("output"))
    assert real_same.operand_port == ""
    assert real_same.required_dtype is DTypeCode.BF16
    hand_real = AffinePortRealization(
        port_name="output", source=real_same.source, required_dtype=DTypeCode.BF16,
        required_align_bits=BITS_PER_BYTE, accepts_strided=False, intent="auto", operand_port="",
    )
    assert canonical_sha256(real_same) == canonical_sha256(hand_real)


def _build_narrow_swiglu_case(rows: int) -> tuple[LogicalGraphBuilder, TensorValue, NodeId]:
    width = 1024
    g = LogicalGraphBuilder(prefix="layer0.ffn", layer_idx=0, role="decode")
    x = g.input("x", (rows, 2048), DTypeCode.BF16, producer=NodeId("layer0.norm"))
    packed = g.matmul(x, weight_shape=(2 * width, 2048), name="gate_up")
    gate = g.narrow(packed, axis=1, start=0, length=width)
    up = g.narrow(packed, axis=1, start=width, length=width)
    assert len(g.nodes) == 1
    shape = (rows, width)
    terms = (
        VectorTermBinding("gate_sig", "unary", "sigmoid", ("gate",), shape, DTypeCode.BF16),
        VectorTermBinding("gate_silu", "binary", "mul", ("gate", "gate_sig"), shape, DTypeCode.BF16),
        VectorTermBinding("out_mul", "binary", "mul", ("gate_silu", "up"), shape, DTypeCode.BF16),
    )
    act = g.vector_ssa(terms, {PortName("gate"): gate, PortName("up"): up}, name="swiglu")
    return g, packed, NodeId(act.producer)


@pytest.mark.tier0
def test_builder_narrow_affine_realization_1row_zero_copy() -> None:
    g, packed, consumer_id = _build_narrow_swiglu_case(rows=1)
    realizations = g.realizations_for(consumer_id)
    assert tuple(r.port_name for r in realizations) == ("gate", "up")
    for realization in realizations:
        verdict = _legalize_ssa_edge(packed, realization, consumer_op_id=consumer_id)
        assert isinstance(verdict, AliasZeroCopyWitness)


@pytest.mark.tier0
def test_builder_narrow_affine_realization_multirow_slice() -> None:
    g, packed, consumer_id = _build_narrow_swiglu_case(rows=8)
    realizations = g.realizations_for(consumer_id)
    assert tuple(r.port_name for r in realizations) == ("gate", "up")
    for realization in realizations:
        verdict = _legalize_ssa_edge(packed, realization, consumer_op_id=consumer_id)
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.kind == "Slice"


@pytest.mark.tier0
def test_builder_permute_and_materialized_reshape_direct_output_shape() -> None:
    g = LogicalGraphBuilder(prefix="layer1", layer_idx=1, role="prefill")
    src = g.input("src", (4, 8), DTypeCode.BF16, producer=NodeId("prev"))

    transposed = g.permute(src, (-1, -2))
    assert len(g.nodes) == 0 and transposed.layout.shape == (8, 4)
    mm = g.matmul(transposed, weight_shape=(16, 4), name="proj")
    (realization,) = g.realizations_for(NodeId(mm.producer))
    verdict = _legalize_ssa_edge(src, realization, consumer_op_id=NodeId(mm.producer))
    assert isinstance(verdict, MaterializeGlueOpWitness) and verdict.kind == "Transpose"

    # Materialized reshape outputs target shape (16,) directly on the emitted node
    narrowed = g.narrow(src, axis=1, start=0, length=4)
    flat = g.reshape(narrowed, (16,), name="flatten")
    assert flat.layout.shape == (16,) and flat.alias_of == ""
    flat_node = {n.op_id: n for n in g.nodes}["layer1.flatten"]
    assert flat_node.logical_outputs[0].shape == (16,)
    assert len(g.realizations_for(NodeId("layer1.flatten"))) == 1


@pytest.mark.tier0
def test_quantized_gate_derives_both_outputs_from_the_real_packed_operand() -> None:
    g = LogicalGraphBuilder(prefix="gate", layer_idx=2)
    src = g.input("up", (7, 512), DTypeCode.BF16, producer=NodeId("gmm"), port=PortName("packed"))
    params = DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True)
    with pytest.raises(ModelingError, match="ssa_quantized_gate_width"):
        g.quantized_gate(src, width=512, params=params, name="invalid")
    pair = g.quantized_gate(src, width=256, params=params, name="out")
    node, = g.emit_logical_nodes()
    assert node.input_producers == ((0, "gmm", "packed"),)
    assert node.logical_inputs[0].shape == (7, 512)
    assert node.op_id == pair.payload.producer == pair.scale.producer
    assert pair.payload.layout.shape == (7, 256)
    assert pair.scale.layout.shape == (7, 4, 2)
    assert node.quant.activation_scale_shape.value == pair.scale.layout.shape
    assert node.quant.activation_scale_bytes.value == 7 * 4 * 2
    assert [s.shape for s in node.logical_outputs] == [pair.payload.layout.shape, pair.scale.layout.shape]


def test_builder_gated_activation_and_moe_ssa_hooks() -> None:
    g = LogicalGraphBuilder(prefix="l2", layer_idx=2, role="decode", stage=1, requests=("r1",))
    x = g.input("x", (4, 128), DTypeCode.BF16, producer=NodeId("l1.out"))
    res = g.input("res", (4, 128), DTypeCode.BF16, producer=NodeId("l1.res"))

    norm_res = g.norm(
        x, kind="add_rmsnorm", residual=res, eps=Slot.of(1e-5), gamma_offset=1.0,
        has_weight=True, has_norm_bias=True, name="pre_norm",
    )
    assert isinstance(norm_res, NormResult) and norm_res.residual.present
    q_pair = g.dynamic_mx_quant(norm_res.normed, name="q_mx")
    assert isinstance(q_pair, QuantPair)
    ag_s = g.collective(q_pair.scale, kind="allgather", axis="ep", group_size=2, dim=0, name="ag_s")

    # Vector hook invariants for gated_activation (family, native_call, situ, compute_dtype, stream, capture)
    packed = g.matmul(norm_res.normed, weight_shape=(256, 128), name="gate_up")
    left = g.narrow(packed, axis=1, start=0, length=128)
    right = g.narrow(packed, axis=1, start=128, length=128)
    situ = ActivationScalarSpec("situ", beta=1.5, linear_beta=Slot.of(2.0))
    call = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",))
    cap = PhysicalCaptureDeclaration(epoch=3)
    vec = g.vector_ssa(
        (VectorTermBinding("prod", "binary", "mul", ("l", "r"), (4, 128), DTypeCode.BF16),),
        ((PortName("l"), left), (PortName("r"), right)),
        name="situ_mul", family=OpFamilyId("situ"),
        native_call=Slot.of(call), situ=Slot.of(situ), compute_dtype=Slot.of(DTypeCode.FP32),
        stream="aux", capture=Slot.of(cap),
    )
    g.add_control_dep(vec, ag_s)
    g.mark_component_exit(vec, published_port=PortName("output"))

    nodes = g.emit_logical_nodes(stage=1, requests=("r1",))
    by_id = {node.op_id: node for node in nodes}

    norm_n = by_id["l2.pre_norm"]
    assert norm_n.semantic_kind == "add_rmsnorm"
    assert norm_n.stage == 1 and norm_n.requests == ("r1",)
    assert isinstance(norm_n.semantics.value, NormPointwiseSemantics)
    assert norm_n.execution.pointwise.norm_eps == Slot.of(1e-5)
    assert norm_n.execution.pointwise.norm_weight_offset == Slot.of(1.0)
    assert norm_n.execution.pointwise.norm_has_weight == Slot.of(True)
    assert norm_n.execution.pointwise.norm_has_bias == Slot.of(True)
    assert norm_n.execution.pointwise.hidden_size == Slot.of(128)

    q_n = by_id["l2.q_mx"]
    assert q_n.semantic_kind == "quantize"
    assert q_n.ports.tensor_outputs == ()
    assert q_n.ports.primary_output == Slot.of(PortName("payload"))
    assert by_id["l2.ag_s"].semantic_kind == "allgather"
    assert isinstance(by_id["l2.ag_s"].semantics.value, CollectiveSemantics)

    vec_n = by_id["l2.situ_mul"]
    assert vec_n.semantic_kind == "situ" and vec_n.stream == "aux"
    assert vec_n.capture == Slot.of(cap)
    assert vec_n.quant.compute_dtype == Slot.of(DTypeCode.FP32)
    assert vec_n.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.Mul))
    assert vec_n.execution.lowering.native_kind == Slot.of(SymbolName("Mul"))
    assert vec_n.execution.lowering.native_implementation == Slot.of(call)
    assert isinstance(vec_n.semantics.value, VectorSemantics) and vec_n.semantics.value.situ == Slot.of(situ)
    assert vec_n.control_deps == ("l2.ag_s",)
    assert vec_n.is_component_exit is True and vec_n.published_call_output_port == Slot.of("output")
    # Two positional operands select different halves of one packed producer.
    binding = PortBindingRecord(NodeId("l2.gate_up"), PortName("output"))
    assert vec_n.ports.input_bindings == Slot.of((binding, binding))
    assert vec_n.data_deps == ("l2.gate_up",)
    assert vec_n.input_producers == ((0, "l2.gate_up", "output"), (1, "l2.gate_up", "output"))


# ---------------------------------------------------------------------------
# 3. Pure SSA Matrix Spec, Dynamic Quant Layouts, and Affine Port Preparation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_real_lowering_matrix_spec_and_dynamic_quant_layouts() -> None:
    g = LogicalGraphBuilder(prefix="m0", layer_idx=0, role="decode", stage=0, requests=("req0",))
    x3d = g.input("x3d", (2, 4, 128), DTypeCode.FP8_E4M3, producer=NodeId("entry"))
    mm3d = g.matmul(
        x3d, weight_shape=(256, 128), transpose_b=True,
        weight_dtype=Slot.of(DTypeCode.FP8_E4M3), output_dtype=Slot.of(DTypeCode.BF16), name="fc_fp8",
    )
    assert mm3d.layout.shape == (2, 4, 256)

    bf16_in = g.input("h", (8, 128), DTypeCode.BF16, producer=NodeId("entry2"))
    g.dynamic_mx_quant(bf16_in, name="mx_q")
    g.dynamic_quant(bf16_in, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, group=0, name="int8_q")

    nodes = g.emit_logical_nodes(stage=0, requests=("req0",))
    by_id = {node.op_id: node for node in nodes}

    # Pure SSA matrix_kernel_spec_logical derives exact (m=8, n=256, k=128) and FP8/BF16 dtypes
    fc_node = by_id["m0.fc_fp8"]
    assert isinstance(fc_node.semantics.value, LinearSemantics)
    mat_spec = matrix_kernel_spec_logical(fc_node, fc_node.execution.matrix.value_or(MatrixExecutionDeclaration()))
    assert (mat_spec.m, mat_spec.n, mat_spec.k) == (8, 256, 128)
    assert fc_node.logical_inputs[0].dtype is DTypeCode.FP8_E4M3
    assert mat_spec.dtype_b == DTypeCode.FP8_E4M3
    assert fc_node.quant.weight_dtype == Slot.of(DTypeCode.FP8_E4M3)
    assert mat_spec.output_dtype == DTypeCode.BF16
    assert mat_spec.transpose_b is True

    # produced_values_logical + _layouts gives role="scale" and exact nonzero scale_bytes for 3D MX and 1D INT8
    mx_vals = produced_values_logical(by_id["m0.mx_q"])
    mx_layouts = {lay.name: lay for lay in physical_layouts(mx_vals)}
    assert mx_vals[0].output == "payload" and mx_vals[0].dtype is DTypeCode.FP8_E4M3
    assert mx_vals[1].output == "activation_scales" and mx_vals[1].role == "scale"
    assert mx_layouts["m0.mx_q.activation_scales"].logical_shape == (8, 2, 2)
    assert mx_layouts["m0.mx_q.activation_scales"].scale_bytes == 8 * 2 * 2

    int8_vals = produced_values_logical(by_id["m0.int8_q"])
    int8_layouts = {lay.name: lay for lay in physical_layouts(int8_vals)}
    assert int8_vals[1].role == "scale"
    assert int8_layouts["m0.int8_q.activation_scales"].logical_shape == (8,)
    assert int8_layouts["m0.int8_q.activation_scales"].scale_bytes == 8 * 4


def _prepare_affine_logical(
    g: LogicalGraphBuilder,
) -> tuple[AffineLogicalRankRewrite, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    nodes = g.emit_logical_nodes()
    by_id = {n.op_id: n for n in nodes}
    values = {n.op_id: produced_values_logical(n) for n in nodes}
    edges = {n.op_id: (n.data_deps, n.control_deps) for n in nodes}
    aliases = frozenset(
        n.op_id for n in nodes if n.semantic_kind == "view" and n.ports.materialized == Slot.of(False)
    )
    rw = prepare_affine_ports_logical(
        nodes, 0, by_id, values, edges,
        lambda node, _deps, vals, _n_by_id: producer_input_values_logical(node, outputs_by_id=vals),
        aliases, {},
    )
    exec_edges = executable_edges_logical(rw.nodes, edges, aliases, {})
    return rw, exec_edges


def _run_shared_temp_rank_inputs(
    rows: int,
) -> tuple[AffineLogicalRankRewrite, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    g = LogicalGraphBuilder(prefix=f"r{rows}", layer_idx=0, role="decode")
    inp = g.input("x", (rows, 64), DTypeCode.BF16)
    packed = g.matmul(inp, weight_shape=(128, 64), name="packed")
    gate = g.narrow(packed, axis=1, start=0, length=64, shared_temporary="gate_tmp")
    up = g.narrow(packed, axis=1, start=64, length=64, shared_temporary="up_tmp")
    shape = (rows, 64)
    c1 = g.vector_ssa(
        (VectorTermBinding("y1", "unary", "sigmoid", ("gate",), shape, DTypeCode.BF16),),
        {PortName("gate"): gate}, name="c1",
    )
    g.vector_ssa(
        (VectorTermBinding("y2", "binary", "mul", ("gate", "up"), shape, DTypeCode.BF16),),
        {PortName("gate"): gate, PortName("up"): up}, name="c2",
    )
    g.materialize_view(c1, name="mat_c1")
    return _prepare_affine_logical(g)


def _run_multiproducer_rank_inputs(
    rows: int,
) -> tuple[AffineLogicalRankRewrite, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    gm = LogicalGraphBuilder(prefix=f"mp{rows}", layer_idx=0, role="decode")
    src = gm.input("x", (rows, 32), DTypeCode.BF16)
    p1 = gm.matmul(src, weight_shape=(64, 32), name="p1")
    p2 = gm.matmul(src, weight_shape=(64, 32), name="p2")
    v1 = gm.narrow(p1, axis=1, start=0, length=32)
    v2 = gm.narrow(p2, axis=1, start=32, length=32)
    gm.vector_ssa(
        (VectorTermBinding("s", "binary", "add", ("a", "b"), (rows, 32), DTypeCode.BF16),),
        {PortName("a"): v1, PortName("b"): v2}, name="join",
    )
    return _prepare_affine_logical(gm)


@pytest.mark.tier0
def test_real_lowering_rank_inputs_affine_ports_1row_multirow_shared_temp_and_multiproducer() -> None:
    prep1, _ = _run_shared_temp_rank_inputs(1)
    assert [t for t in prep1.transfers.values() if t.kind == "Slice"] == []

    # Consumer 1 & Consumer 2 BOTH read gate with shared_temporary="gate_tmp" -> 1 shared Slice (+ 1 for up = 2 total)
    prep8, _ = _run_shared_temp_rank_inputs(8)
    assert len([t for t in prep8.transfers.values() if t.kind == "Slice"]) == 2
    assert prep8.inputs["r8.c1"][0].producer == prep8.inputs["r8.c2"][0].producer

    # Multi-producer "output" views consumed together without affine_consumer_port_not_unique
    mp1, mp1_edges = _run_multiproducer_rank_inputs(1)
    assert [t for t in mp1.transfers.values() if t.kind == "Slice"] == []
    assert mp1_edges["mp1.join"][0] == ("mp1.p1", "mp1.p2")

    mp8, _ = _run_multiproducer_rank_inputs(8)
    assert len([t for t in mp8.transfers.values() if t.kind == "Slice"]) == 2


# ---------------------------------------------------------------------------
# 4. SSA Graph Rewriter Unit + REAL ir/conservation.py Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_replace_all_uses_port_level_and_node_level() -> None:
    g = LogicalGraphBuilder(prefix="l0", layer_idx=0, role="decode")
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    q = g.dynamic_mx_quant(x, name="q0")
    alt_scale = g.collective(q.scale, kind="allgather", axis="ep", group_size=1, dim=0, name="scale_alt")
    pay_consumer = g.matmul(q.payload, weight_shape=(128, 128), output_dtype=Slot.of(DTypeCode.BF16), name="use_pay")
    scale_consumer = g.collective(q.scale, kind="allreduce", axis="tp", group_size=2, name="use_scale")
    g.add_control_dep(pay_consumer, q.payload)

    use_idx = build_def_use_index(g.nodes)
    assert NodeId("l0.use_pay") in use_idx[NodeId("l0.q0")]
    assert NodeId("l0.use_scale") in use_idx[NodeId("l0.q0")]

    rewired = replace_all_uses_with(
        g.nodes,
        PortRef(NodeId("l0.q0"), PortName("activation_scales")),
        PortRef(NodeId(alt_scale.producer), PortName("output")),
        skip_op_ids=(NodeId(alt_scale.producer),),
    )
    by_id = {n.op_id: n for n in rewired}
    assert by_id[scale_consumer.producer].data_deps == ("l0.scale_alt",)
    assert by_id[scale_consumer.producer].input_producers == ((0, "l0.scale_alt", "output"),)
    assert by_id[pay_consumer.producer].input_producers == ((0, "l0.q0", "payload"),)

    binding = LogicalSourceBinding(
        DirectedInputBinding(
            0, 0, Slot.of(0), Slot.of(0), "linear", PortName("x"), "ephemeral_cut",
            NodeId("l0.q0"), "payload", 0, BitAffineIndexMap((8, 128), 0, (128 * 8, 8), 8),
        ),
        consumer_op_id="l0.use_pay",
    )
    with_binding = tuple(replace(n, source_bindings=(binding,)) if n.op_id == "l0.use_pay" else n for n in g.nodes)
    node_rewired = replace_all_uses_with(with_binding, NodeId("l0.q0"), NodeId("l0.q_fused"))
    pay_node = {n.op_id: n for n in node_rewired}["l0.use_pay"]
    assert pay_node.data_deps == ("l0.q_fused",)
    assert pay_node.control_deps == ("l0.q_fused",)
    assert pay_node.source_bindings[0].binding.source_id == NodeId("l0.q_fused")

    with pytest.raises(ModelingError, match="ssa_replace_uses_target_mismatch"):
        replace_all_uses_with(g.nodes, PortRef(NodeId("l0.q0"), PortName("payload")), NodeId("l0.q1"))


@pytest.mark.tier0
def test_replace_subgraph_parallel_branch_convexity_and_cycle_rejection() -> None:
    spec = TensorSpec("output", (4, 16), DTypeCode.BF16, 128)
    m1 = LogicalOpNode("m1", "rmsnorm", 0, "decode", (), (spec,), (), (), "norm")
    consumer = LogicalOpNode(
        "consumer", "rmsnorm", 0, "decode", (spec,), (spec,), ("m1",), (), "norm",
        input_producers=((0, "m1", "output"),),
    )
    dep = LogicalOpNode("dep", "rmsnorm", 0, "decode", (), (spec,), (), (), "norm")
    m2 = LogicalOpNode(
        "m2", "rmsnorm", 0, "decode", (spec,), (spec,), ("dep",), (), "norm",
        input_producers=((0, "dep", "output"),),
    )

    # Linear order is [m1, consumer(m1), dep, m2(dep)] — valid convex parallel branches!
    fused = LogicalOpNode(
        "fused", "rmsnorm", 0, "decode", (spec,), (spec,), ("dep",), (), "norm",
        input_producers=((0, "dep", "output"),),
    )
    reordered, receipt = replace_subgraph_nodes(
        (m1, consumer, dep, m2), (NodeId("m1"), NodeId("m2")), (fused,),
        {NodeId("m1"): NodeId("fused"), NodeId("m2"): NodeId("fused")},
    )
    assert tuple(n.op_id for n in reordered) == ("dep", "fused", "consumer")
    assert receipt.rewired_consumer_ids == (NodeId("consumer"),)

    # Replacement depending on consumer of matched node creates a cycle -> fail closed
    cyclic = LogicalOpNode(
        "fused_cyc", "rmsnorm", 0, "decode", (spec,), (spec,), ("consumer",), (), "norm",
        input_producers=((0, "consumer", "output"),),
    )
    with pytest.raises(ModelingError, match="subgraph_rewrite_cycle"):
        replace_subgraph_nodes(
            (m1, consumer, dep, m2), (NodeId("m1"), NodeId("m2")), (cyclic,),
            {NodeId("m1"): NodeId("fused_cyc"), NodeId("m2"): NodeId("fused_cyc")},
        )


@pytest.mark.tier0
def test_replace_subgraph_real_inplace_op_id_reuse_and_conservation_admission() -> None:
    g = LogicalGraphBuilder(prefix="spec", layer_idx=0, role="draft")
    entry = g.norm(g.input("x", (4, 128), DTypeCode.BF16), kind="rmsnorm", name="entry").normed
    head = g.matmul(entry, weight_shape=(128, 128), name="draft_head")
    g.mark_component_exit(head, published_port=PortName("proposals"))

    pub_exit = PublishedExitObligation(
        NodeId("replica0.call.proposals.exit"), PortName("proposals"), DTypeCode.BF16, (4, 128),
    )
    ledger = replace(
        derive_source_obligation_ledger("ssa-draft", StepBoundary("decode", 4, 128, 1, "model"), ()),
        published_exits=(pub_exit,),
    )
    graph = _make_model_graph(
        g.nodes,
        published_outputs=(((0, "spec.draft_head"), "output", "replica0.call.proposals.exit", "proposals", (4, 128)),),
    )
    admit_logical_graph(graph, ledger)

    # (a) Real in-place op_id reuse: retain "spec.draft_head" with empty output_map
    reused_head = LogicalOpNode(
        "spec.draft_head", "gemm", 0, "draft",
        (TensorSpec("output", (4, 128), DTypeCode.BF16, 4 * 128 * 2),),
        (TensorSpec("output", (4, 128), DTypeCode.BF16, 4 * 128 * 2),),
        ("spec.entry",), (), "linear", input_producers=((0, "spec.entry", "output"),),
    )
    inplace_graph = replace_subgraph(graph, (NodeId("spec.draft_head"),), (reused_head,), {})
    inplace_node = {n.op_id: n for n in dict(inplace_graph.nodes_by_rank)[0]}["spec.draft_head"]
    assert inplace_node.is_component_exit is True
    assert inplace_node.published_call_output_port == Slot.of("proposals")
    admit_logical_graph(inplace_graph, ledger)

    # (b) Rename to fused node with different internal output port "fused_out", preserving public "proposals"!
    fused_head = LogicalOpNode(
        "spec.draft_fused", "gemm", 0, "draft",
        (TensorSpec("output", (4, 128), DTypeCode.BF16, 4 * 128 * 2),),
        (TensorSpec("fused_out", (4, 128), DTypeCode.BF16, 4 * 128 * 2),),
        ("spec.entry",), (), "linear", input_producers=((0, "spec.entry", "output"),),
    )
    fused_graph = replace_subgraph(
        graph, (NodeId("spec.draft_head"),), (fused_head,),
        {
            PortRef(NodeId("spec.draft_head"), PortName("output")): PortRef(
                NodeId("spec.draft_fused"), PortName("fused_out"),
            ),
        },
    )
    fused_node = {n.op_id: n for n in dict(fused_graph.nodes_by_rank)[0]}["spec.draft_fused"]
    assert fused_node.is_component_exit is True
    assert fused_node.published_call_output_port == Slot.of("proposals")
    assert fused_graph.published_outputs == (
        ((0, "spec.draft_fused"), "fused_out", "replica0.call.proposals.exit", "proposals", (4, 128)),
    )
    verified = admit_logical_graph(fused_graph, ledger)
    assert verified.graph == fused_graph

    # (c) Non-proposals call exit ("logits") updates call_exit_id to new op_id so admit_logical_graph passes
    lm_head = replace(g.nodes[1], published_call_output_port=Slot.of("logits"))
    lm_exit_old = call_exit_id((0, "spec.draft_head"), "logits")
    lm_graph = _make_model_graph(
        (g.nodes[0], lm_head),
        published_outputs=(((0, "spec.draft_head"), "output", lm_exit_old, "logits", (4, 128)),),
    )
    lm_rewritten = replace_subgraph(
        lm_graph, (NodeId("spec.draft_head"),), (fused_head,),
        {
            PortRef(NodeId("spec.draft_head"), PortName("output")): PortRef(
                NodeId("spec.draft_fused"), PortName("fused_out"),
            ),
        },
    )
    lm_exit_new = call_exit_id((0, "spec.draft_fused"), "logits")
    assert lm_rewritten.published_outputs == (((0, "spec.draft_fused"), "fused_out", lm_exit_new, "logits", (4, 128)),)
    lm_ledger = replace(
        derive_source_obligation_ledger("ssa-lm", StepBoundary("decode", 4, 128, 1, "model"), ()),
        published_exits=(PublishedExitObligation(NodeId(lm_exit_new), PortName("logits"), DTypeCode.BF16, (4, 128)),),
    )
    admit_logical_graph(lm_rewritten, lm_ledger)


@pytest.mark.tier0
def test_replace_subgraph_supports_lowering_value_id_port_naming() -> None:
    g = LogicalGraphBuilder(prefix="lv", layer_idx=0, role="decode")
    h = g.norm(g.input("x", (4, 64), DTypeCode.BF16), kind="rmsnorm", name="a").normed
    q = g.dynamic_mx_quant(h, name="q")
    g.collective(q.scale, kind="allgather", axis="ep", group_size=2, dim=0, name="ag_s")
    g.mark_component_exit(q.payload)
    raw_a, raw_q, raw_ag = g.emit_logical_nodes()
    lowered = (
        replace(
            raw_a,
            logical_outputs=tuple(replace(s, name=f"lv.a.{s.name}") for s in raw_a.logical_outputs),
        ),
        replace(
            raw_q,
            logical_inputs=(replace(raw_q.logical_inputs[0], name="lv.a.output"),),
            logical_outputs=tuple(replace(s, name=f"lv.q.{s.name}") for s in raw_q.logical_outputs),
            input_producers=((0, "lv.a", "lv.a.output"),),
        ),
        replace(
            raw_ag,
            logical_inputs=(replace(raw_ag.logical_inputs[0], name="lv.q.activation_scales"),),
            logical_outputs=tuple(replace(s, name=f"lv.ag_s.{s.name}") for s in raw_ag.logical_outputs),
            input_producers=((0, "lv.q", "lv.q.activation_scales"),),
        ),
    )
    assert lowered[2].input_producers == ((0, "lv.q", "lv.q.activation_scales"),)

    # Node-level replacement rewrites "lv.q.activation_scales" -> "lv.q2.activation_scales"
    q2 = replace(
        lowered[1], op_id="lv.q2",
        logical_outputs=tuple(replace(s, name=s.name.replace("lv.q.", "lv.q2.")) for s in lowered[1].logical_outputs),
    )
    graph = _make_model_graph(lowered)
    rewritten = replace_subgraph(graph, (NodeId("lv.q"),), (q2,), {NodeId("lv.q"): NodeId("lv.q2")})
    nodes_r = dict(rewritten.nodes_by_rank)[0]
    assert nodes_r[2].input_producers == ((0, "lv.q2", "lv.q2.activation_scales"),)
    assert nodes_r[2].logical_inputs[0].name == "lv.q2.activation_scales"
    ledger = derive_source_obligation_ledger("ssa-lowered", StepBoundary("decode", 4, 128, 1, "model"), ())
    admit_logical_graph(rewritten, ledger, root_op_ids=("lv.ag_s",))


@pytest.mark.tier0
def test_rewire_port_contract_sibling_port_isolation_and_complete_fields() -> None:
    base_geom = TensorGeometry(
        PortName("v"), producer=Slot.of(NodeId("q")), producer_port=Slot.of(PortName("activation_scales")),
    )
    other_geom = TensorGeometry(
        PortName("p"), producer=Slot.of(NodeId("q")), producer_port=Slot.of(PortName("payload")),
    )
    ports = OpPortContract(
        input_bindings=Slot.of((
            PortBindingRecord(NodeId("q"), PortName("payload")),
            PortBindingRecord(NodeId("q"), PortName("activation_scales")),
        )),
        control_edges=Slot.of((ControlEdgeRecord(NodeId("q")),)),
        alias_of=Slot.of(NodeId("q")),
        activation_producer=Slot.of(NodeId("q")),
        payload_producer=Slot.of(NodeId("q")),
        topk_ids_producer=Slot.of(NodeId("q")),
        source_output=Slot.of(PortName("activation_scales")),
        producer_link=Slot.of(PortBindingRecord(NodeId("q"), PortName("activation_scales"))),
        native_tensor_view=Slot.of(base_geom),
        native_tensor_views=(base_geom, other_geom),
        tensor_inputs=(base_geom, other_geom),
        tensor_outputs=(base_geom,),
        source_views=(base_geom,),
        output_port_aliases=(base_geom,),
        affine_realizations=(
            AffinePortRealization(
                port_name="scales_in", operand_port="activation_scales", intent="copy_into",
                write_target=Slot.of(AffinePortReference("q", "activation_scales", Slot.of(1))),
            ),
        ),
    )

    # Port-specific redirect MUST NOT leak to control_edges / alias_of / *_producer or sibling payload!
    port_rewired = rewire_port_contract(
        ports, {PortRef(NodeId("q"), PortName("activation_scales")): PortRef(NodeId("q_alt"), PortName("scales2"))},
    )
    assert port_rewired.input_bindings == Slot.of((
        PortBindingRecord(NodeId("q"), PortName("payload")),
        PortBindingRecord(NodeId("q_alt"), PortName("scales2")),
    ))
    assert port_rewired.control_edges == Slot.of((ControlEdgeRecord(NodeId("q")),))
    assert port_rewired.alias_of == Slot.of(NodeId("q"))
    assert port_rewired.activation_producer == Slot.of(NodeId("q"))
    assert port_rewired.payload_producer == Slot.of(NodeId("q"))
    assert port_rewired.topk_ids_producer == Slot.of(NodeId("q"))
    assert port_rewired.source_output == Slot.of(PortName("scales2"))
    assert port_rewired.producer_link == Slot.of(PortBindingRecord(NodeId("q_alt"), PortName("scales2")))
    assert port_rewired.native_tensor_view.value.producer == Slot.of(NodeId("q_alt"))
    assert port_rewired.native_tensor_views[0].producer == Slot.of(NodeId("q_alt"))
    assert port_rewired.native_tensor_views[1].producer == Slot.of(NodeId("q"))
    assert port_rewired.tensor_outputs[0].producer == Slot.of(NodeId("q_alt"))
    assert port_rewired.output_port_aliases[0].producer == Slot.of(NodeId("q_alt"))
    assert port_rewired.affine_realizations[0].operand_port == "scales2"
    assert port_rewired.affine_realizations[0].write_target == Slot.of(
        AffinePortReference("q_alt", "scales2", Slot.of(1)),
    )

    # Node-level redirect rewires ALL node-level fields too
    node_rewired = rewire_port_contract(ports, {NodeId("q"): NodeId("q_fused")})
    assert node_rewired.control_edges == Slot.of(
        (ControlEdgeRecord(NodeId("q_fused"), "control_deps", Slot.of(NodeId("q"))),),
    )
    assert node_rewired.alias_of == Slot.of(NodeId("q_fused"))
    assert node_rewired.activation_producer == Slot.of(NodeId("q_fused"))
    assert node_rewired.payload_producer == Slot.of(NodeId("q_fused"))
    assert node_rewired.topk_ids_producer == Slot.of(NodeId("q_fused"))
    assert node_rewired.native_tensor_views[1].producer == Slot.of(NodeId("q_fused"))


@pytest.mark.tier0
def test_replace_subgraph_fail_closed_validations() -> None:
    g = LogicalGraphBuilder(prefix="fc", layer_idx=0, role="decode")
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    a = g.norm(x, kind="rmsnorm", name="a").normed
    b = g.norm(a, kind="rmsnorm", name="b").normed
    g.norm(b, kind="rmsnorm", name="c")

    # (a) Non-convex subgraph {a, c} fails closed
    bad_rep = LogicalOpNode(
        "fc.ac", "rmsnorm", 0, "decode",
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        ("fc.b",), (), "norm",
    )
    with pytest.raises(ModelingError, match="non_convex_subgraph_rewrite"):
        replace_subgraph_nodes(
            g.nodes, (NodeId("fc.a"), NodeId("fc.c")), (bad_rep,),
            {NodeId("fc.a"): NodeId("fc.ac"), NodeId("fc.c"): NodeId("fc.ac")},
        )

    # (b) node_aliases missing target port fails closed
    wrong_port = LogicalOpNode(
        "fc.b2", "rmsnorm", 0, "decode",
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("other", (8, 128), DTypeCode.BF16, 2048),),
        ("fc.a",), (), "norm",
    )
    with pytest.raises(ModelingError, match="subgraph_redirect_target_port_invalid"):
        replace_subgraph_nodes(g.nodes, (NodeId("fc.b"),), (wrong_port,), {NodeId("fc.b"): NodeId("fc.b2")})

    # (c) node_aliases dtype mismatch fails closed
    wrong_dtype = LogicalOpNode(
        "fc.b3", "rmsnorm", 0, "decode",
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("output", (8, 128), DTypeCode.FP32, 4096),),
        ("fc.a",), (), "norm",
    )
    with pytest.raises(ModelingError, match="subgraph_redirect_dtype_mismatch"):
        replace_subgraph_nodes(g.nodes, (NodeId("fc.b"),), (wrong_dtype,), {NodeId("fc.b"): NodeId("fc.b3")})

    # (d) Dangling source_views pointing to removed node fails closed
    with_view = (
        g.nodes[0],
        g.nodes[1],
        replace(
            g.nodes[2], data_deps=("fc.a",), input_producers=((0, "fc.a", "output"),),
            logical_attrs=LogicalOpAttributes(
                source_views=(TensorGeometry(PortName("x"), producer=Slot.of(NodeId("fc.b"))),),
            ),
        ),
    )
    with pytest.raises(ModelingError, match="unmapped_subgraph_source_view"):
        replace_subgraph_nodes(with_view, (NodeId("fc.b"),), (), {})

    # (e) Dangling source_bindings pointing to removed node fails closed
    dangling_binding = LogicalSourceBinding(
        DirectedInputBinding(
            0, 0, Slot.of(0), Slot.of(0), "norm", PortName("x"), "ephemeral_cut",
            NodeId("fc.b"), "output", 0, BitAffineIndexMap((8, 128), 0, (128 * 16, 16), 16),
        ),
        consumer_op_id="fc.c",
    )
    with_binding = (
        g.nodes[0],
        g.nodes[1],
        replace(
            g.nodes[2], data_deps=("fc.a",), input_producers=((0, "fc.a", "output"),),
            source_bindings=(dangling_binding,),
        ),
    )
    with pytest.raises(ModelingError, match="unmapped_subgraph_source_binding"):
        replace_subgraph_nodes(with_binding, (NodeId("fc.b"),), (), {})

    # (f) Conflicting duplicate mapping keys fail closed
    with pytest.raises(ModelingError, match="conflicting_subgraph_redirect"):
        replace_subgraph_nodes(
            g.nodes, (NodeId("fc.b"),), (wrong_port,),
            (
                (PortRef(NodeId("fc.b"), PortName("output")), PortRef(NodeId("fc.a"), PortName("output"))),
                (PortRef(NodeId("fc.b"), PortName("output")), PortRef(NodeId("fc.b2"), PortName("other"))),
            ),
        )


@pytest.mark.tier0
def test_values_typed_and_uses_native_logical_ssa() -> None:
    """Native LogicalOpNode values/typed and values/uses def-use + view projections."""
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
    from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
    from mindie_agent.sim.prediction.values import (
        LoweringValue,
        consumer_index_logical,
        consumer_value_uses_logical,
        index_selection_value_logical,
        produced_values_logical,
        producer_input_values_logical,
        project_consumer_input_views_logical,
        project_matmul_input_view_logical,
        rebind_op_precision_logical,
    )
    from mindie_agent.sim.schema.operators import TensorPrecisionABI

    g = LogicalGraphBuilder(prefix="val", layer_idx=0, role="decode")
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    res = g.input("res", (8, 128), DTypeCode.BF16, producer=NodeId("entry_r"))
    norm = g.norm(x, kind="add_rmsnorm", residual=res, name="norm")
    q = g.dynamic_mx_quant(norm.normed, dtype=DTypeCode.FP8_E4M3, group=32, name="quant")
    mm = g.matmul(q.payload, weight_shape=(256, 128), output_dtype=Slot.of(DTypeCode.BF16), name="proj")
    g.norm(mm, kind="rmsnorm", name="tail")
    nodes = g.nodes
    by_id = {node.op_id: node for node in nodes}

    # produced_values_logical preserves multi-output SSA ports natively
    norm_vals = produced_values_logical(by_id["val.norm"])
    assert tuple(v.output for v in norm_vals) == ("output", "residual")
    assert norm_vals[0].value_id == "val.norm.output"
    assert norm_vals[0].dtype is DTypeCode.BF16
    assert norm_vals[0].logical_shape == (8, 128)

    q_vals = produced_values_logical(by_id["val.quant"])
    assert tuple(v.output for v in q_vals) == ("payload", "activation_scales")
    assert q_vals[0].dtype is DTypeCode.FP8_E4M3
    assert q_vals[1].dtype is DTypeCode.FP8_E8M0

    # rebind_op_precision_logical updates TensorSpec dtype & logical_bytes on LogicalOpNode
    fp16_abi = TensorPrecisionABI(
        linear_method="fp8", input_dtype="fp8_e4m3", output_dtype="fp16", weight_dtype="fp8_e4m3",
    )
    rebound_mm = rebind_op_precision_logical(by_id["val.proj"], fp16_abi)
    assert rebound_mm.logical_outputs[0].dtype == DTypeCode.FP16
    assert rebound_mm.logical_outputs[0].logical_bytes == 8 * 256 * 2
    assert rebound_mm.quant.output_format == Slot.of(DTypeCode.FP16)
    fp32_abi = TensorPrecisionABI(linear_method="dense", input_dtype="bf16", output_dtype="fp32")
    rebound_fp32 = rebind_op_precision_logical(by_id["val.proj"], fp32_abi)
    assert rebound_fp32.logical_outputs[0].dtype == DTypeCode.FP32
    assert rebound_fp32.logical_outputs[0].logical_bytes == 8 * 256 * 4

    # index_selection_value_logical resolves selected index tensor when selection_output_dtype differs
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    idx_node = LogicalOpNode(
        "val.router", "moe_gating_topk", 0, "decode", (),
        (TensorSpec("scores", (8, 64), DTypeCode.BF16, 1024),),
        (), (), "none",
        quant=OpQuantContract(selection_output_dtype=Slot.of(DTypeCode.INT32)),
        execution=OpExecutionContract(operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(2)))),
    )
    idx_primary = produced_values_logical(idx_node)[0]
    idx_val = index_selection_value_logical(idx_node, idx_primary)
    assert idx_val.value_id == "val.router.scores"
    assert idx_val.dtype is DTypeCode.INT32
    assert idx_val.logical_shape == (8, 2)

    # consumer_index_logical / consumer_value_uses_logical / producer_input_values_logical
    idx_by_id, consumers = consumer_index_logical(nodes)
    assert set(idx_by_id) == {"val.norm", "val.quant", "val.proj", "val.tail"}
    assert [n.op_id for _, n in consumers["val.norm"]] == ["val.quant"]
    assert [n.op_id for _, n in consumers["val.quant"]] == ["val.proj"]
    assert [n.op_id for _, n in consumers["val.proj"]] == ["val.tail"]

    produced_map = {n.op_id: produced_values_logical(n) for n in nodes}
    uses = consumer_value_uses_logical(by_id["val.proj"], {"val.norm", "val.quant"}, produced_map)
    assert ("val.quant", "payload") in uses

    prod_inputs = producer_input_values_logical(by_id["val.proj"], outputs_by_id=produced_map)
    assert any(v.value_id == "val.quant.payload" for v in prod_inputs)

    # project_matmul_input_view_logical & project_consumer_input_views_logical
    mm_with_view = replace(
        by_id["val.proj"],
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("a"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((2, 4, 128))),),
        ),
    )
    proj_val: LoweringValue = project_matmul_input_view_logical(mm_with_view, q_vals[0], (8, 128))
    assert proj_val.storage_shape == (2, 4, 128)
    tail_with_view = replace(
        by_id["val.tail"],
        ports=OpPortContract(
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((2, 4, 128))),),
        ),
    )
    views = project_consumer_input_views_logical(tail_with_view, (q_vals[0],), (8, 128))
    assert views[0].storage_shape == (2, 4, 128)
    assert q_vals[0].storage_shape == (8, 128)


@pytest.mark.tier0
def test_values_rewrite_native_logical_ssa() -> None:
    """Native LogicalOpNode value graph rewiring preserves operands, ports, and access slots."""
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
    from mindie_agent.sim.prediction.values import (
        produced_values_logical,
        set_input_ports_logical,
    )
    from mindie_agent.sim.prediction.values.rewrite import (
        _attach_quantized_ports_logical,
        _rewire_replacements_logical,
        _rewire_value_graph_logical,
    )

    g = LogicalGraphBuilder(prefix="vr", layer_idx=0, role="decode")
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    n1 = g.norm(x, kind="rmsnorm", name="n1").normed
    q1 = g.dynamic_mx_quant(n1, dtype=DTypeCode.FP8_E4M3, group=32, name="q1")
    g.matmul(q1.payload, weight_shape=(256, 128), output_dtype=Slot.of(DTypeCode.BF16), name="mm")
    n1_node, q1_node, mm_node = g.nodes

    # set_input_ports_logical + _attach_quantized_ports_logical
    rebound_n1 = set_input_ports_logical(n1_node, ({"op": "entry", "output": "x"},))
    assert rebound_n1.ports.input_bindings == Slot.of((PortBindingRecord(NodeId("entry"), PortName("x")),))
    assert rebound_n1.input_producers == ((0, "entry", "x"),)

    mm_quant = replace(
        mm_node,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            operands=Slot.of(OperandExecutionDeclaration(activation_scale_in_mte2=Slot.of(True))),
        ),
    )
    attached_nodes = _attach_quantized_ports_logical((n1_node, q1_node, mm_quant), {"vr.q1": q1_node})
    attached_mm = attached_nodes[2]
    assert attached_mm.ports.input_bindings == Slot.of((
        PortBindingRecord(NodeId("vr.q1"), PortName("payload")),
        PortBindingRecord(NodeId("vr.q1"), PortName("activation_scales")),
    ))

    # _rewire_value_graph_logical moves operand producers, control edges, and operand_read_bytes
    fused = LogicalOpNode(
        "vr.fused_nq", "rmsnorm", 0, "decode",
        n1_node.logical_inputs, q1_node.logical_outputs,
        ("entry",), (), "norm",
        input_producers=((0, "entry", "x"),),
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId("entry"), PortName("x")),))),
    )
    mm_rich = replace(
        attached_mm,
        control_deps=("vr.q1",),
        ports=replace(
            attached_mm.ports,
            control_edges=Slot.of((ControlEdgeRecord(NodeId("vr.q1")),)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            operands=Slot.of(OperandExecutionDeclaration(
                activation_scale_producer=Slot.of(NodeId("vr.q1")),
                group_list_producer=Slot.of(NodeId("vr.q1")),
                inverse_index_producer=Slot.of(NodeId("vr.n1")),
                operand_read_bytes=Slot.of((PortByteCount(PortName("payload"), 1024.0),)),
            )),
        ),
    )
    vals_by_id = {n.op_id: produced_values_logical(n) for n in (n1_node, q1_node, mm_rich)}
    rewired = _rewire_value_graph_logical(
        (n1_node, q1_node, mm_rich),
        replacements={"vr.q1": fused},
        aliases={"vr.q1": "vr.fused_nq", "vr.n1": "vr.fused_nq"},
        removed=("vr.n1",),
        port_map={
            ("vr.q1", "payload"): ("vr.fused_nq", "fused_payload"),
            ("vr.q1", "activation_scales"): ("vr.fused_nq", "activation_scales"),
            ("vr.q1", "group_list"): ("vr.fused_nq", "group_list"),
            ("vr.n1", "inverse_index"): ("vr.fused_nq", "inverse_index"),
        },
        values_by_id=vals_by_id,
    )
    by_id = {n.op_id: n for n in rewired}
    out_mm = by_id["vr.mm"]
    assert "vr.fused_nq" in out_mm.data_deps
    assert "vr.q1" not in out_mm.data_deps
    assert out_mm.execution.operands.value.activation_scale_producer == Slot.of(NodeId("vr.fused_nq"))
    assert out_mm.execution.operands.value.group_list_producer == Slot.of(NodeId("vr.fused_nq"))
    assert out_mm.execution.operands.value.inverse_index_producer == Slot.of(NodeId("vr.fused_nq"))
    assert out_mm.ports.control_edges == Slot.of(
        (ControlEdgeRecord(NodeId("vr.fused_nq"), "control_deps", Slot.of(NodeId("vr.q1"))),),
    )
    read_ports = {entry.port.value: entry.bytes for entry in out_mm.execution.operands.value.operand_read_bytes.value}
    assert read_ports["fused_payload"] == 1024.0

    # _rewire_replacements_logical convenience wrapper
    rewired2 = _rewire_replacements_logical(
        (n1_node, q1_node, mm_rich),
        replacements={"vr.q1": fused},
        aliases={"vr.q1": "vr.fused_nq", "vr.n1": "vr.fused_nq"},
        removed=("vr.n1",),
        ports={"vr.q1": {"payload": "payload", "activation_scales": "activation_scales"}},
    )
    assert rewired2[1].execution.operands.value.activation_scale_producer == Slot.of(NodeId("vr.fused_nq"))


@pytest.mark.tier0
def test_fusion_control_rewrite_and_typed_graph_native_logical_ssa() -> None:
    """Native LogicalOpNode control-boundary classification, TypedGraph, and cycle fail-closed."""
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.prediction.fusion import (
        TypedGraph,
        apply_incoming_controls_logical,
        external_control_names_logical,
        external_declared_control_names_logical,
        incoming_boundary_controls_logical,
    )
    from mindie_agent.sim.prediction.fusion.control_rewrite import (
        _rewrite_consumers_logical,
        rewrite_control_edges,
    )
    from mindie_agent.sim.prediction.fusion.graph import external_readers, is_convex

    evt = LogicalOpNode("f.evt", "event", 0, "decode", (), (), (), (), "none")
    src = LogicalOpNode(
        "f.src", "rmsnorm", 0, "decode", (),
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        (), (), "norm",
    )
    mid_a = LogicalOpNode(
        "f.a", "rmsnorm", 0, "decode",
        (TensorSpec("x", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        ("f.src", "f.evt"), ("f.evt",), "norm",
        input_producers=((0, "f.src", "output"),),
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId("f.src"), PortName("output")),)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId("f.evt")),)),
        ),
    )
    mid_b = LogicalOpNode(
        "f.b", "rmsnorm", 0, "decode",
        (TensorSpec("x", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        ("f.a",), (), "norm",
        input_producers=((0, "f.a", "output"),),
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId("f.a"), PortName("output")),))),
    )
    sink = LogicalOpNode(
        "f.sink", "rmsnorm", 0, "decode",
        (TensorSpec("x", (8, 128), DTypeCode.BF16, 2048),),
        (TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        ("f.b",), ("f.a",), "norm",
        input_producers=((0, "f.b", "output"),),
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId("f.b"), PortName("output")),)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId("f.a")), ControlEdgeRecord(NodeId("f.b")))),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                resource_work=Slot.of(ResourceWorkTerms(aiv_ops=1024.0, hbm_read_bytes=2048.0)),
            ),
        ),
    )
    nodes = (evt, src, mid_a, mid_b, sink)
    by_id = {n.op_id: n for n in nodes}
    members = {"f.a", "f.b"}

    # TypedGraph.from_logical_nodes builds and validates natively on LogicalOpNode
    tg = TypedGraph.from_logical_nodes(nodes, rows=8, public_outputs=("f.sink.output",))
    tg.validate()
    assert is_convex(tg, members)
    assert external_readers(tg, members) == {"f.b.output": ("f.sink",)}
    assert dict((w.resource, w.amount) for w in tg.ops["f.sink"].work) == {"vector": 1024.0, "hbm": 2048.0}

    # Control classification & apply_incoming_controls_logical
    assert external_control_names_logical((mid_a, mid_b), members, by_id) == ("f.evt",)
    assert external_declared_control_names_logical((mid_a, mid_b), members, by_id) == ("f.evt",)
    deps, pure = incoming_boundary_controls_logical((mid_a, mid_b), members, (("f.src", "output"),), by_id)
    assert deps == ("f.src", "f.evt") and pure == ("f.evt",)

    fused = LogicalOpNode(
        "f.ab", "rmsnorm", 0, "decode",
        mid_a.logical_inputs, mid_b.logical_outputs,
        ("f.src",), (), "norm",
        input_producers=((0, "f.src", "output"),),
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId("f.src"), PortName("output")),))),
    )
    fused = apply_incoming_controls_logical(fused, (mid_a, mid_b), members, (("f.src", "output"),), by_id)
    assert fused.data_deps == ("f.src", "f.evt")
    assert fused.control_deps == ("f.evt",)
    assert fused.ports.control_edges == Slot.of((ControlEdgeRecord(NodeId("f.evt")),))

    # rewrite_control_edges redirects and deduplicates
    deduped_ports = rewrite_control_edges(sink.ports, {"f.a": "f.ab", "f.b": "f.ab"})
    assert deduped_ports.control_edges == Slot.of(
        (ControlEdgeRecord(NodeId("f.ab"), "control_deps", Slot.of(NodeId("f.a"))),),
    )

    # _rewrite_consumers_logical rewires sink and anchors fused node topologically
    layout = {
        "f.evt": (), "f.src": (), "f.a": (("f.src", "output"),),
        "f.b": (("f.a", "output"),), "f.sink": (("f.b", "output"),),
    }
    survivors, anchor = _rewrite_consumers_logical(nodes, members, layout, fused, {"output": "output"}, by_id)
    placed = (*survivors[:anchor], fused, *survivors[anchor:])
    assert [n.op_id for n in placed] == ["f.evt", "f.src", "f.ab", "f.sink"]
    out_sink = placed[-1]
    assert out_sink.data_deps == ("f.ab",)
    assert out_sink.control_deps == ("f.ab",)
    assert out_sink.input_producers == ((0, "f.ab", "output"),)

    # Genuine cycle raises fusion_boundary_order_invalid
    cyclic_fused = replace(fused, data_deps=("f.src", "f.sink"))
    with pytest.raises(ValueError, match="fusion_boundary_order_invalid"):
        _rewrite_consumers_logical(nodes, members, layout, cyclic_fused, {"output": "output"}, by_id)


@pytest.mark.tier0
def test_fusion_bridge_prefetch_native_logical_and_legacy_roundtrip() -> None:
    """Native LogicalOpNode prefetch splice/settle/apply roundtrip."""
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.prediction.execution.weight_prefetch import PrefetchDecision
    from mindie_agent.sim.prediction.fusion.bridge import (
        HardwareProfile,
        LogicalPrefetchPlan,
        _apply_prefetch_rewrite_logical,
        _settle_prefetch_rewrite_logical,
        add_prefetch_logical,
    )
    from mindie_agent.sim.prediction.program.recipes import ExecutionPrograms

    g = LogicalGraphBuilder(prefix="pf", layer_idx=0, role="decode")
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    n0 = g.norm(x, kind="rmsnorm", name="norm").normed
    mm = g.matmul(n0, weight_shape=(256, 128), output_dtype=Slot.of(DTypeCode.BF16), name="proj")
    g.norm(mm, kind="rmsnorm", name="tail")
    norm_node, mm_node, tail_node = g.nodes
    mm_node = replace(
        mm_node,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(hbm_read_bytes=65536.0))),
        ),
    )

    decision = PrefetchDecision(
        op_id=mm_node.op_id, weight_ids=("w0",), weight_bytes=65536, target_bytes=32768,
        bytes_prefetched=0, hbm_read_bytes=65536, onchip_read_bytes=0, window_ms=1.0,
        spare_bytes_per_ms=1e9, estimated_gain_ms=0.1, allowed=True, reason="", constraints=(),
    )
    hw = HardwareProfile(hbm_bytes_per_ms=1e9, prefetch_units=4)
    lplan = LogicalPrefetchPlan(nodes=(norm_node, mm_node, tail_node), book=ExecutionPrograms())

    added = add_prefetch_logical(lplan, decision, hw)
    assert added is not None
    lplan2, pf_id = added
    assert pf_id == "prefetch_W_pf.proj"
    assert [n.op_id for n in lplan2.nodes] == ["pf.norm", pf_id, "pf.proj", "release_W_pf.proj", "pf.tail"]
    pf_node = lplan2.nodes[1]
    rel_node = lplan2.nodes[3]
    assert pf_node.semantic_kind == "prefetch" and pf_node.stream == "prefetch"
    assert pf_node.logical_outputs[0].logical_bytes == 32768
    assert pf_node.execution.lowering.resource_work.value.hbm_read_bytes == 32768.0
    assert rel_node.semantic_kind == "release" and rel_node.control_deps == ("pf.proj", pf_id)
    assert "recipe" not in LogicalOpNode.__dataclass_fields__
    assert pf_id in dict(lplan2.pool_holders)
    assert pf_id in lplan2.book.recipes and "release_W_pf.proj" in lplan2.book.recipes

    settled = _settle_prefetch_rewrite_logical(lplan2, decision, pf_id, 16384)
    assert settled is not None
    lplan3 = _apply_prefetch_rewrite_logical(lplan2, settled, pf_id)
    by_id = {n.op_id: n for n in lplan3.nodes}
    assert by_id["pf.proj"].execution.lowering.resource_work.value.mte1_bytes == 16384.0
    assert by_id["pf.proj"].execution.lowering.resource_work.value.hbm_read_bytes == 65536.0 - 16384.0
    assert pf_id in by_id["pf.proj"].data_deps
    assert (1, pf_id, f"{pf_id}:out") in by_id["pf.proj"].input_producers
    assert by_id[pf_id].logical_outputs[0].logical_bytes == 16384
    assert by_id[pf_id].execution.lowering.resource_work.value.hbm_read_bytes == 16384.0


@pytest.mark.tier0
def test_subgraph_rewrite_session_cross_window_affine_and_transform_boundary_lineage() -> None:
    """Verify SubgraphRewriteSession cross-window affine checks and fold_fusion_execution_logical lineage."""
    from mindie_agent.sim.ir.affine_legalize import AffinePortRealization, AffinePortReference
    from mindie_agent.sim.ir.bindings import BitAffineIndexMap
    from mindie_agent.sim.ir.graph_rewriter import SubgraphRewriteSession
    from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
    from mindie_agent.sim.ir.op_domain_contracts import FusionBoundaryDeclaration
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpFusionContract
    from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution_logical

    dense_bf16 = BitAffineIndexMap((4, 16), 0, (256, 16), 16)
    out_spec = TensorSpec("output", (4, 16), DTypeCode.BF16, 128)
    buf_spec = TensorSpec("buf", (4, 16), DTypeCode.BF16, 128)
    src = LogicalOpNode("src", "rmsnorm", 0, "decode", (), (out_spec,), (), (), "norm")
    spacer = LogicalOpNode("spacer", "elementwise", 0, "decode", (), (out_spec,), ("src",), (), "vector")
    dst = LogicalOpNode("dst", "fill", 0, "decode", (), (buf_spec,), (), (), "vector")
    consumer = LogicalOpNode(
        "copy_op", "tensor_copy", 0, "decode", (out_spec,),
        (out_spec,), ("src",), ("dst",), "vector",
        input_producers=((0, "src", "output"),),
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId("src"), PortName("output")),)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId("dst")),)),
            affine_realizations=(AffinePortRealization(
                port_name="output", source=Slot.of(dense_bf16), destination=Slot.of(dense_bf16),
                required_dtype=DTypeCode.BF16, intent="copy_into",
                write_target=Slot.of(AffinePortReference("dst", "buf", Slot.of(0))),
            ),),
        ),
    )
    graph = (src, spacer, dst, consumer)
    buf2_spec = TensorSpec("buf2", (4, 16), DTypeCode.BF16, 128)
    dst2 = LogicalOpNode("dst2", "fill", 0, "decode", (), (buf2_spec,), (), (), "vector")
    redir = {PortRef(NodeId("dst"), PortName("buf")): PortRef(NodeId("dst2"), PortName("buf2"))}
    full_rewritten, _ = replace_subgraph_nodes(graph, (NodeId("dst"),), (dst2,), redir)
    sess = SubgraphRewriteSession(graph)
    sess.replace_subgraph((NodeId("dst"),), (dst2,), redir)
    assert sess.result() == full_rewritten

    buf_fp32 = TensorSpec("buf", (4, 16), DTypeCode.FP32, 256)
    dst_fp32 = LogicalOpNode("dst_fp32", "fill", 0, "decode", (), (buf_fp32,), (), (), "vector")
    with pytest.raises(ModelingError, match="affine_write_target_dtype_mismatch"):
        SubgraphRewriteSession(graph).replace_subgraph(
            (NodeId("dst"),), (dst_fp32,), {NodeId("dst"): NodeId("dst_fp32")}, preserve_dtype=False,
        )

    # fold_fusion_execution_logical must retain transform_boundary.replaced_occurrences (e.g. expert_act)
    gate_out = TensorSpec("output", (4, 32), DTypeCode.BF16, 256)
    gate = LogicalOpNode("s0.l0.expert_up", "grouped_gemm", 0, "decode", (), (gate_out,), (), (), "matrix")
    tail_out = TensorSpec("payload", (4, 16), DTypeCode.INT8, 64)
    tail_boundary = FusionBoundaryDeclaration(
        implementation=Slot.of("activation_quant"),
        replaced_occurrences=("s0.l0.expert_act", "s0.l0.expert_down.quantize"),
    )
    tail = LogicalOpNode(
        "s0.l0.expert_down.quantize", "quantize", 0, "decode", (), (tail_out,), ("s0.l0.expert_up",), (), "quantize",
        execution=OpExecutionContract(fusion=OpFusionContract(transform_boundary=Slot.of(tail_boundary))),
    )
    folded = fold_fusion_execution_logical(gate, (gate, tail), implementation="grouped_swiglu_quant")
    expected_occ = ("s0.l0.expert_up", "s0.l0.expert_act", "s0.l0.expert_down.quantize")
    assert folded.fusion.fusion_boundary.value.replaced_occurrences == expected_occ
    assert folded.fusion.fusion_semantic_ids == expected_occ


def test_specialization_receives_only_unpublished_arguments() -> None:
    from mindie_agent.sim.prediction.ssa_builder import SsaOpSpec

    g = LogicalGraphBuilder(prefix="stamp", layer_idx=3, role="decode", stage=1, requests=("rq",))
    entry = g.input("x", (5, 128), DTypeCode.BF16, producer=NodeId("src"))
    normalized = g.norm(entry, name="n")
    first, = g.emit_logical_nodes()
    payload = g.dynamic_quant(normalized.normed, name="q")
    seen: list[str] = []

    def specialize(spec: SsaOpSpec) -> SsaOpSpec:
        assert type(spec) is SsaOpSpec
        seen.append(spec.op_id)
        return replace(spec, stream="cast", capture=Slot.of(PhysicalCaptureDeclaration(epoch=5)))

    q, = g.emit_logical_nodes(start=1, configure=specialize)
    assert seen == [payload.payload.producer]
    assert q.input_producers == ((0, first.op_id, normalized.normed.output),)
    assert q.stream == "cast" and q.capture.value.epoch == 5
    assert (q.layer_idx, q.stage, q.requests) == (3, 1, ("rq",))
    assert first.stream == "" and not first.capture.present
    with pytest.raises(ModelingError, match="ssa_invalid_primitive_specialization"):
        g.emit_logical_nodes(start=1, configure=lambda spec: replace(spec, op_id="other"))


def _residual_chain(*, read_norm: bool = False) -> tuple[LogicalOpNode, ...]:
    g = LogicalGraphBuilder(prefix="rn", layer_idx=1, role="decode", stage=0, requests=("r",))
    shape, dtype = (8, 128), DTypeCode.BF16
    x = g.input("x", shape, dtype, producer=NodeId("entry"))
    skip = g.input("skip", shape, dtype, producer=NodeId("residual_in"))
    added = g.vector_ssa(
        (VectorTermBinding("sum", "binary", "add", ("x", "skip"), shape, dtype),),
        ((PortName("x"), x), (PortName("skip"), skip)), family=OpFamilyId("add"), name="a",
    )
    norm = g.norm(added, eps=Slot.of(1e-5), name="n")
    q = g.dynamic_quant(norm.normed, name="q")
    for name, tensor in (("skip_use", added), ("value_use", q.payload), ("scale_use", q.scale)):
        view = g.narrow(tensor, axis=0, start=2, length=4)
        g.vector_ssa(
            (VectorTermBinding("z", "unary", "neg", ("v",), view.layout.shape, view.dtype),),
            ((PortName("v"), view),), name=name, accepts_strided=True,
        )
    if read_norm:
        g.norm(norm.normed, name="norm_use", kind="layernorm")
    return g.emit_logical_nodes()


def _contract_chain(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    from mindie_agent.sim.catalog.implementation_evidence import GAMMA_SOURCE
    from mindie_agent.sim.ir.graph_rewriter import canonicalize_norm_residual_graph_ir

    return canonicalize_norm_residual_graph_ir(
        nodes, traits_of=lambda _: None, hidden_size=128, has_gated_ring=False, mla_layers={},
        allow_norm_quant_fusion=True, gamma_source=GAMMA_SOURCE,
        unit_native_source_class=Slot.of("GemmaRMSNorm"), static_quant_symbol=Slot.of(SymbolName("AscendQuantV2")),
    )


def test_residual_quant_contraction_keeps_three_independent_views() -> None:
    original = _residual_chain()
    fused, skip, payload, scales = _contract_chain(original)
    assert fused.semantic_kind == "add_rmsnorm_quant"
    assert [(s.name, s.shape, s.dtype) for s in fused.logical_outputs] == [
        ("payload", (8, 128), DTypeCode.INT8),
        ("activation_scales", (8,), DTypeCode.FP32),
        ("residual", (8, 128), DTypeCode.BF16),
    ]
    for use, port, old in zip((skip, payload, scales), ("residual", "payload", "activation_scales"), original[3:], strict=True):
        assert use.data_deps == (fused.op_id,)
        assert use.input_producers == ((0, fused.op_id, port),)
        assert use.logical_inputs == (replace(old.logical_inputs[0], name=port),)
        assert use.logical_inputs[0].shape[0] == 4
    mismatch = replace(fused, logical_outputs=(replace(fused.logical_outputs[0], shape=(4, 128)), *fused.logical_outputs[1:]))
    with pytest.raises(ModelingError, match="subgraph_redirect_shape_mismatch"):
        replace_subgraph_nodes(
            original, original[:3], (mismatch,), {
                PortRef(NodeId("rn.q"), PortName("payload")): PortRef(NodeId("rn.n"), PortName("payload")),
            },
        )


def test_extra_normalized_user_keeps_the_unquantized_exit() -> None:
    norm, quant, skip, value, scales, normalized = _contract_chain(_residual_chain(read_norm=True))
    assert (norm.semantic_kind, quant.semantic_kind) == ("add_rmsnorm", "quantize")
    assert normalized.input_producers == quant.input_producers == ((0, norm.op_id, "output"),)
    assert skip.input_producers == ((0, norm.op_id, "residual"),)
    assert value.input_producers == ((0, quant.op_id, "payload"),)
    assert scales.input_producers == ((0, quant.op_id, "activation_scales"),)


@pytest.mark.parametrize("boundary", ["control", "stream", "event", "state", "epoch", "stage", "alias", "exit"])
def test_residual_contraction_respects_boundaries(boundary: str) -> None:
    from mindie_agent.sim.ir.logical_graph import (
        CrossStreamEventSpec,
        EventId,
        StateAliasSpec,
        StateHandleId,
        StateVersionRef,
        StreamId,
    )

    add, norm, quant, *users = _residual_chain()
    if boundary == "control":
        norm = replace(norm, control_deps=("entry",))
    elif boundary == "stream":
        norm = replace(norm, stream="secondary")
    elif boundary == "event":
        event = CrossStreamEventSpec(EventId("ev"), "record_event", StreamId("main"))
        norm = replace(norm, cross_stream_events=(event,))
    elif boundary == "state":
        state = StateVersionRef(StateHandleId("kv"), "kv_k", 0, Slot.of(0))
        alias = StateAliasSpec(state, replace(state, version=1), "inplace_update")
        norm = replace(norm, state_aliases=(alias,))
    elif boundary == "epoch":
        norm = replace(norm, capture=Slot.of(PhysicalCaptureDeclaration(epoch=9)))
    elif boundary == "stage":
        norm = replace(norm, stage=1)
    elif boundary == "alias":
        norm = replace(norm, ports=replace(norm.ports, alias_of=Slot.of(NodeId(add.op_id))))
    else:
        norm = replace(norm, is_component_exit=True)
    chain = (add, norm, quant, *users)
    assert _contract_chain(chain) == chain


def _build_all_primitives_graph(*, recipe_tag: str = "") -> LogicalGraphBuilder:
    from mindie_agent.sim.ir.leaf_specs import (
        GdnParams,
        MoeRoutingKernelSpec,
        RecurrentKernelSpec,
        SparseIndexerKernelSpec,
    )
    from mindie_agent.sim.ir.op_contracts import (
        CacheRepresentation,
        FusedExpertTransportGeometry,
        SequenceLengthPair,
    )
    from mindie_agent.sim.ir.op_domain_contracts import (
        MatrixEpilogueContract,
        MoeTransportGeometry,
    )
    from mindie_agent.sim.ir.op_semantics import (
        AttentionSemantics,
        QuantPlaneSpec,
        ReductionOrderKind,
        ReductionTreeSpec,
        RoundingMode,
        SaturationMode,
    )

    g = LogicalGraphBuilder(prefix="nat", layer_idx=3, role="decode", stage=2, requests=("req_a", "req_b"))
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("entry"))
    res = g.input("res", (8, 128), DTypeCode.BF16, producer=NodeId("entry_res"))
    cap = PhysicalCaptureDeclaration(epoch=7)

    norm_res = g.norm(
        x, kind="add_rmsnorm", residual=res, eps=Slot.of(1e-5), gamma_offset=1.0, name="norm", recipe=recipe_tag,
    )
    q_pair = g.dynamic_mx_quant(norm_res.normed, name="q_mx", recipe=recipe_tag)
    mm = g.matmul(
        q_pair.payload, weight_shape=(64, 128), transpose_b=True,
        weight_dtype=Slot.of(DTypeCode.FP8_E4M3), output_dtype=Slot.of(DTypeCode.BF16),
        semantic_n=Slot.of(48), name="mm", recipe=recipe_tag, stream="cube0", capture=Slot.of(cap),
    )
    epilogue = MatrixEpilogueContract(row_scale_bytes=32.0, column_scale_bytes=256.0, operations_per_output=2.0)
    g.grouped_matmul(
        q_pair.payload, weight_shape=(2, 128, 64), group_rows=(4, 4), transpose_b=False,
        capacity_rows=Slot.of(16), weight_dtype=Slot.of(DTypeCode.FP8_E4M3),
        output_dtype=Slot.of(DTypeCode.BF16), epilogue=Slot.of(epilogue), name="gmm", recipe=recipe_tag,
    )
    g.split_matrix(norm_res.normed, weight_shape=(64, 128), axis="col", cut=32, name="split_col", recipe=recipe_tag)
    a2av = g.collective(
        norm_res.normed, kind="alltoallv", axis="ep", group_size=4, dim=0,
        received_extent=Slot.of(12), padded_extent=Slot.of(16),
        sharding_spec=Slot.of(SsaShardingFactor(axis=1, factor=2)), name="a2av", recipe=recipe_tag,
    )
    q_t = g.input("q", (4, 16, 192), DTypeCode.BF16, producer=NodeId("nat.q_src"))
    k_t = g.input("k", (64, 1, 192), DTypeCode.BF16, producer=NodeId("nat.k_src"))
    v_t = g.input("v", (64, 1, 128), DTypeCode.BF16, producer=NodeId("nat.v_src"))
    plane = QuantPlaneSpec("unquantized", DTypeCode.BF16)
    red_tree = ReductionTreeSpec(
        (-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
        RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
    )
    attn_sem = AttentionSemantics(
        "mla_absorbed_decode", 16, 1, 128, 64, 128, Slot.of(64), 0.125,
        red_tree, "causal", EMPTY_SLOT, False, "paged_slot_index", plane, plane, 0, EMPTY_SLOT,
    )
    g.attention(
        q_t, k_t, v_t, kind="mla", return_lse=True, kv_layout="PA_NZ", semantics=Slot.of(attn_sem),
        global_kv_rows=Slot.of(128), physical_query_rows=Slot.of(8), physical_heads=Slot.of(32),
        physical_kv_rows=Slot.of(96), name="mla", recipe=recipe_tag,
    )
    idx_spec = SparseIndexerKernelSpec(
        variant="minimax_indexer", batch_size=1, query_tokens=4, scanned_rows=33,
        index_heads=8, index_dim=64, block_size=1, topk_items=16, fused_topk=False,
        query_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32,
    )
    g.sparse_indexer(
        g.input("iq", (4, 8, 64), DTypeCode.BF16), g.input("ik", (33, 1, 64), DTypeCode.BF16),
        kind="indexer", spec=idx_spec,
        output_layout=Slot.of(replace(TensorLayout.contiguous((8, 4, 33)), storage_shape=(8, 4, 48))),
        msa_head_major=True, name="idx", recipe=recipe_tag,
    )
    meta_out = TensorGeometry(
        PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((512,)), storage_bytes=Slot.of(2048),
    )
    meta_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseFlashMlaMetadata), implementation=Slot.of("sparse_mla_meta"),
        batch=Slot.of(2), query_rows=Slot.of(4),
        inputs=(TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((3,))),),
        outputs=(meta_out,),
    )
    g.attention_metadata(
        (), metadata_call=meta_call, heads=16, head_dim=512, sel_topk=2048,
        sequences=(SequenceLengthPair(2, 64),), batch_query_grid=True, name="meta", recipe=recipe_tag,
    )
    g.cache_store(
        norm_res.normed, kind="cache_store",
        cache_format=Slot.of(CacheRepresentation("mla_latent", DTypeCode.FP8_E4M3)),
        kv_layout="PA_NZ", row_bytes=Slot.of(256), name="kv_store", recipe=recipe_tag,
    )
    mega_base = MoeTransportGeometry(
        kind=Slot.of("fused_dispatch_ffn_combine"), logical_rows=Slot.of(8),
        width=Slot.of(128), top_k=Slot.of(2), world_size=Slot.of(4),
    )
    mega_geom = FusedExpertTransportGeometry(
        base=mega_base, intermediate=64, shared_intermediate=64,
        routed_rows=16.0, dispatch_link_bytes=1024.0, combine_link_bytes=512.0,
    )
    g.moe_transport(
        norm_res.normed, kind="megamoe", axis="ep", world_size=4, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), name="mega", recipe=recipe_tag,
    )
    counts = g.input("counts", (16,), DTypeCode.INT64, producer=NodeId("nat.pack"))
    g.moe_routing(counts, kind="prefix_sum", name="prefix", recipe=recipe_tag)
    rt_spec = MoeRoutingKernelSpec(
        variant="moe_gating_topk", tokens=8, hidden_size=128, num_experts=8, top_k=2,
    )
    g.moe_routing(
        norm_res.normed, kind="routing", routing_spec=Slot.of(rt_spec), name="router", recipe=recipe_tag,
    )
    scan_spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=(8,), gdn=Slot.of(GdnParams(4, 4, 16, 128, 128, chunk_size=64)),
    )
    g.recurrent(
        g.input("qkv", (8, 16, 128), DTypeCode.BF16), kind="recurrent_scan",
        recurrent_spec=Slot.of(scan_spec),
        output_layout=Slot.of(replace(TensorLayout.contiguous((8, 16, 128)), storage_shape=(16, 16, 128))),
        name="rec_scan", recipe=recipe_tag,
    )
    g.native_vector(
        {PortName("x"): norm_res.normed}, family=OpFamilyId("vector"), output_dtype=Slot.of(DTypeCode.FP32),
        reduce_axes=(0,), sharding_spec=Slot.of(SsaShardingFactor(axis=0, factor=4)), name="nv_amax", recipe=recipe_tag,
    )
    sliced = g.narrow(mm, axis=1, start=0, length=24)
    g.materialize_view(sliced, name="view_mat", recipe=recipe_tag)
    vec = g.vector_ssa(
        (VectorTermBinding("y", "unary", "sigmoid", ("x",), (8, 24), DTypeCode.BF16),),
        {PortName("x"): sliced}, compute_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(cann_symbols.SwiGlu), native_kinds=("SwiGlu",))),
        sharding_spec=Slot.of(SsaShardingFactor(axis=1, factor=2)),
        name="vec_silu", recipe=recipe_tag, stream="vec0", capture=Slot.of(cap),
    )
    g.add_control_dep(vec, a2av)
    g.mark_component_exit(vec, published_port=PortName("logits"))
    return g


@pytest.mark.tier0
def test_emit_logical_nodes_all_primitives_recipe_independence_and_contracts() -> None:
    """Native emit_logical_nodes populates all 13 typed Wave II-B1 fields with zero legacy/recipe dependence."""
    g_clean = _build_all_primitives_graph(recipe_tag="")
    g_tagged = _build_all_primitives_graph(recipe_tag="legacy_recipe_should_be_ignored")
    nodes = g_clean.emit_logical_nodes()
    nodes_via_fn = emit_logical_nodes(g_clean)
    nodes_tagged = g_tagged.emit_logical_nodes()

    # Exact parity between method and module-level helper, plus 100% recipe-independence
    assert nodes == nodes_via_fn
    assert tuple(canonical_sha256(n) for n in nodes) == tuple(canonical_sha256(n) for n in nodes_tagged)
    assert all(isinstance(n, LogicalOpNode) for n in nodes)

    # Pure SSA invariants: zero deprecated ports.input_shape/output_shape; builder defaults preserved
    for node in nodes:
        assert not node.ports.input_shape.present
        assert not node.ports.output_shape.present
        assert node.stage == 2
        assert node.requests == ("req_a", "req_b")
        assert node.role == "decode"
        assert node.layer_idx == 3

    by_id = {n.op_id: n for n in nodes}
    # Matmul: ports.output_layout carries semantic_n vs storage_shape; quant/execution/capture/stream populated
    mm_n = by_id["nat.mm"]
    assert mm_n.stream == "cube0"
    assert mm_n.capture == Slot.of(PhysicalCaptureDeclaration(epoch=7))
    assert mm_n.quant.weight_dtype == Slot.of(DTypeCode.FP8_E4M3)
    assert mm_n.quant.output_dtype == Slot.of(DTypeCode.BF16)
    assert mm_n.execution.lowering.program_kind == Slot.of("matmul")
    assert mm_n.ports.output_layout.present
    assert mm_n.ports.output_layout.value.storage_shape == Slot.of((8, 64))

    # Grouped matmul: weight geometry, capacity_rows, packed_weight_bytes, matrix_epilogue
    gmm_n = by_id["nat.gmm"]
    assert gmm_n.execution.matrix.value.variant == Slot.of("grouped_gemm")
    assert gmm_n.execution.matrix.value.matrix_capacity_rows == Slot.of(16)
    assert gmm_n.quant.packed_weight_bytes == Slot.of(2 * 128 * 64)
    assert any(g.port == PortName("weight") for g in gmm_n.ports.tensor_inputs)

    # DynamicQuant: primary_output=payload, empty tensor_outputs, scale contract
    dq_n = by_id["nat.q_mx"]
    assert dq_n.ports.primary_output == Slot.of(PortName("payload"))
    assert dq_n.ports.tensor_outputs == ()
    assert dq_n.quant.activation_scale_shape == Slot.of((8, 2, 2))
    assert dq_n.execution.lowering.native_kind == Slot.of(SymbolName("DynamicMxQuant"))

    # Collective + NativeVector + VectorSsa: sharding.assembled_shape carries unsharded extent
    a2av_n = by_id["nat.a2av"]
    assert a2av_n.sharding.collective == Slot.of("alltoallv")
    assert a2av_n.sharding.assembled_shape == Slot.of((12, 256))
    assert a2av_n.ports.output_layout.value.storage_shape == Slot.of((16, 128))
    assert by_id["nat.nv_amax"].sharding.assembled_shape == Slot.of((512,))

    # Attention: physical_kv_rows written to k input storage_shape + kv_layout on execution.attention
    mla_n = by_id["nat.mla"]
    assert mla_n.execution.attention.kv_layout == Slot.of("PA_NZ")
    assert mla_n.execution.attention.context_rows == Slot.of(128)
    k_geom = next(g for g in mla_n.ports.tensor_inputs if g.port == PortName("k"))
    assert k_geom.layout.value.storage_shape == Slot.of((96, 1, 192))

    # SparseIndexer, AttentionMetadata, CacheStore, MoeTransport, View
    assert by_id["nat.idx"].execution.kernels.value.sparse_indexer.present
    meta_n = by_id["nat.meta"]
    assert meta_n.source_boundary == "kernel"
    assert meta_n.execution.lowering.invocation_class == Slot.of("aicpu")
    assert by_id["nat.kv_store"].execution.memory.cache_row_bytes == Slot.of(256.0)
    mega_n = by_id["nat.mega"]
    assert mega_n.source_boundary == "kernel"
    assert mega_n.sharding.comm_group_size == Slot.of(4)
    assert by_id["nat.view_mat"].ports.materialized == Slot.of(False)

    # Post-emit control_dep and mark_component_exit reflected directly in ports & node fields
    vec_n = by_id["nat.vec_silu"]
    assert vec_n.stream == "vec0"
    assert vec_n.control_deps == ("nat.a2av",)
    assert vec_n.ports.control_edges == Slot.of((ControlEdgeRecord(NodeId("nat.a2av")),))
    assert vec_n.is_component_exit is True
    assert vec_n.ports.component_exit == Slot.of(True)
    assert vec_n.published_call_output_port == Slot.of("logits")
    assert vec_n.ports.published_call_output == Slot.of(PortName("logits"))
    assert len(vec_n.ports.affine_realizations) == 1

    # Emit-time overrides: phase normalization, stage, requests, layer_idx, default stream (preserves per-op stream)
    overridden = g_clean.emit_logical_nodes(
        stage=5, requests=("r_ov",), phase="draft_prefill", layer_idx=9, stream="default_s",
    )
    ov_by_id = {n.op_id: n for n in overridden}
    assert ov_by_id["nat.norm"].role == "draft"
    assert ov_by_id["nat.norm"].stage == 5
    assert ov_by_id["nat.norm"].requests == ("r_ov",)
    assert ov_by_id["nat.norm"].layer_idx == 9
    assert ov_by_id["nat.norm"].stream == "default_s"
    assert ov_by_id["nat.mm"].stream == "cube0"
    assert g_clean.emit_logical_nodes(phase="denoise_step")[0].role == "denoise"

    # Pure SSA direct shape/storage/port/contract assertions across every emitted primitive
    assert mm_n.logical_outputs[0].shape == (8, 48)
    assert mm_n.ports.tensor_outputs[0].shape == Slot.of((8, 48))
    assert mm_n.ports.tensor_outputs[0].layout.value.storage_shape == Slot.of((8, 64))
    assert gmm_n.logical_outputs[0].shape == (8, 64)
    assert gmm_n.ports.output_layout.value.storage_shape == Slot.of((16, 64))
    assert by_id["nat.split_col"].logical_outputs[0].shape == (8, 32)
    assert by_id["nat.split_col_overlap"].logical_outputs[0].shape == (8, 32)
    assert a2av_n.logical_outputs[0].shape == (12, 128)
    assert isinstance(a2av_n.semantics.value, CollectiveSemantics)
    assert mla_n.logical_outputs[0].shape == (4, 16, 128)
    assert mla_n.ports.output_layout.value.storage_shape == Slot.of((8, 32, 128))
    assert by_id["nat.kv_store"].logical_outputs[0].dtype is DTypeCode.FP8_E4M3
    assert meta_n.ports.tensor_outputs[0].shape == Slot.of((512,))
    assert meta_n.ports.tensor_outputs[0].storage_bytes == Slot.of(2048)
    assert by_id["nat.idx"].logical_outputs[0].shape == (8, 4, 33)
    assert by_id["nat.idx"].ports.output_layout.value.storage_shape == Slot.of((8, 4, 48))
    assert by_id["nat.prefix"].semantic_kind == "prefix_sum" and by_id["nat.prefix"].logical_outputs[0].shape == (16,)
    assert by_id["nat.router"].execution.kernels.value.routing.present
    assert by_id["nat.rec_scan"].ports.output_layout.value.storage_shape == Slot.of((16, 16, 128))
    assert by_id["nat.nv_amax"].logical_outputs[0].shape == (128,)
    assert by_id["nat.view_mat"].logical_outputs[0].shape == (8, 24)


@pytest.mark.tier0
def test_emit_logical_nodes_direct_to_stage3_compile_logical_program() -> None:
    """Zero-mock end-to-end: LogicalGraphBuilder.emit_logical_nodes -> admit -> compile_logical_program -> evaluate."""
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.conservation import VerifiedLogicalProgram
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.step import StepRequest
    from tests.sim.hub._fixtures import compose_hub_case, resolve_hub_environment

    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = parse_case(compose_hub_case("qwen3-32b", "a3", admission_mode=probe, tp=1, layers=1))
    spine = CanonicalOriginSpine(case)
    request = StepRequest(admission_mode=probe, phase="decode", tokens=1, context=16, sequences=1, scope="subgraph")
    environment = resolve_hub_environment(case, request)
    hidden = case.model.hidden_size

    builder = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("req0",))
    x1 = builder.input("x1", (1, hidden), DTypeCode.BF16)
    x2 = builder.input("x2", (1, hidden), DTypeCode.BF16)
    added = builder.vector_ssa(
        (VectorTermBinding("sum", "binary", "add", ("x1", "x2"), (1, hidden), DTypeCode.BF16),),
        ((PortName("x1"), x1), (PortName("x2"), x2)),
        family=OpFamilyId("add"), name="native_add",
    )
    normed = builder.norm(added, kind="rmsnorm", eps=Slot.of(1e-6), name="native_norm").normed
    proj = builder.matmul(normed, weight_shape=(hidden, hidden), transpose_b=True, name="native_proj")
    builder.mark_component_exit(proj, published_port=PortName("output"))

    nodes = builder.emit_logical_nodes()
    assert tuple(n.op_id for n in nodes) == ("s0.l0.native_add", "s0.l0.native_norm", "s0.l0.native_proj")
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in nodes)

    exit_obligation = PublishedExitObligation(
        NodeId("replica0.native_proj.exit"), PortName("output"), DTypeCode.BF16, (1, hidden),
    )
    ledger = replace(
        derive_source_obligation_ledger(case.model.name, StepBoundary("decode", 1, 16, 1, "subgraph"), ()),
        published_exits=(exit_obligation,),
    )
    program = spine.admit_logical_nodes(
        request, ((0, nodes),), environment=environment, ledger=Slot.of(ledger),
        published_outputs=(((0, "s0.l0.native_proj"), "output", "replica0.native_proj.exit", "output", (1, hidden)),),
    )
    assert isinstance(program, VerifiedLogicalProgram)
    plan = spine.compile_logical_program(program, environment=environment, request=request)
    assert plan.logical_graph_sha256 == program.graph.logical_graph_sha256
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    evaluated = spine.evaluate(plan)
    assert evaluated.summary.step_span_ns > 0


def test_affine_producer_uses_port_axes_and_bounds_writes_by_storage() -> None:
    mixed = typed_value(
        producer="stream_mix", output="output", role="activation", source="operator",
        shape=(4, 2048), dtype="bf16", storage_shape=(1, 4, 2048),
        strides=(2048, 1), write_bytes=16384,
    )
    layout, auth = _producer_layout(mixed, {})
    assert layout.shape == (4, 2048) and layout.strides_bits == (32768, 16)
    assert layout.alloc_bits == 131072 and (auth.start_bits, auth.end_bits) == (0, 131072)
    # A same-rank padded full write owns all four rows. A partial write
    # to the same allocation may only expose the two rows actually written.
    padded = typed_value(
        producer="pad", output="output", role="activation", source="operator",
        shape=(2, 2048), dtype="bf16", storage_shape=(4, 2048),
        strides=(2048, 1), write_bytes=16384,
    )
    physical, full = _producer_layout(padded, {})
    assert physical.shape == (4, 2048) and full.end_bits == 131072
    partial, valid = _producer_layout(replace(padded, write_bytes=Slot.of(8192.0)), {})
    assert partial.shape == (2, 2048) and valid.end_bits == 65536
    assert not affine_legalize.check_authorized_bit_region(physical, valid)
