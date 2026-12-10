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
from mindie_agent.sim.hub.lowering import (
    RankOps,
    _layouts,
    _matrix_spec,
    _produced,
    _rank_inputs,
    logical_nodes,
)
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
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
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
    build_affine_realization,
    emit_op_spec_bridge,
    infer_outputs,
)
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
    auth = affine_legalize.AuthorizedBitRegion(alloc_id, str(backing.output), backing.state_version.value_or(0), first, end)
    req_dtype = realization.required_dtype if isinstance(realization.required_dtype, DTypeCode) else dtype
    consumer = affine_legalize.ConsumerPortContract(
        consumer_op_id.value, realization.port_name, req_dtype,
        realization.required_align_bits, accepts_strided=realization.accepts_strided, realization=Slot.of(realization),
    )
    return affine_legalize.legalize_affine_edge(producer_layout, auth, consumer, producer_layout=Slot.of(producer_layout))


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

    (ag2d,) = infer_outputs((_tensor((8, 32), DTypeCode.FP32),), CollectiveParams("allgather", "ep", group_size=4, dim=0))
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

    p3, s3 = infer_outputs((x,), DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True))
    assert p3.shape == (16, 4096) and s3.shape == (16, 64, 2) and s3.dtype is DTypeCode.FP8_E8M0

    _, s4 = infer_outputs((_tensor((2, 16, 4096)),), DynamicQuantParams(DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True))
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
# 2. LogicalGraphBuilder, INV-CANONICAL-WIRE-BIJECTION, and OpSpec Bridge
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
def test_builder_gated_activation_and_moe_bridge_hooks() -> None:
    g = LogicalGraphBuilder(prefix="l2", layer_idx=2, role="decode", stage=1, requests=("r1",))
    x = g.input("x", (4, 128), DTypeCode.BF16, producer=NodeId("l1.out"))
    res = g.input("res", (4, 128), DTypeCode.BF16, producer=NodeId("l1.res"))

    norm_res = g.norm(
        x, kind="add_rmsnorm", residual=res, eps=Slot.of(1e-5), gamma_offset=1.0,
        has_weight=True, has_norm_bias=True, name="pre_norm", recipe="custom_norm",
    )
    assert isinstance(norm_res, NormResult) and norm_res.residual.present
    q_pair = g.dynamic_mx_quant(norm_res.normed, name="q_mx", recipe="dynamic_quantize")
    assert isinstance(q_pair, QuantPair)
    ag_s = g.collective(q_pair.scale, kind="allgather", axis="ep", group_size=2, dim=0, name="ag_s", recipe="moe_ep_allgather")

    # Vector hook parity for gated_activation.py (family, native_call, situ, compute_dtype, stream, capture, deduped input_bindings)
    packed = g.matmul(norm_res.normed, weight_shape=(256, 128), name="gate_up")
    left = g.narrow(packed, axis=1, start=0, length=128)
    right = g.narrow(packed, axis=1, start=128, length=128)
    situ = ActivationScalarSpec("situ", beta=1.5, linear_beta=Slot.of(2.0))
    call = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",))
    cap = PhysicalCaptureDeclaration(epoch=3)
    vec = g.vector_ssa(
        (VectorTermBinding("prod", "binary", "mul", ("l", "r"), (4, 128), DTypeCode.BF16),),
        ((PortName("l"), left), (PortName("r"), right)),
        name="situ_mul", recipe="situ_product", family=OpFamilyId("situ"),
        native_call=Slot.of(call), situ=Slot.of(situ), compute_dtype=Slot.of(DTypeCode.FP32),
        stream="aux", capture=Slot.of(cap),
    )
    g.add_control_dep(vec, ag_s)
    g.mark_component_exit(vec, published_port=PortName("output"))

    specs = emit_op_spec_bridge(g, stage=1, requests=("r1",))
    by_id = {op.op_id: op for op in specs}

    norm_op = by_id["l2.pre_norm"]
    assert norm_op.recipe == "custom_norm"
    assert isinstance(norm_op.semantics.value, NormPointwiseSemantics)
    assert norm_op.execution.pointwise.norm_eps == Slot.of(1e-5)
    assert norm_op.execution.pointwise.norm_weight_offset == Slot.of(1.0)
    assert norm_op.execution.pointwise.norm_has_weight == Slot.of(True)
    assert norm_op.execution.pointwise.norm_has_bias == Slot.of(True)
    assert norm_op.execution.pointwise.hidden_size == Slot.of(128)

    q_op = by_id["l2.q_mx"]
    assert q_op.recipe == "dynamic_quantize"
    assert q_op.ports.tensor_outputs == ()
    assert by_id["l2.ag_s"].recipe == "moe_ep_allgather"
    assert isinstance(by_id["l2.ag_s"].semantics.value, CollectiveSemantics)

    vec_op = by_id["l2.situ_mul"]
    assert vec_op.family == "situ" and vec_op.recipe == "situ_product" and vec_op.stream == "aux"
    assert vec_op.capture == Slot.of(cap)
    assert vec_op.quant.compute_dtype == Slot.of(DTypeCode.FP32)
    assert vec_op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.Mul))
    assert vec_op.execution.lowering.native_kind == Slot.of(SymbolName("Mul"))
    assert vec_op.execution.lowering.native_implementation == Slot.of(call)
    assert isinstance(vec_op.semantics.value, VectorSemantics) and vec_op.semantics.value.situ == Slot.of(situ)
    # Deduplicated input_bindings: left and right share (l2.gate_up, output)
    assert vec_op.ports.input_bindings == Slot.of((PortBindingRecord(NodeId("l2.gate_up"), PortName("output")),))


# ---------------------------------------------------------------------------
# 3. REAL hub/lowering.py Integration Tests (_matrix_spec, _layouts, _rank_inputs)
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
    g.dynamic_mx_quant(bf16_in, name="mx_q", recipe="dynamic_quantize")
    g.dynamic_quant(bf16_in, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, group=0, name="int8_q", recipe="dynamic_quantize")

    specs = emit_op_spec_bridge(g, stage=0, requests=("req0",))
    by_id = {op.op_id: op for op in specs}

    # Real hub/lowering.py:_matrix_spec gets exact (m=8, n=256, k=128) and exact FP8/BF16 dtypes
    fc_op = by_id["m0.fc_fp8"]
    assert isinstance(fc_op.semantics.value, LinearSemantics)
    mat_spec = _matrix_spec(fc_op, fc_op.dtype, EMPTY_SLOT, fc_op.family)
    assert (mat_spec.m, mat_spec.n, mat_spec.k) == (8, 256, 128)
    assert mat_spec.dtype_a == "fp8_e4m3"
    assert mat_spec.dtype_b == "fp8_e4m3"
    assert mat_spec.compute_dtype == "fp8_e4m3"
    assert mat_spec.output_dtype == "bf16"
    assert mat_spec.transpose_b is True

    # Real _produced + _layouts gives role="scale" and exact nonzero scale_bytes for 3D MX and 1D INT8
    mx_vals = _produced(by_id["m0.mx_q"], by_id)
    mx_layouts = {lay.name: lay for lay in _layouts(mx_vals)}
    assert mx_vals[0]["output"] == "payload" and mx_vals[0]["dtype"] == "fp8_e4m3"
    assert mx_vals[1]["output"] == "activation_scales" and mx_vals[1]["role"] == "scale"
    assert mx_layouts["m0.mx_q.activation_scales"].logical_shape == (8, 2, 2)
    assert mx_layouts["m0.mx_q.activation_scales"].scale_bytes == 8 * 2 * 2

    int8_vals = _produced(by_id["m0.int8_q"], by_id)
    int8_layouts = {lay.name: lay for lay in _layouts(int8_vals)}
    assert int8_vals[1]["role"] == "scale"
    assert int8_layouts["m0.int8_q.activation_scales"].logical_shape == (8,)
    assert int8_layouts["m0.int8_q.activation_scales"].scale_bytes == 8 * 4


def _run_shared_temp_rank_inputs(rows: int):
    g = LogicalGraphBuilder(prefix=f"r{rows}", layer_idx=0, role="decode")
    inp = g.input("x", (rows, 64), DTypeCode.BF16)
    packed = g.matmul(inp, weight_shape=(128, 64), name="packed")
    gate = g.narrow(packed, axis=1, start=0, length=64, shared_temporary="gate_tmp")
    up = g.narrow(packed, axis=1, start=64, length=64, shared_temporary="up_tmp")
    shape = (rows, 64)
    c1 = g.vector_ssa((VectorTermBinding("y1", "unary", "sigmoid", ("gate",), shape, DTypeCode.BF16),), {PortName("gate"): gate}, name="c1")
    g.vector_ssa((VectorTermBinding("y2", "binary", "mul", ("gate", "up"), shape, DTypeCode.BF16),), {PortName("gate"): gate, PortName("up"): up}, name="c2")
    g.materialize_view(c1, name="mat_c1")
    return _rank_inputs(RankOps(0, emit_op_spec_bridge(g)))


def _run_multiproducer_rank_inputs(rows: int):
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
    return _rank_inputs(RankOps(0, emit_op_spec_bridge(gm)))


@pytest.mark.tier0
def test_real_lowering_rank_inputs_affine_ports_1row_multirow_shared_temp_and_multiproducer() -> None:
    prep1 = _run_shared_temp_rank_inputs(1)
    assert [t for t in prep1.affine.transfers.values() if t.kind == "Slice"] == []

    # Consumer 1 & Consumer 2 BOTH read gate with shared_temporary="gate_tmp" -> 1 shared Slice (+ 1 for up = 2 total)
    prep8 = _run_shared_temp_rank_inputs(8)
    assert len([t for t in prep8.affine.transfers.values() if t.kind == "Slice"]) == 2
    assert prep8.affine.inputs["r8.c1"][0]["producer"] == prep8.affine.inputs["r8.c2"][0]["producer"]

    # Multi-producer "output" views consumed together without affine_consumer_port_not_unique
    mp1 = _run_multiproducer_rank_inputs(1)
    assert [t for t in mp1.affine.transfers.values() if t.kind == "Slice"] == []
    assert mp1.executable_edges["mp1.join"][0] == ("mp1.p1", "mp1.p2")

    mp8 = _run_multiproducer_rank_inputs(8)
    assert len([t for t in mp8.affine.transfers.values() if t.kind == "Slice"]) == 2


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
    consumer = LogicalOpNode("consumer", "rmsnorm", 0, "decode", (spec,), (spec,), ("m1",), (), "norm", input_producers=((0, "m1", "output"),))
    dep = LogicalOpNode("dep", "rmsnorm", 0, "decode", (), (spec,), (), (), "norm")
    m2 = LogicalOpNode("m2", "rmsnorm", 0, "decode", (spec,), (spec,), ("dep",), (), "norm", input_producers=((0, "dep", "output"),))

    # Linear order is [m1, consumer(m1), dep, m2(dep)] — valid convex parallel branches!
    fused = LogicalOpNode("fused", "rmsnorm", 0, "decode", (spec,), (spec,), ("dep",), (), "norm", input_producers=((0, "dep", "output"),))
    reordered, receipt = replace_subgraph_nodes(
        (m1, consumer, dep, m2), (NodeId("m1"), NodeId("m2")), (fused,),
        {NodeId("m1"): NodeId("fused"), NodeId("m2"): NodeId("fused")},
    )
    assert tuple(n.op_id for n in reordered) == ("dep", "fused", "consumer")
    assert receipt.rewired_consumer_ids == (NodeId("consumer"),)

    # Replacement depending on consumer of matched node creates a cycle -> fail closed
    cyclic = LogicalOpNode("fused_cyc", "rmsnorm", 0, "decode", (spec,), (spec,), ("consumer",), (), "norm", input_producers=((0, "consumer", "output"),))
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

    pub_exit = PublishedExitObligation(NodeId("replica0.call.proposals.exit"), PortName("proposals"), DTypeCode.BF16, (4, 128))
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
        {PortRef(NodeId("spec.draft_head"), PortName("output")): PortRef(NodeId("spec.draft_fused"), PortName("fused_out"))},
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
        {PortRef(NodeId("spec.draft_head"), PortName("output")): PortRef(NodeId("spec.draft_fused"), PortName("fused_out"))},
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
    q = g.dynamic_mx_quant(h, name="q", recipe="dynamic_quantize")
    g.collective(q.scale, kind="allgather", axis="ep", group_size=2, dim=0, name="ag_s")
    g.mark_component_exit(q.payload)
    specs = emit_op_spec_bridge(g)
    base_graph = _make_model_graph(())
    lowered = tuple(logical_nodes(specs, "decode", base_graph.checkpoint_quant.cache_state_abi))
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
    base_geom = TensorGeometry(PortName("v"), producer=Slot.of(NodeId("q")), producer_port=Slot.of(PortName("activation_scales")))
    other_geom = TensorGeometry(PortName("p"), producer=Slot.of(NodeId("q")), producer_port=Slot.of(PortName("payload")))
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
    assert port_rewired.affine_realizations[0].write_target == Slot.of(AffinePortReference("q_alt", "scales2", Slot.of(1)))

    # Node-level redirect rewires ALL node-level fields too
    node_rewired = rewire_port_contract(ports, {NodeId("q"): NodeId("q_fused")})
    assert node_rewired.control_edges == Slot.of((ControlEdgeRecord(NodeId("q_fused"), "control_deps", Slot.of(NodeId("q"))),))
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
        replace_subgraph_nodes(g.nodes, (NodeId("fc.a"), NodeId("fc.c")), (bad_rep,), {NodeId("fc.a"): NodeId("fc.ac"), NodeId("fc.c"): NodeId("fc.ac")})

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
            logical_attrs=LogicalOpAttributes(source_views=(TensorGeometry(PortName("x"), producer=Slot.of(NodeId("fc.b"))),)),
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
        replace(g.nodes[2], data_deps=("fc.a",), input_producers=((0, "fc.a", "output"),), source_bindings=(dangling_binding,)),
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
