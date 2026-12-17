# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit and spine tests for MXFP8 KV quant/write dedup and non-contiguous KV Slice materialization."""
from __future__ import annotations

from dataclasses import replace

import pytest
from _support.clean_step import compile_clean_step, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.attn_gqa import SharedKvSource, build_gqa_attention_layer
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    build_step_capture_intent,
)
from mindie_agent.sim.frontend.driver import _make_replica_context
from mindie_agent.sim.frontend.norm_residual import _mx_scale_shape
from mindie_agent.sim.hub.lowering.abi_ports import (
    attention_abi_ports,
    cache_abi_ports,
    qfa_abi_ports,
    resolve_qkv_producer_ports,
)
from mindie_agent.sim.hub.lowering.types import port
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    MaterializeGlueOpWitness,
    is_dense_bits,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, StateHandleId, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
)
from mindie_agent.sim.spec import (
    ParallelSpec as SpecParallelSpec,
)

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * shape[idx + 1]
    return tuple(strides)


def _make_mxfp8_quant_producer(
    op_id: str,
    shape: tuple[int, int, int],
    *,
    with_scale: bool = True,
) -> LogicalOpNode:
    rows, heads, dim = shape
    _, packed_pairs, pair_w = _mx_scale_shape(rows * heads, dim)
    scale_shape = (rows, heads, packed_pairs, pair_w)
    out_specs = [TensorSpec("y", shape, DTypeCode.FP8_E4M3, rows * heads * dim)]
    out_geoms = [TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP8_E4M3), Slot.of(shape))]
    if with_scale:
        out_specs.append(TensorSpec("mxscale", scale_shape, DTypeCode.FP8_E8M0, rows * heads * packed_pairs * pair_w))
        out_geoms.append(TensorGeometry(PortName("mxscale"), Slot.of(DTypeCode.FP8_E8M0), Slot.of(scale_shape)))
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind="quant" if with_scale else "cast",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=tuple(out_specs),
        data_deps=("s0.l0.rope",),
        control_deps=(),
        quant_role="quant",
        ports=OpPortContract(tensor_outputs=tuple(out_geoms)),
        quant=OpQuantContract(
            scale_shape=Slot.of(scale_shape) if with_scale else Slot(),
            activation_format=Slot.of(DTypeCode.FP8_E4M3),
        ),
    )


def test_mxfp8_scale_geometry_short_tail_and_packing_directions():
    # Full group multiple: 256 / 32 = 8 groups -> 4 packed pairs of 2.
    assert _mx_scale_shape(32, 256) == (32, 4, 2)
    # Short tail groups: 16 -> 1 group padded to 2 (1, 2); 40 -> 2 groups (1, 2); 96 -> 3 groups padded to 4 (2, 2).
    assert _mx_scale_shape(6, 16) == (6, 1, 2)
    assert _mx_scale_shape(6, 40) == (6, 1, 2)
    assert _mx_scale_shape(20, 96) == (20, 2, 2)

    # QFA query scale layout preserves (ceil(width/64), 2) trailing pack across short and full tails.
    lay_full, sh_full = qfa_query_scale(tokens=4, heads=8, kv_heads=2, width=256, max_query=1)
    assert (lay_full, sh_full[-2:]) == ("N2TGD", (4, 2))
    lay_short, sh_short = qfa_query_scale(tokens=2, heads=8, kv_heads=2, width=40, max_query=1)
    assert (lay_short, sh_short[-2:]) == ("N2TGD", (1, 2))


def test_mxfp8_owner_vs_shared_consumer_and_empty_kv():
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=_A5, num_devices=2),
        parallel=SpecParallelSpec(tp=2, dp=1, pp=1),
        opt=OptimizationSpec(quant="bf16", kv_cache_dtype="mxfp8"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=2, ctx=600))
    step_request = resolve_step_request(step)
    rctx = _make_replica_context(
        step, resolve_deployment(step.scenario), step_request, 0, dict(step_request.requests_by_replica)[0], kv_pool_num_blocks=64, capture_intent=build_step_capture_intent(step),
    )
    owner_plan = replace(rctx.model.layer_plans[0], index=0, kv_owner_layer_id=-1, num_heads=16, num_kv_heads=4, head_dim=128)
    shared_plan = replace(rctx.model.layer_plans[1], index=1, kv_owner_layer_id=0, num_heads=16, num_kv_heads=4, head_dim=128)
    hidden = TensorValue("embedding", rctx.act_dtype, TensorLayout.contiguous((2, rctx.model.hidden_size)), output="out")

    owner_nodes, _ = build_gqa_attention_layer(
        LayerBuildContext(rctx, 0, owner_plan, 0, "s0.l0"), hidden, ExplainAccumulator(),
    )
    owner_ids = {n.op_id: n for n in owner_nodes}
    assert "s0.l0.kv_cache_store" in owner_ids
    assert "s0.l0.q_qfa_quant" in owner_ids
    assert "s0.l0.attn" in owner_ids
    assert owner_ids["s0.l0.attn"].logical_attrs.fa_quant_mode == Slot.of("mxfp8_qfa")

    # Shared KV consumer: MUST quantize active Q every step and NEVER duplicate kv_cache_store.
    shared_src = {
        0: SharedKvSource(
            owner_layer_idx=0,
            k_pool_id=BufferName("s0.l0.kv_k_pool"),
            v_pool_id=BufferName("s0.l0.kv_v_pool"),
            k_state_id=StateHandleId("s0.l0.kv_k"),
            v_state_id=StateHandleId("s0.l0.kv_v"),
        ),
    }
    shared_nodes, _ = build_gqa_attention_layer(
        LayerBuildContext(rctx, 1, shared_plan, 0, "s0.l1"),
        hidden,
        ExplainAccumulator(),
        shared_kv_sources=shared_src,
    )
    shared_ids = {n.op_id: n for n in shared_nodes}
    assert "s0.l1.q_qfa_quant" in shared_ids
    assert "s0.l1.attn" in shared_ids
    assert "s0.l1.kv_cache_store" not in shared_ids


def test_mxfp8_metadata_deduplication_cache_keys_and_spine_end_to_end():
    # End-to-end multi-layer Qwen3.5 MXFP8 QFA compile via clean-sheet spine.
    qwen_case = compose_clean_case("qwen3.5-397b-a17b", _A5, options={
        "layers": 8, "tp": 4, "ep": 4, "quant": "w4a8_mxfp", "kv_cache_dtype": "mxfp8",
    })
    req = StepRequest("decode", 2, 1024, 1, scope="model", admission_mode=_PROBE)
    spine, _, _, physical = compile_clean_step(qwen_case, req)
    physical.validate_executable_abis()
    physical.verify_work_conservation()
    assert spine.evaluate(physical, req.scope).summary.step_span_ns > 0

    rank0_ops = {k.occurrence_key[-1]: k for k in physical.kernels_by_rank[0][1]}
    for layer_idx in (3, 7):
        assert rank0_ops[f"s0.l{layer_idx}.q_qfa_quant"].abi_binding.abi_id == "aclnnDynamicMxQuant"
        assert rank0_ops[f"s0.l{layer_idx}.kv_cache_store"].abi_binding.abi_id == "_C_ascend.npu_scatter_pa_kv_cache"
        attn_abi = rank0_ops[f"s0.l{layer_idx}.attn"].abi_binding
        assert attn_abi.abi_id == "cann_ops_transformer.ops.quant_flash_attn"
        assert attn_abi.aclnn_symbol == "aclnnQuantFlashAttn"


def test_non_contiguous_kv_view_materialization_and_zero_copy_counterexamples():
    storage = (16, 128, 4, 128)
    view_shape = (16, 64, 4, 128)
    raw_strides = _contiguous_strides(storage)
    dense_strides = _contiguous_strides(view_shape)

    int8_elem_bits = 1 * BITS_PER_BYTE
    int8_strides_bits = tuple(s * int8_elem_bits for s in raw_strides)
    assert not is_dense_bits(view_shape, int8_strides_bits, int8_elem_bits)
    int8_alloc_bits = 16 * 128 * 4 * 128 * int8_elem_bits
    int8_layout = BitAffineLayout(
        "s0.l0.cache", int8_alloc_bits, 256 * BITS_PER_BYTE, 0,
        view_shape, int8_strides_bits, int8_elem_bits, DTypeCode.INT8,
    )
    auth = AuthorizedBitRegion("s0.l0.cache", "key_cache", 0, 0, int8_alloc_bits)
    verdict_int8 = legalize_affine_edge(
        int8_layout, auth, ConsumerPortContract("attn", "key_cache", DTypeCode.INT8, int8_elem_bits, accepts_strided=False),
    )
    assert isinstance(verdict_int8, MaterializeGlueOpWitness)
    assert verdict_int8.kind == "Slice"
    assert verdict_int8.reason == "non_dense_strided_view"
    expected_int8_bytes = 16 * 64 * 4 * 128
    assert int8_layout.payload_bytes == expected_int8_bytes

    # Anti-hardcoding check: BF16 with identical non-contiguous geometry ALSO materializes at 2x bytes.
    bf16_elem_bits = 2 * BITS_PER_BYTE
    bf16_alloc_bits = 16 * 128 * 4 * 128 * bf16_elem_bits
    bf16_layout = BitAffineLayout(
        "s0.l0.cache_bf16", bf16_alloc_bits, 256 * BITS_PER_BYTE, 0,
        view_shape, tuple(s * bf16_elem_bits for s in raw_strides), bf16_elem_bits, DTypeCode.BF16,
    )
    verdict_bf16 = legalize_affine_edge(
        bf16_layout,
        AuthorizedBitRegion("s0.l0.cache_bf16", "key_cache", 0, 0, bf16_alloc_bits),
        ConsumerPortContract("attn", "key_cache", DTypeCode.BF16, bf16_elem_bits, accepts_strided=False),
    )
    assert isinstance(verdict_bf16, MaterializeGlueOpWitness)
    assert verdict_bf16.kind == "Slice"
    assert bf16_layout.payload_bytes == 2 * expected_int8_bytes

    # Counterexamples: strided-capable consumer or already contiguous view -> ZERO copy (AliasZeroCopyWitness).
    verdict_strided = legalize_affine_edge(
        int8_layout, auth, ConsumerPortContract("attn", "key_cache", DTypeCode.INT8, int8_elem_bits, accepts_strided=True),
    )
    assert isinstance(verdict_strided, AliasZeroCopyWitness)

    dense_layout = BitAffineLayout(
        "s0.l0.cache_dense", expected_int8_bytes * BITS_PER_BYTE, 256 * BITS_PER_BYTE, 0,
        view_shape, tuple(s * int8_elem_bits for s in dense_strides), int8_elem_bits, DTypeCode.INT8,
    )
    verdict_dense = legalize_affine_edge(
        dense_layout,
        AuthorizedBitRegion("s0.l0.cache_dense", "key_cache", 0, 0, expected_int8_bytes * BITS_PER_BYTE),
        ConsumerPortContract("attn", "key_cache", DTypeCode.INT8, int8_elem_bits, accepts_strided=False),
    )
    assert isinstance(verdict_dense, AliasZeroCopyWitness)

    # Inner-axis non-contiguous view (axis 2 sliced) MUST materialize when consumer requires contiguous.
    inner_storage = (8, 64, 8, 128)
    inner_view = (8, 64, 4, 128)
    inner_alloc_bits = 8 * 64 * 8 * 128 * int8_elem_bits
    inner_layout = BitAffineLayout(
        "s0.l0.cache_inner", inner_alloc_bits, 256 * BITS_PER_BYTE, 0,
        inner_view, tuple(s * int8_elem_bits for s in _contiguous_strides(inner_storage)), int8_elem_bits, DTypeCode.INT8,
    )
    verdict_inner = legalize_affine_edge(
        inner_layout,
        AuthorizedBitRegion("s0.l0.cache_inner", "value_cache", 0, 0, inner_alloc_bits),
        ConsumerPortContract("attn", "value_cache", DTypeCode.INT8, int8_elem_bits, accepts_strided=False),
    )
    assert isinstance(verdict_inner, MaterializeGlueOpWitness)
    assert verdict_inner.kind == "Slice"
    assert inner_layout.payload_bytes == 8 * 64 * 4 * 128


def test_abi_ports_producer_derivation_short_tail_qfa_and_conflict_warnings():
    # Build real Q/K DMQ and V static quant producers with short tail dim D=40.
    q_prod = _make_mxfp8_quant_producer("s0.l0.q_mxfp8_quant", (2, 8, 40), with_scale=True)
    k_prod = _make_mxfp8_quant_producer("s0.l0.k_mxfp8_quant", (2, 2, 40), with_scale=True)
    v_prod = _make_mxfp8_quant_producer("s0.l0.v_mxfp8_quant", (2, 2, 40), with_scale=False)
    by_id = {n.op_id: n for n in (q_prod, k_prod, v_prod)}

    attn_node = LogicalOpNode(
        op_id="s0.l0.attention",
        semantic_kind="gqa",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("out", (2, 8, 40), DTypeCode.BF16, 2 * 8 * 40 * 2),),
        data_deps=("s0.l0.q_mxfp8_quant", "s0.l0.k_mxfp8_quant", "s0.l0.v_mxfp8_quant"),
        control_deps=(),
        quant_role="attention",
        logical_attrs=LogicalOpAttributes(fa_quant_mode=Slot.of("mxfp8_qfa")),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(PortName("q"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((2, 8, 40)),
                               producer=Slot.of(NodeId("s0.l0.q_mxfp8_quant")), producer_port=Slot.of(PortName("y"))),
                TensorGeometry(PortName("k"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((2, 2, 40)),
                               producer=Slot.of(NodeId("s0.l0.k_mxfp8_quant")), producer_port=Slot.of(PortName("y"))),
                TensorGeometry(PortName("v"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((2, 2, 40)),
                               producer=Slot.of(NodeId("s0.l0.v_mxfp8_quant")), producer_port=Slot.of(PortName("y"))),
            ),
        ),
        quant=OpQuantContract(query_dtype=Slot.of(DTypeCode.MXFP8), kv_cache_dtype=Slot.of(DTypeCode.MXFP8)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sequences=(SequenceLengthPair(1, 70), SequenceLengthPair(1, 130)),
                heads=Slot.of(8),
                kv_heads=Slot.of(2),
                head_dim=Slot.of(40),
                v_head_dim=Slot.of(40),
                page_size=Slot.of(64),
            ),
        ),
    )
    raw_ins = (
        port("q", "bf16", (2, 8, 40)),
        port("k", "bf16", (200, 2, 40)),
        port("v", "bf16", (200, 2, 40)),
    )
    raw_outs = (port("out", "bf16", (2, 8, 40)),)
    resolved = resolve_qkv_producer_ports(attn_node, raw_ins, raw_outs, by_id)
    assert (resolved.query.dtype, resolved.key.dtype, resolved.value.dtype) == ("fp8_e4m3fn", "fp8_e4m3fn", "fp8_e4m3fn")
    assert resolved.query_scale_shape == (2, 8, 1, 2)
    assert not resolved.warnings

    qfa_in, qfa_out = qfa_abi_ports(attn_node, raw_ins, raw_outs, by_id)
    # Cross-page: ceil(70/64)=2 + ceil(130/64)=3 => 5 blocks; D=40 => ceil(40/32)=2 groups, no zero dims!
    assert qfa_in[1].shape == (5, 2, 2, 64, 32)
    assert qfa_in[2].shape == (5, 2, 2, 64, 32)
    assert qfa_in[3].role == "q_descale" and qfa_in[3].shape[-2:] == (1, 2)
    assert qfa_in[4].role == "k_descale" and qfa_in[4].shape == (5, 2, 4, 1, 16, 2)
    assert qfa_in[5].role == "v_descale" and qfa_in[5].shape == (5, 2, 3, 1, 16, 2)
    assert qfa_in[6].role == "block_table" and qfa_in[6].shape == (2, 3)
    assert qfa_out[0].role == "attn_out" and qfa_out[0].layout == "TND"

    # Dtype-source conflict warning preserved when declared kv_cache_dtype disagrees with producer.
    conflict_node = replace(
        attn_node,
        quant=OpQuantContract(query_dtype=Slot.of(DTypeCode.BF16), kv_cache_dtype=Slot.of(DTypeCode.INT8)),
    )
    conflict_res = resolve_qkv_producer_ports(conflict_node, raw_ins, raw_outs, by_id)
    assert "dtype_source_conflict:query:producer=fp8_e4m3fn:declared=bf16" in conflict_res.warnings
    assert "dtype_source_conflict:key:producer=fp8_e4m3fn:declared=int8" in conflict_res.warnings
    assert "dtype_source_conflict:value:producer=fp8_e4m3fn:declared=int8" in conflict_res.warnings

    # attention_abi_ports with by_id inherits materialized slice_view producer layout/dtype.
    slice_prod = LogicalOpNode(
        op_id="s0.l0.kv_view_materialize.key",
        semantic_kind="slice_view",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (200, 2, 40), DTypeCode.INT8, 200 * 2 * 40),),
        data_deps=("s0.l0.cache",),
        control_deps=(),
        quant_role="view",
        ports=OpPortContract(
            output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((200, 2, 40)), format="ND")),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((200, 2, 40))),),
        ),
    )
    attn_slice = replace(
        attn_node,
        data_deps=("s0.l0.q_mxfp8_quant", "s0.l0.kv_view_materialize.key"),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(PortName("q"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((2, 8, 40)),
                               producer=Slot.of(NodeId("s0.l0.q_mxfp8_quant")), producer_port=Slot.of(PortName("y"))),
                TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((200, 2, 40)),
                               producer=Slot.of(NodeId("s0.l0.kv_view_materialize.key")), producer_port=Slot.of(PortName("output"))),
                TensorGeometry(PortName("v"), Slot.of(DTypeCode.INT8), Slot.of((200, 2, 40)),
                               producer=Slot.of(NodeId("s0.l0.kv_view_materialize.key")), producer_port=Slot.of(PortName("output"))),
            ),
        ),
        quant=OpQuantContract(query_dtype=Slot.of(DTypeCode.FP8_E4M3), kv_cache_dtype=Slot.of(DTypeCode.INT8)),
    )
    attn_in, _ = attention_abi_ports(attn_slice, raw_ins, raw_outs, {**by_id, slice_prod.op_id: slice_prod})
    assert (attn_in[0].dtype, attn_in[1].dtype, attn_in[2].dtype) == ("fp8_e4m3fn", "int8", "int8")
    assert attn_in[1].layout == "ND"

    # cache_abi_ports strips trailing E8M0 scale input and derives real K/V fp8_e4m3fn dtypes from producers.
    cache_node = LogicalOpNode(
        op_id="s0.l0.cache",
        semantic_kind="cache_store",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("cache", (2, 2, 40), DTypeCode.FP8_E4M3, 160),),
        data_deps=("s0.l0.k_mxfp8_quant", "s0.l0.v_mxfp8_quant"),
        control_deps=(),
        quant_role="cache",
    )
    c_in, _ = cache_abi_ports(
        cache_node,
        (port("k", "bf16", (2, 2, 40)), port("v", "bf16", (2, 2, 40))),
        (port("cache", "fp8_e4m3fn", (2, 2, 40)),),
        by_id,
    )
    assert (c_in[0].dtype, c_in[1].dtype) == ("fp8_e4m3fn", "fp8_e4m3fn")
