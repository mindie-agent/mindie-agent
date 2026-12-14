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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.hub.lowering.abi_ports import (
    attention_abi_ports,
    cache_abi_ports,
    qfa_abi_ports,
    resolve_qkv_producer_ports,
)
from mindie_agent.sim.hub.lowering.types import port
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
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
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    MXFP8_GROUP_SIZE,
    QFA_DEFAULT_BLOCK_SIZE,
    Mxfp8MetadataCacheKey,
    Mxfp8StepMetadataPlan,
    _publish_gqa_cache_logical,
    deduplicate_qfa_step_metadata_logical,
    emit_mxfp8_dynamic_quant_logical,
    emit_mxfp8_v_static_quant_logical,
    is_mxfp8_kv_path,
    mxfp8_scale_geometry,
)
from mindie_agent.sim.prediction.frontend.gqa_request_geometry import (
    DEFAULT_KV_SECTOR_BYTES,
    KvApiStrideCapability,
    KvViewDescriptor,
    _gqa_request_node_logical,
    contiguous_strides,
    decide_kv_view_materialization,
    is_contiguous_view,
    is_first_axis_only_non_contiguous,
    kv_slice_sector_union_bytes,
    materialize_non_contiguous_kv_views_logical,
)
from mindie_agent.sim.prediction.memory_traffic import require_machine_memory_hierarchy
from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


def _make_rope_node(
    op_id: str,
    *,
    layer: int,
    rows: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    v_dim: int,
    stage: int = 0,
    dtype: DTypeCode = DTypeCode.BF16,
) -> LogicalOpNode:
    q_bytes = rows * q_heads * head_dim * 2
    k_bytes = rows * kv_heads * head_dim * 2
    v_bytes = rows * kv_heads * v_dim * 2
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind="rotary",
        layer_idx=layer,
        role="decode",
        logical_inputs=(),
        logical_outputs=(
            TensorSpec("query", (rows, q_heads * head_dim), dtype, q_bytes),
            TensorSpec("key", (rows, kv_heads * head_dim), dtype, k_bytes),
            TensorSpec("value", (rows, kv_heads * v_dim), dtype, v_bytes),
        ),
        data_deps=(f"s{stage}.l{layer}.qkv",),
        control_deps=(),
        quant_role="vector",
        stage=stage,
        requests=("req-0",),
        ports=OpPortContract(
            tensor_outputs=(
                TensorGeometry(PortName("query"), Slot.of(dtype), Slot.of((rows, q_heads * head_dim))),
                TensorGeometry(PortName("key"), Slot.of(dtype), Slot.of((rows, kv_heads * head_dim))),
                TensorGeometry(PortName("value"), Slot.of(dtype), Slot.of((rows, kv_heads * v_dim))),
            ),
        ),
    )


def _brute_force_sector_union(
    base_bytes: int,
    outer_axes: tuple[tuple[int, int], ...],
    span_bytes: int,
    sector_bytes: int,
) -> int:
    offsets = [base_bytes]
    for ext, stride_b in outer_axes:
        offsets = [pos + idx * stride_b for pos in offsets for idx in range(ext)]
    sectors: set[int] = set()
    for pos in offsets:
        lo = pos // sector_bytes
        hi = (pos + span_bytes + sector_bytes - 1) // sector_bytes
        sectors.update(range(lo, hi))
    return len(sectors) * sector_bytes


def test_mxfp8_scale_geometry_short_tail_and_packing_directions():
    full = mxfp8_scale_geometry((4, 8, 256), axis=-1)
    assert full.group_size == MXFP8_GROUP_SIZE
    assert (full.raw_groups, full.padded_groups, full.packed_pairs, full.pad_groups) == (8, 8, 4, 0)
    assert full.packing_direction == "tail_axis"
    assert full.scale_shape == (4, 8, 4, 2)
    assert full.scale_bytes == 4 * 8 * 4 * 2

    # Short tail groups: 16 -> 1 group padded to 2; 40 -> 2 groups (no pad); 96 -> 3 groups padded to 4.
    tail_16 = mxfp8_scale_geometry((3, 2, 16), axis=-1)
    assert (tail_16.raw_groups, tail_16.padded_groups, tail_16.packed_pairs, tail_16.pad_groups) == (1, 2, 1, 1)
    assert tail_16.scale_shape == (3, 2, 1, 2)

    tail_40 = mxfp8_scale_geometry((3, 2, 40), axis=-1)
    assert (tail_40.raw_groups, tail_40.padded_groups, tail_40.packed_pairs, tail_40.pad_groups) == (2, 2, 1, 0)
    assert tail_40.scale_shape == (3, 2, 1, 2)

    tail_96 = mxfp8_scale_geometry((5, 4, 96), axis=-1)
    assert (tail_96.raw_groups, tail_96.padded_groups, tail_96.packed_pairs, tail_96.pad_groups) == (3, 4, 2, 1)
    assert tail_96.scale_shape == (5, 4, 2, 2)

    # Non-tail axis interleaves packed pairs along the quantized axis with trailing pack dim = 2.
    non_tail = mxfp8_scale_geometry((70, 4, 128), axis=0)
    assert non_tail.packing_direction == "interleaved_non_tail_axis"
    assert (non_tail.raw_groups, non_tail.padded_groups, non_tail.packed_pairs, non_tail.pad_groups) == (3, 4, 2, 1)
    assert non_tail.scale_shape == (2, 4, 128, 2)

    with pytest.raises(ModelingError, match="mxfp8_scale_axis_out_of_range"):
        mxfp8_scale_geometry((2, 4, 128), axis=3)
    with pytest.raises(ModelingError, match="mxfp8_scale_geometry_invalid"):
        mxfp8_scale_geometry((), axis=-1)


def test_mxfp8_owner_vs_shared_consumer_and_empty_kv():
    case = compose_case("qwen3-32b", _A5, options={"layers": 2, "quant": "bf16", "admission_mode": _PROBE})
    model = case.model
    owner_plan = replace(model.layer_plans[0], index=0, kv_owner_layer_id=-1, num_heads=16, num_kv_heads=4, head_dim=128)
    shared_plan = replace(model.layer_plans[1], index=1, kv_owner_layer_id=0, num_heads=16, num_kv_heads=4, head_dim=128)
    model = replace(model, layer_plans=(owner_plan, shared_plan))
    parallel = ParallelSpec(tp=2, dp=1, pp=1, cp=1, pcp=1)
    quant = quant_preset("bf16")
    mxfp8_fmt = CacheFormat("mxfp8")
    assert is_mxfp8_kv_path(mxfp8_fmt, mxfp8_fmt)
    assert not is_mxfp8_kv_path(mxfp8_fmt, mxfp8_fmt, cacheless=True)
    assert not is_mxfp8_kv_path(CacheFormat("int8"), CacheFormat("int8"))

    views = (
        RequestView("req-0", 1, 600, True, "decode"),
        RequestView("req-1", 1, 1100, True, "decode"),
    )
    meta_cache: dict[Mxfp8MetadataCacheKey, Mxfp8StepMetadataPlan] = {}

    owner_nodes: list[LogicalOpNode] = []
    owner_rope = _make_rope_node("s0.l0.rope", layer=0, rows=2, q_heads=8, kv_heads=2, head_dim=128, v_dim=128)
    valid_0, _, owner_deps = _publish_gqa_cache_logical(
        owner_nodes, owner_rope, (), False, views, parallel, "s0.l0", 0, owner_plan,
        ("req-0", "req-1"), "decode", 2, 2, 128, quant, 128, False, {}, lambda _l: 0,
        True, model, mxfp8_fmt, mxfp8_fmt, metadata_cache=meta_cache, block_size=QFA_DEFAULT_BLOCK_SIZE,
    )
    assert valid_0 == 2
    owner_ids = {n.op_id: n for n in owner_nodes}
    assert {
        "s0.l0.mxfp8_kv_metadata",
        "s0.l0.q_mxfp8_quant",
        "s0.l0.k_mxfp8_quant",
        "s0.l0.v_mxfp8_inv_scale",
        "s0.l0.v_mxfp8_quant",
        "s0.l0.cache",
        "s0.l0.k_scale_scatter",
    } <= set(owner_ids)
    assert owner_ids["s0.l0.cache"].data_deps == ("s0.l0.k_mxfp8_quant", "s0.l0.v_mxfp8_quant")
    assert owner_ids["s0.l0.v_mxfp8_quant"].data_deps == ("s0.l0.v_mxfp8_inv_scale",)
    assert owner_ids["s0.l0.k_scale_scatter"].data_deps == ("s0.l0.k_mxfp8_quant", "s0.l0.mxfp8_kv_metadata")
    assert owner_ids["s0.l0.q_mxfp8_quant"].quant.scale_shape == Slot.of((2, 8, 2, 2))
    assert owner_ids["s0.l0.k_mxfp8_quant"].quant.scale_shape == Slot.of((2, 2, 2, 2))
    assert "s0.l0.q_mxfp8_quant" in owner_deps
    assert "s0.l0.cache" in owner_deps
    # Cross-page: ceil(601/512) + ceil(1101/512) = 2 + 3 = 5 pages, max_pages = 3.
    cached_plan = next(iter(meta_cache.values()))
    assert cached_plan.total_pages == 5
    assert cached_plan.max_pages_per_request == 3

    # Shared KV consumer: MUST quantize active Q every step, reuse step metadata, and NEVER duplicate K/V quant or scatter.
    shared_nodes: list[LogicalOpNode] = []
    shared_rope = _make_rope_node("s0.l1.rope", layer=1, rows=2, q_heads=8, kv_heads=2, head_dim=128, v_dim=128)
    _, _, shared_deps = _publish_gqa_cache_logical(
        shared_nodes, shared_rope, (), True, views, parallel, "s0.l1", 0, shared_plan,
        ("req-0", "req-1"), "decode", 2, 2, 128, quant, 128, False, {0: "s0.l0.cache"}, lambda _l: 0,
        True, model, mxfp8_fmt, mxfp8_fmt, metadata_cache=meta_cache, block_size=QFA_DEFAULT_BLOCK_SIZE,
    )
    shared_ids = {n.op_id for n in shared_nodes}
    assert "s0.l1.q_mxfp8_quant" in shared_ids
    assert "s0.l1.shared_cache_ready" in shared_ids
    assert "s0.l1.mxfp8_kv_metadata" not in shared_ids
    assert not any(
        op_id.endswith((".k_mxfp8_quant", ".v_mxfp8_inv_scale", ".v_mxfp8_quant", ".cache", ".k_scale_scatter"))
        for op_id in shared_ids
    )
    assert "s0.l0.mxfp8_kv_metadata" in shared_deps
    assert "s0.l1.q_mxfp8_quant" in shared_deps

    # Empty / all-padding KV views: zero K/V quant, zero scatter, zero Q DMQ.
    pad_views = (RequestView("pad-0", 0, 0, True, "decode", padding=True),)
    empty_nodes: list[LogicalOpNode] = []
    empty_rope = _make_rope_node("s0.l0.rope", layer=0, rows=0, q_heads=8, kv_heads=2, head_dim=128, v_dim=128)
    _publish_gqa_cache_logical(
        empty_nodes, empty_rope, (), False, pad_views, parallel, "s0.l0", 0, owner_plan,
        ("pad-0",), "decode", 2, 2, 128, quant, 128, False, {}, lambda _l: 0,
        True, model, mxfp8_fmt, mxfp8_fmt, metadata_cache={}, block_size=QFA_DEFAULT_BLOCK_SIZE,
    )
    assert [n.op_id for n in empty_nodes] == ["s0.l0.rope"]


def test_mxfp8_metadata_deduplication_cache_keys_and_spine_end_to_end():
    case = compose_case("qwen3-32b", _A5, options={"layers": 3, "quant": "bf16", "admission_mode": _PROBE})
    model = case.model
    parallel = ParallelSpec(tp=2, dp=1, pp=1, cp=1, pcp=1)
    mxfp8_fmt = CacheFormat("mxfp8")
    views = (RequestView("req-0", 1, 256, True, "decode"),)
    cache: dict[Mxfp8MetadataCacheKey, Mxfp8StepMetadataPlan] = {}

    plan0, node0 = deduplicate_qfa_step_metadata_logical(
        prefix="s0.l0", stage=0, plan=model.layer_plans[0], requests=("req-0",), mode="decode",
        views=views, kv_heads=2, q_heads=8, key_dim=128, value_dim=128, store_rows=1,
        store_dcp=1, cp_interleave_size=128, model=model, parallel=parallel,
        key_fmt=mxfp8_fmt, value_fmt=mxfp8_fmt, metadata_cache=cache, block_size=512,
    )
    plan1, node1 = deduplicate_qfa_step_metadata_logical(
        prefix="s0.l1", stage=0, plan=model.layer_plans[1], requests=("req-0",), mode="decode",
        views=views, kv_heads=2, q_heads=8, key_dim=128, value_dim=128, store_rows=1,
        store_dcp=1, cp_interleave_size=128, model=model, parallel=parallel,
        key_fmt=mxfp8_fmt, value_fmt=mxfp8_fmt, metadata_cache=cache, block_size=512,
    )
    plan2, node2 = deduplicate_qfa_step_metadata_logical(
        prefix="s0.l2", stage=0, plan=model.layer_plans[2], requests=("req-0",), mode="decode",
        views=views, kv_heads=2, q_heads=8, key_dim=128, value_dim=128, store_rows=1,
        store_dcp=1, cp_interleave_size=128, model=model, parallel=parallel,
        key_fmt=mxfp8_fmt, value_fmt=mxfp8_fmt, metadata_cache=cache, block_size=128,
    )
    assert plan0.emitted and node0 is not None and plan0.op_id == "s0.l0.mxfp8_kv_metadata"
    assert not plan1.emitted and node1 is None and plan1.op_id == plan0.op_id
    assert plan2.emitted and node2 is not None and plan2.op_id == "s0.l2.mxfp8_kv_metadata"

    # End-to-end multi-layer Qwen3.5 MXFP8 QFA compile: layers 3 and 7 share a single metadata kernel.
    qwen_case = compose_case("qwen3.5-397b-a17b", _A5, options={
        "layers": 8, "tp": 4, "ep": 4, "quant": "w4a8_mxfp", "kv_cache_dtype": "mxfp8",
    })
    spine = CanonicalOriginSpine(qwen_case)
    req = StepRequest("decode", 2, 1024, 1, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req)
    physical = spine.compile_physical_plan(inv.program, inv)
    physical.validate_executable_abis()
    physical.verify_work_conservation()
    assert spine.evaluate(physical, req.scope).summary.step_span_ns > 0

    rank0_ops = {k.occurrence_key[-1]: k for k in physical.kernels_by_rank[0][1]}
    meta_ops = [op for op in rank0_ops if op.endswith(".mxfp8_kv_metadata")]
    assert meta_ops == ["s0.l3.mxfp8_kv_metadata"]
    for layer_idx in (3, 7):
        assert rank0_ops[f"s0.l{layer_idx}.q_mxfp8_quant"].abi_binding.abi_id == "aclnnDynamicMxQuant"
        assert rank0_ops[f"s0.l{layer_idx}.k_mxfp8_quant"].abi_binding.abi_id == "aclnnDynamicMxQuant"
        assert rank0_ops[f"s0.l{layer_idx}.v_mxfp8_inv_scale"].abi_binding.abi_id == "aclnnMul"
        assert rank0_ops[f"s0.l{layer_idx}.v_mxfp8_quant"].abi_binding.abi_id == "aclnnCast"
        assert rank0_ops[f"s0.l{layer_idx}.cache"].abi_binding.abi_id == "_C_ascend.npu_scatter_pa_kv_cache"
        assert rank0_ops[f"s0.l{layer_idx}.attention"].abi_binding.abi_id == "aclnnQuantFlashAttn"


def test_non_contiguous_kv_view_materialization_and_sector_union():
    # Whole page table sliced along slot axis: storage (16, 128, 4, 128), view (16, 64, 4, 128).
    storage = (16, 128, 4, 128)
    view_shape = (16, 64, 4, 128)
    raw_strides = contiguous_strides(storage)
    assert not is_contiguous_view(view_shape, raw_strides)
    assert is_first_axis_only_non_contiguous(view_shape, raw_strides)

    int8_view = KvViewDescriptor(
        role="key",
        producer_op_id="s0.l0.cache",
        producer_port="key_cache",
        storage_shape=storage,
        view_shape=view_shape,
        strides=raw_strides,
        offset=0,
        dtype=DTypeCode.INT8,
        declared_cache_dtype=DTypeCode.INT8,
        container="paged_block_pool",
        layout="BNSD",
    )
    # API without TensorV2 / BNSD C8 path -> forces contiguous Slice over FULL view range (all 16 pages).
    fia_bnsd_c8 = KvApiStrideCapability(
        api_name="aclnnFusedInferAttentionScoreV2",
        supports_tensor_v2=False,
        is_cache_scene=True,
        supports_native_stride=False,
        supports_dim0_stride_fai=False,
        sector_bytes=DEFAULT_KV_SECTOR_BYTES,
    )
    dec_int8 = decide_kv_view_materialization(int8_view, fia_bnsd_c8)
    assert dec_int8.requires_materialization
    assert dec_int8.policy == "make_contiguous"
    assert dec_int8.bridge_kind == "slice"
    assert dec_int8.active_view_rows == 16
    expected_span_bytes = 64 * 4 * 128
    assert dec_int8.contiguous_span_bytes == expected_span_bytes
    assert dec_int8.materialized_write_bytes == 16 * expected_span_bytes
    expected_union = _brute_force_sector_union(
        0, ((16, raw_strides[0]),), expected_span_bytes, DEFAULT_KV_SECTOR_BYTES,
    )
    assert dec_int8.sector_union_read_bytes == expected_union
    assert not dec_int8.warnings

    # Anti-hardcoding check: BF16 with identical non-contiguous geometry ALSO materializes (not gated on INT8).
    bf16_view = replace(int8_view, dtype=DTypeCode.BF16, declared_cache_dtype=DTypeCode.BF16)
    dec_bf16 = decide_kv_view_materialization(bf16_view, fia_bnsd_c8)
    assert dec_bf16.requires_materialization
    assert dec_bf16.materialized_write_bytes == 2 * dec_int8.materialized_write_bytes

    # Disjoint sector gap + non-zero unaligned offset + multi-axis non-contiguous exact union check.
    disjoint_union = kv_slice_sector_union_bytes(
        base_offset_bytes=128,
        outer_axes=((13, 1536),),
        contiguous_span_bytes=640,
        sector_bytes=512,
    )
    assert disjoint_union == _brute_force_sector_union(128, ((13, 1536),), 640, 512)
    multi_axis_union = kv_slice_sector_union_bytes(
        base_offset_bytes=64,
        outer_axes=((4, 4096), (3, 1024)),
        contiguous_span_bytes=300,
        sector_bytes=512,
    )
    assert multi_axis_union == _brute_force_sector_union(64, ((4, 4096), (3, 1024)), 300, 512)


def test_kv_view_counterexamples_zero_copy_and_dtype_conflict_warnings():
    storage = (8, 128, 4, 128)
    view_shape = (8, 64, 4, 128)
    strided = contiguous_strides(storage)
    dense = contiguous_strides(view_shape)

    strided_int8 = KvViewDescriptor(
        role="key",
        producer_op_id="s0.l0.cache",
        producer_port="key_cache",
        storage_shape=storage,
        view_shape=view_shape,
        strides=strided,
        dtype=DTypeCode.INT8,
        declared_cache_dtype=DTypeCode.BF16,  # Intentional conflict -> MUST warn!
    )
    # 1) TensorV2 + FAI dim0 stride support -> ZERO full-pool copy, warning preserved.
    fai_tensor_v2 = KvApiStrideCapability(
        api_name="aclnnFusedInferAttentionScoreV3",
        supports_tensor_v2=True,
        is_cache_scene=True,
        supports_dim0_stride_fai=True,
    )
    dec_fai = decide_kv_view_materialization(strided_int8, fai_tensor_v2)
    assert not dec_fai.requires_materialization
    assert dec_fai.policy == "keep_fai_kv_dim0"
    assert (dec_fai.sector_union_read_bytes, dec_fai.materialized_write_bytes) == (0, 0)
    assert dec_fai.warnings == ("dtype_source_conflict:key:view=int8:declared=bf16",)

    # 2) TensorV2 + Arch22 MLA dim0 stride support -> ZERO copy.
    mla_tensor_v2 = KvApiStrideCapability(
        api_name="aclnnFusedInferAttentionScoreV3",
        supports_tensor_v2=True,
        is_cache_scene=True,
        supports_dim0_stride_arch22_mla=True,
    )
    dec_mla = decide_kv_view_materialization(strided_int8, mla_tensor_v2)
    assert not dec_mla.requires_materialization
    assert dec_mla.policy == "keep_arch22_mla_kv_rope_dim0"

    # 3) Already contiguous INT8 view -> ZERO copy even without TensorV2.
    contig_int8 = replace(strided_int8, strides=dense, declared_cache_dtype=DTypeCode.INT8)
    dec_contig = decide_kv_view_materialization(
        contig_int8,
        KvApiStrideCapability(api_name="aclnnFusedInferAttentionScoreV2", supports_tensor_v2=False),
    )
    assert not dec_contig.requires_materialization
    assert dec_contig.policy == "keep_contiguous"
    assert (dec_contig.sector_union_read_bytes, dec_contig.materialized_write_bytes) == (0, 0)

    # 4) Native stride or zero-copy transform -> ZERO copy.
    dec_native = decide_kv_view_materialization(
        strided_int8,
        KvApiStrideCapability(api_name="native_strided_attn", supports_native_stride=True),
    )
    assert not dec_native.requires_materialization
    assert dec_native.policy == "keep_native_stride"

    dec_zc = decide_kv_view_materialization(
        replace(contig_int8, zero_copy_transform=True),
        KvApiStrideCapability(api_name="aclnnFusedInferAttentionScoreV2"),
    )
    assert not dec_zc.requires_materialization
    assert dec_zc.policy == "zero_copy_transform"

    # 5) Inner-axis non-contiguous view (axis 2 sliced) MUST materialize even with TensorV2 + FAI!
    inner_view = KvViewDescriptor(
        role="value",
        producer_op_id="s0.l0.cache",
        producer_port="value_cache",
        storage_shape=(8, 64, 8, 128),
        view_shape=(8, 64, 4, 128),
        strides=contiguous_strides((8, 64, 8, 128)),
        dtype=DTypeCode.INT8,
    )
    assert not is_first_axis_only_non_contiguous(inner_view.view_shape, inner_view.strides)
    dec_inner = decide_kv_view_materialization(inner_view, fai_tensor_v2)
    assert dec_inner.requires_materialization
    assert dec_inner.policy == "make_contiguous"
    assert dec_inner.reason == "inner_axis_non_contiguous_stride"


def test_explicit_read_write_consume_chain_and_request_node_wiring():
    storage = (8, 128, 2, 128)
    view_shape = (8, 64, 2, 128)
    raw_strides = contiguous_strides(storage)
    k_view = KvViewDescriptor(
        role="key", producer_op_id="s0.l0.cache", producer_port="key_cache",
        storage_shape=storage, view_shape=view_shape, strides=raw_strides, dtype=DTypeCode.INT8,
    )
    v_view = KvViewDescriptor(
        role="value", producer_op_id="s0.l0.cache", producer_port="value_cache",
        storage_shape=storage, view_shape=view_shape, strides=raw_strides, dtype=DTypeCode.INT8,
    )
    cap_slice = KvApiStrideCapability(api_name="aclnnFusedInferAttentionScoreV2", supports_tensor_v2=False)
    mat_nodes, decisions, deps = materialize_non_contiguous_kv_views_logical(
        prefix="s0.l0.attention.0", stage=0, layer=0, requests=("req-0",), phase="decode",
        kv_views=(k_view, v_view), capability=cap_slice, base_deps=("s0.l0.cache", "s0.l0.rope"),
    )
    assert len(mat_nodes) == 2
    assert all(d.requires_materialization and d.bridge_kind == "slice" for d in decisions)
    for node, dec in zip(mat_nodes, decisions, strict=True):
        assert node.semantic_kind == "slice_view"
        assert node.data_deps == ("s0.l0.cache",)
        assert node.ports.materialized == Slot.of(True)
        read_acc, write_acc = node.execution.memory.memory_accesses
        assert read_acc.direction == "read" and read_acc.bytes == float(dec.sector_union_read_bytes)
        assert write_acc.direction == "write" and write_acc.bytes == float(dec.materialized_write_bytes)
        assert node.op_id in deps

    # End-to-end wiring inside _gqa_request_node_logical.
    case = compose_case("qwen3-32b", _A5, options={"layers": 1, "quant": "bf16", "admission_mode": _PROBE})
    hierarchy = require_machine_memory_hierarchy(case.machine)
    view = RequestView("req-0", 1, 256, True, "decode")
    plan = replace(case.model.layer_plans[0], index=0, num_heads=8, num_kv_heads=2, head_dim=128)
    emitted_mat: list[LogicalOpNode] = []
    attn_node, _, _ = _gqa_request_node_logical(
        0, view, 257.0, (257.0,), (257,), 257.0, 257, 257, 1,
        kv_heads=2, local_heads=8, dcp_heads=8, dp_width=1, width=128, kv_row_bytes=512.0,
        plan=plan, mode="decode", hierarchy=hierarchy, policy=AttentionPolicy(),
        model=case.model, sel_topk=0, topk_id=None, eff_topk=0, prefix="s0.l0", stage=0,
        local_attn_deps=("s0.l0.cache", "s0.l0.rope"), dcp_attn_deps=("s0.l0.cache", "s0.l0.rope"),
        streams=2, quant=quant_preset("bf16"), parallel=ParallelSpec(tp=1), eff_window=0, dense_win=0,
        runtime=case.runtime, cacheless=False, selected=None, query_producer="s0.l0.rope",
        dcp_query_producer="s0.l0.rope", key_fmt=CacheFormat("int8"), value_fmt=CacheFormat("int8"),
        shared_format=True, cp_interleave_size=128, block_size=128,
        kv_views=(k_view, v_view), kv_stride_capability=cap_slice, kv_materialization_nodes=emitted_mat,
    )
    assert len(emitted_mat) == 2
    assert "s0.l0.attention.0.kv_view_materialize.key" in attn_node.data_deps
    assert "s0.l0.attention.0.kv_view_materialize.value" in attn_node.data_deps

    # Native-stride counterexample inside _gqa_request_node_logical -> zero materialization nodes.
    zero_mat: list[LogicalOpNode] = []
    cap_native = KvApiStrideCapability(api_name="native_strided_attn", supports_native_stride=True)
    attn_zero, _, _ = _gqa_request_node_logical(
        0, view, 257.0, (257.0,), (257,), 257.0, 257, 257, 1,
        kv_heads=2, local_heads=8, dcp_heads=8, dp_width=1, width=128, kv_row_bytes=512.0,
        plan=plan, mode="decode", hierarchy=hierarchy, policy=AttentionPolicy(),
        model=case.model, sel_topk=0, topk_id=None, eff_topk=0, prefix="s0.l0", stage=0,
        local_attn_deps=("s0.l0.cache", "s0.l0.rope"), dcp_attn_deps=("s0.l0.cache", "s0.l0.rope"),
        streams=2, quant=quant_preset("bf16"), parallel=ParallelSpec(tp=1), eff_window=0, dense_win=0,
        runtime=case.runtime, cacheless=False, selected=None, query_producer="s0.l0.rope",
        dcp_query_producer="s0.l0.rope", key_fmt=CacheFormat("int8"), value_fmt=CacheFormat("int8"),
        shared_format=True, cp_interleave_size=128, block_size=128,
        kv_views=(k_view, v_view), kv_stride_capability=cap_native, kv_materialization_nodes=zero_mat,
    )
    assert not zero_mat
    assert attn_zero.data_deps == ("s0.l0.cache", "s0.l0.rope")


def test_abi_ports_producer_derivation_short_tail_qfa_and_conflict_warnings():
    # Build real Q/K DMQ and V static quant producers with short tail dim D=40.
    q_prod, q_geom = emit_mxfp8_dynamic_quant_logical(
        op_id="s0.l0.q_mxfp8_quant", source_op_id="s0.l0.rope", source_port="query",
        tensor_shape=(2, 8, 40), input_dtype=DTypeCode.BF16, stage=0, layer=0,
        requests=("req-0", "req-1"), mode="decode",
    )
    k_prod, _ = emit_mxfp8_dynamic_quant_logical(
        op_id="s0.l0.k_mxfp8_quant", source_op_id="s0.l0.rope", source_port="key",
        tensor_shape=(2, 2, 40), input_dtype=DTypeCode.BF16, stage=0, layer=0,
        requests=("req-0", "req-1"), mode="decode",
    )
    _, v_prod = emit_mxfp8_v_static_quant_logical(
        prefix="s0.l0", source_op_id="s0.l0.rope", source_port="value",
        tensor_shape=(2, 2, 40), input_dtype=DTypeCode.BF16, stage=0, layer=0,
        requests=("req-0", "req-1"), mode="decode",
    )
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
    assert resolved.query_scale_shape == q_geom.scale_shape == (2, 8, 1, 2)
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
