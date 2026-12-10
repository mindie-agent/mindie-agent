# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA long-cache, sparse offload, and context-parallel cache calls."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.attention_common import store_dcp_degree
from mindie_agent.sim.catalog.cache import completed_rows, packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.ops import barrier_op, comm_op, gemm_op, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AffinePortRealization,
    AffinePortReference,
    BitAffineLayout,
)
from mindie_agent.sim.ir.bindings import BitAffineIndexMap, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_specs import CompressionPoolParams
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.cache_representation import store as representation_store
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_output_exchange_combine,
    emit_pcp_restore_unpermute,
    emit_sfa_prefill_kv_gather,
    emit_v41_pcp_c2_ring_gather,
    emit_v41_pcp_c2_ring_write,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import compressor
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    kv_cache_epilog,
    native_cache_store,
)
from mindie_agent.sim.prediction.frontend.mla_projection_builders import _store_rows
from mindie_agent.sim.prediction.frontend.mla_view_geometry import owned_completed_rows
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    build_window_compressed_scatter,
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.frontend.sparse_offload_memory import SparseOffloadConfig
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_codec import declared_field

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.prediction.frontend.mla_head_builders import HeadPadding
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.lowering import Builder, BuilderCoordinates
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _DecodeOffload(Protocol):
        def __call__(
            self, builder: Builder, /, *, plan: LayerPlan, views: tuple[RequestView, ...],
            store_id: str | None, topk_id: str | None, budget: SparseOffloadConfig,
            parallel: ParallelSpec, physical_rank: int | None, fuse_copy_sfa_attention: bool,
        ) -> tuple[str, str | None, JsonObject]: ...

    class _LowerMetadata(Protocol):
        def __call__(
            self, builder: Builder, /, *, views: tuple[RequestView, ...], plan: LayerPlan,
            parallel: ParallelSpec, quant: QuantSpec, deps: tuple[str, ...],
            padded_tokens: int, stage_of: Callable[[int], int], **options: JsonValue,
        ) -> str | None: ...

    class _LowerAttention(Protocol):
        def __call__(
            self, builder: Builder, /, *, views: tuple[RequestView, ...], plan: LayerPlan,
            heads: int, runtime: Software | None, query: str, rotary: str, store: str | None,
            **options: JsonValue | HeadPadding | None,
        ) -> str: ...


def _cache_builder_context(b: Builder) -> BuilderCoordinates:
    return b.common


def _paired_mla_cache_layouts(
    abi: CacheStateABI,
) -> tuple[BitAffineLayout, BitAffineLayout, Slot[BitAffineLayout]]:
    """Project a paired MLA backing and its NoPE and RoPE operand layouts."""
    if abi.component_role != "mla_latent" or not abi.kv_pool_num_blocks.present or not abi.pool_region.present:
        raise ModelingError(f"paired_mla_cache_pool_required:{abi.producer_key}")
    region = abi.pool_region.value
    blocks = abi.kv_pool_num_blocks.value
    pages, page_size = abi.physical_key_view_pages(blocks), abi.effective_kernel_block_size
    payload = next(plane for plane in abi.planes if plane.plane_kind == "payload")
    dtype = payload.dtype
    width_bits = int(dtype_bytes(dtype) * BITS_PER_BYTE)
    row_bits = region.block_stride_bytes * BITS_PER_BYTE // abi.kv_block_size
    shape = (pages, page_size, 1, row_bits // width_bits)
    offset_bits = region.offset_bytes_per_pool_block * blocks * BITS_PER_BYTE
    allocation_bits = region.slab_bytes_per_pool_block * blocks * BITS_PER_BYTE
    backing = BitAffineLayout(
        region.backing_id, allocation_bits, width_bits, offset_bits, shape,
        BitAffineIndexMap.dense_strides(shape, width_bits), width_bits, dtype,
    )
    if payload.layout == "packed_row":
        return backing, backing, EMPTY_SLOT
    rotary = next(plane for plane in abi.planes if plane.plane_kind == "suffix")
    nope_width, rope_width = payload.physical_shape[-1], rotary.physical_shape[-1]
    nope = (pages, page_size, 1, nope_width)
    rope = (pages, page_size, 1, rope_width)
    nope_strides = BitAffineIndexMap.dense_strides(nope, width_bits)
    rope_strides = BitAffineIndexMap.dense_strides(rope, width_bits)
    key = replace(backing, shape=nope, strides_bits=(backing.strides_bits[0], *nope_strides[1:]))
    key_rope = replace(
        backing, offset_bits=offset_bits + page_size * nope_width * width_bits, shape=rope,
        strides_bits=(backing.strides_bits[0], *rope_strides[1:]),
    )
    return backing, key, Slot.of(key_rope)


def paired_mla_pool_writer(op: OpSpec) -> bool:
    return (
        op.phase == "decode" and op.recipe == "kv_store" and op.local_shape[0] > 0
        and any(dep.endswith(".kv_a") for dep in op.deps)
    )


def paired_mla_pool_operands(
    op: OpSpec, abi: CacheStateABI, *, arch: str, flat_slab: bool, version: int,
) -> tuple[OpSpec, ...]:
    """Bind the writer and the three formal cache reads to the same physical pool."""
    writer = paired_mla_pool_writer(op)
    kernels = op.execution.kernels.value_or(KernelExecutionDeclarations())
    if not (writer or kernels.paired_float_sfa.value_or(False)) or not abi.kv_pool_num_blocks.value_or(0):
        return (op,)
    backing, key, rotary = _paired_mla_cache_layouts(abi)
    if not rotary.present:
        return (op,)
    backing_id = op.op_id + ".pool"
    extent = (backing.alloc_bits // backing.elem_bits,)
    writers = tuple(dep for dep in op.deps if dep.endswith(".kv_store"))
    pool = replace(
        barrier_op(
            op_id=backing_id, deps=writers, stage=op.stage, layer=op.layer,
            requests=op.requests, phase=op.phase, recipe="paired_mla_pool_input",
            shape=extent,
            ports=OpPortContract(
                alias_of=Slot.of(NodeId(backing.alloc_id)),
                control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in writers)),
                tensor_outputs=(TensorGeometry(
                    PortName("pool"), Slot.of(backing.dtype), Slot.of(extent),
                    data_version=Slot.of(version),
                ),),
            ),
            execution=OpExecutionContract(),
            semantics=EMPTY_SLOT,
            capture=op.capture,
            sharding=op.sharding,
            provenance=op.provenance,
            notes=op.notes,
        ),
        dtype=backing.dtype.value,
        stream=op.stream,
    )
    binding_planes = (
        (("k_cache", rotary.value), ("ckv_cache", key))
        if writer else (("key", key), ("value", key), ("key_rope", rotary.value))
    )
    bindings = []
    for name, view in binding_planes:
        index = Slot.of(BitAffineIndexMap(view.shape, view.offset_bits, view.strides_bits, view.elem_bits))
        bindings.append(AffinePortRealization(
            name, index, destination=index if writer else EMPTY_SLOT,
            required_dtype=view.dtype, operand_port="pool", accepts_strided=writer and arch == "A5",
            intent="view_write" if writer else "auto",
            write_target=Slot.of(AffinePortReference(backing_id, "pool")) if writer else EMPTY_SLOT,
            materialize_as_strided=not writer and flat_slab and name != "key_rope",
        ))
    if writer:
        op = op.with_execution(replace(
            op.execution, lowering=replace(
                op.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.KvRmsNormRopeCacheV2)),
            ),
        ))
    return pool, replace(
        op, deps=(*op.deps, backing_id),
        ports=replace(
            op.ports, affine_realizations=(*op.ports.affine_realizations, *bindings),
            input_bindings=Slot.of((*op.ports.input_bindings.value_or(()),
                                   PortBindingRecord(NodeId(backing_id), PortName("pool")))),
        ),
    )


def _apply_mla_dcp_prefill_kv_gather(
    b: Builder, *, prefix: str, stage: int, plan: LayerPlan, model: ModelSpec,
    views: tuple[RequestView, ...], mode: str, store: str | None, long_store: str | None,
    sfa_replicated_prefill_path: bool, is_sparse: bool, layer_dcp: int, has_prefill: bool,
    cp_interleave_size: int,
    dcp_cohort_views_by_member: Sequence[Sequence[RequestView] | None] | None = None,
) -> tuple[str | None, str | None]:
    member_lists = tuple(dcp_cohort_views_by_member) if dcp_cohort_views_by_member else (views,)
    if sfa_replicated_prefill_path:
        pf_kv_rows = max(
            (sum(int(view.kv_len) for view in (member_views or ())) for member_views in member_lists),
            default=0,
        )
        if pf_kv_rows > 0:
            kv_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase=mode)
            ops: list[OpSpec] = b.ops
            requests: tuple[str, ...] = _cache_builder_context(b)["requests"]
            if TYPE_CHECKING:
                assert store is not None
            store = emit_sfa_prefill_kv_gather(
                ops, prefix=prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode, store_dep=store,
                prefill_context_rows=pf_kv_rows,
                kv_row_bytes=packed_region_row_bytes(
                    model, "mla_kv", plan.cache_row_elements, plan=Slot.of(plan) if plan is not None else EMPTY_SLOT, phase=mode),
                layer_dcp=layer_dcp, kv_dtype=kv_fmt.dtype,
                recipe="sfa_dcp_prefill_kv_gather")
            if plan.cache_kind == "dense":
                long_store = store
    elif not is_sparse and layer_dcp > 1 and has_prefill:
        vblock = max(1, int(layer_dcp) * int(cp_interleave_size))
        pf_ctx_padded = max(
            (
                sum(
                    math.ceil(int(view.context) / vblock) * int(cp_interleave_size) * int(layer_dcp)
                    for view in (member_views or ()) if view.phase == "prefill" and view.context > 0
                )
                for member_views in member_lists
            ),
            default=0,
        )
        if pf_ctx_padded > 0:
            kv_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase=mode)
            ops = b.ops
            requests = _cache_builder_context(b)["requests"]
            if TYPE_CHECKING:
                assert store is not None
            store = emit_sfa_prefill_kv_gather(
                ops, prefix=prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode, store_dep=store,
                prefill_context_rows=pf_ctx_padded,
                kv_row_bytes=packed_region_row_bytes(
                    model, "mla_kv", plan.cache_row_elements, plan=Slot.of(plan) if plan is not None else EMPTY_SLOT, phase=mode),
                layer_dcp=layer_dcp, kv_dtype=kv_fmt.dtype,
                recipe="dcp_prefill_kv_gather")
            if plan.cache_kind == "dense":
                long_store = store
    return store, long_store


def _resolve_mla_index_inputs(
    *, runtime: Software | None, plan: LayerPlan, is_v41: bool, pcp_prefill: bool,
    kpool_gathered: tuple[str, tuple[RequestView, ...], int] | None, v4_hidden_gathered: bool,
    cache_hidden: str, cache_views: tuple[RequestView, ...], cache_q: int,
    views: tuple[RequestView, ...], parallel: ParallelSpec, q: int,
) -> tuple[Selection | None, bool, str | None, tuple[RequestView, ...] | None, int | None]:
    pool_binding = (select(runtime.kernels.get("lowerings", {}), "pool_key_indexer")
                    if runtime and plan.index_kpool > 1 else None)
    v41_comp_gathered = bool(
        is_v41 and pcp_prefill and plan.owns_long_kv
        and plan.cache_kind == "window_compressed" and plan.compress_ratio > 0
        and plan.index_input == "compressed"
    )
    if kpool_gathered is not None:
        idx_hidden, idx_views, idx_q = kpool_gathered
    elif v4_hidden_gathered:
        idx_hidden, idx_views, idx_q = cache_hidden, cache_views, cache_q
    elif v41_comp_gathered:
        idx_views = tuple(
            replace(v, q_len=int(v.global_q_len or v.q_len),
                    query_ranges=((0, int(v.global_q_len or v.q_len)),))
            if v.phase == "prefill" else v for v in views
        )
        idx_hidden, idx_q = None, max(q * parallel.pcp, sum(v.q_len for v in idx_views))
    else:
        idx_hidden, idx_views, idx_q = None, None, None
    return pool_binding, v41_comp_gathered, idx_hidden, idx_views, idx_q


def _apply_mla_sparse_offload_and_selected(
    b: Builder, *, prefix: str, stage: int, mode: str, plan: LayerPlan, model: ModelSpec,
    runtime: Software | None, parallel: ParallelSpec, quant: QuantSpec, views: tuple[RequestView, ...],
    deps: str, store: str | None, long_store: str | None, attn_topk: str | None, q: int,
    stage_of: Callable[[int], int], heads: int, dcp_heads: int, logical_heads: int, latent_dim: int,
    decode_dcp: bool, paired_sfa_mode: bool, pcp_factor: int, tp_gather: int, dp_width: int,
    cohort_dec_views: tuple[RequestView, ...], peer_dec_rows: Sequence[int] | None, local_dp_pos: int,
    q_local: str, rotary_local: str, q_dcp: str, rotary_dcp: str,
    head_contract: HeadPadding | None, selected: Selection | None,
    paged: Selection | None, mixed_quant: Selection | None = None, machine: Hardware | None = None,
    physical_rank: int | None = None,
) -> tuple[str | None, str | None, str | None, JsonObject | None, str | None, list[str]]:
    sparse_offload = (select(runtime.kernels.get("lowerings", {}), "sparse_kv_offload")
                      if runtime else None)
    offload_budget = SparseOffloadConfig(declared_field(model.metadata, "sparse_kv_offload").value_or(JsonNull.NULL))
    offload_info = None
    if sparse_offload is not None and plan.index in offload_budget.shape("offload_layers"):
        prefill_views = tuple(view for view in views if view.phase == "prefill")
        decode_views = tuple(view for view in views if view.phase == "decode")
        if prefill_views and offload_budget.record("options").flag("layerwise_kv_offload"):
            sparse_offload.module.lower_prefill_offload(
                b, plan=plan, views=prefill_views, store_id=store, budget=offload_budget)
        if decode_views:
            lower_decode_offload: _DecodeOffload = sparse_offload.module.lower_decode_offload
            store, attn_topk, offload_info = lower_decode_offload(
                b, plan=plan, views=decode_views, store_id=store, topk_id=attn_topk,
                budget=offload_budget, parallel=parallel, physical_rank=physical_rank,
                fuse_copy_sfa_attention=True)
            if plan.cache_kind == "dense":
                long_store = store
    outputs: list[str] = []
    metadata_ready: str | None = None
    metadata_source = (select(runtime.kernels.get("lowerings", {}), "sparse_mla_metadata")
                       if runtime else None)
    if metadata_source:
        lower_metadata: _LowerMetadata = metadata_source.module.lower
        metadata_ready = lower_metadata(
            b, views=views, plan=plan, parallel=parallel, quant=quant,
            deps=(attn_topk or deps,), padded_tokens=q, stage_of=stage_of,
            **metadata_source.options)
    if mixed_quant is not None and metadata_ready is not None:
        representations = tuple(
            CacheRepresentation(
                region, DTypeCode(fmt.dtype),
                group_size=Slot.of(fmt.group_size), packed_elements=Slot.of(fmt.packed_elements),
                scale_dtype=Slot.of(DTypeCode(fmt.scale_dtype)) if fmt.group_size else EMPTY_SLOT,
                suffix_elements=Slot.of(fmt.suffix_elements),
                suffix_dtype=Slot.of(DTypeCode(fmt.suffix_dtype)) if fmt.suffix_elements else EMPTY_SLOT,
            )
            for region in ("window", "compressed_kv") for fmt in (cache_format(model, region),)
        )
        cache_inputs = tuple(
            TensorGeometry(
                PortName(role), dtype=Slot.of(DTypeCode(cache_format(model, region).dtype)),
                shape=Slot.of((rows, plan.num_kv_heads, plan.cache_row_elements)),
                producer=Slot.of(NodeId(producer)) if producer is not None else EMPTY_SLOT,
            )
            for role, region, rows, producer in (
                ("ori_kv", "window", sum(min(plan.window, view.kv_len) for view in views), store),
                ("cmp_kv", "compressed_kv",
                 sum(completed_rows(view.kv_len, max(1, plan.compress_ratio)) for view in views), long_store),
            )
            if role == "ori_kv" or plan.compress_ratio > 0
        )
        if attn_topk is not None:
            cache_inputs += (TensorGeometry(
                PortName("cmp_sparse_indices"), dtype=Slot.of(DTypeCode.INT32),
                shape=Slot.of((sum(view.q_len for view in views), plan.num_kv_heads, plan.index_topk)),
                producer=Slot.of(NodeId(attn_topk)),
            ),)
        metadata_index = next(index for index, op in enumerate(b.ops) if op.op_id == metadata_ready)
        metadata_op = b.ops[metadata_index]
        b.ops[metadata_index] = replace(
            metadata_op, ports=replace(metadata_op.ports, tensor_inputs=cache_inputs),
            execution=replace(metadata_op.execution, attention=replace(
                metadata_op.execution.attention, cache_representations=representations,
            )),
        )
    if selected:
        sel_heads = dcp_heads if decode_dcp else heads
        sel_views = (cohort_dec_views if (decode_dcp and dp_width > 1 and cohort_dec_views)
                     else views)
        lower_attention: _LowerAttention = selected.module.lower_attention
        sel_out = lower_attention(
            b, views=sel_views, plan=plan, heads=sel_heads, runtime=runtime,
            query=q_dcp if decode_dcp else q_local,
            rotary=rotary_dcp if decode_dcp else rotary_local, store=store,
            **({"head_contract": head_contract,
                "padded_tokens": sum(v.q_len for v in sel_views) if dp_width > 1 else q}
               if paged else {}),
            **selected.options)
        if decode_dcp and not paired_sfa_mode:
            ops: list[OpSpec] = b.ops
            requests: tuple[str, ...] = _cache_builder_context(b)["requests"]
            sel_out = emit_dcp_output_exchange_combine(
                ops, prefix=prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode, deps=(sel_out,),
                rows=max(1, q), local_heads=logical_heads, v_dim=latent_dim,
                act_dtype=model.activation_dtype, pcp_factor=pcp_factor,
                tp_gather=tp_gather, dp_width=dp_width,
                peer_rows=(peer_dec_rows if dp_width > 1 else None),
                local_dp_pos=local_dp_pos)
        outputs.append(sel_out)
    return store, long_store, attn_topk, offload_info, metadata_ready, outputs


def _emit_v41_pcp_c2_pool_stage(
    b: Builder, *, views: tuple[RequestView, ...], deps: str, valid: int, parallel: ParallelSpec,
    runtime: Software | None, plan: LayerPlan, width: int, expansion: int, hidden: int,
    act_dtype: str, act_bytes: float, local_comp_rows: int, common_peer_rows: int, global_token_rows: int,
) -> tuple[str, str | None]:
    """Emit FP32 C2 projection, PCP ring tail gather, ``_pool_kernel``, and ring write."""
    from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
        CAST_VECTOR_OPS_PER_ELEMENT,
        COMPRESSION_FP32_RECIPE,
        FP32_BYTES,
        KV_SCORE_PAIR_STREAMS,
    )
    from mindie_agent.sim.prediction.graph import GraphPolicy
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common = _cache_builder_context(b)
    ratio = max(1, plan.compress_ratio)
    proj_tokens = valid
    input_cast = b.add(vector_op(
        op_id=f"{prefix}.compress_input_cast", deps=(deps,), elements=proj_tokens * hidden,
        ops_per_element=CAST_VECTOR_OPS_PER_ELEMENT,
        family="cast", recipe="compress_input_cast", dtype="fp32", shape=Slot.of((proj_tokens, hidden)),
        read_bytes_override=Slot.of(proj_tokens * hidden * act_bytes),
        write_bytes_override=Slot.of(proj_tokens * hidden * FP32_BYTES),
        quant_contract=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)), input_dtype=Slot.of(DTypeCode(canonical_format(act_dtype))),
            output_format=Slot.of("fp32"), output_dtype=Slot.of(DTypeCode.FP32),
        ),
        **b.common,
    ))
    projection, gates = (
        b.add(gemm_op(
            op_id=f"{prefix}.{name}", deps=(input_cast,), m=proj_tokens, n=expansion * width, k=hidden,
            quant=b.quant, category=COMPRESSION_FP32_RECIPE, recipe=name, activation_dtype="fp32", output_dtype="fp32",
            quant_contract=OpQuantContract(compute_format=Slot.of("fp32")), **b.common,
        ))
        for name in ("compress_values", "compress_gates")
    )
    actual_scope = (
        GraphPolicy().select(views, runtime)[1] if runtime is not None else "none"
    )
    full_capture = actual_scope == "full"
    ring_gather_id = emit_v41_pcp_c2_ring_gather(
        ops, prefix=prefix, stage=common["stage"],
        layer=plan.index, requests=common["requests"],
        mode=common["phase"], deps=(projection, gates), views=views,
        pcp=parallel.pcp, compressor_width=expansion,
        head_dim=width, min_send_rows=(common_peer_rows if full_capture else 0))
    expected_gather_id = f"{prefix}.pcp_c2_ring_tail_gather"
    has_gather = ring_gather_id == expected_gather_id
    pool_deps = (projection, gates, ring_gather_id) if has_gather else (projection, gates)
    pool_read_bytes = (
        local_comp_rows * ratio * KV_SCORE_PAIR_STREAMS * expansion * width * FP32_BYTES
        if local_comp_rows > 0 else 0
    )
    pool_write_bytes = (valid + local_comp_rows) * width * act_bytes
    pool = CompressionPoolParams(local_comp_rows, ratio, width, expansion, valid)
    pool_vec_ops = pool.arithmetic()
    pooled = b.add(vector_op(
        op_id=f"{prefix}.compress_pool", deps=pool_deps, elements=valid * width, ops_per_element=0,
        family="elementwise", recipe="compress_pool", dtype=act_dtype,
        shape=Slot.of((valid, width)), vector_ops_override=Slot.of(pool_vec_ops),
        read_bytes_override=Slot.of(pool_read_bytes),
        write_bytes_override=Slot.of(pool_write_bytes),
        quant_contract=OpQuantContract(state_dtype=Slot.of(DTypeCode.FP32)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(valid_store_rows=Slot.of(local_comp_rows), compress_ratio=Slot.of(ratio)),
            kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool))),
            token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(valid)),
            lowering=OpLoweringContract(
                kernel=Slot.of(SymbolName("_pool_kernel")),
                native_kinds=(SymbolName("ZerosLike"), SymbolName("_pool_kernel")),
            ),
        ),
        **b.common,
    ))
    ring_write_dep = (
        emit_v41_pcp_c2_ring_write(
            ops, prefix=prefix, stage=common["stage"],
            layer=plan.index, requests=common["requests"],
            mode=common["phase"], deps=(ring_gather_id, pooled),
            views=views, compressor_width=expansion, head_dim=width,
            num_ring_rows=(global_token_rows if full_capture else 0))
        if has_gather else None
    )
    return pooled, ring_write_dep


def _produce_v41_pcp_long_cache(
    b: Builder, views: tuple[RequestView, ...], deps: str, valid: int, q: int,
    parallel: ParallelSpec, native_cache_epilogs: bool, runtime: Software | None,
    *, arch: str = "",
) -> tuple[str | None, str]:
    """Exact ``dsa_v41_cp.py:662-743`` pre-pool C2 ring gather -> pool -> latent gather -> store."""
    from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
        COMPRESSION_RECIPE,
        FP32_BYTES,
        NORM_VECTOR_OPS_PER_ELEMENT,
        ROPE_TRIG_TABLES,
        ROTARY_VECTOR_OPS_PER_ELEMENT,
    )
    plan: LayerPlan = b.plan
    model: ModelSpec = b.model
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common = _cache_builder_context(b)
    ratio = max(1, plan.compress_ratio)
    width = plan.head_dim
    expansion, hidden = plan.compressor_width, model.hidden_size
    act_dtype = model.activation_dtype
    act_bytes = dtype_bytes(act_dtype)
    local_comp_rows = sum(owned_completed_rows(view, ratio) for view in views)
    global_comp_rows = sum(
        completed_rows(
            view.context + (view.global_q_len or view.q_len if view.phase == "prefill" else view.q_len),
            ratio,
        ) - completed_rows(view.context, ratio)
        for view in views
    )
    global_comp_rows = max(global_comp_rows, local_comp_rows)
    common_peer_rows, global_token_rows = pcp_uniform_peer_rows(
        views, parallel.pcp, local_rows=valid,
    )
    pooled: str
    if ratio == 2:
        pooled, ring_write_dep = _emit_v41_pcp_c2_pool_stage(
            b, views=views, deps=deps, valid=valid, parallel=parallel,
            runtime=runtime, plan=plan, width=width, expansion=expansion,
            hidden=hidden, act_dtype=act_dtype, act_bytes=act_bytes,
            local_comp_rows=local_comp_rows, common_peer_rows=common_peer_rows,
            global_token_rows=global_token_rows,
        )
    else:
        pooled = b.add(gemm_op(
            op_id=f"{prefix}.compress_values", deps=(deps,), m=q, n=expansion * width, k=hidden,
            quant=b.quant, category=COMPRESSION_RECIPE, recipe="compress_values", **b.common,
        ))
        ring_write_dep = None
    norm_rows = valid if ratio == 2 else local_comp_rows
    local_latent: str = (
        b.add(vector_op(
            op_id=f"{prefix}.compress_norm", deps=(pooled,), elements=norm_rows * width,
            ops_per_element=NORM_VECTOR_OPS_PER_ELEMENT, family="rmsnorm", recipe="compress_norm", dtype=act_dtype,
            shape=Slot.of((norm_rows, width)),
            read_bytes_override=Slot.of(norm_rows * width * act_bytes
                                + width * dtype_bytes(plan.compressor_norm_dtype)),
            write_bytes_override=Slot.of(norm_rows * width * act_bytes),
            quant_contract=OpQuantContract(norm_weight_dtype=Slot.of(DTypeCode(canonical_format(plan.compressor_norm_dtype)))),
            execution=OpExecutionContract(pointwise=OpPointwiseContract(
                reduction_width=Slot.of(width), norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
            )),
            **b.common,
        ))
        if norm_rows > 0 else pooled
    )
    # Upstream ``dsa_v41_cp.py:656-660,742`` pads token-aligned latent rows to
    # ``local_num_tokens_after_padding`` across PCP ranks, AllGathers, then
    # restores ``hidden_restore_idx`` (``global_token_rows``).
    per_peer_latent = max(1, common_peer_rows)
    global_latent_rows = max(1, global_token_rows)
    latent_row_b = float(width) * act_bytes
    gathered = b.add(comm_op(
        op_id=f"{prefix}.pcp_compressed_kv_gather", deps=(local_latent,),
        link_bytes=float(per_peer_latent) * latent_row_b * float(parallel.pcp - 1),
        family="allgather", recipe="pcp_compressed_kv_gather", dtype=act_dtype,
        shape=(per_peer_latent * int(parallel.pcp), width),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
        execution=OpExecutionContract(lowering=OpLoweringContract(source=Slot.of(DeclarationSource(
            name="pcp_compressed_kv_gather", path=_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP.relative_path,
        )))),
        **b.common,
    ))
    restored_latent = emit_pcp_restore_unpermute(
        ops, prefix=prefix, name="pcp_compressed_kv_restore",
        stage=common["stage"], layer=plan.index,
        requests=common["requests"], mode=common["phase"],
        dep=gathered, global_rows=global_latent_rows,
        row_bytes=latent_row_b, dtype=act_dtype)
    rotated = restored_latent
    partial_rotary = (
        select(runtime.kernels["lowerings"], "v41_rotary")
        if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
        else None
    )
    if plan.mla_do_rope and (ratio == 2 or global_comp_rows > 0):
        rope_dim = plan.qk_rope_head_dim
        rotary_rows = global_latent_rows if ratio == 2 else global_comp_rows
        if partial_rotary is not None:
            rotated = partial_rotary.module.declare(
                b, name="compress_rotary", deps=(restored_latent,), tokens=rotary_rows,
                heads=1, head_dim=width, rotary_width=rope_dim,
            )
        else:
            rotated = b.add(vector_op(
                op_id=f"{prefix}.compress_rotary", deps=(restored_latent,), elements=rotary_rows * rope_dim,
                ops_per_element=ROTARY_VECTOR_OPS_PER_ELEMENT, family="rotary", recipe="compress_rotary", dtype=act_dtype,
                shape=Slot.of((rotary_rows, width)),
                read_bytes_override=Slot.of(rotary_rows * (
                    rope_dim * act_bytes + rope_dim * FP32_BYTES * ROPE_TRIG_TABLES)),
                write_bytes_override=Slot.of(rotary_rows * rope_dim * act_bytes),
                **b.common,
            ))
    if global_comp_rows <= 0:
        return None, restored_latent
    store_deps = (rotated, ring_write_dep) if ring_write_dep else (rotated,)
    long_store = representation_store(
        b, "compressed_store", store_deps, global_comp_rows,
        plan.cache_row_elements, "compressed_kv")
    if long_store is not None:
        compressed_fmt = cache_format(model, "compressed_kv")
        for position, item in enumerate(ops):
            if item.op_id == long_store:
                if (native_cache_epilogs and not compressed_fmt.group_size
                        and compressed_fmt.dtype in {"bf16", "fp16"}):
                    ops[position] = build_window_compressed_scatter(
                        item, rows=global_comp_rows, width=plan.cache_row_elements, arch=arch,
                    )
                else:
                    written = kv_cache_epilog(
                        item, compressed_fmt, "compressed_kv",
                        native=native_cache_epilogs, arch=arch)
                    ops[position] = native_cache_store(
                        written, native=native_cache_epilogs)
                long_store = ops[position].op_id
                break
    return long_store, restored_latent


def _produce_long_cache(
    b: Builder, store: str | None, stage_of: Callable[[int], int], views: tuple[RequestView, ...],
    deps: str, valid: int, q: int, native_fusion: bool, parallel: ParallelSpec, own_block: int,
    native_cache_epilogs: bool, pcp_prefill: bool, cache_ids: Mapping[int, str], cp: int,
    *, runtime: Software | None = None, is_v41: bool = False, layer_dcp: int = 1,
    store_rank_candidates: Sequence[int] | None = None, arch: str = "",
    shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[str | None, str | None]:
    plan: LayerPlan = b.plan
    model: ModelSpec = b.model
    long_store = store if plan.cache_kind == "dense" else None
    compressed_latent = None

    def owner(mapping: Mapping[int, str], layer: int, name: str, volume: float) -> str:
        if layer not in mapping:
            prefix: str = b.prefix
            raise ModelingError(f"producer_missing:{prefix}:{name}:{layer}")
        ready = mapping[layer]
        producer_stage = stage_of(layer)
        common = _cache_builder_context(b)
        if producer_stage != common["stage"]:
            transfer = f"{name}_transfer"
            ready = b.add(comm_op(
                op_id=f"{b.prefix}.{transfer}", deps=(ready,), link_bytes=volume,
                family="cache_transfer", recipe=transfer, shape=(math.ceil(volume),),
                dtype=model.activation_dtype, sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("pp")), source_stage=Slot.of(producer_stage),
                    destination_stage=Slot.of(common["stage"]),
                ),
                **b.common,
            ))
        return ready

    ratio = max(1, plan.compress_ratio)
    if plan.cache_kind == "window_compressed" and plan.compress_ratio:
        compressed_rows = [owned_completed_rows(view, ratio) for view in views]
        if plan.owns_long_kv:
            if is_v41 and pcp_prefill and int(parallel.pcp) > 1:
                return _produce_v41_pcp_long_cache(
                    b, views, deps, valid, q, parallel, native_cache_epilogs, runtime, arch=arch)
            new_rows = sum(compressed_rows)
            partial_rotary = (
                select(runtime.kernels["lowerings"], "v41_rotary")
                if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
                else None
            )
            compression: tuple[str, str] = compressor(
                b, name="compress", source=deps, tokens=valid, padded_tokens=q,
                valid_rows=new_rows, width=plan.head_dim, plan=plan, model=model,
                return_latent=True, fused=native_fusion, arch=arch,
                shipping_available=shipping_available,
                tokens_by_view=[v.q_len for v in views],
                partial_rotary=partial_rotary)
            compressed_latent, rotated = compression
            storage_degrees = [
                min(store_dcp_degree(parallel, view.phase), max(1, int(layer_dcp)))
                for view in views
            ]
            store_row_count = (
                _store_rows(
                    [view.q_len for view in views], views, parallel, own_block,
                    rank_candidates=store_rank_candidates,
                    storage_degrees=storage_degrees, ratio=ratio,
                ) if new_rows else 0
            )
            long_store = representation_store(
                b, "compressed_store", (rotated,), store_row_count,
                plan.cache_row_elements, "compressed_kv")
            if long_store is not None:
                compressed_fmt = cache_format(model, "compressed_kv")
                ops: list[OpSpec] = b.ops
                for position, item in enumerate(ops):
                    if item.op_id == long_store:
                        if (native_cache_epilogs and not compressed_fmt.group_size
                                and compressed_fmt.dtype in {"bf16", "fp16"}):
                            ops[position] = build_window_compressed_scatter(
                                item, rows=store_row_count, width=plan.cache_row_elements, arch=arch,
                            )
                        else:
                            written = kv_cache_epilog(
                                item, compressed_fmt, "compressed_kv",
                                native=native_cache_epilogs, arch=arch)
                            ops[position] = native_cache_store(
                                written, native=native_cache_epilogs)
                        long_store = ops[position].op_id
                        break
            if pcp_prefill:
                global_comp_rows = sum(
                    completed_rows(view.context + (view.global_q_len or view.q_len), ratio)
                    - completed_rows(view.context, ratio)
                    for view in views if view.phase == "prefill")
                if global_comp_rows > 0:
                    comp_fmt = cache_format(model, "compressed_kv")
                    comp_row_bytes = packed_region_row_bytes(
                        model, "compressed_kv", plan.cache_row_elements)
                    volume = global_comp_rows * comp_row_bytes * (parallel.pcp - 1) / parallel.pcp
                    long_store = b.add(comm_op(
                        op_id=f"{b.prefix}.pcp_compressed_kv_gather",
                        deps=(long_store,) if long_store is not None else (),
                        link_bytes=volume, family="allgather", recipe="pcp_compressed_kv_gather",
                        shape=(math.ceil(volume),), dtype=comp_fmt.dtype,
                        sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
                        **b.common,
                    ))
                    ops = b.ops
                    prefix: str = b.prefix
                    common = _cache_builder_context(b)
                    long_store = emit_pcp_restore_unpermute(
                        ops, prefix=prefix, name="pcp_compressed_kv_restore",
                        stage=common["stage"], layer=plan.index,
                        requests=common["requests"], mode=common["phase"],
                        dep=long_store, global_rows=global_comp_rows,
                        row_bytes=comp_row_bytes, dtype=comp_fmt.dtype)
        else:
            rows = sum(completed_rows(view.kv_len, ratio) for view in views)
            long_store = owner(cache_ids, plan.kv_owner_layer_id, "compressed_cache",
                               rows * packed_region_row_bytes(
                                   model, "compressed_kv", plan.cache_row_elements) / max(1, cp))
    return long_store, compressed_latent
