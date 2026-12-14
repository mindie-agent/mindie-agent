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
from mindie_agent.contracts.abi_registry.symbols import CANN_ARCH22_BINARY_SUPPORT
from mindie_agent.sim.catalog.attention_common import store_dcp_degree
from mindie_agent.sim.catalog.cache import completed_rows, packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AffinePortRealization,
    AffinePortReference,
    BitAffineLayout,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.cache_representation import store as representation_store
from mindie_agent.sim.prediction.frontend import paged_mla_membase_builders, sparse_offload_builders
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_output_exchange_combine_logical,
    emit_pcp_restore_unpermute_logical,
    emit_sfa_prefill_kv_gather_logical,
    emit_v41_pcp_c2_ring_gather_logical,
    emit_v41_pcp_c2_ring_write_logical,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    COMPRESSION_RECIPE,
    build_compress_rotary_logical,
    build_v41_pcp_c2_pool_node_logical,
    build_v41_pcp_c2_proj_nodes_logical,
    compressor_logical,
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    kv_cache_epilog_logical,
    native_cache_store_logical,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    attach_dcp_exchange_wire_bytes_logical,
    with_collective_wire_bytes_logical,
)
from mindie_agent.sim.prediction.frontend.mla_projection_builders import _store_rows
from mindie_agent.sim.prediction.frontend.mla_view_geometry import owned_completed_rows
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    build_window_compressed_scatter_logical,
    parse_bridge_phase,
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.frontend.sparse_offload_memory import SparseOffloadConfig
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_wire import is_wire_null, plain_json_value, wire_integer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.prediction.frontend.mla_head_builders import (
        HeadPadding,
        LogicalMlaBuilder,
    )
    from mindie_agent.sim.prediction.frontend.paged_mla_source_contract import _Dispatch
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.case import Software, SparseKvOffloadBudgetSpec
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _LowerMetadataLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
            model: ModelSpec, views: Sequence[RequestView], plan: LayerPlan,
            parallel: ParallelSpec, quant: QuantSpec, deps: Sequence[str | None],
            padded_tokens: int, stage_of: Callable[[int], int], **options: JsonValue,
        ) -> tuple[tuple[LogicalOpNode, ...], str] | None: ...

    class _LowerAttentionLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, model: ModelSpec, quant: QuantSpec,
            views: tuple[RequestView, ...], plan: LayerPlan, heads: int,
            runtime: Software | None, query: str, rotary: str, store: str | None,
            **options: JsonValue | HeadPadding | None,
        ) -> tuple[tuple[LogicalOpNode, ...], str]: ...

    class _DeclareRotaryLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, dtype: str, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int,
        ) -> LogicalOpNode: ...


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


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def paired_mla_pool_writer_logical(node: LogicalOpNode) -> bool:
    """True when ``node`` is a decode MLA KV-cache writer consuming ``.kv_a``."""
    shape = node_primary_shape(node)
    cache_kind = node.execution.attention.cache_kind.value_or("latent")
    return (
        node.role == "decode"
        and node.semantic_kind in {"cache_store", "kv_compress_epilog"}
        and cache_kind in {"latent", "mla", "none"}
        and bool(shape) and shape[0] > 0
        and any(dep.endswith(".kv_a") for dep in node.data_deps)
    )


def paired_mla_pool_operands_logical(
    node: LogicalOpNode, abi: CacheStateABI, *, arch: str, flat_slab: bool, version: int,
) -> tuple[LogicalOpNode, ...]:
    """Bind the writer and the three formal cache reads to the same physical pool in pure SSA."""
    writer = paired_mla_pool_writer_logical(node)
    kernels = node.execution.kernels.value_or(KernelExecutionDeclarations())
    if not (writer or kernels.paired_float_sfa.value_or(False)) or not abi.kv_pool_num_blocks.value_or(0):
        return (node,)
    backing, key, rotary = _paired_mla_cache_layouts(abi)
    if not rotary.present:
        return (node,)
    backing_id = node.op_id + ".pool"
    extent = (backing.alloc_bits // backing.elem_bits,)
    writers = tuple(dep for dep in node.data_deps if dep.endswith(".kv_store"))
    pool = LogicalOpNode(
        op_id=backing_id, semantic_kind="barrier", layer_idx=node.layer_idx, role=node.role,
        logical_inputs=(), logical_outputs=(TensorSpec("pool", extent, backing.dtype, 0),),
        data_deps=writers, control_deps=writers, quant_role="barrier",
        ports=OpPortContract(
            alias_of=Slot.of(NodeId(backing.alloc_id)),
            control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in writers)),
            tensor_outputs=(TensorGeometry(
                PortName("pool"), Slot.of(backing.dtype), Slot.of(extent),
                data_version=Slot.of(version),
            ),),
        ),
        execution=OpExecutionContract(), capture=node.capture, sharding=node.sharding,
        provenance=node.provenance, stage=node.stage, requests=node.requests, stream=node.stream,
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
    bound = node
    if writer:
        bound = replace(
            bound, execution=replace(
                bound.execution, lowering=replace(
                    bound.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.KvRmsNormRopeCacheV2)),
                ),
            ),
        )
    return pool, replace(
        bound, data_deps=(*bound.data_deps, backing_id),
        ports=replace(
            bound.ports, affine_realizations=(*bound.ports.affine_realizations, *bindings),
            input_bindings=Slot.of((*bound.ports.input_bindings.value_or(()),
                                   PortBindingRecord(NodeId(backing_id), PortName("pool")))),
        ),
    )


def _apply_mla_dcp_prefill_kv_gather(
    b: LogicalMlaBuilder, *, prefix: str, stage: int, plan: LayerPlan, model: ModelSpec,
    views: tuple[RequestView, ...], mode: str, store: str | None, long_store: str | None,
    sfa_replicated_prefill_path: bool, is_sparse: bool, layer_dcp: int, has_prefill: bool,
    cp_interleave_size: int,
    dcp_cohort_views_by_member: Sequence[Sequence[RequestView] | None] | None = None,
) -> tuple[str | None, str | None]:
    member_lists = tuple(dcp_cohort_views_by_member) if dcp_cohort_views_by_member else (views,)
    gather_rows, gather_name = 0, ""
    if sfa_replicated_prefill_path:
        gather_rows = max(
            (sum(int(view.kv_len) for view in (member_views or ())) for member_views in member_lists), default=0,
        )
        gather_name = "sfa_dcp_prefill_kv_gather"
    elif not is_sparse and layer_dcp > 1 and has_prefill:
        vblock = max(1, int(layer_dcp) * int(cp_interleave_size))
        gather_rows = max(
            (sum(math.ceil(int(view.context) / vblock) * int(cp_interleave_size) * int(layer_dcp)
                 for view in (member_views or ()) if view.phase == "prefill" and view.context > 0)
             for member_views in member_lists),
            default=0,
        )
        gather_name = "dcp_prefill_kv_gather"
    if gather_rows > 0:
        kv_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase=mode)
        requests: tuple[str, ...] = b.common["requests"]
        if TYPE_CHECKING:
            assert store is not None
        kv_row_b = packed_region_row_bytes(
            model, "mla_kv", plan.cache_row_elements, plan=Slot.of(plan) if plan is not None else EMPTY_SLOT, phase=mode,
        )
        gather_node = emit_sfa_prefill_kv_gather_logical(
            prefix=prefix, stage=stage, layer=plan.index, requests=requests, mode=mode,
            store_dep=store, prefill_context_rows=gather_rows,
            kv_row_bytes=kv_row_b,
            layer_dcp=layer_dcp, kv_dtype=kv_fmt.dtype, name=gather_name,
        )
        if gather_node is not None:
            wire_b = float(gather_rows) * float(kv_row_b) * float(layer_dcp - 1) / float(layer_dcp)
            store = b.add(with_collective_wire_bytes_logical(gather_node, wire_b))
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


def _offload_budget_config(
    budget: SparseKvOffloadBudgetSpec,
    *,
    arch_family: str,
) -> SparseOffloadConfig:
    """Project typed ``SparseKvOffloadBudgetSpec`` to ``SparseOffloadConfig`` for offload builders."""
    raw_opts = budget.options.value.to_wire_value() if budget.options.present else {}
    opts: JsonObject = raw_opts if isinstance(raw_opts, dict) else {}
    copy_sfa = CANN_ARCH22_BINARY_SUPPORT if arch_family.strip().upper() in {"A2", "A3"} else "analytical_model"
    raw: JsonObject = {
        "implementation": budget.implementation,
        "options": opts,
        "tp": budget.tp,
        "tp_groups": [list(group) for group in budget.tp_groups],
        "offload_layers": list(budget.offload_layers),
        "kv_row_bytes": budget.kv_row_bytes,
        "kv_row_bytes_by_layer": {str(e.layer_index): e.value for e in budget.kv_row_bytes_by_layer},
        "block_size": budget.block_size,
        "topk_buffer_size": budget.topk_buffer_size,
        "topk_buffer_rows": budget.topk_buffer_rows,
        "h2d_effective_bw_gbps": budget.h2d_effective_bw_gbps,
        "d2h_effective_bw_gbps": budget.d2h_effective_bw_gbps,
        "h2d_alpha_us": budget.h2d_alpha_us,
        "d2h_alpha_us": budget.d2h_alpha_us,
        "hardware_support": {"copy_sfa_attention": copy_sfa},
    }
    return SparseOffloadConfig(raw)


def _apply_mla_sparse_offload_and_selected(
    b: LogicalMlaBuilder, *, prefix: str, stage: int, mode: str, plan: LayerPlan, model: ModelSpec,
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
    lowerings = runtime.kernels.get("lowerings", {}) if runtime else {}
    sparse_offload = select(lowerings, "sparse_kv_offload")
    budget_slot = runtime.execution_overrides.sparse_kv_offload_budget if runtime is not None else EMPTY_SLOT
    offload_info = None
    common = b.common
    if sparse_offload is not None and budget_slot.present and plan.index in budget_slot.value.offload_layers:
        arch_family = machine.arch_family if machine is not None else runtime.stack_context.target_arch if runtime else "generic"
        offload_budget = _offload_budget_config(budget_slot.value, arch_family=arch_family)
        prefill_views = tuple(view for view in views if view.phase == "prefill")
        decode_views = tuple(view for view in views if view.phase == "decode")
        phase_b = parse_bridge_phase(common["phase"])
        if store is None:
            raise ModelingError("sparse_offload_cache_producer_required")
        if prefill_views and offload_budget.record("options").flag("layerwise_kv_offload"):
            pf_nodes, _ = sparse_offload_builders.lower_prefill_offload_logical(
                prefix=prefix, stage=common["stage"], layer=common["layer"],
                requests=common["requests"], phase=phase_b, kv_dtype=model.kv_dtype,
                plan=plan, views=prefill_views, store_id=store, budget=offload_budget)
            b.extend(pf_nodes)
        if decode_views:
            dec_nodes, fused_topk, store, attn_topk, offload_info = sparse_offload_builders.lower_decode_offload_logical(
                b.nodes, prefix=prefix, stage=common["stage"], layer=common["layer"],
                requests=common["requests"], phase=phase_b, kv_dtype=model.kv_dtype,
                plan=plan, views=decode_views, store_id=store, topk_id=attn_topk,
                budget=offload_budget, parallel=parallel, physical_rank=physical_rank,
                fuse_copy_sfa_attention=True)
            if fused_topk is not None:
                b.nodes[:] = [fused_topk if n.op_id == fused_topk.op_id else n for n in b.nodes]
            b.extend(dec_nodes)
            if plan.cache_kind == "dense":
                long_store = store
    outputs: list[str] = []
    metadata_ready: str | None = None
    metadata_source = select(lowerings, "sparse_mla_metadata")
    meta_result = None
    if metadata_source:
        lower_metadata: _LowerMetadataLogical = metadata_source.module.lower_logical
        meta_result = lower_metadata(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=common["phase"], model=model,
            views=views, plan=plan, parallel=parallel, quant=quant,
            deps=(attn_topk or deps,), padded_tokens=q, stage_of=stage_of,
            **metadata_source.options)
    elif (runtime is not None and mode == "decode" and selected is None and paged is None
          and mixed_quant is None and offload_info is None and not paired_sfa_mode and not decode_dcp
          and q == len(views) and store is not None and (plan.compress_ratio <= 1 or long_store is not None)):
        from mindie_agent.sim.prediction.frontend.sharedkv_decode import declare_metadata

        meta_result = declare_metadata(
            prefix=prefix, stage=stage, requests=common["requests"], runtime=runtime, plan=plan,
            model=model, views=views, heads=heads, parallel=parallel, stage_of=stage_of, indexed=bool(attn_topk),
        )
    if meta_result is not None:
        meta_nodes, metadata_ready = meta_result
        b.extend(meta_nodes)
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
        metadata_index = next(index for index, node in enumerate(b.nodes) if node.op_id == metadata_ready)
        metadata_node = b.nodes[metadata_index]
        b.nodes[metadata_index] = replace(
            metadata_node, ports=replace(metadata_node.ports, tensor_inputs=cache_inputs),
            execution=replace(metadata_node.execution, attention=replace(
                metadata_node.execution.attention, cache_representations=representations,
            )),
        )
    if selected:
        sel_heads = dcp_heads if decode_dcp else heads
        sel_views = (cohort_dec_views if (decode_dcp and dp_width > 1 and cohort_dec_views)
                     else views)
        if selected.module is paged_mla_membase_builders and runtime is not None and store is not None:
            raw_retained = selected.options.get("retained_kv_rows")
            raw_cap = selected.options.get("native_query_capacity")
            raw_disp = selected.options.get("dispatch")
            disp: _Dispatch = (
                raw_disp if type(raw_disp) is str
                else {key: plain_json_value(item) for key, item in raw_disp.items()}
                if isinstance(raw_disp, dict) else None
            )
            retained = 0 if raw_retained is None or is_wire_null(raw_retained) else wire_integer(raw_retained, "paged_mla_membase.retained_kv_rows")
            native_cap = None if raw_cap is None or is_wire_null(raw_cap) else wire_integer(raw_cap, "paged_mla_membase.native_query_capacity")
            sel_nodes, sel_out = paged_mla_membase_builders.lower_attention_logical(
                prefix=prefix, stage=common["stage"], layer=common["layer"], requests=common["requests"],
                phase=parse_bridge_phase(common["phase"]), model=model, quant=b.quant,
                views=sel_views, plan=plan, heads=sel_heads, runtime=runtime,
                query=q_dcp if decode_dcp else q_local, rotary=rotary_dcp if decode_dcp else rotary_local, store=store,
                head_contract=head_contract if paged else None,
                padded_tokens=(sum(v.q_len for v in sel_views) if dp_width > 1 else q) if paged else None,
                dispatch=disp, retained_kv_rows=retained, native_query_capacity=native_cap,
            )
        else:
            lower_attention: _LowerAttentionLogical = selected.module.lower_attention_logical
            sel_nodes, sel_out = lower_attention(
                prefix=prefix, stage=common["stage"], layer=common["layer"], requests=common["requests"],
                phase=parse_bridge_phase(common["phase"]), model=model, quant=b.quant,
                views=sel_views, plan=plan, heads=sel_heads, runtime=runtime,
                query=q_dcp if decode_dcp else q_local,
                rotary=rotary_dcp if decode_dcp else rotary_local, store=store,
                **({"head_contract": head_contract,
                    "padded_tokens": sum(v.q_len for v in sel_views) if dp_width > 1 else q}
                   if paged else {}),
                **selected.options)
        b.extend(sel_nodes)
        if decode_dcp and not paired_sfa_mode:
            requests: tuple[str, ...] = common["requests"]
            dcp_nodes, sel_out = emit_dcp_output_exchange_combine_logical(
                prefix=prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode, deps=(sel_out,),
                rows=max(1, q), local_heads=logical_heads, v_dim=latent_dim,
                act_dtype=model.activation_dtype, pcp_factor=pcp_factor,
                tp_gather=tp_gather, dp_width=dp_width,
                peer_rows=(peer_dec_rows if dp_width > 1 else None),
                local_dp_pos=local_dp_pos, prior_nodes=b.nodes)
            b.extend(attach_dcp_exchange_wire_bytes_logical(
                dcp_nodes, rows=max(1, q), local_heads=logical_heads, v_dim=latent_dim,
                act_dtype=model.activation_dtype, pcp_factor=pcp_factor,
                tp_gather=tp_gather, dp_width=dp_width,
                peer_rows=(peer_dec_rows if dp_width > 1 else None),
                local_dp_pos=local_dp_pos,
            ))
        outputs.append(sel_out)
    return store, long_store, attn_topk, offload_info, metadata_ready, outputs


def _apply_compressed_store_epilog_logical(
    node: LogicalOpNode, *, compressed_fmt: CacheFormat, rows: int, width: int,
    native_cache_epilogs: bool, arch: str,
) -> LogicalOpNode:
    if native_cache_epilogs and not compressed_fmt.group_size and compressed_fmt.dtype in {"bf16", "fp16"}:
        return build_window_compressed_scatter_logical(node, rows=rows, width=width, arch=arch)
    written = kv_cache_epilog_logical(node, compressed_fmt, "compressed_kv", native=native_cache_epilogs, arch=arch)
    return native_cache_store_logical(written, native=native_cache_epilogs)


def _apply_compressed_store_epilog_in_place(
    nodes: list[LogicalOpNode], store_id: str | None, *, model: ModelSpec, rows: int, width: int,
    native_cache_epilogs: bool, arch: str,
) -> str | None:
    if store_id is None:
        return None
    compressed_fmt = cache_format(model, "compressed_kv")
    for pos, node in enumerate(nodes):
        if node.op_id != store_id:
            continue
        updated = _apply_compressed_store_epilog_logical(
            node, compressed_fmt=compressed_fmt, rows=rows, width=width,
            native_cache_epilogs=native_cache_epilogs, arch=arch,
        )
        nodes[pos] = updated
        return updated.op_id
    return store_id


def _ssa(prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase) -> LogicalGraphBuilder:
    return LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=common["stage"], requests=common["requests"],
    )


def _emit_v41_pcp_c2_pool_stage(
    b: LogicalMlaBuilder, *, views: tuple[RequestView, ...], deps: str, valid: int, parallel: ParallelSpec,
    runtime: Software | None, plan: LayerPlan, width: int, expansion: int, hidden: int,
    act_dtype: str, local_comp_rows: int, common_peer_rows: int, global_token_rows: int,
) -> tuple[str, str | None]:
    """Emit FP32 C2 projection, PCP ring tail gather, ``_pool_kernel``, and ring write in SSA."""
    from mindie_agent.sim.prediction.graph import GraphPolicy
    prefix, common = b.prefix, b.common
    phase, ratio = parse_bridge_phase(common["phase"]), max(1, plan.compress_ratio)
    cast_n, val_n, gate_n = build_v41_pcp_c2_proj_nodes_logical(
        prefix, common, plan.index, phase,
        deps=deps, quant=b.quant, proj_tokens=valid, hidden=hidden, expansion=expansion, width=width, act_dtype=act_dtype,
    )
    b.add(cast_n)
    projection = b.add(val_n)
    gates = b.add(gate_n)
    full_capture = (GraphPolicy().select(views, runtime)[1] if runtime is not None else "none") == "full"
    ring_gather_node = emit_v41_pcp_c2_ring_gather_logical(
        prefix=prefix, stage=common["stage"], layer=plan.index, requests=common["requests"],
        mode=common["phase"], deps=(projection, gates), views=views,
        pcp=parallel.pcp, compressor_width=expansion, head_dim=width,
        min_send_rows=(common_peer_rows if full_capture else 0),
    )
    if ring_gather_node is not None:
        row_elems = 2 * max(1, int(expansion)) * max(1, int(width))
        ring_wire = float(ring_gather_node.sharding.pcp_c2_send_rows.value * row_elems * 4) * float(parallel.pcp - 1)
        ring_gather_id = b.add(with_collective_wire_bytes_logical(ring_gather_node, ring_wire))
    else:
        ring_gather_id = ""
    has_gather = ring_gather_id == f"{prefix}.pcp_c2_ring_tail_gather"
    pool_deps = (projection, gates, ring_gather_id) if has_gather else (projection, gates)
    pool_node = build_v41_pcp_c2_pool_node_logical(
        prefix, common, plan.index, phase, pool_deps=pool_deps, valid=valid, width=width,
        expansion=expansion, ratio=ratio, local_comp_rows=local_comp_rows, act_dtype=act_dtype,
    )
    pooled = b.add(pool_node)
    ring_write_dep: str | None = None
    if has_gather:
        rw_node = emit_v41_pcp_c2_ring_write_logical(
            prefix=prefix, stage=common["stage"], layer=plan.index, requests=common["requests"],
            mode=common["phase"], deps=(ring_gather_id, pooled), views=views,
            compressor_width=expansion, head_dim=width, num_ring_rows=(global_token_rows if full_capture else 0),
        )
        ring_write_dep = b.add(rw_node) if rw_node is not None else None
    return pooled, ring_write_dep


def _build_v41_pcp_values_norm_gather_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    deps: str, pooled_id: str | None, quant: QuantSpec, model: ModelSpec, plan: LayerPlan,
    q: int, norm_rows: int, width: int, expansion: int, hidden: int, per_peer_latent: int, pcp: int,
) -> tuple[LogicalOpNode, ...]:
    act_dtype = model.activation_dtype
    act_dt = parse_dtype_code(canonical_format(act_dtype))
    ssa = _ssa(prefix, common, layer, phase)
    patches: dict[str, tuple[OpQuantContract | None, OpExecutionContract | None]] = {}
    if pooled_id is None:
        mm_act, mm_w, mm_out, mm_comp, mm_q, mm_e = resolve_quant_matmul_contracts_logical(
            quant, COMPRESSION_RECIPE, q, expansion * width, hidden,
        )
        v_out = ssa.matmul(
            ssa.input("x", (q, hidden), mm_act, producer=NodeId(deps)), weight_shape=(expansion * width, hidden),
            transpose_b=True, output_dtype=Slot.of(mm_out), weight_dtype=Slot.of(mm_w),
            compute_dtype=Slot.of(mm_comp), name="compress_values",
        )
        patches[v_out.producer] = (mm_q, mm_e)
        cur_id = v_out.producer
    else:
        cur_id = pooled_id
    if norm_rows > 0:
        (n_out,) = ssa.native_vector(
            ((PortName("x"), ssa.input("x", (norm_rows, width), act_dt, producer=NodeId(cur_id))),),
            family=OpFamilyId("rmsnorm"), output_dtype=Slot.of(act_dt),
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName("norm"), Slot.of(act_dt), Slot.of((norm_rows, width))),
            ))),
            name="compress_norm",
        )
        fmt = Slot.of(op_enums.parse_numeric_format(act_dtype))
        patches[n_out.producer] = (
            OpQuantContract(
                input_format=fmt, output_format=fmt,
                norm_weight_dtype=Slot.of(DTypeCode(canonical_format(plan.compressor_norm_dtype))),
            ),
            OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rmsnorm"))),
                pointwise=OpPointwiseContract(
                    norm_type=Slot.of("rmsnorm"), reduction_width=Slot.of(width),
                    norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
                ),
            ),
        )
        cur_id = n_out.producer
    g_out = ssa.collective(
        ssa.input("x", (per_peer_latent, width), act_dt, producer=NodeId(cur_id)),
        kind="allgather", axis="pcp", group_size=pcp, dim=0, name="pcp_compressed_kv_gather",
    )
    patches[g_out.producer] = (
        None,
        OpExecutionContract(lowering=OpLoweringContract(source=Slot.of(DeclarationSource(
            name="pcp_compressed_kv_gather", path=_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP.relative_path,
        )))),
    )
    out_nodes: list[LogicalOpNode] = []
    for n in ssa.emit_logical_nodes():
        patch = patches.get(n.op_id)
        if patch is not None:
            p_q, p_e = patch
            n = replace(n, quant=p_q if p_q is not None else n.quant, execution=p_e if p_e is not None else n.execution)
        out_nodes.append(n)
    return tuple(out_nodes)


def _build_cache_transfer_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    transfer_name: str, dep: str, volume: float, act_dtype: str, producer_stage: int,
) -> LogicalOpNode:
    dt, shape, nbytes = parse_dtype_code(canonical_format(act_dtype)), (math.ceil(volume),), round(volume)
    return LogicalOpNode(
        op_id=f"{prefix}.{transfer_name}", semantic_kind="cache_transfer", layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(TensorSpec("x", shape, dt, nbytes),), logical_outputs=(TensorSpec("output", shape, dt, nbytes),),
        data_deps=(dep,), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
            source_stage=Slot.of(producer_stage), destination_stage=Slot.of(common["stage"]),
            wire_bytes=Slot.of(float(max(0.0, volume))),
        ),
        stage=common["stage"], requests=common["requests"],
    )


def _build_pcp_byte_gather_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    dep: str | None, volume: float, pcp: int, dtype: str,
) -> LogicalOpNode:
    dt, shape, nbytes = parse_dtype_code(canonical_format(dtype)), (math.ceil(volume),), round(volume)
    return LogicalOpNode(
        op_id=f"{prefix}.pcp_compressed_kv_gather", semantic_kind="allgather", layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(TensorSpec("x", shape, dt, nbytes),), logical_outputs=(TensorSpec("output", shape, dt, nbytes),),
        data_deps=(dep,) if dep is not None else (), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pcp")), comm_axis=Slot.of(AxisName("pcp")),
            collective=Slot.of("allgather"), comm_group_size=Slot.of(pcp),
            wire_bytes=Slot.of(float(max(0.0, volume))),
        ),
        stage=common["stage"], requests=common["requests"],
    )


def _produce_v41_pcp_long_cache(
    b: LogicalMlaBuilder, views: tuple[RequestView, ...], deps: str, valid: int, q: int,
    parallel: ParallelSpec, native_cache_epilogs: bool, runtime: Software | None, *, arch: str = "",
) -> tuple[str | None, str]:
    """Exact ``dsa_v41_cp.py:662-743`` pre-pool C2 ring gather -> pool -> latent gather -> store."""
    plan, model, prefix, common = b.plan, b.model, b.prefix, b.common
    phase, ratio, width = parse_bridge_phase(common["phase"]), max(1, plan.compress_ratio), plan.head_dim
    expansion, hidden = plan.compressor_width, model.hidden_size
    act_dtype, act_bytes = model.activation_dtype, dtype_bytes(model.activation_dtype)
    local_comp_rows = sum(owned_completed_rows(view, ratio) for view in views)
    global_comp_rows = max(
        sum(completed_rows(view.context + (view.global_q_len or view.q_len if view.phase == "prefill" else view.q_len), ratio)
            - completed_rows(view.context, ratio) for view in views),
        local_comp_rows,
    )
    common_peer_rows, global_token_rows = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=valid)
    pooled_id, ring_write_dep = (
        _emit_v41_pcp_c2_pool_stage(
            b, views=views, deps=deps, valid=valid, parallel=parallel, runtime=runtime, plan=plan,
            width=width, expansion=expansion, hidden=hidden, act_dtype=act_dtype,
            local_comp_rows=local_comp_rows, common_peer_rows=common_peer_rows, global_token_rows=global_token_rows,
        )
        if ratio == 2 else (None, None)
    )
    norm_rows = valid if ratio == 2 else local_comp_rows
    per_peer_latent, global_latent_rows = max(1, common_peer_rows), max(1, global_token_rows)
    tail_nodes = _build_v41_pcp_values_norm_gather_logical(
        prefix, common, plan.index, phase, deps=deps, pooled_id=pooled_id, quant=b.quant, model=model, plan=plan,
        q=q, norm_rows=norm_rows, width=width, expansion=expansion, hidden=hidden,
        per_peer_latent=per_peer_latent, pcp=parallel.pcp,
    )
    b.extend(tail_nodes)
    gathered = tail_nodes[-1].op_id if tail_nodes else ""
    restore_node = emit_pcp_restore_unpermute_logical(
        prefix=prefix, name="pcp_compressed_kv_restore",
        stage=common["stage"], layer=plan.index, requests=common["requests"], mode=common["phase"],
        dep=gathered, global_rows=global_latent_rows, row_bytes=float(width) * act_bytes, dtype=act_dtype,
    )
    restored_latent = b.add(restore_node) if restore_node is not None else gathered
    rotated = restored_latent
    partial_rotary = (select(runtime.kernels["lowerings"], "v41_rotary")
                      if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model) else None)
    if plan.mla_do_rope and (ratio == 2 or global_comp_rows > 0):
        rope_dim, rotary_rows = plan.qk_rope_head_dim, (global_latent_rows if ratio == 2 else global_comp_rows)
        if partial_rotary is not None:
            declare_rotary: _DeclareRotaryLogical = partial_rotary.module.declare_logical
            rotated = b.add(declare_rotary(
                prefix=prefix, stage=common["stage"], layer=common["layer"], requests=common["requests"],
                phase=phase, dtype=act_dtype, name="compress_rotary", deps=(restored_latent,),
                tokens=rotary_rows, heads=1, head_dim=width, rotary_width=rope_dim,
            ))
        else:
            rot_node = build_compress_rotary_logical(
                prefix, common, plan.index, phase,
                dep=restored_latent, rotary_rows=rotary_rows, width=width, act_dtype=act_dtype,
            )
            rotated = b.add(rot_node)
    if global_comp_rows <= 0:
        return None, restored_latent
    store_deps = (rotated, ring_write_dep) if ring_write_dep else (rotated,)
    long_store: str | None = representation_store(
        b, "compressed_store", store_deps, global_comp_rows, plan.cache_row_elements, "compressed_kv",
    )
    long_store = _apply_compressed_store_epilog_in_place(
        b.nodes, long_store, model=model, rows=global_comp_rows, width=plan.cache_row_elements,
        native_cache_epilogs=native_cache_epilogs, arch=arch,
    )
    return long_store, restored_latent


def _produce_long_cache(
    b: LogicalMlaBuilder, store: str | None, stage_of: Callable[[int], int], views: tuple[RequestView, ...],
    deps: str, valid: int, q: int, native_fusion: bool, parallel: ParallelSpec, own_block: int,
    native_cache_epilogs: bool, pcp_prefill: bool, cache_ids: Mapping[int, str], cp: int,
    *, runtime: Software | None = None, is_v41: bool = False, layer_dcp: int = 1,
    store_rank_candidates: Sequence[int] | None = None, arch: str = "",
    shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[str | None, str | None]:
    plan, model = b.plan, b.model
    long_store, compressed_latent = (store if plan.cache_kind == "dense" else None), None

    def owner(mapping: Mapping[int, str], layer: int, name: str, volume: float) -> str:
        if layer not in mapping:
            raise ModelingError(f"producer_missing:{b.prefix}:{name}:{layer}")
        ready, producer_stage, common = mapping[layer], stage_of(layer), b.common
        if producer_stage != common["stage"]:
            transfer, phase = f"{name}_transfer", parse_bridge_phase(common["phase"])
            node = _build_cache_transfer_logical(
                b.prefix, common, plan.index, phase, transfer_name=transfer, dep=ready,
                volume=volume, act_dtype=model.activation_dtype, producer_stage=producer_stage,
            )
            ready = b.add(node)
        return ready

    ratio = max(1, plan.compress_ratio)
    if plan.cache_kind == "window_compressed" and plan.compress_ratio:
        compressed_rows = [owned_completed_rows(view, ratio) for view in views]
        if plan.owns_long_kv:
            if is_v41 and pcp_prefill and int(parallel.pcp) > 1:
                return _produce_v41_pcp_long_cache(
                    b, views, deps, valid, q, parallel, native_cache_epilogs, runtime, arch=arch)
            new_rows = sum(compressed_rows)
            partial_rotary = (select(runtime.kernels["lowerings"], "v41_rotary")
                              if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model) else None)
            common = b.common
            comp_nodes, compressed_latent, rotated = compressor_logical(
                prefix=b.prefix, stage=common["stage"], layer=common["layer"],
                requests=common["requests"], phase=parse_bridge_phase(common["phase"]),
                quant=b.quant, name="compress", source=deps, tokens=valid, padded_tokens=q,
                valid_rows=new_rows, width=plan.head_dim, plan=plan, model=model,
                fused=native_fusion, arch=arch, shipping_available=shipping_available,
                tokens_by_view=[v.q_len for v in views], partial_rotary=partial_rotary,
            )
            b.extend(comp_nodes)
            storage_degrees = [min(store_dcp_degree(parallel, v.phase), max(1, int(layer_dcp))) for v in views]
            store_row_count = (
                _store_rows([v.q_len for v in views], views, parallel, own_block,
                            rank_candidates=store_rank_candidates, storage_degrees=storage_degrees, ratio=ratio)
                if new_rows else 0
            )
            long_store = representation_store(
                b, "compressed_store", (rotated,), store_row_count, plan.cache_row_elements, "compressed_kv",
            )
            long_store = _apply_compressed_store_epilog_in_place(
                b.nodes, long_store, model=model, rows=store_row_count, width=plan.cache_row_elements,
                native_cache_epilogs=native_cache_epilogs, arch=arch,
            )
            if pcp_prefill:
                global_comp_rows = sum(
                    completed_rows(view.context + (view.global_q_len or view.q_len), ratio)
                    - completed_rows(view.context, ratio)
                    for view in views if view.phase == "prefill"
                )
                if global_comp_rows > 0:
                    comp_fmt = cache_format(model, "compressed_kv")
                    comp_row_bytes = packed_region_row_bytes(model, "compressed_kv", plan.cache_row_elements)
                    volume = global_comp_rows * comp_row_bytes * (parallel.pcp - 1) / parallel.pcp
                    phase = parse_bridge_phase(common["phase"])
                    gather_node = _build_pcp_byte_gather_logical(
                        b.prefix, common, plan.index, phase,
                        dep=long_store, volume=volume, pcp=parallel.pcp, dtype=comp_fmt.dtype,
                    )
                    long_store = b.add(gather_node)
                    restore_node = emit_pcp_restore_unpermute_logical(
                        prefix=b.prefix, name="pcp_compressed_kv_restore",
                        stage=common["stage"], layer=plan.index, requests=common["requests"], mode=common["phase"],
                        dep=long_store, global_rows=global_comp_rows, row_bytes=comp_row_bytes, dtype=comp_fmt.dtype,
                    )
                    if restore_node is not None:
                        long_store = b.add(restore_node)
        else:
            rows = sum(completed_rows(view.kv_len, ratio) for view in views)
            long_store = owner(cache_ids, plan.kv_owner_layer_id, "compressed_cache",
                               rows * packed_region_row_bytes(
                                   model, "compressed_kv", plan.cache_row_elements) / max(1, cp))
    return long_store, compressed_latent
