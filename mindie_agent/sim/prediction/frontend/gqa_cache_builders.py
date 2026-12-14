# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA KV cache publication, MXFP8 Q/K/V quant/scatter, and tensor ports."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree, owned_positions
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import KvPortGeometry, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    resolve_cp_rank_candidates,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import emit_pcp_kv_allgather_logical
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import _store_cache_logical
from mindie_agent.sim.prediction.frontend.index_cache_builders import SLOT_INDEX_BYTES
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    _barrier_node_logical,
    _logical_role,
    shared_kv_input_logical,
)
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

MXFP8_GROUP_SIZE: Final[int] = 32
MXFP8_E8M0_PACK_PAIR: Final[int] = 2
MXFP8_SCALE_ELEMENT_BYTES: Final[int] = 1
QFA_DEFAULT_BLOCK_SIZE: Final[int] = 512
QFA_K_SCALE_FRAG_SIZE: Final[int] = 16
INT64_INDEX_BYTES: Final[int] = 8
DEFAULT_KV_SECTOR_BYTES: Final[int] = 512
KV_MIN_NONCONTIGUOUS_RANK: Final[int] = 2
KV_MATERIALIZE_BRIDGE_KIND: Final[Literal["slice"]] = "slice"
KV_SUPPORTED_CONTAINERS: Final[frozenset[str]] = frozenset({"tensor", "tensor_list", "paged_block_pool"})
MXFP8_MUL_NATIVE_KIND: Final[str] = "Mul"
MXFP8_K_SCALE_SCATTER_ABI: Final[str] = "_C_ascend.npu_scatter_nd_update_sk"
MXFP8_K_SCALE_SCATTER_KERNEL: Final[str] = "ScatterNdUpdateSk"
MXFP8_CACHE_DTYPES: Final[frozenset[str]] = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3", "mxfp8_e4m3fn"})
MXFP8_FP8_STORAGE_DTYPES: Final[frozenset[str]] = frozenset({"fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2"})
MXFP8_SCALE_DTYPES: Final[frozenset[str]] = frozenset({"fp8_e8m0", "e8m0"})
_KvPolicy = Literal[
    "keep_contiguous", "zero_copy_transform", "keep_native_stride",
    "keep_fai_kv_dim0", "keep_arch22_mla_kv_rope_dim0", "make_contiguous",
]


@dataclass(frozen=True, slots=True)
class Mxfp8ScaleGeometry:
    """E8M0 scale group, padding, and packing geometry for dynamic MX quantization."""

    axis: int
    group_size: int
    raw_groups: int
    padded_groups: int
    packed_pairs: int
    pad_groups: int
    packing_direction: Literal["tail_axis", "interleaved_non_tail_axis"]
    scale_shape: tuple[int, ...]
    scale_bytes: int


@dataclass(frozen=True, slots=True)
class Mxfp8MetadataCacheKey:
    """Step-level deduplication key for shared MXFP8 QFA/KV cache metadata."""

    stage: int
    mode: str
    block_size: int
    kv_heads: int
    key_dim: int
    value_dim: int
    view_signature: tuple[tuple[int, int, int, bool], ...]
    store_dcp: int
    cp_interleave_size: int
    store_rows: int


@dataclass(frozen=True, slots=True)
class Mxfp8StepMetadataPlan:
    """Deduplicated step-level metadata plan shared across MXFP8 layers."""

    cache_key: Mxfp8MetadataCacheKey
    op_id: str
    emitted: bool
    block_size: int
    total_pages: int
    max_pages_per_request: int
    max_query_len: int
    active_requests: int
    k_scale_segments_per_block: int
    q_scale_layout: Literal["TND", "N2TGD"]


@dataclass(frozen=True, slots=True)
class Mxfp8KvWriteResult:
    """Structured SSA result of the MXFP8 Q/K/V quantization and KV write path."""

    emitted_nodes: tuple[LogicalOpNode, ...]
    q_quant_id: str | None
    k_quant_id: str | None
    v_scale_id: str | None
    v_quant_id: str | None
    k_scale_scatter_id: str | None
    metadata_plan: Mxfp8StepMetadataPlan | None
    kv_store_ids: tuple[str, ...]
    attention_dep_ids: tuple[str, ...]
    kv_owner_active: bool


@dataclass(frozen=True, slots=True)
class KvViewDescriptor:
    """Raw storage, view geometry, stride, offset, container, and dtype of a KV operand."""

    role: Literal["key", "value"]
    producer_op_id: str
    producer_port: str
    storage_shape: tuple[int, ...]
    view_shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int = 0
    dtype: DTypeCode = DTypeCode.BF16
    declared_cache_dtype: DTypeCode | None = None
    container: Literal["tensor", "tensor_list", "paged_block_pool"] = "tensor"
    layout: str = "BNSD"
    zero_copy_transform: bool = False
    active_view_rows: int | None = None


@dataclass(frozen=True, slots=True)
class KvApiStrideCapability:
    """Stride and container capability declared by the target attention API."""

    api_name: str
    supports_tensor_v2: bool = False
    is_cache_scene: bool = True
    supports_native_stride: bool = False
    supports_dim0_stride_fai: bool = False
    supports_dim0_stride_arch22_mla: bool = False
    supported_containers: frozenset[str] = KV_SUPPORTED_CONTAINERS
    sector_bytes: int = DEFAULT_KV_SECTOR_BYTES


@dataclass(frozen=True, slots=True)
class KvMaterializationDecision:
    """Structural contiguity verdict and exact sector-union traffic for one KV view."""

    role: Literal["key", "value"]
    requires_materialization: bool
    policy: _KvPolicy
    bridge_kind: Literal["none", "slice"]
    reason: str
    is_contiguous: bool
    is_first_axis_only_non_contiguous: bool
    active_view_rows: int
    contiguous_span_elements: int
    contiguous_span_bytes: int
    outer_stride_bytes: int
    logical_payload_bytes: int
    sector_union_read_bytes: int
    materialized_write_bytes: int
    sector_bytes: int
    warnings: tuple[str, ...]


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Row-major dense strides for ``shape``."""
    dims = tuple(int(dim) for dim in shape)
    if not dims:
        return ()
    result, running = [1] * len(dims), 1
    for axis in range(len(dims) - 1, -1, -1):
        result[axis], running = running, running * max(0, dims[axis])
    return tuple(result)


def is_contiguous_view(view_shape: Sequence[int], strides: Sequence[int]) -> bool:
    """True when every axis with extent > 1 matches row-major dense strides."""
    dims, sts = tuple(int(d) for d in view_shape), tuple(int(s) for s in strides)
    if len(dims) != len(sts):
        raise ModelingError(f"kv_view_rank_mismatch:shape={dims}:strides={sts}")
    if not dims or 0 in dims:
        return True
    running = 1
    for axis in range(len(dims) - 1, -1, -1):
        if dims[axis] > 1:
            if sts[axis] != running:
                return False
            running *= dims[axis]
    return True


def is_first_axis_only_non_contiguous(view_shape: Sequence[int], strides: Sequence[int]) -> bool:
    """True when only axis 0 is positively strided while inner axes 1..ndim-1 are contiguous."""
    dims, sts = tuple(int(d) for d in view_shape), tuple(int(s) for s in strides)
    if len(dims) != len(sts):
        raise ModelingError(f"kv_view_rank_mismatch:shape={dims}:strides={sts}")
    if len(dims) < KV_MIN_NONCONTIGUOUS_RANK or 0 in dims or dims[0] <= 1 or sts[0] <= 0:
        return False
    running = 1
    for axis in range(len(dims) - 1, 0, -1):
        if dims[axis] > 1:
            if sts[axis] != running:
                return False
            running *= dims[axis]
    return sts[0] != running


def contiguous_inner_split(view_shape: Sequence[int], strides: Sequence[int]) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """Split ``view_shape``/``strides`` into outer strided axes and maximal contiguous inner span."""
    dims, sts = tuple(int(d) for d in view_shape), tuple(int(s) for s in strides)
    if len(dims) != len(sts):
        raise ModelingError(f"kv_view_rank_mismatch:shape={dims}:strides={sts}")
    if not dims or 0 in dims:
        return len(dims), 0, ()
    running, split_axis = 1, len(dims)
    for axis in range(len(dims) - 1, -1, -1):
        if dims[axis] == 1:
            split_axis = axis
        elif sts[axis] == running:
            running, split_axis = running * dims[axis], axis
        else:
            break
    return split_axis, running, tuple((dims[ax], sts[ax]) for ax in range(split_axis) if dims[ax] > 1)


def is_mxfp8_cache_format(fmt: CacheFormat) -> bool:
    """True when ``fmt`` represents an MXFP8 KV plane (explicit tag or FP8+E8M0/32)."""
    if fmt.dtype.strip().lower() in MXFP8_CACHE_DTYPES:
        return True
    return (
        canonical_format(fmt.dtype) in MXFP8_FP8_STORAGE_DTYPES
        and int(fmt.group_size) == MXFP8_GROUP_SIZE
        and fmt.scale_dtype.strip().lower() in MXFP8_SCALE_DTYPES
    )


def is_mxfp8_kv_path(key_fmt: CacheFormat, value_fmt: CacheFormat, *, cacheless: bool = False) -> bool:
    """True when the layer uses the MXFP8 Q/K dynamic + V static paged KV write path."""
    return (
        not cacheless and is_mxfp8_cache_format(key_fmt)
        and (is_mxfp8_cache_format(value_fmt) or canonical_format(value_fmt.dtype) in MXFP8_FP8_STORAGE_DTYPES)
    )


def mxfp8_scale_geometry(
    tensor_shape: Sequence[int], *, axis: int = -1, group_size: int = MXFP8_GROUP_SIZE,
) -> Mxfp8ScaleGeometry:
    """Compute E8M0 scale shape, padding, and packing direction (1 scale per 32 elems)."""
    shape = tuple(int(dim) for dim in tensor_shape)
    if not shape or group_size <= 0 or any(dim < 0 for dim in shape):
        raise ModelingError(f"mxfp8_scale_geometry_invalid:shape={shape}:group={group_size}")
    ndim = len(shape)
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise ModelingError(f"mxfp8_scale_axis_out_of_range:axis={axis}:ndim={ndim}")
    axis_len = shape[norm_axis]
    raw_groups = (axis_len + group_size - 1) // group_size if axis_len > 0 else 0
    packed_pairs = (raw_groups + MXFP8_E8M0_PACK_PAIR - 1) // MXFP8_E8M0_PACK_PAIR if raw_groups > 0 else 0
    padded_groups = packed_pairs * MXFP8_E8M0_PACK_PAIR
    direction: Literal["tail_axis", "interleaved_non_tail_axis"] = (
        "tail_axis" if norm_axis == ndim - 1 else "interleaved_non_tail_axis"
    )
    scale_shape = (*shape[:norm_axis], packed_pairs, *shape[norm_axis + 1 :], MXFP8_E8M0_PACK_PAIR)
    return Mxfp8ScaleGeometry(
        norm_axis, group_size, raw_groups, padded_groups, packed_pairs,
        padded_groups - raw_groups, direction, scale_shape, math.prod(scale_shape) * MXFP8_SCALE_ELEMENT_BYTES,
    )


def qfa_query_scale_layout(
    tokens: int, *, num_q_heads: int, num_kv_heads: int, head_dim: int, max_query_len: int,
) -> Literal["TND", "N2TGD"]:
    """Resolve QFA E8M0 query scale layout (``N2TGD`` vs ``TND``) from step geometry."""
    layout, _ = qfa_query_scale(
        max(1, int(tokens)), max(1, int(num_q_heads)), max(1, int(num_kv_heads)),
        max(1, int(head_dim)), max(1, int(max_query_len)),
    )
    return "N2TGD" if layout == "N2TGD" else "TND"


def _active_query_rows(views: Sequence[RequestView]) -> int:
    return sum(int(v.logical_q_len) for v in views if not v.padding and int(v.logical_q_len) > 0)


def _resolved_q_heads(plan: LayerPlan, parallel: ParallelSpec, rope: LogicalOpNode, width: int) -> int:
    if width > 0:
        for out in rope.ports.tensor_outputs:
            if out.port.value == "query" and out.shape.present and out.shape.value:
                last_dim = int(out.shape.value[-1])
                if last_dim >= width and last_dim % width == 0:
                    return last_dim // width
    return max(1, int(plan.num_heads) // max(1, int(parallel.tp or 1)))


def mxfp8_metadata_cache_key(
    *, stage: int, mode: str, block_size: int, kv_heads: int, key_dim: int, value_dim: int,
    views: Sequence[RequestView], store_dcp: int, cp_interleave_size: int, store_rows: int,
) -> Mxfp8MetadataCacheKey:
    """Build deterministic step-level cache key for shared QFA/KV metadata."""
    view_sig = tuple((int(v.logical_q_len), int(v.context), int(v.kv_len), bool(v.padding)) for v in views)
    return Mxfp8MetadataCacheKey(
        int(stage), str(mode), max(1, int(block_size)), int(kv_heads), int(key_dim),
        int(value_dim), view_sig, max(1, int(store_dcp)), int(cp_interleave_size), max(0, int(store_rows)),
    )


def _prior_mxfp8_metadata_op_id(
    *, stage: int, plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec,
    cache_ids: Mapping[int, str] | None, stage_of: Callable[[int], int],
    key_fmt: CacheFormat, value_fmt: CacheFormat,
) -> str | None:
    if not cache_ids or not model.layer_plans or not is_mxfp8_kv_path(key_fmt, value_fmt):
        return None
    cur_dcp = layer_dcp_degree(plan, parallel)
    for prev_idx in sorted(cache_ids):
        if prev_idx >= plan.index or prev_idx < 0 or prev_idx >= len(model.layer_plans) or stage_of(prev_idx) != stage:
            continue
        p = model.layer_plans[prev_idx]
        if (
            (p.attention, p.cache_kind, p.num_kv_heads, p.head_dim, p.v_head_dim, p.window)
            == (plan.attention, plan.cache_kind, plan.num_kv_heads, plan.head_dim, plan.v_head_dim, plan.window)
            and layer_dcp_degree(p, parallel) == cur_dcp
        ):
            return f"{cache_ids[prev_idx].rsplit('.', 1)[0]}.mxfp8_kv_metadata"
    return None


def deduplicate_qfa_step_metadata_logical(
    *, prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...], mode: str,
    views: Sequence[RequestView], kv_heads: int, q_heads: int, key_dim: int, value_dim: int,
    store_rows: int, store_dcp: int, cp_interleave_size: int, model: ModelSpec, parallel: ParallelSpec,
    key_fmt: CacheFormat, value_fmt: CacheFormat, cache_ids: Mapping[int, str] | None = None,
    stage_of: Callable[[int], int] | None = None,
    metadata_cache: MutableMapping[Mxfp8MetadataCacheKey, Mxfp8StepMetadataPlan] | None = None,
    block_size: int = QFA_DEFAULT_BLOCK_SIZE,
) -> tuple[Mxfp8StepMetadataPlan, LogicalOpNode | None]:
    """Emit or reuse step-level MXFP8 QFA/KV metadata keyed by ``Mxfp8MetadataCacheKey``."""
    eff_block = max(QFA_K_SCALE_FRAG_SIZE, int(block_size))
    cache_key = mxfp8_metadata_cache_key(
        stage=stage, mode=mode, block_size=eff_block, kv_heads=kv_heads, key_dim=key_dim,
        value_dim=value_dim, views=views, store_dcp=store_dcp, cp_interleave_size=cp_interleave_size, store_rows=store_rows,
    )
    if metadata_cache is not None and cache_key in metadata_cache:
        return replace(metadata_cache[cache_key], emitted=False), None
    active_views = tuple(v for v in views if not v.padding and int(v.logical_q_len) > 0)
    per_req_pages = tuple(
        max(1, math.ceil(max(1, int(v.kv_len or (int(v.context) + int(v.logical_q_len)))) / eff_block))
        for v in active_views
    )
    total_pages, max_pages = (sum(per_req_pages) if per_req_pages else 1), max(per_req_pages, default=1)
    max_q, active_q = max((int(v.logical_q_len) for v in active_views), default=1), sum(int(v.logical_q_len) for v in active_views)
    q_scale_lay = qfa_query_scale_layout(max(1, active_q), num_q_heads=q_heads, num_kv_heads=max(1, kv_heads), head_dim=max(1, key_dim), max_query_len=max_q)
    k_scale_segs = max(1, math.ceil(eff_block / QFA_K_SCALE_FRAG_SIZE))
    if metadata_cache is None and stage_of is not None:
        reused_id = _prior_mxfp8_metadata_op_id(
            stage=stage, plan=plan, model=model, parallel=parallel, cache_ids=cache_ids,
            stage_of=stage_of, key_fmt=key_fmt, value_fmt=value_fmt,
        )
        if reused_id is not None:
            return Mxfp8StepMetadataPlan(
                cache_key, reused_id, False, eff_block, total_pages, max_pages, max_q, len(active_views), k_scale_segs, q_scale_lay,
            ), None
    op_id, meta_rows = f"{prefix}.mxfp8_kv_metadata", max(1, store_rows, len(active_views))
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Cast), batch=Slot.of(max(1, len(active_views))), query_rows=Slot.of(max(1, active_q)),
        kv_rows=Slot.of(max(1, store_rows)), block_size=Slot.of(eff_block),
        inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT32), Slot.of((meta_rows,))),),
        outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT64), Slot.of((meta_rows,))),),
    )
    builder = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
    builder.native_vector(family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.INT64), native_call=Slot.of(call), name=op_id)
    (raw_node,) = builder.emit_logical_nodes()
    meta_node = replace(
        raw_node, data_deps=(),
        logical_outputs=(TensorSpec("y", (meta_rows,), DTypeCode.INT64, meta_rows * INT64_INDEX_BYTES),),
        ports=replace(raw_node.ports, tensor_inputs=call.inputs, tensor_outputs=call.outputs),
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT64), slot_dtype=Slot.of(DTypeCode.INT32)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(kv_block_size=Slot.of(eff_block), page_size=Slot.of(eff_block), query_rows=Slot.of(active_q)),
            memory=OpMemoryContract(slot_table_bytes=Slot.of(float(meta_rows * (SLOT_INDEX_BYTES + INT64_INDEX_BYTES)))),
            lowering=OpLoweringContract(native_implementation=Slot.of(call)),
        ),
    )
    plan_record = Mxfp8StepMetadataPlan(
        cache_key, op_id, True, eff_block, total_pages, max_pages, max_q, len(active_views), k_scale_segs, q_scale_lay,
    )
    if metadata_cache is not None:
        metadata_cache[cache_key] = plan_record
    return plan_record, meta_node


def emit_mxfp8_dynamic_quant_logical(
    *, op_id: str, source_op_id: str, source_port: str, tensor_shape: tuple[int, ...],
    input_dtype: DTypeCode, stage: int, layer: int, requests: tuple[str, ...], mode: str,
    axis: int = -1, group_size: int = MXFP8_GROUP_SIZE,
) -> tuple[LogicalOpNode, Mxfp8ScaleGeometry]:
    """Emit a dynamic MXFP8 quantization node with exact E8M0 packed scale shape."""
    geom = mxfp8_scale_geometry(tensor_shape, axis=axis, group_size=group_size)
    builder = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(mode), stage=stage, requests=requests)
    src = builder.input(source_port, tensor_shape, input_dtype)
    builder.dynamic_mx_quant(src, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0, group=group_size, pack=MXFP8_E8M0_PACK_PAIR, name=op_id)
    (raw_node,) = builder.emit_logical_nodes()
    payload_bytes = int(round(math.prod(tensor_shape) * dtype_bytes(DTypeCode.FP8_E4M3.value)))
    quant_node = replace(
        raw_node, data_deps=(source_op_id,),
        logical_outputs=(
            TensorSpec("y", tensor_shape, DTypeCode.FP8_E4M3, payload_bytes),
            TensorSpec("scale", geom.scale_shape, DTypeCode.FP8_E8M0, geom.scale_bytes),
        ),
        ports=replace(
            raw_node.ports,
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(input_dtype), Slot.of(tensor_shape), producer=Slot.of(NodeId(source_op_id)), producer_port=Slot.of(PortName(source_port))),),
            tensor_outputs=(
                TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP8_E4M3), Slot.of(tensor_shape)),
                TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP8_E8M0), Slot.of(geom.scale_shape)),
            ),
        ),
        quant=replace(
            raw_node.quant, input_dtype=Slot.of(input_dtype), output_dtype=Slot.of(DTypeCode.FP8_E4M3),
            scale_dtype=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(group_size),
            activation_scale_format=Slot.of(DTypeCode.FP8_E8M0), output_format=Slot.of(DTypeCode.FP8_E4M3),
            scale_format=Slot.of(DTypeCode.FP8_E8M0), scale_shape=Slot.of(geom.scale_shape), mx_scale_bytes=Slot.of(geom.scale_bytes),
        ),
    )
    return set_input_ports_logical(quant_node, ({"op": source_op_id, "output": source_port},)), geom


def emit_mxfp8_v_static_quant_logical(
    *, prefix: str, source_op_id: str, source_port: str, tensor_shape: tuple[int, ...],
    input_dtype: DTypeCode, stage: int, layer: int, requests: tuple[str, ...], mode: str,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Emit V static quantization with inverse scale (mul by inv_scale -> FP8 cast)."""
    scale_op_id, quant_op_id = f"{prefix}.v_mxfp8_inv_scale", f"{prefix}.v_mxfp8_quant"
    in_bytes = int(round(math.prod(tensor_shape) * dtype_bytes(input_dtype.value)))
    out_bytes = int(round(math.prod(tensor_shape) * dtype_bytes(DTypeCode.FP8_E4M3.value)))
    s_bld = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(mode), stage=stage, requests=requests)
    v_in = s_bld.input(source_port, tensor_shape, input_dtype)
    s_bld.native_vector(((PortName("x1"), v_in),), family=OpFamilyId("mul"), output_dtype=Slot.of(input_dtype), name=scale_op_id)
    (raw_scale,) = s_bld.emit_logical_nodes()
    scale_node = set_input_ports_logical(replace(
        raw_scale, data_deps=(source_op_id,),
        logical_outputs=(TensorSpec("y", tensor_shape, input_dtype, in_bytes),),
        ports=replace(
            raw_scale.ports,
            tensor_inputs=(
                TensorGeometry(PortName("x1"), Slot.of(input_dtype), Slot.of(tensor_shape), producer=Slot.of(NodeId(source_op_id)), producer_port=Slot.of(PortName(source_port))),
                TensorGeometry(PortName("x2"), Slot.of(input_dtype), Slot.of((1,))),
            ),
            tensor_outputs=(TensorGeometry(PortName("y"), Slot.of(input_dtype), Slot.of(tensor_shape)),),
        ),
        quant=OpQuantContract(input_dtype=Slot.of(input_dtype), output_dtype=Slot.of(input_dtype), scale_dtype=Slot.of(DTypeCode.FP32), scale_format=Slot.of(DTypeCode.FP32), scale_shape=Slot.of((1,))),
        execution=replace(raw_scale.execution, lowering=replace(raw_scale.execution.lowering, native_kind=Slot.of(SymbolName(MXFP8_MUL_NATIVE_KIND)))),
    ), ({"op": source_op_id, "output": source_port},))

    c_bld = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(mode), stage=stage, requests=requests)
    scaled_in = c_bld.input("y", tensor_shape, input_dtype)
    c_bld.native_vector(((PortName("x"), scaled_in),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.FP8_E4M3), name=quant_op_id)
    (raw_cast,) = c_bld.emit_logical_nodes()
    cast_node = replace(
        raw_cast, data_deps=(scale_op_id,),
        logical_outputs=(TensorSpec("y", tensor_shape, DTypeCode.FP8_E4M3, out_bytes),),
        ports=replace(
            raw_cast.ports,
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(input_dtype), Slot.of(tensor_shape), producer=Slot.of(NodeId(scale_op_id)), producer_port=Slot.of(PortName("y"))),),
            tensor_outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.FP8_E4M3), Slot.of(tensor_shape)),),
        ),
        quant=OpQuantContract(
            input_dtype=Slot.of(input_dtype), output_dtype=Slot.of(DTypeCode.FP8_E4M3), input_format=Slot.of(input_dtype),
            output_format=Slot.of(DTypeCode.FP8_E4M3), scale_dtype=Slot.of(DTypeCode.FP32), scale_format=Slot.of(DTypeCode.FP32), scale_shape=Slot.of((1,)),
        ),
    )
    return scale_node, cast_node


def _emit_k_scale_scatter_logical(
    *, prefix: str, k_quant_id: str, metadata_op_id: str, k_scale_geom: Mxfp8ScaleGeometry,
    metadata_plan: Mxfp8StepMetadataPlan, store_rows: int, kv_heads: int,
    stage: int, layer: int, requests: tuple[str, ...], mode: str,
) -> LogicalOpNode:
    """Emit K-scale cache scatter consuming K DMQ E8M0 scales and deduplicated metadata."""
    op_id, scale_shape = f"{prefix}.k_scale_scatter", k_scale_geom.scale_shape
    cache_shape = (
        metadata_plan.total_pages, kv_heads, metadata_plan.k_scale_segments_per_block,
        k_scale_geom.packed_pairs, QFA_K_SCALE_FRAG_SIZE, MXFP8_E8M0_PACK_PAIR,
    )
    pa_nz_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(cache_shape), storage_shape=Slot.of(cache_shape), format="PA_NZ"))
    idx_rows = max(1, store_rows, metadata_plan.active_requests)
    idx_bytes = idx_rows * INT64_INDEX_BYTES
    call = NativeCallDeclaration(
        abi_id=Slot.of(MXFP8_K_SCALE_SCATTER_ABI), kv_rows=Slot.of(store_rows), block_size=Slot.of(metadata_plan.block_size),
        native_kinds=(MXFP8_K_SCALE_SCATTER_KERNEL,),
        inputs=(
            TensorGeometry(PortName("var"), Slot.of(DTypeCode.UINT8), Slot.of(scale_shape)),
            TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), Slot.of((idx_rows,)), producer=Slot.of(NodeId(metadata_op_id)), producer_port=Slot.of(PortName("y"))),
            TensorGeometry(PortName("updates"), Slot.of(DTypeCode.UINT8), Slot.of(scale_shape), producer=Slot.of(NodeId(k_quant_id)), producer_port=Slot.of(PortName("scale"))),
        ),
        outputs=(TensorGeometry(PortName("var"), Slot.of(DTypeCode.UINT8), Slot.of(scale_shape)),),
    )
    upd_port = TensorPortContract("updates", "ND", DTypeCode.UINT8, scale_shape, scale_shape, k_scale_geom.scale_bytes, k_scale_geom.scale_bytes)
    var_port = TensorPortContract("var", "ND", DTypeCode.UINT8, scale_shape, scale_shape, k_scale_geom.scale_bytes, k_scale_geom.scale_bytes)
    idx_port = TensorPortContract("indices", "ND", DTypeCode.INT64, (idx_rows,), (idx_rows,), idx_bytes, idx_bytes)
    vec_sem = VectorSemantics(
        inputs=((PortName("updates"), upd_port), (PortName("indices"), idx_port)),
        terms=(VectorTermBinding("var", "indexed_move", "scatter", ("updates", "indices"), scale_shape, DTypeCode.UINT8),),
        outputs=((PortName("var"), var_port),),
        independent_rows=max(1, store_rows),
    )
    builder = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(mode), stage=stage, requests=requests)
    src_val = builder.input("scale", scale_shape, DTypeCode.UINT8)
    builder.native_vector(((PortName("updates"), src_val),), family=OpFamilyId("tensor_copy"), output_dtype=Slot.of(DTypeCode.UINT8), native_call=Slot.of(call), name=op_id)
    (raw_node,) = builder.emit_logical_nodes()
    return replace(
        raw_node, data_deps=(k_quant_id, metadata_op_id),
        logical_outputs=(TensorSpec("var", scale_shape, DTypeCode.UINT8, k_scale_geom.scale_bytes),),
        semantics=Slot.of(vec_sem),
        ports=replace(raw_node.ports, tensor_inputs=call.inputs, tensor_outputs=call.outputs, output_layout=pa_nz_lay),
        quant=OpQuantContract(scale_dtype=Slot.of(DTypeCode.FP8_E8M0), scale_shape=Slot.of(scale_shape), mx_scale_bytes=Slot.of(k_scale_geom.scale_bytes), slot_dtype=Slot.of(DTypeCode.INT64)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(kv_block_size=Slot.of(metadata_plan.block_size), kv_layout=Slot.of("PA_NZ")),
            memory=OpMemoryContract(slot_table_bytes=Slot.of(float(store_rows * INT64_INDEX_BYTES)), cert_hbm_bytes=Slot.of(float(k_scale_geom.scale_bytes * MXFP8_E8M0_PACK_PAIR))),
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(MXFP8_K_SCALE_SCATTER_KERNEL)),
                implementation=Slot.of(MXFP8_K_SCALE_SCATTER_KERNEL),
                native_implementation=Slot.of(call),
            ),
        ),
    )


def emit_mxfp8_kv_write_logical(
    nodes: list[LogicalOpNode], *, rope: LogicalOpNode, key_source_id: str, value_source_id: str,
    shared: bool, cacheless: bool, views: Sequence[RequestView], parallel: ParallelSpec, prefix: str,
    stage: int, plan: LayerPlan, requests: tuple[str, ...], mode: str, cache_planes: int,
    kv_heads: int, width: int, v_width: int, store_rows: int, store_dcp: int, cp_interleave_size: int,
    quant: QuantSpec, shared_format: bool, model: ModelSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    cache_ids: Mapping[int, str] | None = None, stage_of: Callable[[int], int] | None = None,
    store_ranks: Sequence[int] = (0,),
    metadata_cache: MutableMapping[Mxfp8MetadataCacheKey, Mxfp8StepMetadataPlan] | None = None,
    block_size: int = QFA_DEFAULT_BLOCK_SIZE,
) -> Mxfp8KvWriteResult:
    """Emit MXFP8 active Q DMQ, deduplicated step metadata, and owner-only K/V quant+scatter."""
    start_len, act_dtype = len(nodes), parse_dtype_code(model.activation_dtype)
    q_heads, active_q_rows = _resolved_q_heads(plan, parallel, rope, width), _active_query_rows(views)
    kv_owner_active = not cacheless and not shared and store_rows > 0 and kv_heads > 0 and width > 0 and cache_planes > 0
    meta_plan: Mxfp8StepMetadataPlan | None = None
    if active_q_rows > 0 or kv_owner_active:
        meta_plan, meta_node = deduplicate_qfa_step_metadata_logical(
            prefix=prefix, stage=stage, plan=plan, requests=requests, mode=mode, views=views,
            kv_heads=kv_heads, q_heads=q_heads, key_dim=width, value_dim=v_width, store_rows=store_rows,
            store_dcp=store_dcp, cp_interleave_size=cp_interleave_size, model=model, parallel=parallel,
            key_fmt=key_fmt, value_fmt=value_fmt, cache_ids=cache_ids, stage_of=stage_of,
            metadata_cache=metadata_cache, block_size=block_size,
        )
        if meta_node is not None:
            nodes.append(meta_node)
    q_quant_id: str | None = None
    if active_q_rows > 0 and q_heads > 0 and width > 0:
        q_node, _ = emit_mxfp8_dynamic_quant_logical(
            op_id=f"{prefix}.q_mxfp8_quant", source_op_id=rope.op_id, source_port="query",
            tensor_shape=(active_q_rows, q_heads, width), input_dtype=act_dtype,
            stage=stage, layer=plan.index, requests=requests, mode=mode,
        )
        nodes.append(q_node)
        q_quant_id = q_node.op_id
    k_quant_id: str | None = None
    v_scale_id: str | None = None
    v_quant_id: str | None = None
    k_scale_scatter_id: str | None = None
    kv_store_ids: tuple[str, ...] = ()
    if shared and not cacheless:
        if stage_of is None:
            raise ModelingError(f"shared_kv_stage_lookup_missing:{plan.index}")
        extra, owner_ready = shared_kv_input_logical(
            prefix=prefix, plan=plan, stage=stage, views=views, cache_ids=cache_ids or {},
            stage_of=stage_of, parallel=parallel, quant=quant, mode=mode, model=model,
            rank_candidates=tuple(store_ranks), cp_interleave_size=cp_interleave_size,
        )
        nodes.extend(extra)
        readiness = _barrier_node_logical(
            op_id=f"{prefix}.shared_cache_ready", deps=(rope.op_id, owner_ready),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
        )
        nodes.append(readiness)
        kv_store_ids = (readiness.op_id,)
    elif kv_owner_active:
        k_node, k_scale_geom = emit_mxfp8_dynamic_quant_logical(
            op_id=f"{prefix}.k_mxfp8_quant", source_op_id=key_source_id,
            source_port="key" if key_source_id == rope.op_id else "output",
            tensor_shape=(store_rows, kv_heads, width), input_dtype=act_dtype,
            stage=stage, layer=plan.index, requests=requests, mode=mode,
        )
        nodes.append(k_node)
        k_quant_id = k_node.op_id
        scatter_deps: tuple[str, ...] = (k_quant_id,)
        if cache_planes == MXFP8_E8M0_PACK_PAIR and v_width > 0:
            v_scale_node, v_quant_node = emit_mxfp8_v_static_quant_logical(
                prefix=prefix, source_op_id=value_source_id,
                source_port="value" if value_source_id == rope.op_id else "output",
                tensor_shape=(store_rows, kv_heads, v_width), input_dtype=act_dtype,
                stage=stage, layer=plan.index, requests=requests, mode=mode,
            )
            nodes.extend((v_scale_node, v_quant_node))
            v_scale_id, v_quant_id = v_scale_node.op_id, v_quant_node.op_id
            scatter_deps = (k_quant_id, v_quant_id)
        kv_store_ids = _emit_kv_store_planes_logical(
            nodes, prefix=prefix, key_deps=(k_quant_id,), value_deps=(v_quant_id,) if v_quant_id is not None else (),
            combined_deps=scatter_deps, rows=store_rows, kv_heads=kv_heads, width=width, v_width=v_width,
            cache_planes=cache_planes, shared_format=shared_format, stage=stage, plan=plan,
            requests=requests, mode=mode, model=model, views=views, parallel=parallel, quant=quant,
            key_fmt=key_fmt, value_fmt=value_fmt, pre_quantized=True,
        )
        if meta_plan is not None:
            k_scale_node = _emit_k_scale_scatter_logical(
                prefix=prefix, k_quant_id=k_quant_id, metadata_op_id=meta_plan.op_id,
                k_scale_geom=k_scale_geom, metadata_plan=meta_plan, store_rows=store_rows,
                kv_heads=kv_heads, stage=stage, layer=plan.index, requests=requests, mode=mode,
            )
            nodes.append(k_scale_node)
            k_scale_scatter_id = k_scale_node.op_id
    dep_candidates: list[str] = list(kv_store_ids)
    for opt_id in (k_scale_scatter_id, q_quant_id, meta_plan.op_id if meta_plan is not None else None):
        if opt_id is not None and opt_id not in dep_candidates:
            dep_candidates.append(opt_id)
    return Mxfp8KvWriteResult(
        tuple(nodes[start_len:]), q_quant_id, k_quant_id, v_scale_id, v_quant_id,
        k_scale_scatter_id, meta_plan, kv_store_ids, tuple(dep_candidates), kv_owner_active,
    )


def _view_store_q(view: RequestView) -> int:
    """Logical query tokens written to KV cache (0 for DP padding views)."""
    if view.padding:
        return 0
    return int(view.global_q_len or view.logical_q_len)


def _dcp_store_rows(
    views: Sequence[RequestView], *, store_dcp: int, parallel: ParallelSpec, cp_interleave_size: int,
    pcp_factor: int, tp_gather: int, dp_width: int, local_dp_pos: int,
    physical_rank: int | None, explicit_dp_cohort: bool, explicit_physical_rank: bool,
) -> int:
    """Rank-owned KV cache rows to scatter for ``views`` under DCP slot ownership."""
    store_ranks = resolve_cp_rank_candidates(
        parallel, eff_cp=store_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        explicit_dp_cohort=explicit_dp_cohort,
        explicit_physical_rank=explicit_physical_rank,
    )
    return max(
        (
            sum(
                0 if _view_store_q(v) <= 0 else (
                    _view_store_q(v) if store_dcp <= 1 else owned_positions(
                        v.context, v.context + _view_store_q(v) - 1,
                        store_dcp, cp_interleave_size, rank,
                    )
                )
                for v in views
            )
            for rank in store_ranks
        ),
        default=0,
    )


def _annotate_kv_cache_ports_logical(
    nodes: list[LogicalOpNode], *, rows: int, kv_heads: int, key_dim: int, value_dim: int,
    key_fmt: CacheFormat, value_fmt: CacheFormat, shared_format: bool, cache_planes: int,
    port_role: str = "combined", pre_quantized: bool = False,
) -> None:
    """Attach explicit executed KV port/plane ownership (Dk, Dv, 1 slot table) to ``nodes[-1]``."""
    if not nodes:
        return
    node = nodes[-1]

    def plane(name: str, width: int, layout: CacheFormat) -> KvPortGeometry:
        return KvPortGeometry(PortName(name), kv_heads, width, DTypeCode(canonical_format(layout.dtype)), Slot.of(layout.row_bytes(kv_heads * width)))

    if shared_format and cache_planes == 2:
        ports: tuple[KvPortGeometry, ...] = (plane("key", key_dim, key_fmt), plane("value", value_dim, value_fmt))
    elif port_role == "value":
        ports = (plane("value", value_dim, value_fmt),)
    else:
        ports = (plane("key", key_dim, key_fmt),)
    lowering = node.execution.lowering
    if pre_quantized and lowering.resource_work.present and lowering.resource_work.value.aiv_ops > 0:
        lowering = replace(lowering, resource_work=Slot.of(replace(lowering.resource_work.value, aiv_ops=0.0)))
    nodes[-1] = replace(
        node, ports=replace(node.ports, kv_ports=ports),
        quant=replace(node.quant, slot_dtype=Slot.of(DTypeCode.INT32 if len(ports) == 2 else DTypeCode.INT64)),
        execution=replace(
            node.execution, lowering=lowering,
            attention=replace(node.execution.attention, kv_plane_count=Slot.of(len(ports))),
            memory=replace(node.execution.memory, slot_table_bytes=Slot.of(float(rows * SLOT_INDEX_BYTES))),
        ),
    )


def _emit_kv_store_planes_logical(
    nodes: list[LogicalOpNode], *, prefix: str, key_deps: tuple[str, ...], value_deps: tuple[str, ...],
    combined_deps: tuple[str, ...], rows: int, kv_heads: int, width: int, v_width: int,
    cache_planes: int, shared_format: bool, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, model: ModelSpec, views: Sequence[RequestView],
    parallel: ParallelSpec, quant: QuantSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    pre_quantized: bool = False,
) -> tuple[str, ...]:
    """Emit combined or split K/V cache store nodes and attach KV port metadata."""

    def emit_one(deps: tuple[str, ...], plane_w: int, region: str, name: str, role: str, planes: int) -> str:
        op_id = _store_cache_logical(
            nodes, prefix=prefix, deps=deps, rows=rows, width=plane_w * kv_heads, region=region, name=name,
            stage=stage, layer=plan.index, requests=requests, phase=mode, model=model, views=views,
            kv_heads=kv_heads, head_width=width, parallel=parallel, quant=quant, key_fmt=key_fmt,
            value_fmt=value_fmt, shared_format=shared_format, v_head_width=v_width, plan=plan,
        )
        _annotate_kv_cache_ports_logical(
            nodes, rows=rows, kv_heads=kv_heads, key_dim=width, value_dim=v_width, key_fmt=key_fmt,
            value_fmt=value_fmt, shared_format=shared_format, cache_planes=planes, port_role=role, pre_quantized=pre_quantized,
        )
        return op_id

    if shared_format:
        kv_plane_width = (width + v_width) if cache_planes == MXFP8_E8M0_PACK_PAIR else (cache_planes * width)
        return (emit_one(combined_deps, kv_plane_width, "gqa_kv", "cache", "combined", cache_planes),)
    key_store = emit_one(key_deps, width, "gqa_kv_key", "cache_key", "key", 1)
    if not value_deps:
        return (key_store,)
    return (key_store, emit_one(value_deps, v_width, "gqa_kv_value", "cache_value", "value", 1))


def _emit_idle_dcp_cache_store_logical(
    nodes: list[LogicalOpNode], *, deps: tuple[str, ...], cohort_dec_views: Sequence[RequestView],
    parallel: ParallelSpec, prefix: str, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, cache_planes: int, kv_heads: int, width: int,
    v_width: int, quant: QuantSpec, cp_interleave_size: int, cacheless: bool, shared: bool,
    shared_format: bool, model: ModelSpec, key_fmt: CacheFormat, value_fmt: CacheFormat,
    pcp_factor: int, tp_gather: int, dp_width: int, local_dp_pos: int,
    physical_rank: int | None, explicit_dp_cohort: bool, explicit_physical_rank: bool,
) -> tuple[str, ...]:
    """Publish DCP-owned decode KV slots on an otherwise idle DP cohort member as ``LogicalOpNode``."""
    if cacheless or shared or not cohort_dec_views:
        return ()
    store_dcp = max(1, layer_dcp_degree(plan, parallel))
    store_rows = _dcp_store_rows(
        cohort_dec_views, store_dcp=store_dcp, parallel=parallel, cp_interleave_size=cp_interleave_size,
        pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width, local_dp_pos=local_dp_pos,
        physical_rank=physical_rank, explicit_dp_cohort=explicit_dp_cohort, explicit_physical_rank=explicit_physical_rank,
    )
    if store_rows <= 0:
        return ()
    return _emit_kv_store_planes_logical(
        nodes, prefix=prefix, key_deps=deps, value_deps=deps, combined_deps=deps, rows=store_rows,
        kv_heads=kv_heads, width=width, v_width=v_width, cache_planes=cache_planes, shared_format=shared_format,
        stage=stage, plan=plan, requests=requests, mode=mode, model=model, views=cohort_dec_views,
        parallel=parallel, quant=quant, key_fmt=key_fmt, value_fmt=value_fmt,
    )


def _publish_gqa_cache_logical(
    nodes: list[LogicalOpNode], rope: LogicalOpNode, split_copies: Sequence[LogicalOpNode], shared: bool,
    views: Sequence[RequestView], parallel: ParallelSpec, prefix: str, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, cache_planes: int, kv_heads: int, width: int,
    quant: QuantSpec, cp_interleave_size: int, cacheless: bool, cache_ids: Mapping[int, str] | None,
    stage_of: Callable[[int], int],
    shared_format: bool, model: ModelSpec, key_fmt: CacheFormat, value_fmt: CacheFormat, *,
    pcp_factor: int = 1, tp_gather: int = 1, dp_width: int = 1,
    local_dp_pos: int = 0, physical_rank: int | None = None,
    explicit_dp_cohort: bool = False, explicit_physical_rank: bool = False,
    cohort_dec_views: Sequence[RequestView] | None = None,
    metadata_cache: MutableMapping[Mxfp8MetadataCacheKey, Mxfp8StepMetadataPlan] | None = None,
    block_size: int = QFA_DEFAULT_BLOCK_SIZE,
) -> tuple[int, bool, tuple[str, ...]]:
    """Publish GQA KV cache nodes purely in SSA ``LogicalOpNode`` IR."""
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    valid, store_ready = sum(int(view.logical_q_len) for view in views), rope.op_id
    value_ready = split_copies[VALUE_COPY].op_id if split_copies and not shared else None
    pcp_prefill = not shared and parallel.pcp > 1 and any(v.phase == "prefill" and _view_store_q(v) > 0 for v in views)
    nodes.append(rope)
    store_deps = (store_ready, value_ready) if value_ready else (store_ready,)
    key_source_id, value_source_id = store_ready, value_ready or store_ready
    pcp_decode = not shared and parallel.pcp > 1 and layer_dcp_degree(plan, parallel) <= 1
    gather_views = tuple(v for v in views if _view_store_q(v) > 0 and (v.phase == "prefill" or pcp_decode))
    if parallel.pcp > 1 and not shared and gather_views:
        peer_rows, _ = pcp_uniform_peer_rows(
            gather_views, parallel.pcp, local_rows=sum(_view_store_q(v) for v in gather_views if v.phase == "decode"),
        )
        key_gather = emit_pcp_kv_allgather_logical(
            op_id=prefix + ".kv_gather", source=rope.op_id, stage=stage, layer=plan.index,
            requests=requests, phase=mode, rows=peer_rows, width=kv_heads * width,
            pcp=parallel.pcp, dtype=model.activation_dtype,
        )
        nodes.append(key_gather)
        store_deps, key_source_id = (key_gather.op_id,), key_gather.op_id
        if cache_planes == MXFP8_E8M0_PACK_PAIR:
            value_gather = emit_pcp_kv_allgather_logical(
                op_id=prefix + ".value_gather", source=value_ready or prefix + ".qkv",
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                rows=peer_rows, width=kv_heads * v_width, pcp=parallel.pcp, dtype=model.activation_dtype,
            )
            nodes.append(value_gather)
            store_deps, value_source_id = (*store_deps, value_gather.op_id), value_gather.op_id
    store_dcp = max(1, layer_dcp_degree(plan, parallel) if not cacheless else 1)
    store_views = (
        tuple(v for v in views if v.phase == "prefill") + tuple(cohort_dec_views)
        if (dp_width > 1 and store_dcp > 1 and cohort_dec_views) else views
    )
    store_ranks = resolve_cp_rank_candidates(
        parallel, eff_cp=store_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
        local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        explicit_dp_cohort=explicit_dp_cohort, explicit_physical_rank=explicit_physical_rank,
    )
    store_rows = _dcp_store_rows(
        store_views, store_dcp=store_dcp, parallel=parallel, cp_interleave_size=cp_interleave_size,
        pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width, local_dp_pos=local_dp_pos,
        physical_rank=physical_rank, explicit_dp_cohort=explicit_dp_cohort, explicit_physical_rank=explicit_physical_rank,
    )
    store_ids: tuple[str, ...]
    if cacheless:
        store_ids = store_deps
    elif is_mxfp8_kv_path(key_fmt, value_fmt, cacheless=cacheless):
        mxfp8_result = emit_mxfp8_kv_write_logical(
            nodes, rope=rope, key_source_id=key_source_id, value_source_id=value_source_id,
            shared=shared, cacheless=cacheless, views=views, parallel=parallel, prefix=prefix,
            stage=stage, plan=plan, requests=requests, mode=mode, cache_planes=cache_planes,
            kv_heads=kv_heads, width=width, v_width=v_width, store_rows=store_rows,
            store_dcp=store_dcp, cp_interleave_size=cp_interleave_size, quant=quant,
            shared_format=shared_format, model=model, key_fmt=key_fmt, value_fmt=value_fmt,
            cache_ids=cache_ids, stage_of=stage_of, store_ranks=store_ranks,
            metadata_cache=metadata_cache, block_size=block_size,
        )
        store_ids = mxfp8_result.attention_dep_ids or store_deps
    elif shared:
        extra, owner_ready = shared_kv_input_logical(
            prefix=prefix, plan=plan, stage=stage, views=views,
            cache_ids=cache_ids or {}, stage_of=stage_of,
            parallel=parallel, quant=quant, mode=mode, model=model,
            rank_candidates=store_ranks, cp_interleave_size=cp_interleave_size)
        nodes.extend(extra)
        readiness = _barrier_node_logical(
            op_id=prefix + ".shared_cache_ready", deps=(rope.op_id, owner_ready),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
        )
        nodes.append(readiness)
        store_ids = (readiness.op_id,)
    else:
        store_ids = _emit_kv_store_planes_logical(
            nodes, prefix=prefix, key_deps=store_deps, value_deps=store_deps, combined_deps=store_deps,
            rows=store_rows, kv_heads=kv_heads, width=width, v_width=v_width,
            cache_planes=cache_planes, shared_format=shared_format, stage=stage, plan=plan,
            requests=requests, mode=mode, model=model, views=views, parallel=parallel, quant=quant,
            key_fmt=key_fmt, value_fmt=value_fmt,
        )
    return valid, pcp_prefill, store_ids


VALUE_COPY: Final[int] = 0
