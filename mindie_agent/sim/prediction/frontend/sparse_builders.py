# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble sparse-indexer metadata and normalize the offload declaration."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import BufferName, PortName, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    CachePageGeometry,
    CacheRepresentation,
    OpPortContract,
    OpQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import ARCH22_TOPK_LIMIT
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec

IMPLEMENTATION = 'ascend_sparse_mla_metadata'


def before_forward_logical(nodes: Sequence[LogicalOpNode], ready: str) -> tuple[LogicalOpNode, ...]:
    """Hoist ``pre_forward`` metadata groups ahead of layer execution on pure SSA nodes."""
    calls = [node for node in nodes if node.execution.lowering.metadata_schedule.text_or('') == 'pre_forward']
    if not calls:
        return tuple(nodes)
    ids = {node.op_id for node in calls}
    publications = tuple(
        node.op_id for node in calls
        if node.execution.memory.metadata_buffer_publication.value_or(False)
    )
    prepared = [
        replace(node, data_deps=(ready,))
        if node.execution.lowering.implementation == Slot.of(IMPLEMENTATION)
        else node
        for node in calls
    ]

    def with_publications(node: LogicalOpNode) -> LogicalOpNode:
        dependencies: dict[str, None] = dict.fromkeys((*node.data_deps, *publications))
        return replace(node, data_deps=tuple(dependencies))

    rest = [
        with_publications(node) if ready in node.data_deps else node
        for node in nodes if node.op_id not in ids
    ]
    return (*prepared, *rest)


def strip_case(model: ModelSpec, runtime: Software) -> tuple[ModelSpec, Software]:
    """Remove derived sparse_kv_offload declarations when unselected on case reuse."""
    memory_cfg = dict(runtime.memory)
    overrides = runtime.execution_overrides
    if overrides.sparse_kv_offload_base_page_groups.present:
        memory_cfg["cache_page_groups"] = [
            group.to_wire_dict() for group in overrides.sparse_kv_offload_base_page_groups.value
        ]
    clean_model = replace(
        model,
        cache_policy=replace(
            model.cache_policy,
            sparse_kv_offload=False,
            sparse_kv_offload_base_page_groups=EMPTY_SLOT,
        ),
    )
    clean_runtime = replace(
        runtime,
        memory=memory_cfg,
        execution_overrides=replace(
            overrides,
            sparse_kv_offload=False,
            sparse_kv_offload_budget=EMPTY_SLOT,
            sparse_kv_offload_base_page_groups=EMPTY_SLOT,
        ),
    )
    return clean_model, clean_runtime


def is_block_msa_indexer(plan: LayerPlan | None) -> bool:
    """Identify GQA block-maxima MSA indexers with Q heads sharded across TP."""
    if plan is None or plan.attention != "gqa":
        return False
    cand_blk = plan.candidate_block_size
    cand_topk = plan.candidate_topk_blocks
    idx_topk = plan.index_topk
    return (
        cand_blk > 0
        and cand_topk > 0
        and not plan.index_kpool_compress
        and (idx_topk <= 0 or cand_topk < idx_topk)
    )


_CACHE_ALIASES = {"fp8": "fp8_e4m3", "fp4": "mxfp4", "a4c4": "mxfp4", "bfloat16": "bf16", "float16": "fp16"}


_DTYPE_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "int32": "int32"}


V1_QK_DTYPES = frozenset({"bf16", "fp16"})


V1_OUTPUT_DTYPE = "int32"


V1_TOPK_MAX = 8192


V1_TOPK_MULTIPLE = 1024


V1_SPARSE_MODE_NONE = 0


V1_SPARSE_MODE_CAUSAL = 3


V1_INVALID_SENTINEL = -1


ARCH22_ID = "npu_arch_2201"


ARCH35_ID = "npu_arch_3510"


ARCH22_V1_MAX_HEADS = 64


ARCH35_V1_HEAD_COUNTS = frozenset({8, 16, 24, 32, 64})


def _normalize_dtype(value: str) -> str:
    text = str(value or "").strip().lower()
    return _DTYPE_ALIASES.get(text, _CACHE_ALIASES.get(text, text))


def normalize_indexer_arch_id(arch: str) -> str:
    """Resolve an arch preset, family or ArchId string to canonical Arch22/Arch35 ID."""
    text = str(arch or "").strip().lower()
    if not text:
        return ""
    if "3510" in text or "950" in text or text == "a5" or text.startswith("a5_"):
        return ARCH35_ID
    if "2201" in text or "910" in text or text in {"a2", "a3"} or text.startswith(("a2_", "a3_")):
        return ARCH22_ID
    return ""


def bf16_v1_lightning_domain_reason(
    *,
    arch_id: str,
    layers: Sequence[LayerPlan],
    query_dtype: str,
    cache_dtype: str,
    weight_dtype: str = "",
) -> str | None:
    """Verify CANN ``aclnnLightningIndexer`` (V1) host-tiling domain."""
    if arch_id not in {ARCH22_ID, ARCH35_ID}:
        return "v1_lightning_indexer_requires_ascend_arch22_or_arch35"
    q_dt = _normalize_dtype(query_dtype)
    k_dt = _normalize_dtype(cache_dtype)
    w_dt = _normalize_dtype(weight_dtype) or q_dt
    if q_dt != k_dt or q_dt not in V1_QK_DTYPES:
        return f"v1_lightning_indexer_qk_dtype_unsupported:{q_dt}/{k_dt}"
    if arch_id == ARCH35_ID:
        if w_dt != q_dt:
            return f"v1_arch35_weight_dtype_must_match_qk:{w_dt}!={q_dt}"
    elif w_dt not in {q_dt, "fp32"}:
        return f"v1_arch22_weight_dtype_unsupported:{w_dt}"
    for plan in layers:
        heads = plan.index_heads
        dim = plan.index_dim
        topk = plan.index_topk
        ratio = max(1, plan.compress_ratio)
        if ratio != 1:
            return f"v1_lightning_indexer_requires_uncompressed_ratio1:{ratio}"
        if dim != _DEFAULT_HEAD_DIM:
            return f"v1_lightning_indexer_requires_head_dim_{_DEFAULT_HEAD_DIM}:{dim}"
        if arch_id == ARCH35_ID and heads not in ARCH35_V1_HEAD_COUNTS:
            return f"v1_arch35_head_count_unsupported:{heads}"
        if arch_id == ARCH22_ID and not 1 <= heads <= ARCH22_V1_MAX_HEADS:
            return f"v1_arch22_head_count_unsupported:{heads}"
        if not 1 <= topk <= V1_TOPK_MAX or (topk > ARCH22_TOPK_LIMIT and topk % V1_TOPK_MULTIPLE != 0):
            return f"v1_lightning_indexer_sparse_count_unsupported:{topk}"
    return None


def default_bf16_lightning_policy(
    *,
    arch: str,
    layers: Sequence[LayerPlan],
    query_dtype: str,
    cache_dtype: str,
    packed_elements: int,
    weight_dtype: str,
    cp: int,
) -> tuple[Literal["v1", "v2", "analytical", "none"], str]:
    """Resolve the automatic BF16 LightningIndexer binding for a body."""
    unpooled = tuple(plan for plan in layers if plan.indexer and plan.index_kpool == 1)
    if not unpooled:
        return "none", "no_unpooled_indexer_layers"
    q_dt = _normalize_dtype(query_dtype)
    k_dt = _normalize_dtype(cache_dtype)
    if k_dt != "bf16" or packed_elements != 1:
        return "analytical", "lightning_indexer_requires_bf16_index_cache"
    if q_dt != "bf16":
        return "analytical", "lightning_indexer_requires_bf16_query"
    if cp != 1:
        return "analytical", "lightning_indexer_requires_cp1"
    if any(plan.candidate_filter for plan in unpooled):
        return "analytical", "lightning_indexer_disallows_candidate_filter"
    if any(plan.index_heads < 1 or plan.index_dim < 1 for plan in unpooled):
        return "analytical", "lightning_indexer_requires_declared_index_geometry"
    if any(plan.compress_ratio > 1 for plan in unpooled):
        return "v2", "declared_bf16_compressed_v2_lightning_indexer"
    reason = bf16_v1_lightning_domain_reason(
        arch_id=normalize_indexer_arch_id(arch), layers=unpooled, query_dtype=q_dt,
        cache_dtype=k_dt, weight_dtype=_normalize_dtype(weight_dtype) or q_dt,
    )
    if reason is None:
        return "v1", "declared_bf16_v1_lightning_indexer"
    return "analytical", reason


# Caller citations used when projecting source evidence.
_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')


_CALLER_MODELS_QWEN4_EXP_LIGHTNING_INDEXER_PY = SourceRef('', '', 'vllm_ascend/models/qwen4_exp/lightning_indexer.py', '')


BF16_V2_IMPLEMENTATION = "cann_bf16_lightning_indexer_v2_complete"


BF16_V2_RECIPE = "bf16_lightning_indexer_v2"


BF16_V2_SOURCE = DeclarationSource(
    name="LightningIndexerV2",
    repository=_CALLER_ASCEND_CALLER_REPOSITORY.repository,
    revision="3c1b834495af94efb2af1f1a91da2fc8bd18441e",
    path=_CALLER_MODELS_QWEN4_EXP_LIGHTNING_INDEXER_PY.relative_path,
    line=Slot.of(155),
    sha256="9af7711bcabc3becc4dc4b97dce81551b1307830e8c1d28ae181c5f6c1880b53",
)


_DEFAULT_COMPRESSION = 4


_DEFAULT_QUERY_HEADS = 4


_MAX_QUERY_HEADS = 64


_DEFAULT_HEAD_DIM = 128


_NATIVE_KV_HEADS = 1


_DEFAULT_TOPK = 512


_DEFAULT_KEY_PAGE_ROWS = 128


_CAUSAL_MASK_MODE = 3


BF16_V2_WEIGHT_DTYPES = frozenset({"fp32", "bf16", "fp16"})


INDEX_ELEMENT_BYTES = int(dtype_bytes("int32"))


_WEIGHTED_REDUCTION_OPS_PER_HEAD = 3


def _ceil_div(value: int, divisor: int) -> int:
    return -(-int(value) // int(divisor))


def _weighted_vector_ops(pairs: int, heads: int, kv_heads: int) -> int:
    """One weight multiply, ReLU and accumulate per head, then one sum."""
    return pairs * (_WEIGHTED_REDUCTION_OPS_PER_HEAD * heads - kv_heads)


def _sentinel_elements(spans: Sequence[tuple[int, int]], compression: int, topk: int, kv_heads: int) -> int:
    """Missing TopK slots initialized per query row and KV head."""
    total = 0
    for q, c in spans:
        short = max(0, min(q, topk * compression - c - 1))
        total += short * topk - _floor_sum(short, compression, 1, c + 1)
    return total * kv_heads


def _integer(value: JsonValue | None, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ModelingError("bf16_lightning_indexer_invalid_" + name)
    return value


def _compressed_rows(query_rows: int, context: int, compression: int) -> int:
    """Materialized compressed K rows for one contiguous span."""
    return (int(context) + int(query_rows)) // int(compression)


def _physical_key_pages(compressed_rows: int, key_rows_per_page: int) -> int:
    return _ceil_div(compressed_rows, key_rows_per_page)


def causal_pairs(query_rows: int, context: int, compression: int = _DEFAULT_COMPRESSION) -> int:
    """Independent rows see floor((context + row + 1) / compression) keys."""
    _integer(query_rows, "query_rows", minimum=1)
    _integer(context, "context")
    _integer(compression, "compression", minimum=1)
    return _floor_sum(query_rows, compression, 1, context + 1)


def _gather_spans(
    query_rows: int | None, context: int | None,
    query_lengths: Iterable[int] | None, context_lengths: Iterable[int] | None,
) -> tuple[tuple[int, int], ...]:
    queries = tuple(query_lengths or ())
    contexts = tuple(context_lengths or ())
    if bool(queries) != bool(contexts):
        raise ModelingError("bf16_lightning_indexer_incomplete_sequence_lengths")
    if queries:
        if len(queries) != len(contexts):
            raise ModelingError("bf16_lightning_indexer_incomplete_sequence_lengths")
        spans = []
        for q, c in zip(queries, contexts, strict=True):
            _integer(q, "query_length", minimum=1)
            _integer(c, "context_length")
            spans.append((q, c))
        total = sum(q for q, _ in spans)
        if query_rows is not None and _integer(query_rows, "query_rows", minimum=1) != total:
            raise ModelingError("bf16_lightning_indexer_query_rows_disagree_with_lengths")
        if context is not None and _integer(context, "context") != max(
                c for _, c in spans):
            raise ModelingError("bf16_lightning_indexer_context_disagrees_with_lengths")
        return tuple(spans)
    if query_rows is None or context is None:
        raise ModelingError("bf16_lightning_indexer_geometry_required")
    return ((_integer(query_rows, "query_rows", minimum=1),
             _integer(context, "context")),)


def _visible_rows(spans: Sequence[tuple[int, int]], compression: int) -> int:
    """Rows that own at least one visible compressed key."""
    return sum(max(0, q - max(0, compression - c - 1)) for q, c in spans)


def _topk_comparisons(
    pairs: int, topk: int, kv_heads: int, spans: Sequence[tuple[int, int]], compression: int,
) -> float:
    """Selection comparisons per (query row, KV head) domain.

    A heap selects TopK for K>1; Top1 is a maximum reduction over its visible
    candidates and therefore needs ``visible - 1`` comparisons, not zero.
    """
    if topk == 1:
        return max(0, pairs - _visible_rows(spans, compression)) * kv_heads
    return pairs * kv_heads * math.log2(topk)


def _logical_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def make_bf16_lightning_node_logical(
    *, query_rows: int | None = None, context: int | None = None,
    op_id: str = "lightning_indexer", deps: Iterable[str] = (),
    stage: int = 0, layer: int = 0, requests: Iterable[str] = (),
    phase: str = "prefill", stream: str = "",
    heads: int = _DEFAULT_QUERY_HEADS, head_dim: int = _DEFAULT_HEAD_DIM,
    topk: int = _DEFAULT_TOPK, compression: int = _DEFAULT_COMPRESSION,
    page_size: int = _DEFAULT_KEY_PAGE_ROWS, kv_heads: int = 1,
    query_dtype: str = "bf16", cache_dtype: str = "bf16", weight_dtype: str = "fp32",
    query_lengths: Iterable[int] | None = (), context_lengths: Iterable[int] | None = (),
    block_table_columns: int | None = None, cache_owner: int = 0,
    l2_capacity_bytes: int | None = None, exchange_grant: str | dict[str, JsonValue | None] | None = None,
    binding_revision: str = "unknown", runtime_version: str = "unknown",
) -> LogicalOpNode:
    """Emit one BF16 LightningIndexerV2 pure SSA ``LogicalOpNode`` with typed contracts."""
    spans = _gather_spans(query_rows, context, query_lengths, context_lengths)
    for name, value in (("heads", heads), ("head_dim", head_dim),
                        ("topk", topk), ("page_size", page_size),
                        ("kv_heads", kv_heads)):
        _integer(value, name, minimum=1)
    if heads % kv_heads:
        raise ModelingError("bf16_lightning_indexer_kv_heads_must_divide_heads")
    if kv_heads != _NATIVE_KV_HEADS or head_dim != _DEFAULT_HEAD_DIM or heads > _MAX_QUERY_HEADS:
        raise ModelingError("bf16_lightning_indexer_v2_domain_mismatch")
    cache_owner = _integer(cache_owner, "cache_owner", minimum=0)
    if l2_capacity_bytes is not None:
        l2_capacity_bytes = _integer(
            l2_capacity_bytes, "l2_capacity_bytes", minimum=0)
    grant_name = ""
    grant_bytes: int | JsonValue | None = None
    if exchange_grant is not None:
        if isinstance(exchange_grant, dict):
            grant_name = str(exchange_grant.get("name")
                             or exchange_grant.get("grant") or "")
            grant_bytes = exchange_grant.get("bytes")
        else:
            grant_name, grant_bytes = str(exchange_grant), None
        if not grant_name:
            raise ModelingError("bf16_lightning_indexer_exchange_grant_invalid")
        if grant_bytes is not None:
            grant_bytes = _integer(grant_bytes, "exchange_grant_bytes")
    if query_dtype != "bf16" or cache_dtype != "bf16":
        raise ModelingError("bf16_lightning_indexer_v2_domain_mismatch")
    weight_dtype = str(weight_dtype).strip().lower()
    if weight_dtype not in BF16_V2_WEIGHT_DTYPES:
        raise ModelingError("bf16_lightning_indexer_v2_domain_mismatch")
    rows = sum(q for q, _ in spans)
    pairs = sum(causal_pairs(q, c, compression) for q, c in spans)
    compressed_rows = tuple(_compressed_rows(q, c, compression) for q, c in spans)
    key_rows = sum(compressed_rows)
    key_pages = tuple(_physical_key_pages(count, page_size)
                      for count in compressed_rows)
    required_columns = max(key_pages)
    if block_table_columns is None:
        columns = required_columns
    else:
        columns = _integer(block_table_columns, "block_table_columns", minimum=1)
        if columns < required_columns:
            raise ModelingError("bf16_lightning_indexer_block_table_too_short")
    batch = len(spans)
    query_bytes = rows * heads * head_dim * dtype_bytes("bf16")
    key_bytes = key_rows * kv_heads * head_dim * dtype_bytes("bf16")
    weight_bytes = rows * heads * dtype_bytes(weight_dtype)
    metadata_bytes = batch * (2 + columns) * INDEX_ELEMENT_BYTES
    output_bytes = rows * kv_heads * topk * INDEX_ELEMENT_BYTES
    weighted_ops = _weighted_vector_ops(pairs, heads, kv_heads)
    comparison_ops = _topk_comparisons(pairs, topk, kv_heads, spans, compression)
    sentinel = _sentinel_elements(spans, compression, topk, kv_heads)
    total_vec_ops = weighted_ops + comparison_ops + sentinel
    read_bytes = query_bytes + key_bytes + weight_bytes + metadata_bytes
    qk_flops = 2 * pairs * heads * head_dim
    shape = (rows, heads, head_dim)
    output_shape = (rows, kv_heads, topk)
    query_port = TensorGeometry(PortName("query"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of(shape))
    key_port = TensorGeometry(
        PortName("key"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((sum(key_pages), page_size, kv_heads, head_dim)),
    )
    weight_port = TensorGeometry(
        PortName("weights"), dtype=Slot.of(DTypeCode(weight_dtype)), shape=Slot.of((rows, heads)),
    )
    output_port = TensorGeometry(PortName("indices"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of(output_shape))
    native_call = NativeCallDeclaration(
        abi_id=Slot.of("LightningIndexerV2"), implementation=Slot.of(BF16_V2_IMPLEMENTATION),
        source=Slot.of(BF16_V2_SOURCE), batch=Slot.of(batch), query_rows=Slot.of(rows), kv_rows=Slot.of(key_rows),
        block_size=Slot.of(page_size), inputs=(query_port, key_port, weight_port), outputs=(output_port,),
    )
    kernel = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=batch, query_tokens=rows,
        scanned_rows=key_rows, index_heads=heads, index_dim=head_dim,
        block_size=1, page_size=page_size, manager_block_size=page_size, topk_items=topk,
        fused_topk=True, compress_ratio=compression, request_spans=tuple((q, q + c) for q, c in spans),
        cache_dtype=parse_dtype_code(cache_dtype), query_dtype=parse_dtype_code(query_dtype),
        head_weight_dtype=parse_dtype_code(weight_dtype),
        layout_query="TND", layout_key="PA_BBND", sparse_mode=Slot.of(_CAUSAL_MASK_MODE),
    )
    evidence = OpaqueProvenance.from_pairs((
        ("binding_revision", binding_revision), ("runtime_version", runtime_version),
        ("dispatch_identity", "caller ABI and profiler boundary"),
    ))
    attention = OpAttentionContract(
        query_rows=Slot.of(rows), compress_ratio=Slot.of(compression), sel_topk=Slot.of(topk),
        block_table_columns=Slot.of(columns), page_size=Slot.of(page_size),
        cache_representation=Slot.of(CacheRepresentation(
            "index_k", DTypeCode.BF16, native_layer=Slot.of(cache_owner), layout=Slot.of("PA_BBND"),
        )),
        index_cache_page_geometry=Slot.of(CachePageGeometry(
            page_size=Slot.of(page_size), max_pages_per_request=Slot.of(required_columns),
            columns=Slot.of(columns), index_width=Slot.of(head_dim),
        )),
        lightning_indexer_work=Slot.of(ResourceWorkTerms(
            aic_flops=(("bf16", qk_flops),), aiv_ops=float(total_vec_ops), hbm_read_bytes=read_bytes,
            hbm_write_bytes=output_bytes, mte2_aic_bytes=query_bytes + key_bytes,
            mte2_aiv_bytes=weight_bytes + metadata_bytes, mte3_bytes=output_bytes,
        )),
    )
    role = _logical_role(phase)
    idx_builder = LogicalGraphBuilder(
        layer_idx=layer, role=role, stage=stage, requests=tuple(requests),
    )
    q_val = idx_builder.input("query", shape, DTypeCode.BF16)
    k_val = idx_builder.input("key", (sum(key_pages), page_size, kv_heads, head_dim), DTypeCode.BF16)
    w_val = idx_builder.input("weights", (rows, heads), parse_dtype_code(weight_dtype))
    idx_builder.sparse_indexer(
        q_val, k_val, kind="lightning_indexer", spec=kernel, output_dtype=Slot.of(DTypeCode.INT32),
        native_call=Slot.of(native_call), extra_inputs=((PortName("weights"), w_val),),
        name=op_id, stream=stream,
    )
    (emitted,) = idx_builder.emit_logical_nodes()
    return replace(
        emitted,
        data_deps=tuple(deps),
        source_boundary="kernel",
        ports=OpPortContract(
            layout_query=Slot.of("TND"), layout_key=Slot.of("PA_BBND"),
            native_tensor_view=Slot.of(query_port), tensor_inputs=native_call.inputs,
            tensor_outputs=native_call.outputs,
        ),
        quant=OpQuantContract(
            query_dtype=Slot.of(DTypeCode.BF16), kv_cache_dtype=Slot.of(DTypeCode.BF16),
            weight_dtype=Slot.of(DTypeCode(weight_dtype)), selection_output_dtype=Slot.of(DTypeCode.INT32),
        ),
        execution=OpExecutionContract(
            attention=attention,
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName("LightningIndexerV2")),
                implementation=Slot.of(BF16_V2_IMPLEMENTATION), native_source=Slot.of(BF16_V2_SOURCE),
                native_call=Slot.of(native_call),
            ),
            memory=OpMemoryContract(workspace=Slot.of(BufferName(grant_name)) if grant_name else EMPTY_SLOT),
            kernels=Slot.of(KernelExecutionDeclarations(
                sparse_indexer=Slot.of(kernel),
                workspace_bytes=Slot.of(float(grant_bytes)) if isinstance(grant_bytes, int) else EMPTY_SLOT,
            )),
        ),
        provenance=evidence,
    )
