# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve direct indexer geometry and BF16 caller policy."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.attention_common import _floor_sum

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.workload import RequestView


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def align(n: int, granule: int) -> int:
    return ceil_div(n, granule) * granule


def _normalize_dtype(value: str | None) -> str:
    text = str(value or "").strip().lower()
    return _DTYPE_ALIASES.get(text, _CACHE_ALIASES.get(text, text))


def normalize_indexer_arch_id(arch: str | None) -> str:
    """Resolve an arch preset, family or ArchId string to canonical Arch22/Arch35 ID."""
    text = str(arch or "").strip().lower()
    if not text:
        return ""
    if "3510" in text or "950" in text or text == "a5" or text.startswith("a5_"):
        return ARCH35_ID
    if "2201" in text or "910" in text or text in {"a2", "a3"} or text.startswith(("a2_", "a3_")):
        return ARCH22_ID
    return ""


@dataclass(frozen=True, slots=True)
class BF16LightningSelection:
    """Single-source BF16 LightningIndexer V1/V2 selection outcome."""

    mode: Literal["v1", "v2", "analytical", "none"]
    abi: str
    implementation: str
    reason: str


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
        heads = int((plan.index_heads if plan is not None else 0) or 0)
        dim = int((plan.index_dim if plan is not None else 0) or 0)
        topk = int((plan.index_topk if plan is not None else 0) or 0)
        ratio = max(1, int((plan.compress_ratio if plan is not None else 1) or 1))
        if ratio != 1:
            return f"v1_lightning_indexer_requires_uncompressed_ratio1:{ratio}"
        if dim != DEFAULT_INDEX_DIM:
            return f"v1_lightning_indexer_requires_head_dim_{DEFAULT_INDEX_DIM}:{dim}"
        if arch_id == ARCH35_ID and heads not in ARCH35_V1_HEAD_COUNTS:
            return f"v1_arch35_head_count_unsupported:{heads}"
        if arch_id == ARCH22_ID and not 1 <= heads <= ARCH22_V1_MAX_HEADS:
            return f"v1_arch22_head_count_unsupported:{heads}"
        if not 1 <= topk <= V1_TOPK_MAX or (topk > ARCH22_TOPK_LIMIT and topk % V1_TOPK_MULTIPLE != 0):
            return f"v1_lightning_indexer_sparse_count_unsupported:{topk}"
    return None


def select_bf16_lightning_indexer_policy(
    *,
    arch: str | None,
    layers: Sequence[LayerPlan],
    query_dtype: str | None,
    cache_dtype: str | None,
    packed_elements: int = 1,
    weight_dtype: str | None = "",
    cp: int = 1,
    raw_eager: bool = False,
    explicit_lowering: JsonValue | None = None,
    has_explicit_lowering: bool = False,
) -> BF16LightningSelection:
    """Single-source V1/V2 BF16 LightningIndexer policy shared by stack, compose and emit."""
    unpooled = tuple(p for p in layers if p.indexer and int(p.index_kpool or 1) == 1)
    if not unpooled:
        return BF16LightningSelection("none", "", "", "no_unpooled_indexer_layers")
    if raw_eager:
        return BF16LightningSelection("analytical", "", "analytical", "raw_eager_requested")
    if has_explicit_lowering:
        if explicit_lowering is None or explicit_lowering == "analytical":
            return BF16LightningSelection("analytical", "", "analytical", "explicit_analytical_preserved")
        if explicit_lowering == BF16_V2_IMPLEMENTATION:
            return BF16LightningSelection(
                "v2", LIGHTNING_V2_ABI, BF16_V2_IMPLEMENTATION, "explicit_implementation_preserved",
            )
        return BF16LightningSelection("none", "", str(explicit_lowering), "explicit_implementation_preserved")
    q_dt = _normalize_dtype(query_dtype)
    k_dt = _normalize_dtype(cache_dtype)
    if k_dt != "bf16" or int(packed_elements) != 1:
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_requires_bf16_index_cache")
    if q_dt != "bf16":
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_requires_bf16_query")
    if int(cp or 1) != 1:
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_requires_cp1")
    if any(bool(p.candidate_filter) for p in unpooled):
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_disallows_candidate_filter")
    if any(int(p.index_heads or 0) < 1 or int(p.index_dim or 0) < 1 for p in unpooled):
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_requires_declared_index_geometry")
    if any(max(1, int(p.compress_ratio or 1)) > 1 for p in unpooled):
        return BF16LightningSelection(
            "v2", LIGHTNING_V2_ABI, BF16_V2_IMPLEMENTATION, "declared_bf16_compressed_v2_lightning_indexer",
        )
    arch_id = normalize_indexer_arch_id(arch)
    v1_reason = bf16_v1_lightning_domain_reason(
        arch_id=arch_id,
        layers=unpooled,
        query_dtype=q_dt,
        cache_dtype=k_dt,
        weight_dtype=_normalize_dtype(weight_dtype) or q_dt,
    )
    if v1_reason is None:
        return BF16LightningSelection("v1", LIGHTNING_ABI, FAMILY, "declared_bf16_v1_lightning_indexer")
    return BF16LightningSelection("analytical", "", "analytical", v1_reason)


def is_block_msa_indexer(plan: LayerPlan | None) -> bool:
    """Single source of truth for GQA block-maxima MSA indexers (Q heads sharded across TP)."""
    if plan is None or str((plan.attention if plan is not None else "") or "") != "gqa":
        return False
    cand_blk = int((plan.candidate_block_size if plan is not None else 0) or 0)
    cand_topk = int((plan.candidate_topk_blocks if plan is not None else 0) or 0)
    idx_topk = int((plan.index_topk if plan is not None else 0) or 0)
    return (
        cand_blk > 0
        and cand_topk > 0
        and not bool(plan.index_kpool_compress if plan is not None else False)
        and (idx_topk <= 0 or cand_topk < idx_topk)
    )


def is_region_csa_indexer(plan: LayerPlan | None) -> bool:
    """Single source of truth for compressed region-score CSA indexers (cand_block == kpool)."""
    if plan is None or str((plan.attention if plan is not None else "") or "") != "gqa":
        return False
    kpool = int((plan.index_kpool if plan is not None else 1) or 1)
    cand_blk = int((plan.candidate_block_size if plan is not None else 0) or 0)
    cand_topk = int((plan.candidate_topk_blocks if plan is not None else 0) or 0)
    idx_topk = int((plan.index_topk if plan is not None else 0) or 0)
    return (
        bool(plan.index_kpool_compress if plan is not None else False)
        and kpool > 1
        and cand_blk == kpool
        and cand_topk > 0
        and (idx_topk <= 0 or cand_topk * cand_blk == idx_topk)
    )


def is_qsa_pooled_indexer(plan: LayerPlan | None) -> bool:
    """Single source of truth for pooled-K QSA indexers (LightningIndexerV2)."""
    if plan is None or str((plan.attention if plan is not None else "") or "") != "gqa":
        return False
    kpool = int((plan.index_kpool if plan is not None else 1) or 1)
    return (
        bool(plan.index_kpool_compress if plan is not None else False)
        and kpool > 1
        and not is_region_csa_indexer(plan)
    )


def _causal_request_pairs(
    q: int, scanned_rows: int, compress_ratio: int, residual_tokens: int,
) -> int:
    """Exact sum of causally visible compressed key rows for one right-aligned request."""
    if q <= 0 or scanned_rows <= 0:
        return 0
    total_orig = scanned_rows * compress_ratio + residual_tokens
    if q <= total_orig:
        return _floor_sum(q, compress_ratio, 1, total_orig - q + 1)
    return _floor_sum(total_orig, compress_ratio, 1, 1)


def _causal_active_queries(
    q: int, scanned_rows: int, compress_ratio: int, residual_tokens: int,
) -> int:
    """Queries in one right-aligned causal request with at least one visible key row."""
    if q <= 0 or scanned_rows <= 0:
        return 0
    total_orig = scanned_rows * compress_ratio + residual_tokens
    return min(q, max(0, total_orig - compress_ratio + 1))


def _span_scanned_rows(
    kv_tokens: int, max_scanned_rows: int, compress_ratio: int, max_residual: int,
) -> tuple[int, int]:
    step = max(1, compress_ratio)
    rows, rem = divmod(max(0, kv_tokens), step)
    if rows < max_scanned_rows or (rows == max_scanned_rows and rem <= max_residual):
        return rows, rem
    return max_scanned_rows, max_residual


def _region_request_pairs(q: int, kv_tokens: int, scanned_rows: int, compress_ratio: int) -> int:
    if q <= 0 or scanned_rows <= 0:
        return 0
    step = max(1, compress_ratio)
    history_base = max(0, kv_tokens - q)
    total = idx = 0
    while idx < q:
        raw_regions = (history_base + idx) // step
        regions = min(scanned_rows, raw_regions)
        until = (
            q if raw_regions >= scanned_rows
            else min(q, (raw_regions + 1) * step - history_base)
        )
        total += (until - idx) * regions
        idx = until
    return total


def _region_active_queries(q: int, kv_tokens: int, scanned_rows: int, compress_ratio: int) -> int:
    if q <= 0 or scanned_rows <= 0:
        return 0
    step = max(1, compress_ratio)
    history_base = max(0, kv_tokens - q)
    if history_base >= step:
        return q
    return max(0, q - (step - history_base))


def _spans_from_request_views(request_views: Sequence[RequestView]) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for req in request_views:
        if req.padding:
            continue
        raw_ranges = tuple(
            (int(start), int(end))
            for start, end in (req.query_ranges or ())
            if int(end) > int(start)
        )
        if raw_ranges:
            req_ctx = int(req.context)
            for start, end in raw_ranges:
                spans.append((end - start, req_ctx + end))
            continue
        q = int(req.logical_q_len)
        kv = int(req.kv_len)
        spans.append((q, kv))
    return tuple(spans)


def _kv_lens_to_spans(query_tokens: int, batch_size: int, kv_lens: Sequence[int]) -> tuple[tuple[int, int], ...]:
    q_base, q_rem = divmod(query_tokens, batch_size)
    return tuple(
        (q_base + (1 if i < q_rem else 0), int(kv))
        for i, kv in enumerate(kv_lens)
    )


FAMILY = "sparse_indexer"


LIGHTNING_ABI = cann_symbols.LightningIndexer


LIGHTNING_V2_ABI = cann_symbols.LightningIndexerV2


_CACHE_ALIASES = {"fp8": "fp8_e4m3", "fp4": "mxfp4", "a4c4": "mxfp4", "bfloat16": "bf16", "float16": "fp16"}


_DTYPE_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "int32": "int32"}


V1_QK_DTYPES = frozenset({"bf16", "fp16"})


V1_TOPK_MAX = 8192


V1_TOPK_MULTIPLE = 1024


ARCH22_ID = "npu_arch_2201"


ARCH35_ID = "npu_arch_3510"


ARCH22_V1_MAX_HEADS = 64


ARCH35_V1_HEAD_COUNTS = frozenset({8, 16, 24, 32, 64})


BF16_V2_IMPLEMENTATION = "cann_bf16_lightning_indexer_v2_complete"


ARCH22_TOPK_LIMIT = 2048


DEFAULT_INDEX_DIM = 128
