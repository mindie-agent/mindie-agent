# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared sparse indexer contract, work ledger, and finite pipeline lowering.

[Role] Convert query and S2 geometry into matrix, transfer, reduction and
  selection work. Bind leaf-specific score handoffs and selection schedules.
[Invariants] The descriptor and executable program use the same phase work.
  Physical tiles can include padding while useful dot FLOPs and the valid
  candidate extent follow the live rows.
[Timeouts & Locks] Planning uses a bounded set of tile shapes. Execution keeps
  only the active owners and their live tiles; no I/O or locks.
[Side-Effect Policy] Builds immutable plans for the caller's virtual engine.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from functools import partial
import math
from typing import Any, Literal

from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import expand_manager_block_ids, validate_index_cache_page_geometry

from ...engine import Allocation, Engine, Resource
from ...mechanism import OperatorPlan, Work
from ...ownership import read_role
from ...program import KernelProgram, ParallelProgram, PipelineProgram, RecipeContext, Stage
from ...results import FusedPipelineDescriptor, FusedPipelineSpec, PipelinePhase, WorkItem
from ...runtime.l2_residency import RawDieL2Bytes, resolve_usable_l2_bytes
from ...runtime.ring_buffer import RingBuffer
from ..attention.common import planning_sequence_spans, sequence_layout_metadata
from ..contracts import OperatorPlanningContext
from ..matrix.refill_steady import (
    PeriodicPipelineSpec,
    compact_periodic_peer_group,
    compact_periodic_pipeline,
)


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def align(n: int, granule: int) -> int:
    return ceil_div(n, granule) * granule


from ._lowering import S1Partition, S2Partition, _DisjointOwnerProgram, request_program, sort_ops

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
FAMILY = "sparse_indexer"

LIGHTNING_ABI = "aclnnLightningIndexer"
LIGHTNING_V2_ABI = "aclnnLightningIndexerV2"
QLI_V2_ABI = "aclnnQuantLightningIndexerV2"
VLLM_QLI_ABI = "VllmQuantLightningIndexer"
VLLM_QLI_ABIS = frozenset({VLLM_QLI_ABI, "vllm_quant_lightning_indexer_v2", "npu_quant_lightning_indexer_v2"})
QSA_ABI = "aclnnLightningIndexerQSA"
# The manifest's weight-free entry records the analytical overlay's provenance.
# The mounted QSA caller materializes uniform weights at the native boundary.
QSA_OVERLAY_SOURCE = SourceRef(
    repository="mindie-agent/sim", revision="c1bc55e59facc21a6a775da346e7ad7ae4909cfd",
    relative_path="mindie_sim/stacks/vllm_ascend/manifest.json",
    source_sha256="3a68c55fe152187f2ac4237622152c6b1be6cd514880ef210e3b6741d9518b7e",
)
MSA_ABI = "aclnnMsaIndexScore"
MSA_V2_ABI = "aclnnMsaIndexScoreV2"
REGION_ABI = "npu_indexer_region_score"
DSL_QSLI_ABI = "tilelang_dsl.quant_sparse_lightning_indexer"
MSA_ABIS = frozenset({MSA_ABI, MSA_V2_ABI})
QUANT_ABIS = VLLM_QLI_ABIS | {QLI_V2_ABI}
SUPPORTED_ABIS = MSA_ABIS | QUANT_ABIS | {
    LIGHTNING_ABI, LIGHTNING_V2_ABI, QSA_ABI, REGION_ABI, DSL_QSLI_ABI,
}

MSA_INDEX_SCORE_RECIPE = "msa_index_score_arch35"
MSA_INDEX_SCORE_V2_RECIPE = "msa_index_score_v2_arch35"
STEP5_REGION_SCORE_RECIPE = "step5_indexer_region_score_arch35"
LIGHTNING_INDEXER_QSA_RECIPE = "lightning_indexer_qsa_arch35"
SCORER_RECIPES = {
    MSA_ABI: MSA_INDEX_SCORE_RECIPE, MSA_V2_ABI: MSA_INDEX_SCORE_V2_RECIPE,
    REGION_ABI: STEP5_REGION_SCORE_RECIPE, QSA_ABI: LIGHTNING_INDEXER_QSA_RECIPE,
}
_CACHE_ALIASES = {"fp8": "fp8_e4m3", "fp4": "mxfp4", "a4c4": "mxfp4", "bfloat16": "bf16", "float16": "fp16"}
_CACHE_DTYPES = frozenset({"bf16", "fp16", "fp8_e4m3", "int8", "mxfp4"})
_DTYPE_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "int32": "int32"}
V1_QK_DTYPES = frozenset({"bf16", "fp16"})
V1_WEIGHT_DTYPES = frozenset({"bf16", "fp16", "fp32"})
V1_OUTPUT_DTYPE = "int32"
V1_LAYOUT_QUERY_SUPPORTED = frozenset({"TND", "BSND"})
V1_LAYOUT_KEY_SUPPORTED = frozenset({"PA_BSND", "TND", "BSND"})
V1_TOPK_MAX = 8192
V1_TOPK_MULTIPLE = 1024
V1_PAGE_SIZE_ALIGN = 16
V1_PAGE_SIZE_MAX = 1024
V1_SPARSE_MODE_NONE = 0
V1_SPARSE_MODE_CAUSAL = 3
V1_INVALID_SENTINEL = -1
ARCH22_ID = "npu_arch_2201"
ARCH35_ID = "npu_arch_3510"
ARCH22_V1_MAX_HEADS = 64
ARCH35_V1_HEAD_COUNTS = frozenset({8, 16, 24, 32, 64})
BF16_V2_IMPLEMENTATION = "cann_bf16_lightning_indexer_v2_complete"
BF16_BYTES = 2
FP32_BYTES = 4
INT32_BYTES = 4
PAIR_BYTES = FP32_BYTES + INT32_BYTES
MX_SCALE_GROUP = 32
MSA_SHORT_BLOCK = 16
MSA_SCORE_STRIDE_ALIGNMENT = 16
MSA_RETURN_INDICES_VALUES = 2
SORT_GROUP = 32
MERGE_FAN_IN = 4
ARCH22_FLUSH_BLOCKS = 4
ARCH22_SMALL_QUERY_MAX = 4
ARCH22_TOPK_LIMIT = 2048
ARCH22_SPLIT_RECORD_BYTES = 128  # Sixteen int64 fields per owner.
QLI_SPLIT_LIST_ALIGNMENT = 16
DEFAULT_S2_TILE = 512
SCORE_SLOTS = 2
SCORE_SLOT_NAME = "index_score"
DEFAULT_INDEX_DIM = 128
REGION_INDEX_DIM = 256
LIGHTNING_V2_MAX_HEAD_GROUP = 64
ARCH22_QLI_HEADS = 64
ARCH22_QLI_DIM = 128
ARCH22_QLI_HEAD_REDUCE_M = 16
RADIX_BINS = 256
DSL_TRUNK_ITEMS = 16384
MIN_INTERIOR_TILES = 3
COMPACT_TILE_THRESHOLD = 8
COMPACT_S1_THRESHOLD = 8
_COMPACT_PROBE_BASE = 4
_COMPACT_STEP_MIN = 2
_UNDECLARED_POOL_CAPACITY_BYTES = 1e18
_COMPACT_REL_TOL = 1e-11
_COMPACT_TRACE_TOL = 1e-12
_MIN_AFFINE_POINTS = 3
_RING_EVEN_BASE = 2
_RING_ODD_BASE = 3
_RING_SLOPE_VERIFY_N = 6
_RING_PRE_SLOPE_MAX = 4
_RING_BISECT_SPLIT_MIN = 4
_MS_PER_SECOND = 1000.0
LIGHTNING_V1_TILER = SourceRef(
    repository="cann/ops-transformer",
    revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
    relative_path="attention/lightning_indexer/op_host/lightning_indexer_tiling.cpp",
    source_sha256="66bb1e54e086487e3e1bc5d5515d3e16df81ed63babc2502f249b0b79b4d896b",
)
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/lightning_indexer/op_host/lightning_indexer_tiling.cpp",
        source_sha256="66bb1e54e086487e3e1bc5d5515d3e16df81ed63babc2502f249b0b79b4d896b",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/lightning_indexer_v2/op_host/lightning_indexer_v2_tiling.cpp",
        source_sha256="b8988f5bdc1ccf8900c2a7853c4edf012f8cb99f6e9b5af40af56167bcd9aade",
    ),
)


def _normalize_dtype(value: Any) -> str:
    text = str(value or "").strip().lower()
    return _DTYPE_ALIASES.get(text, _CACHE_ALIASES.get(text, text))


def normalize_indexer_arch_id(arch: Any) -> str:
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
    layers: Sequence[Any],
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
        heads = int(getattr(plan, "index_heads", 0) or 0)
        dim = int(getattr(plan, "index_dim", 0) or 0)
        topk = int(getattr(plan, "index_topk", 0) or 0)
        ratio = max(1, int(getattr(plan, "compress_ratio", 1) or 1))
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
    arch: Any,
    layers: Sequence[Any],
    query_dtype: Any,
    cache_dtype: Any,
    packed_elements: int = 1,
    weight_dtype: Any = "",
    cp: int = 1,
    raw_eager: bool = False,
    explicit_lowering: Any = None,
    has_explicit_lowering: bool = False,
) -> BF16LightningSelection:
    """Single-source V1/V2 BF16 LightningIndexer policy shared by stack, compose and emit."""
    unpooled = tuple(p for p in layers if getattr(p, "indexer", False) and int(getattr(p, "index_kpool", 1) or 1) == 1)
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
    if any(bool(getattr(p, "candidate_filter", False)) for p in unpooled):
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_disallows_candidate_filter")
    if any(int(getattr(p, "index_heads", 0) or 0) < 1 or int(getattr(p, "index_dim", 0) or 0) < 1 for p in unpooled):
        return BF16LightningSelection("analytical", "", "analytical", "lightning_indexer_requires_declared_index_geometry")
    if any(max(1, int(getattr(p, "compress_ratio", 1) or 1)) > 1 for p in unpooled):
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


def is_block_msa_indexer(plan) -> bool:
    """Single source of truth for GQA block-maxima MSA indexers (Q heads sharded across TP)."""
    if plan is None or str(getattr(plan, "attention", "") or "") != "gqa":
        return False
    cand_blk = int(getattr(plan, "candidate_block_size", 0) or 0)
    cand_topk = int(getattr(plan, "candidate_topk_blocks", 0) or 0)
    idx_topk = int(getattr(plan, "index_topk", 0) or 0)
    return (
        cand_blk > 0
        and cand_topk > 0
        and not bool(getattr(plan, "index_kpool_compress", False))
        and (idx_topk <= 0 or cand_topk < idx_topk)
    )


def is_region_csa_indexer(plan) -> bool:
    """Single source of truth for compressed region-score CSA indexers (cand_block == kpool)."""
    if plan is None or str(getattr(plan, "attention", "") or "") != "gqa":
        return False
    kpool = int(getattr(plan, "index_kpool", 1) or 1)
    cand_blk = int(getattr(plan, "candidate_block_size", 0) or 0)
    cand_topk = int(getattr(plan, "candidate_topk_blocks", 0) or 0)
    idx_topk = int(getattr(plan, "index_topk", 0) or 0)
    return (
        bool(getattr(plan, "index_kpool_compress", False))
        and kpool > 1
        and cand_blk == kpool
        and cand_topk > 0
        and (idx_topk <= 0 or cand_topk * cand_blk == idx_topk)
    )


def is_qsa_pooled_indexer(plan) -> bool:
    """Single source of truth for pooled-K QSA indexers (LightningIndexerV2)."""
    if plan is None or str(getattr(plan, "attention", "") or "") != "gqa":
        return False
    kpool = int(getattr(plan, "index_kpool", 1) or 1)
    return (
        bool(getattr(plan, "index_kpool_compress", False))
        and kpool > 1
        and not is_region_csa_indexer(plan)
    )


def _integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"sparse_indexer_invalid_{name}:{value!r}")


def unsupported(code: str, message: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability=FAMILY, entry="sparse_indexer.build",
        code=f"sparse_indexer_{code}", message=message,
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


def _causal_block_rows(
    req_q: int, block_end: int, scanned_rows: int, compress_ratio: int, residual_tokens: int,
    *, exclude_current: bool = False,
) -> int:
    """Causally visible compressed S2 extent for a query block ending at ``block_end``."""
    if scanned_rows <= 0 or block_end <= 0:
        return 0
    total_orig = scanned_rows * compress_ratio + residual_tokens
    if exclude_current:
        history_base = max(0, total_orig - req_q)
        return min(scanned_rows, (history_base + block_end - 1) // compress_ratio)
    end_orig = total_orig - (req_q - block_end)
    if end_orig <= 0:
        return 0
    return min(scanned_rows, end_orig // compress_ratio)


def _sum_floor_range(lo: int, hi: int, a: int, b: int, d: int) -> int:
    """Exact sum_{i=lo}^{hi-1} floor((a + b * i) / d) for a + b * lo >= 0, b >= 0, d > 0."""
    if hi <= lo:
        return 0
    return _floor_sum(hi - lo, d, b, a + b * lo)


def _count_floor_mod(lo: int, hi: int, a: int, b: int, d: int, m: int, r: int) -> int:
    """Exact count of i in [lo, hi) with floor((a + b * i) / d) % m == r."""
    if hi <= lo:
        return 0
    return (
        _sum_floor_range(lo, hi, a + (m - r) * d, b, m * d)
        - _sum_floor_range(lo, hi, a + (m - 1 - r) * d, b, m * d)
    )


def _first_ge(lo: int, hi: int, a: int, b: int, d: int, target: int) -> int:
    """Smallest i in [lo, hi] such that (a + b * i) // d >= target."""
    need = target * d - a
    if need <= lo * b:
        return lo
    idx = ceil_div(need, b)
    return hi if idx >= hi else idx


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


def _spans_from_request_views(request_views: Sequence[Any]) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for req in request_views:
        if getattr(req, "padding", False):
            continue
        raw_ranges = tuple(
            (int(start), int(end))
            for start, end in (getattr(req, "query_ranges", ()) or ())
            if int(end) > int(start)
        )
        if raw_ranges:
            req_ctx = int(req.context)
            for start, end in raw_ranges:
                spans.append((end - start, req_ctx + end))
            continue
        q = int(getattr(req, "logical_q_len", getattr(req, "q_len", 0)))
        kv = int(getattr(req, "kv_len", int(getattr(req, "context", 0)) + q))
        spans.append((q, kv))
    return tuple(spans)


def _kv_lens_to_spans(query_tokens: int, batch_size: int, kv_lens: Sequence[int]) -> tuple[tuple[int, int], ...]:
    q_base, q_rem = divmod(query_tokens, batch_size)
    return tuple(
        (q_base + (1 if i < q_rem else 0), int(kv))
        for i, kv in enumerate(kv_lens)
    )


@dataclass(frozen=True, slots=True)
class SparseIndexerContract:
    query_tokens: int
    scanned_rows: int
    index_heads: int
    index_dim: int
    block_size: int = 1
    topk_items: int = ARCH22_TOPK_LIMIT
    fused_topk: bool = True
    cache_dtype: str = "bf16"
    has_head_weights: bool = True
    has_mask3_sort: bool = False
    abi: str = LIGHTNING_ABI
    s2_splits: int = 1
    s2_tile_size: int = DEFAULT_S2_TILE
    batch_size: int = 1
    shared_prefix: bool = False
    causal: bool = True
    is_sparse_count_over_2k: bool = False
    return_choice: int | None = None
    compress_ratio: int = 1
    residual_tokens: int = 0
    native_split_core: bool = True
    request_spans: tuple[tuple[int, int], ...] = ()
    query_dtype: str = ""
    head_weight_dtype: str = ""
    page_size: int = 0
    manager_block_size: int = 0
    layout_query: str = ""
    layout_key: str = ""
    output_dtype: str = V1_OUTPUT_DTYPE
    return_values: bool = False
    sparse_mode: int | None = None
    invalid_sentinel: int = V1_INVALID_SENTINEL

    def __post_init__(self) -> None:
        if self.abi in MSA_ABIS and self.return_choice is not None:
            object.__setattr__(self, "fused_topk", self.return_choice != 0)
        if self.query_dtype:
            object.__setattr__(self, "query_dtype", _normalize_dtype(self.query_dtype))
        if self.head_weight_dtype:
            object.__setattr__(self, "head_weight_dtype", _normalize_dtype(self.head_weight_dtype))
        if self.output_dtype:
            object.__setattr__(self, "output_dtype", _normalize_dtype(self.output_dtype))
        if self.request_spans:
            normalized = tuple(
                tuple(span) if isinstance(span, (list, tuple)) else span
                for span in self.request_spans
            )
            object.__setattr__(self, "request_spans", normalized)

    @property
    def effective_query_dtype(self) -> str:
        return self.query_dtype or self.cache_dtype

    @property
    def effective_head_weight_dtype(self) -> str:
        if self.head_weight_dtype:
            return self.head_weight_dtype
        if self.abi in {LIGHTNING_V2_ABI, QSA_ABI, REGION_ABI}:
            return "fp32"
        if self.cache_dtype in {"bf16", "int8"}:
            return "bf16"
        if self.cache_dtype == "fp16":
            return "fp16"
        return "fp32"

    @property
    def head_weight_item_bytes(self) -> int:
        return FP32_BYTES if self.effective_head_weight_dtype == "fp32" else BF16_BYTES

    @property
    def effective_sparse_mode(self) -> int:
        if self.sparse_mode is not None:
            return self.sparse_mode
        return V1_SPARSE_MODE_CAUSAL if self.causal else V1_SPARSE_MODE_NONE

    @property
    def effective_manager_block_size(self) -> int:
        return self.manager_block_size or self.page_size

    @property
    def pages_per_manager_block(self) -> int:
        mgr = self.effective_manager_block_size
        if self.page_size <= 0 or mgr <= 0:
            return 1
        return mgr // self.page_size

    def expand_manager_block_ids(self, manager_block_ids: Sequence[int]) -> tuple[int, ...]:
        """Expand allocator manager block IDs into physical kernel-page IDs."""
        return expand_manager_block_ids(
            manager_block_ids,
            manager_block_size=self.effective_manager_block_size,
            kernel_block_size=self.page_size,
        )

    def physical_key_view_pages(self, scanned_rows: int | None = None) -> int:
        """Physical kernel-page count for the PA_BSND key view and expanded block table."""
        rows = self.scanned_rows if scanned_rows is None else int(scanned_rows)
        mgr = self.effective_manager_block_size
        if rows <= 0 or mgr <= 0 or self.page_size <= 0:
            return 0
        manager_blocks = ceil_div(rows, mgr)
        return manager_blocks * self.pages_per_manager_block

    def _span_pairs(self, q_i: int, kv_i: int) -> tuple[int, int, int]:
        scanned_i, residual_i = _span_scanned_rows(
            kv_i, self.scanned_rows, self.compress_ratio, self.residual_tokens,
        )
        if q_i <= 0 or scanned_i <= 0:
            return 0, scanned_i, residual_i
        if not self.causal:
            return q_i * scanned_i, scanned_i, residual_i
        if self.abi == REGION_ABI:
            return _region_request_pairs(q_i, kv_i, self.scanned_rows, self.compress_ratio), scanned_i, residual_i
        return _causal_request_pairs(q_i, scanned_i, self.compress_ratio, residual_i), scanned_i, residual_i

    @property
    def useful_pairs(self) -> int:
        if self.query_tokens <= 0 or self.scanned_rows <= 0:
            return 0
        if self.request_spans:
            return sum(self._span_pairs(q_i, kv_i)[0] for q_i, kv_i in self.request_spans)
        if not self.causal:
            return self.query_tokens * self.scanned_rows
        q_base, extra = divmod(self.query_tokens, self.batch_size)
        total = 0
        if self.abi == REGION_ABI:
            kv_tokens = self.scanned_rows * max(1, self.compress_ratio) + self.residual_tokens
            if extra:
                total += extra * _region_request_pairs(
                    q_base + 1, kv_tokens, self.scanned_rows, self.compress_ratio,
                )
            if q_base:
                total += (self.batch_size - extra) * _region_request_pairs(
                    q_base, kv_tokens, self.scanned_rows, self.compress_ratio,
                )
            return total
        if extra:
            total += extra * _causal_request_pairs(
                q_base + 1, self.scanned_rows, self.compress_ratio, self.residual_tokens,
            )
        if q_base:
            total += (self.batch_size - extra) * _causal_request_pairs(
                q_base, self.scanned_rows, self.compress_ratio, self.residual_tokens,
            )
        return total

    @property
    def matrix_flops(self) -> int:
        return 2 * self.useful_pairs * self.index_heads * self.index_dim

    @property
    def matrix_dtype(self) -> str:
        return self.cache_dtype

    @property
    def cache_row_bytes(self) -> int:
        if self.cache_dtype == "int8" and self.abi in QUANT_ABIS:
            return self.index_dim + BF16_BYTES
        return cache_row_bytes(self.cache_dtype, self.index_dim)

    @property
    def score_items(self) -> int:
        return ceil_div(self.scanned_rows, self.block_size)

    @property
    def packed_index_items(self) -> int:
        return self.topk_items + self.compress_ratio - 1

    @property
    def arch22_retained_items(self) -> int:
        return self.topk_items if self.is_sparse_count_over_2k else max(self.topk_items, ARCH22_TOPK_LIMIT)

    @property
    def msa_score_heads(self) -> int:
        return 1 if self.block_size == MSA_SHORT_BLOCK else self.index_heads

    @property
    def msa_score_stride(self) -> int:
        return align(max(1, self.score_items), MSA_SCORE_STRIDE_ALIGNMENT)

    @property
    def aiv_scale_bytes(self) -> int:
        if self.abi in QUANT_ABIS and self.cache_dtype in {"fp8_e4m3", "int8"}:
            return self.cache_row_bytes - self.index_dim
        return 0


def cache_row_bytes(cache_dtype: str, dim: int) -> int:
    """Packed E2M1 payload and E8M0 group scales, or the dense row storage."""
    cache_dtype = _CACHE_ALIASES.get(cache_dtype, cache_dtype)
    if cache_dtype == "mxfp4":
        return ceil_div(dim, 2) + ceil_div(dim, MX_SCALE_GROUP)
    if cache_dtype in {"fp8_e4m3", "int8"}:
        return dim + FP32_BYTES  # Per-row quantization scale.
    if cache_dtype in V1_QK_DTYPES:
        return dim * BF16_BYTES
    raise unsupported("cache_dtype", f"Unsupported index cache dtype {cache_dtype!r}")


def validate_contract(contract: SparseIndexerContract) -> None:
    for name in ("index_heads", "index_dim", "block_size", "topk_items",
                 "s2_splits", "s2_tile_size", "batch_size"):
        _integer(name, getattr(contract, name))
    _integer("query_tokens", contract.query_tokens, minimum=0)
    _integer("scanned_rows", contract.scanned_rows, minimum=0)
    _integer("compress_ratio", contract.compress_ratio)
    _integer("residual_tokens", contract.residual_tokens, minimum=0)
    _integer("page_size", contract.page_size, minimum=0)
    _integer("manager_block_size", contract.manager_block_size, minimum=0)
    if type(contract.invalid_sentinel) is not int:
        raise ModelingError(f"sparse_indexer_invalid_sentinel:{contract.invalid_sentinel!r}")
    if contract.residual_tokens >= contract.compress_ratio:
        raise ModelingError("sparse_indexer_residual_tokens_must_fit_compress_ratio")
    if contract.abi not in SUPPORTED_ABIS:
        raise unsupported("abi", f"Unsupported sparse indexer ABI {contract.abi!r}")
    if contract.cache_dtype not in _CACHE_DTYPES:
        raise unsupported("cache_dtype", f"Unsupported index cache dtype {contract.cache_dtype!r}")
    if contract.query_dtype and contract.query_dtype not in _CACHE_DTYPES:
        raise unsupported("query_dtype", f"Unsupported index query dtype {contract.query_dtype!r}")
    if contract.head_weight_dtype and contract.head_weight_dtype not in V1_WEIGHT_DTYPES:
        raise unsupported("head_weight_dtype", f"Unsupported head weight dtype {contract.head_weight_dtype!r}")
    if contract.sparse_mode is not None:
        if type(contract.sparse_mode) is not int or contract.sparse_mode not in {V1_SPARSE_MODE_NONE, V1_SPARSE_MODE_CAUSAL}:
            raise ModelingError(f"sparse_indexer_invalid_sparse_mode:{contract.sparse_mode!r}")
        if contract.abi == LIGHTNING_ABI and (contract.sparse_mode == V1_SPARSE_MODE_CAUSAL) != bool(contract.causal):
            raise ModelingError(f"sparse_indexer_sparse_mode_causal_mismatch:{contract.sparse_mode}:{contract.causal}")
    if contract.abi == LIGHTNING_ABI:
        if contract.output_dtype != V1_OUTPUT_DTYPE:
            raise unsupported("v1_output_dtype", f"{LIGHTNING_ABI} requires int32 sparse_indices, got {contract.output_dtype!r}")
        if contract.page_size > 0 and (contract.page_size % V1_PAGE_SIZE_ALIGN != 0 or contract.page_size > V1_PAGE_SIZE_MAX):
            raise ModelingError(f"sparse_indexer_invalid_page_size:{contract.page_size}")
        if contract.manager_block_size > 0:
            if contract.page_size <= 0:
                raise ModelingError(f"sparse_indexer_invalid_page_size:{contract.page_size}")
            validate_index_cache_page_geometry(
                contract.manager_block_size, contract.page_size, require_v1_bounds=True,
            )
        if contract.layout_query and contract.layout_query not in V1_LAYOUT_QUERY_SUPPORTED:
            raise ModelingError(f"sparse_indexer_invalid_layout_query:{contract.layout_query!r}")
        if contract.layout_key and contract.layout_key not in V1_LAYOUT_KEY_SUPPORTED:
            raise ModelingError(f"sparse_indexer_invalid_layout_key:{contract.layout_key!r}")
        if (contract.layout_query and contract.layout_key
                and contract.layout_key != "PA_BSND" and contract.layout_query != contract.layout_key):
            raise ModelingError(f"sparse_indexer_non_pa_layout_mismatch:{contract.layout_query}!={contract.layout_key}")
        if contract.return_values and contract.layout_key == "PA_BSND":
            raise ModelingError("sparse_indexer_return_values_disallows_pa_bsnd")
    if contract.abi in QUANT_ABIS | {LIGHTNING_V2_ABI} and contract.has_head_weights is not True:
        raise ModelingError(f"sparse_indexer_v2_requires_head_weights:{contract.abi}")
    if contract.abi == QSA_ABI and type(contract.has_head_weights) is not bool:
        raise ModelingError("sparse_indexer_invalid_has_head_weights")
    choice = contract.return_choice
    if choice is not None and (contract.abi not in MSA_ABIS or type(choice) is not int
                               or not 0 <= choice <= MSA_RETURN_INDICES_VALUES):
        raise ModelingError(f"sparse_indexer_invalid_return_choice:{choice!r}")
    if (contract.abi in MSA_ABIS and contract.block_size == MSA_SHORT_BLOCK
            and contract.fused_topk):
        raise ModelingError("sparse_indexer_msa_block16_disallows_fused_topk")
    if contract.abi == MSA_ABI and contract.fused_topk:
        raise ModelingError("sparse_indexer_msa_v1_returns_scores")
    if contract.request_spans:
        span_q = 0
        for span in contract.request_spans:
            if not isinstance(span, tuple) or len(span) != 2:
                raise ModelingError(f"sparse_indexer_invalid_request_span:{span!r}")
            q_i, kv_i = span
            _integer("request_query_tokens", q_i, minimum=0)
            _integer("request_kv_tokens", kv_i, minimum=0)
            span_q += q_i
        if span_q != contract.query_tokens:
            raise ModelingError(
                f"sparse_indexer_request_spans_query_mismatch:{span_q}!={contract.query_tokens}"
            )


@dataclass(frozen=True, slots=True)
class PhaseWork:
    name: str
    work: Work = field(default_factory=Work)
    aic: bool = False
    metadata: dict[str, int | bool | str] = field(default_factory=dict)


def vector(name: str, ops: int, **metadata: int | bool | str) -> PhaseWork:
    return PhaseWork(name, Work(resources={"vector": ops}), metadata=metadata)


def pair_merge(name: str, incoming: int, retained: int, output: int, **metadata) -> PhaseWork:
    return vector(name, incoming + retained, input_pair_bytes=(incoming + retained) * PAIR_BYTES,
                  output_pair_bytes=output * PAIR_BYTES, **metadata)


def indexer_contract(op: OpSpec, ctx: OperatorPlanningContext, default_abi: str) -> SparseIndexerContract:
    metadata = dict(op.metadata)
    raw = dict(metadata.get("indexer_contract") or metadata.get("scorer_geometry") or {})
    abi = raw.get("abi") or metadata.get("native_kind")
    if abi is not None and ctx.requested_abi is not None and abi != ctx.requested_abi:
        raise unsupported("abi_conflict", f"Requested {ctx.requested_abi!r} for an {abi!r} operator")
    abi = ctx.requested_abi or abi or default_abi
    required = {"query_tokens", "scanned_rows", "index_heads", "index_dim"}
    if not required <= raw.keys():
        raise unsupported("missing_geometry", f"{op.op_id} requires {sorted(required - raw.keys())}")
    raw.setdefault("has_head_weights", abi not in MSA_ABIS)
    dtype = raw.get("cache_dtype", "bf16").lower()
    raw["cache_dtype"] = _CACHE_ALIASES.get(dtype, dtype)
    raw["abi"] = abi
    if not raw.get("request_spans"):
        if ctx.requests:
            req_spans = _spans_from_request_views(ctx.requests)
            if req_spans and sum(q for q, _ in req_spans) == int(raw["query_tokens"]):
                raw["request_spans"] = req_spans
        elif isinstance(metadata.get("kv_lens"), (list, tuple)):
            batch = int(raw.get("batch_size", 1))
            raw_kv = metadata["kv_lens"]
            if len(raw_kv) == batch:
                raw["request_spans"] = _kv_lens_to_spans(int(raw["query_tokens"]), batch, raw_kv)
    contract = SparseIndexerContract(**{f.name: raw[f.name] for f in fields(SparseIndexerContract)
                                       if f.name in raw})
    validate_contract(contract)
    return contract


def _effective_scanned_rows(contract: SparseIndexerContract) -> int:
    """Maximum S2 rows visible to any query under the uniform contract."""
    if contract.abi == REGION_ABI and contract.causal and contract.scanned_rows > 0:
        total_orig = contract.scanned_rows * contract.compress_ratio + contract.residual_tokens
        max_q = ceil_div(contract.query_tokens, contract.batch_size) if contract.query_tokens > 0 else 0
        max_pos = max(total_orig, max_q) - 1
        return min(contract.scanned_rows, max(0, max_pos) // contract.compress_ratio)
    return contract.scanned_rows


def _has_varying_causal_rows(contract: SparseIndexerContract, query_block_size: int) -> bool:
    """True iff causal right-aligned masking varies visible rows across query blocks."""
    eff_rows = _effective_scanned_rows(contract)
    if not contract.causal or eff_rows <= 0:
        return False
    max_q = ceil_div(contract.query_tokens, contract.batch_size)
    if max_q <= query_block_size:
        return False
    return _causal_block_rows(
        max_q, query_block_size, contract.scanned_rows,
        contract.compress_ratio, contract.residual_tokens,
        exclude_current=(contract.abi == REGION_ABI),
    ) < eff_rows


def _request_contract_spans(contract: SparseIndexerContract, ctx: OperatorPlanningContext):
    step = max(1, contract.compress_ratio)
    if not ctx.requests:
        if not contract.request_spans:
            return
        q_offset = kv_offset = 0
        for q, kv in contract.request_spans:
            if contract.abi == REGION_ABI:
                history_base = max(0, kv - q)
                idx = 0
                while idx < q:
                    raw_regions = (history_base + idx) // step
                    regions = min(contract.scanned_rows, raw_regions)
                    until = (
                        q if raw_regions >= contract.scanned_rows
                        else min(q, (raw_regions + 1) * step - history_base)
                    )
                    yield (
                        replace(contract, query_tokens=until - idx, batch_size=1,
                                scanned_rows=regions, causal=False, request_spans=()),
                        (q_offset + idx, kv_offset),
                    )
                    idx = until
            else:
                scanned, residual = _span_scanned_rows(
                    kv, contract.scanned_rows, step, contract.residual_tokens,
                )
                yield (
                    replace(contract, query_tokens=q, batch_size=1,
                            scanned_rows=scanned, residual_tokens=residual, request_spans=()),
                    (q_offset, kv_offset),
                )
            q_offset += q
            kv_offset += kv
        return
    spans = planning_sequence_spans(ctx, "TND")
    reqs = tuple(ctx.requests) if ctx.requests and len(ctx.requests) == len(spans) else (None,) * len(spans)
    for req, (q, kv, q_offset, kv_offset, padding) in zip(reqs, spans, strict=True):
        if padding:
            continue
        raw_ranges = tuple(
            (int(start), int(end))
            for start, end in (getattr(req, "query_ranges", ()) or ())
            if int(end) > int(start)
        ) if req is not None else ()
        if raw_ranges:
            req_ctx = int(req.context)
            local_q_offset = q_offset
            for start, end in raw_ranges:
                chunk_q = end - start
                if contract.abi == REGION_ABI:
                    history_base = req_ctx + start
                    idx = 0
                    while idx < chunk_q:
                        raw_regions = (history_base + idx) // step
                        regions = min(contract.scanned_rows, raw_regions)
                        until = (
                            chunk_q if raw_regions >= contract.scanned_rows
                            else min(chunk_q, (raw_regions + 1) * step - history_base)
                        )
                        yield (
                            replace(contract, query_tokens=until - idx, batch_size=1,
                                    scanned_rows=regions, causal=False, request_spans=()),
                            (local_q_offset + idx, kv_offset),
                        )
                        idx = until
                else:
                    chunk_kv = req_ctx + end
                    scanned, residual = _span_scanned_rows(
                        chunk_kv, contract.scanned_rows, step, contract.residual_tokens,
                    )
                    yield (
                        replace(contract, query_tokens=chunk_q, batch_size=1,
                                scanned_rows=scanned, residual_tokens=residual, request_spans=()),
                        (local_q_offset, kv_offset),
                    )
                local_q_offset += chunk_q
            continue
        if contract.abi == REGION_ABI:
            history_base = max(0, kv - q)
            idx = 0
            while idx < q:
                raw_regions = (history_base + idx) // step
                regions = min(contract.scanned_rows, raw_regions)
                until = (
                    q if raw_regions >= contract.scanned_rows
                    else min(q, (raw_regions + 1) * step - history_base)
                )
                yield (
                    replace(contract, query_tokens=until - idx, batch_size=1,
                            scanned_rows=regions, causal=False, request_spans=()),
                    (q_offset + idx, kv_offset),
                )
                idx = until
        else:
            scanned, residual = _span_scanned_rows(
                kv, contract.scanned_rows, step, contract.residual_tokens,
            )
            yield (
                replace(contract, query_tokens=q, batch_size=1,
                        scanned_rows=scanned, residual_tokens=residual, request_spans=()),
                (q_offset, kv_offset),
            )


def request_contracts(contract: SparseIndexerContract, ctx: OperatorPlanningContext):
    for request, _ in _request_contract_spans(contract, ctx):
        yield request


def _spans_match_uniform_contract(contract: SparseIndexerContract) -> bool:
    """Return True when ``request_spans`` carries no shape detail beyond the uniform contract."""
    spans = contract.request_spans
    if not spans or contract.abi == REGION_ABI or len(spans) != contract.batch_size:
        return False
    q_base, q_rem = divmod(contract.query_tokens, contract.batch_size)
    for i, (q_i, kv_i) in enumerate(spans):
        if q_i != q_base + (1 if i < q_rem else 0):
            return False
        scanned_i, residual_i = _span_scanned_rows(
            kv_i, contract.scanned_rows, contract.compress_ratio, contract.residual_tokens,
        )
        if scanned_i != contract.scanned_rows or residual_i != contract.residual_tokens:
            return False
    return True


def _minimum_indexer_io(contract: SparseIndexerContract) -> tuple[float, float, float, float]:
    """Conservative physical (hbm, mte2, mte3, vector_ops) lower bound for L* soundness."""
    pairs = contract.useful_pairs
    if contract.request_spans:
        active_q = 0
        max_scanned = 0
        block_max_raw = 0
        for q_i, kv_i in contract.request_spans:
            span_pairs, scanned_i, residual_i = contract._span_pairs(q_i, kv_i)
            if span_pairs <= 0:
                continue
            if contract.abi == REGION_ABI and contract.causal:
                visible_i = (
                    min(contract.scanned_rows, (kv_i - 1) // max(1, contract.compress_ratio))
                    if kv_i > 0 else 0
                )
            else:
                visible_i = scanned_i
            max_scanned = max(max_scanned, visible_i)
            if not contract.causal:
                active_q += q_i
            elif contract.abi == REGION_ABI:
                active_q += _region_active_queries(q_i, kv_i, contract.scanned_rows, contract.compress_ratio)
            else:
                active_q += _causal_active_queries(q_i, scanned_i, contract.compress_ratio, residual_i)
            if contract.block_size > 1:
                block_max_raw += max(0, span_pairs - q_i * ceil_div(scanned_i, contract.block_size))
        k_rows = max_scanned
    else:
        if pairs and contract.causal:
            q_base, extra = divmod(contract.query_tokens, contract.batch_size)
            if contract.abi == REGION_ABI:
                kv_tokens = contract.scanned_rows * max(1, contract.compress_ratio) + contract.residual_tokens
                active_q = (
                    extra * _region_active_queries(q_base + 1, kv_tokens, contract.scanned_rows, contract.compress_ratio)
                    + (contract.batch_size - extra) * _region_active_queries(q_base, kv_tokens, contract.scanned_rows, contract.compress_ratio)
                )
                k_rows = (
                    min(contract.scanned_rows, (kv_tokens - 1) // max(1, contract.compress_ratio))
                    if kv_tokens > 0 else 0
                )
            else:
                active_q = (
                    extra * _causal_active_queries(q_base + 1, contract.scanned_rows, contract.compress_ratio, contract.residual_tokens)
                    + (contract.batch_size - extra) * _causal_active_queries(q_base, contract.scanned_rows, contract.compress_ratio, contract.residual_tokens)
                )
                k_rows = contract.scanned_rows
        else:
            active_q = contract.query_tokens if pairs else 0
            k_rows = contract.scanned_rows if pairs else 0
        block_max_raw = max(0, pairs - contract.query_tokens * contract.score_items) if (contract.block_size > 1 and pairs) else 0
    q_elem = float(cache_row_bytes(contract.cache_dtype, contract.index_dim))
    q_bytes = float(active_q * contract.index_heads) * q_elem
    k_bytes = float(k_rows) * float(contract.cache_row_bytes) if pairs else 0.0
    out_items = contract.topk_items if contract.fused_topk else contract.score_items
    out_heads = contract.msa_score_heads if contract.abi in MSA_ABIS else 1
    out_elem = float(INT32_BYTES if contract.fused_topk else FP32_BYTES)
    out_bytes = float(contract.query_tokens * out_heads * out_items) * out_elem
    if contract.abi in MSA_ABIS:
        head_max = (contract.index_heads - contract.msa_score_heads) * pairs
        block_max = block_max_raw * contract.msa_score_heads
        vec_ops = float(head_max + block_max)
    elif contract.abi in QUANT_ABIS and contract.cache_dtype == "int8":
        # Arch22 QLI V2 executes head reduction on FP16 Cube, leaving key descale on AIV.
        vec_ops = float(pairs)
    else:
        vec_ops = float(pairs * contract.index_heads)
    read_b = q_bytes + k_bytes
    return read_b + out_bytes, read_b, out_bytes, vec_ops


def make_op(
    contract: SparseIndexerContract, *, op_id: str, deps: tuple[str, ...] = (),
    stage: int = 0, layer: int = 0, requests: tuple[str, ...] = (),
    phase: str = "decode", recipe: str | None = None, source: SourceRef | None = None,
    request_views: Sequence[Any] | None = None, kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> OpSpec:
    dtype = _CACHE_ALIASES.get(contract.cache_dtype, contract.cache_dtype)
    if dtype != contract.cache_dtype:
        contract = replace(contract, cache_dtype=dtype)
    if not contract.request_spans:
        if request_views is not None:
            spans = _spans_from_request_views(request_views)
            if spans:
                contract = replace(contract, request_spans=spans)
        elif kv_lens is not None:
            if len(kv_lens) != contract.batch_size:
                raise ModelingError(
                    f"sparse_indexer_kv_lens_batch_mismatch:{len(kv_lens)}!={contract.batch_size}"
                )
            if query_lens is not None:
                if len(query_lens) != contract.batch_size:
                    raise ModelingError(
                        f"sparse_indexer_query_lens_batch_mismatch:{len(query_lens)}!={contract.batch_size}"
                    )
                inferred = tuple((int(q_i), int(kv_i)) for q_i, kv_i in zip(query_lens, kv_lens))
            else:
                inferred = _kv_lens_to_spans(contract.query_tokens, contract.batch_size, kv_lens)
                if contract.causal and any(q_i > kv_i > 0 for q_i, kv_i in inferred):
                    raise ModelingError(
                        "sparse_indexer_kv_lens_requires_query_lens"
                    )
            contract = replace(contract, request_spans=inferred)
    validate_contract(contract)
    items = contract.topk_items if contract.fused_topk else contract.score_items
    shape = (contract.query_tokens, items)
    padded_shape = shape
    returns = ()
    meta = {"indexer_contract": asdict(contract), "native_kind": contract.abi}
    if contract.abi == LIGHTNING_ABI:
        meta["query_dtype"] = contract.effective_query_dtype
        if contract.has_head_weights:
            meta["weight_dtype"] = contract.effective_head_weight_dtype
        meta["selection_output_dtype"] = contract.output_dtype
        meta["sparse_mode"] = contract.effective_sparse_mode
        meta["invalid_sentinel"] = contract.invalid_sentinel
        meta["outputs"] = ("sparse_indices", "sparse_values") if contract.return_values else ("sparse_indices",)
        if contract.fused_topk:
            meta["fused_members"] = ("index_scores", "index_topk")
        if contract.page_size > 0:
            meta["page_size"] = contract.page_size
            meta["kernel_block_size"] = contract.page_size
            meta["manager_block_size"] = contract.effective_manager_block_size
            meta["pages_per_manager_block"] = contract.pages_per_manager_block
            phys_pages = contract.physical_key_view_pages()
            meta["key_view_shape"] = (phys_pages, contract.page_size, 1, contract.index_dim)
            meta["block_table_columns"] = phys_pages
        if contract.layout_query:
            meta["layout_query"] = contract.layout_query
        if contract.layout_key:
            meta["layout_key"] = contract.layout_key
        if contract.return_values:
            returns = ("sparse_values",)
            meta["values_dtype"] = contract.effective_query_dtype
    if contract.request_spans and len(contract.request_spans) == contract.batch_size:
        q_base, q_rem = divmod(contract.query_tokens, contract.batch_size)
        if all(q_i == q_base + (1 if i < q_rem else 0) for i, (q_i, _) in enumerate(contract.request_spans)):
            meta["kv_lens"] = tuple(kv_i for _, kv_i in contract.request_spans)
    if contract.abi in MSA_ABIS:
        shape = (contract.msa_score_heads, *shape)
        padded_shape = shape if contract.fused_topk else (*shape[:-1], contract.msa_score_stride)
        meta["output_shape"] = padded_shape
        if contract.return_choice == MSA_RETURN_INDICES_VALUES:
            returns = ("values",)
            meta.update(values_shape=shape, values_dtype="fp32")
    if source is not None:
        meta["native_source"] = source.to_dict()
        # Existing scorer callers expose this structural record in exports.
        meta["scorer_geometry"] = meta["indexer_contract"].copy()
    hbm_bytes, mte2_bytes, mte3_bytes, vector_ops = _minimum_indexer_io(contract)
    return OpSpec(
        op_id=op_id, deps=deps, family="indexer", recipe=recipe or FAMILY,
        phase=phase, stage=stage, layer=layer, requests=requests,
        semantic_shape=shape, local_shape=shape, padded_shape=padded_shape, launch_shape=padded_shape,
        dtype="int32" if contract.fused_topk else "fp32", flops=contract.matrix_flops,
        matrix_flops=((contract.matrix_dtype, contract.matrix_flops),),
        vector_ops=vector_ops, hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        source_boundary="kernel", returns=returns, metadata=tuple(sorted(meta.items())),
    )


TileSelection = Callable[[SparseIndexerContract, int, int, int, int], tuple[PhaseWork, ...]]
OwnerSelection = Callable[[SparseIndexerContract, int], tuple[PhaseWork, ...]]


@dataclass(frozen=True, slots=True)
class Lowering:
    implementation: str
    tiling: str
    tile_size: int
    score_path: str
    tile_selection: TileSelection | None = None
    owner_selection: OwnerSelection | None = None
    flush_period: int = 1
    score_align: int = 1
    slots: int = 1
    gm_score_row: bool = False
    aivs_per_aic: int = 1
    query_block_size: int = 1
    handoff_query_alignment: int = 1
    gm_key_staging: bool = False
    score_row_item_bytes: int = FP32_BYTES
    owner_score_row: bool = False
    handoff_item_bytes: int = FP32_BYTES
    head_weight_item_bytes: int | None = None
    handoff_alignment: int = 1
    handoff_columns: Callable[[int], int] | None = None
    score_slot_bytes: int = 0
    score_row_read_align: int = 1
    cube_head_reduce_fp16: bool = False

    def __post_init__(self) -> None:
        if self.head_weight_item_bytes is None:
            default = FP32_BYTES if self.implementation in {LIGHTNING_V2_ABI, REGION_ABI} else BF16_BYTES
            object.__setattr__(self, "head_weight_item_bytes", default)

    def handoff_bytes(self, rows: int, heads: int, queries: int) -> int:
        if self.gm_key_staging:
            rows = self.tile_size
        columns = self.handoff_columns(rows) if self.handoff_columns else align(rows, self.score_align)
        m = align(queries, self.handoff_query_alignment) * heads
        destination_bytes = ceil_div(columns * m * self.handoff_item_bytes, self.aivs_per_aic)
        return self.aivs_per_aic * align(destination_bytes, self.handoff_alignment)


def owner_pairs(ctx: OperatorPlanningContext, aivs_per_aic: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    owners = ctx.stream_owners
    aics = (owners.aic or owners.pool_aic) if owners else ()
    aivs = (owners.aiv or owners.pool_aiv) if owners else ()
    active_aic = frozenset((aics or range(ctx.datapath.aic_count))[:ctx.effective_aic_cores])
    active_aiv = frozenset((aivs or range(ctx.datapath.aiv_count))[:ctx.effective_aiv_cores])
    return tuple((aic, siblings[:aivs_per_aic]) for aic, paired in ctx.datapath.aic_aiv_pairs
                 if aic in active_aic
                 and len(siblings := tuple(aiv for aiv in paired if aiv in active_aiv)) >= aivs_per_aic)


def _unroll_small_pipeline(prog: PipelineProgram) -> KernelProgram:
    """Unroll a small PipelineProgram into a DAG-isomorphic KernelProgram."""
    if prog.count <= 0:
        return KernelProgram(())
    emitted: list[Stage] = []
    stage_tail: dict[str, str] = {}
    tile_events: dict[int, dict[str, str]] = {}
    tile_retires: list[str | None] = []
    for index in range(prog.count):
        stages = tuple(prog.tile(index))
        previous = dict(stage_tail)
        slot_gate = tile_retires[index - prog.slots] if index >= prog.slots else None
        slot = index % prog.slots
        local: dict[str, str] = {}
        consumed: set[str] = set()
        for stage in stages:
            if stage.after:
                consumed.update(stage.after)
            deps = [local[key] for key in stage.after]
            if not stage.after and slot_gate is not None:
                deps.append(slot_gate)
            deps.extend(previous[key] for key in stage.previous if key in previous)
            for dep_name, lag in stage.previous_lags:
                target = index - lag
                if target >= 0 and dep_name in tile_events.get(target, {}):
                    deps.append(tile_events[target][dep_name])
            if stage.name in stage_tail:
                deps.append(stage_tail[stage.name])
            uname = f"t{index}_{stage.name}"
            acq = tuple(
                Allocation(f"{a.name}_s{slot}", a.pool, a.size, a.units) for a in stage.acquire
            )
            fr = tuple(
                Allocation(f"{a.name}_s{slot}", a.pool, a.size, a.units) for a in stage.free
            )
            emitted.append(replace(
                stage, name=uname, after=tuple(dict.fromkeys(deps)),
                previous=(), previous_lags=(), acquire=acq, free=fr,
            ))
            local[stage.name] = stage_tail[stage.name] = uname
        tile_events[index] = local
        sinks = tuple(dict.fromkeys(local[st.name] for st in stages if st.name not in consumed))
        if len(sinks) == 1:
            tile_retires.append(sinks[0])
        elif sinks:
            rname = f"t{index}_retire"
            emitted.append(Stage(rname, after=sinks))
            tile_retires.append(rname)
        else:
            tile_retires.append(slot_gate)
    return KernelProgram(tuple(emitted))


def _steady_program_span_ms(prog: KernelProgram) -> float:
    """Extract exact steady-state span_ms from a compacted KernelProgram."""
    for st in prog.stages:
        if st.name.startswith("steady_pipeline"):
            for key, cap in st.caps.items():
                if cap > 0.0 and st.work.get(key, 0.0) > 0.0:
                    return float(st.work[key]) / float(cap)
            if st.latency > 0.0:
                return float(st.latency)
    return 0.0


def _collect_program_work_groups(
    prog: KernelProgram,
    unit_group_work: dict[tuple[str, tuple[int, ...]], float],
    mult: int = 1,
) -> None:
    """Accumulate (resource, placement_units) -> work from a flat or nested KernelProgram."""
    for st in prog.stages:
        if st.program is not None:
            if isinstance(st.program, KernelProgram):
                _collect_program_work_groups(st.program, unit_group_work, mult)
            elif isinstance(st.program, ParallelProgram):
                for br in st.program.programs:
                    if isinstance(br, KernelProgram):
                        _collect_program_work_groups(br, unit_group_work, mult)
        for key, val in st.work.items():
            if val:
                units = tuple(sorted(set(st.placement.get(key, ()))))
                unit_group_work[(key, units)] = unit_group_work.get((key, units), 0.0) + float(val) * mult


def _build_serial_phase_lookup(
    ctx: RecipeContext, owner: tuple[int, tuple[int, ...]], aic_count: int, aiv_count: int,
) -> tuple[dict[tuple[bool, str], tuple[str, tuple[int, ...], float, float] | None], tuple[str, tuple[int, ...], float] | None]:
    """Precompute per-owner (phys, units, eff_rate, scale) for allocation-free serial PhaseWork."""
    aic, aivs = owner
    role_table: dict[tuple[bool, str], tuple[str, tuple[int, ...], float, float] | None] = {}
    for is_aic in (True, False):
        for role, phys in ctx.resource_names.items():
            if is_aic:
                units = tuple(sorted(set(ctx.owned(aic, aic_count, (role,)).get(phys, ()))))
            else:
                units = tuple(sorted({u for aiv in aivs for u in ctx.owned(aiv, aiv_count, (role,)).get(phys, ())}))
            declared = ctx.resource_units.get(role, 1)
            eff_rate = float(ctx.rates[phys]) * (len(units) / declared) if units else float(ctx.rates[phys])
            role_table[(is_aic, role)] = (phys, units, eff_rate, 1.0)
        for sm_role, (res_role, sm_rate) in ctx.service_modes.items():
            base = role_table.get((is_aic, res_role))
            if base is not None:
                phys, units, eff_rate, _ = base
                scale = float(ctx.rates[phys]) * _MS_PER_SECOND / float(sm_rate)
                role_table[(is_aic, sm_role)] = (phys, units, eff_rate, scale)
        if (is_aic, "mte3") not in role_table:
            role_table[(is_aic, "mte3")] = None
    cube_base = role_table.get((True, "cube"))
    cube_info = (cube_base[0], cube_base[1], cube_base[2]) if cube_base is not None else None
    return role_table, cube_info


def _eval_serial_phases_fast(
    ctx: RecipeContext,
    lookup: tuple[dict[tuple[bool, str], tuple[str, tuple[int, ...], float, float] | None], tuple[str, tuple[int, ...], float] | None],
    phases: tuple[PhaseWork, ...],
    queries: int = 1,
) -> tuple[float, dict[tuple[str, tuple[int, ...]], float], tuple[str | None, ...] | None] | None:
    """Exact 0-ULP serial duration, unit-group work, and bottleneck argmax without Stage allocations."""
    role_table, cube_info = lookup
    total_t = 0.0
    wg: dict[tuple[str, tuple[int, ...]], float] = {}
    argmax_list: list[str | None] = []
    q_scale = float(queries)
    for phase in phases:
        w = phase.work
        demand: dict[str, tuple[float, tuple[int, ...], float]] = {}
        if w.matrix:
            if cube_info is None:
                return None
            c_phys, c_units, c_rate = cube_info
            bound_mat = ctx.bind(Work(matrix=w.matrix))
            c_amt = float(bound_mat.get(c_phys, 0.0)) * q_scale
            if c_amt:
                demand[c_phys] = (c_amt, c_units, c_rate)
        for role, raw_amt in w.resources.items():
            if not raw_amt:
                continue
            key = (phase.aic, role)
            if key not in role_table:
                return None
            info = role_table[key]
            if info is None:
                continue
            phys, units, eff_rate, scale = info
            amt = float(raw_amt) * q_scale * scale
            prev = demand.get(phys)
            if prev is None:
                demand[phys] = (amt, units, eff_rate)
            else:
                demand[phys] = (prev[0] + amt, prev[1], prev[2])
        dur = 0.0
        winner: str | None = None
        tied = False
        for phys, (amt, units, eff_rate) in demand.items():
            wg[(phys, units)] = wg.get((phys, units), 0.0) + amt
            t_r = amt / eff_rate
            if t_r > dur:
                dur = t_r
                winner = phys
                tied = False
            elif t_r == dur and winner is not None:
                tied = True
        total_t += dur
        argmax_list.append(None if tied else winner)
    has_untracked = any(w is None and (ph.work.matrix or ph.work.resources) for w, ph in zip(argmax_list, phases))
    return total_t, wg, (None if has_untracked else tuple(argmax_list))


def _ring_probe_signature(
    start_ev, end_ev, all_evs: list[tuple[int, str, Any, dict[str, float], tuple]],
    tile_evs: list[dict[str, Any]], n_cnt: int,
    probe_rates: dict[str, float], vec_phys: str, fix_phys: str, hbm_phys: str,
    *, need_sig: bool = True,
) -> tuple[float, tuple | None, _RingWcWitness | None, _RingShiftWitness | None]:
    """Extract duration, exact per-resource event signature, vector WC witness, and shift witness."""
    t0_r = float(start_ev.time)
    dur = float(end_ev.time) - t0_r
    if not need_sig:
        return dur, None, None, _extract_ring_shift_witness(t0_r, tile_evs, n_cnt - 1)
    last_ti = n_cnt - 1
    by_res: dict[str, list[tuple[float, int, int]]] = {}
    post_by_res: dict[str, list[tuple[float, int, int]]] = {}
    bind_preds: list[tuple[int, tuple[int, ...]]] = []
    post_bind: list[tuple[int, tuple[int, ...]]] = []
    mr_flags: list[tuple[int, tuple[int, ...]]] = []
    post_mr: list[tuple[int, tuple[int, ...]]] = []
    tail2_vec_min_s: float | None = None
    tail2_vec_max_e: float | None = None
    tail2_vec_work = 0.0
    earlier_vec_max_e = -1.0
    prev_vec_start: float | None = None
    prev_vec_work = 0.0
    pre_cube_names = frozenset({"key_load", "key_scale_load", "load_operands"})
    for idx_e, (ti, sname, ev, swork, deps) in enumerate(all_evs):
        st_t = float(ev.started) - t0_r
        en_t = float(ev.time) - t0_r
        is_last_pre = ti == last_ti and sname in pre_cube_names
        for rk, rv in swork.items():
            if not rv:
                continue
            by_res.setdefault(rk, []).append((st_t, 0, idx_e))
            by_res[rk].append((en_t, 1, idx_e))
            if not is_last_pre:
                post_by_res.setdefault(rk, []).append((st_t, 0, idx_e))
                post_by_res[rk].append((en_t, 1, idx_e))
            if rk == vec_phys:
                if ti >= last_ti - 1:
                    tail2_vec_work += float(rv)
                    if tail2_vec_min_s is None or st_t < tail2_vec_min_s:
                        tail2_vec_min_s = st_t
                    if tail2_vec_max_e is None or en_t > tail2_vec_max_e:
                        tail2_vec_max_e = en_t
                    if ti == last_ti - 1:
                        prev_vec_work += float(rv)
                        if prev_vec_start is None or st_t < prev_vec_start:
                            prev_vec_start = st_t
                elif en_t > earlier_vec_max_e:
                    earlier_vec_max_e = en_t
        if len(deps) > 1:
            tol_d = _COMPACT_TRACE_TOL * max(1.0, abs(float(ev.started)))
            mx = max(float(d.time) for d in deps)
            bp = (idx_e, tuple(i for i, d in enumerate(deps) if float(d.time) >= mx - tol_d))
            bind_preds.append(bp)
            if not is_last_pre:
                post_bind.append(bp)
        if len(swork) > 1:
            d_act = en_t - st_t
            tol_m = _COMPACT_TRACE_TOL * max(1.0, d_act)
            flags = (idx_e, tuple(
                -1 if (float(rv) / probe_rates[rk]) - d_act < -tol_m
                else (1 if (float(rv) / probe_rates[rk]) - d_act > tol_m else 0)
                for rk, rv in sorted(swork.items())
            ))
            mr_flags.append(flags)
            if not is_last_pre:
                post_mr.append(flags)

    def _orders(src: dict[str, list[tuple[float, int, int]]]) -> dict[str, tuple]:
        out: dict[str, tuple] = {}
        for rk in sorted(src):
            ord_r: list[tuple] = []
            last_t: float | None = None
            bkt: list[tuple[int, int]] = []
            for ts_e, ke, ie in sorted(src[rk]):
                if last_t is not None and abs(ts_e - last_t) <= _COMPACT_TRACE_TOL * max(1.0, abs(ts_e)):
                    bkt.append((ke, ie))
                else:
                    if bkt:
                        ord_r.append(tuple(sorted(bkt)))
                    bkt = [(ke, ie)]
                    last_t = ts_e
            if bkt:
                ord_r.append(tuple(sorted(bkt)))
            out[rk] = tuple(ord_r)
        return out

    res_orders = _orders(by_res)
    post_orders = _orders(post_by_res)
    full_sig = (
        (tuple(sorted(res_orders.items())), tuple(bind_preds), tuple(mr_flags)),
        (tuple(sorted(post_orders.items())), tuple(post_bind), tuple(post_mr)),
    )
    wc_info = _extract_ring_wc_witness(
        t0_r, end_ev, all_evs, tile_evs, last_ti, probe_rates, vec_phys, fix_phys, hbm_phys,
        tail2_vec_min_s, tail2_vec_max_e, tail2_vec_work, earlier_vec_max_e,
        prev_vec_start, prev_vec_work, res_orders,
    )
    shift_info = _extract_ring_shift_witness(t0_r, tile_evs, last_ti)
    return dur, full_sig, wc_info, shift_info


@dataclass(frozen=True, slots=True)
class _RingWcWitness:
    vec_min_s: float
    ho_start: float
    ho_dur: float
    prev_vec_solo_end: float
    prev_kd_end: float
    prev_store_dur: float
    vec_max_e: float
    hbm_order: tuple


@dataclass(frozen=True, slots=True)
class _RingShiftWitness:
    prev_ho_end: float
    last_lo_end: float
    last_kl_end: float
    prev_ksl_end: float
    last_ksl_end: float
    prev_store_start: float
    lag2_release_end: float


def _extract_ring_wc_witness(
    t0_r: float, end_ev, all_evs: list, tile_evs: list[dict[str, Any]], last_ti: int,
    probe_rates: dict[str, float], vec_phys: str, fix_phys: str, hbm_phys: str,
    tail2_vec_min_s: float | None, tail2_vec_max_e: float | None, tail2_vec_work: float,
    earlier_vec_max_e: float, prev_vec_start: float | None, prev_vec_work: float,
    res_orders: dict[str, tuple],
) -> _RingWcWitness | None:
    """Return vector work-conservation witness when last two tiles saturate vector without gaps."""
    if not (vec_phys and fix_phys and tail2_vec_min_s is not None and tail2_vec_max_e is not None and prev_vec_start is not None and last_ti >= 1):
        return None
    if earlier_vec_max_e > tail2_vec_min_s + _COMPACT_TRACE_TOL:
        return None
    vec_ideal = tail2_vec_work / probe_rates[vec_phys]
    if abs((tail2_vec_max_e - tail2_vec_min_s) - vec_ideal) > _COMPACT_TRACE_TOL * max(1.0, vec_ideal):
        return None
    ho_ev = tile_evs[last_ti].get("score_handoff")
    store_ev = tile_evs[last_ti].get("score_row_store")
    prev_store_ev = tile_evs[last_ti - 1].get("score_row_store")
    prev_kd_ev = tile_evs[last_ti - 1].get("key_descale")
    ksl_ev = tile_evs[last_ti].get("key_scale_load") or tile_evs[last_ti].get("key_load")
    if not (ho_ev and store_ev and prev_store_ev and prev_kd_ev and ksl_ev):
        return None
    if abs((float(store_ev.started) - t0_r) - tail2_vec_max_e) > _COMPACT_TRACE_TOL * max(1.0, tail2_vec_max_e):
        return None
    if abs((float(end_ev.time) - t0_r) - (float(store_ev.time) - t0_r)) > _COMPACT_TRACE_TOL:
        return None
    _, _, _, last_work, _ = all_evs[-1]
    solo_store = max((float(rv) / probe_rates[rk] for rk, rv in last_work.items() if rv), default=0.0)
    if abs((float(store_ev.time) - float(store_ev.started)) - solo_store) > _COMPACT_TRACE_TOL * max(1.0, solo_store):
        return None
    if float(prev_store_ev.started) <= float(ksl_ev.time) + _COMPACT_TRACE_TOL:
        return None
    if float(prev_store_ev.time) >= float(store_ev.started) - _COMPACT_TRACE_TOL:
        return None
    return _RingWcWitness(
        vec_min_s=tail2_vec_min_s,
        ho_start=float(ho_ev.started) - t0_r,
        ho_dur=float(ho_ev.time) - float(ho_ev.started),
        prev_vec_solo_end=prev_vec_start + prev_vec_work / probe_rates[vec_phys],
        prev_kd_end=float(prev_kd_ev.time) - t0_r,
        prev_store_dur=float(prev_store_ev.time) - float(prev_store_ev.started),
        vec_max_e=tail2_vec_max_e,
        hbm_order=res_orders.get(hbm_phys, ()),
    )


def _extract_ring_shift_witness(t0_r: float, tile_evs: list[dict[str, Any]], last_ti: int) -> _RingShiftWitness | None:
    """Return boundary timestamps proving exact rigid translation from n=2 to n=3 tiles."""
    if last_ti < 1:
        return None
    prev_t = tile_evs[last_ti - 1]
    last_t = tile_evs[last_ti]
    prev_ho = prev_t.get("score_handoff")
    last_lo = last_t.get("load_operands")
    last_kl = last_t.get("key_load")
    last_ksl = last_t.get("key_scale_load") or last_kl
    prev_store = prev_t.get("score_row_store")
    if not (prev_ho and last_lo and last_kl and last_ksl and prev_store):
        return None
    prev_ksl = prev_t.get("key_scale_load")
    lag2_rel = tile_evs[last_ti - _RING_EVEN_BASE].get("score_release") if last_ti >= _RING_EVEN_BASE else None
    return _RingShiftWitness(
        prev_ho_end=float(prev_ho.time) - t0_r,
        last_lo_end=float(last_lo.time) - t0_r,
        last_kl_end=float(last_kl.time) - t0_r,
        prev_ksl_end=(float(prev_ksl.time) - t0_r) if prev_ksl is not None else -1.0,
        last_ksl_end=float(last_ksl.time) - t0_r,
        prev_store_start=float(prev_store.started) - t0_r,
        lag2_release_end=(float(lag2_rel.time) - t0_r) if lag2_rel is not None else -1.0,
    )


class _RingProbeSession:
    """Single-owner reusable C-native Engine session for exact ring-buffered tile probing."""

    def __init__(self, builder: _SparseIndexerProgramBuilder, ctx: RecipeContext, owner0, ring: RingBuffer):
        self.builder = builder
        self.ctx = ctx
        self.owner0 = owner0
        self.ring = ring
        g = builder.lowering
        self.slots = g.slots
        self.tile_size = g.tile_size
        sample_sts = builder._tile_stages(
            ctx, owner0, g.tile_size * 2, 0, False, ring, True, 1, None,
            block_score_items=ceil_div(g.tile_size * 2, builder.contract.block_size), compact_ring=True,
        )
        res_units: dict[str, set[int]] = {}
        pool_units_used: dict[str, set[int]] = {}
        for st in sample_sts:
            for k, val in st.work.items():
                if val:
                    res_units.setdefault(k, set()).update(st.placement.get(k, ()))
            for a in (*st.acquire, *st.free):
                pool_units_used.setdefault(a.pool, set()).update(a.units or (0,))
        phys_to_role = {phys: role for role, phys in ctx.resource_names.items()}
        self.unit_maps: dict[str, dict[int, int]] = {}
        self.probe_rates: dict[str, float] = {}
        resources: list[Resource] = []
        host = ctx.resource_names.get("host")
        for k in sorted(res_units):
            used = sorted(res_units[k])
            declared = ctx.resource_units.get(phys_to_role.get(k, ""), 1)
            self.unit_maps[k] = {u: idx for idx, u in enumerate(used)} if used else {}
            pr = ctx.rates[k] * (len(used) / declared) if used else ctx.rates[k]
            self.probe_rates[k] = pr
            resources.append(Resource(k, pr, policy="fifo" if k == host else "fair", units=len(used) if used else 1))
        ub_cap = float(ctx.pool_capacities.get("ub", _UNDECLARED_POOL_CAPACITY_BYTES))
        self.ub_nonblocking = ("ub" not in ctx.pool_names) or (self.slots * float(g.score_slot_bytes) <= ub_cap)
        self.single_slot_fits = ("ub" not in ctx.pool_names) or (float(g.score_slot_bytes) <= ub_cap)
        pools: dict[str, float] = {}
        pool_units: dict[str, int] = {}
        self.pool_unit_maps: dict[str, dict[int, int]] = {}
        if not self.ub_nonblocking:
            pool_phys_to_role = {phys: role for role, phys in ctx.pool_names.items()}
            for p in sorted(pool_units_used):
                p_u = sorted(pool_units_used[p]) or [0]
                self.pool_unit_maps[p] = {u: idx for idx, u in enumerate(p_u)}
                pools[p] = float(ctx.pool_capacities.get(pool_phys_to_role.get(p, ""), _UNDECLARED_POOL_CAPACITY_BYTES))
                pool_units[p] = len(p_u)
        self.vec_phys = ctx.resource_names.get("vector", "")
        self.fix_phys = ctx.resource_names.get("fixpipe", "")
        self.hbm_phys = ctx.resource_names.get("hbm", "")
        self.eng = Engine(tuple(resources), pools=pools, pool_units=pool_units, backend="c")
        self.cur = self.eng.submit("ready")
        self.req_counter = 0
        self.max_live_slots = 0
        self._raw_cache: dict[tuple, tuple[Stage, ...]] = {}
        self._prep_cache: dict[tuple, tuple[tuple[Stage, Any], ...]] = {}
        self._wg_cache: dict[tuple, dict[tuple[str, tuple[int, ...]], float]] = {}

    def close(self) -> None:
        self.eng.close()

    def _note_live_slots(self, tile_evs: list[dict[str, Any]]) -> None:
        pts: list[tuple[float, int]] = []
        for loc in tile_evs:
            ho = loc.get("score_handoff")
            rel = loc.get("score_release")
            if ho is not None and rel is not None:
                pts.append((float(ho.started), 1))
                pts.append((float(rel.time), -1))
        pts.sort()
        live = 0
        for _, delta in pts:
            live += delta
            if live > self.max_live_slots:
                self.max_live_slots = live

    def raw_tile(self, q: int, kind: str, valid: int, slot: int) -> tuple[Stage, ...]:
        ck = (q, kind, valid, slot)
        sts = self._raw_cache.get(ck)
        if sts is None:
            ts = self.tile_size
            if kind == "only":
                rows_arg, idx_arg = valid, 0
            elif kind == "head":
                rows_arg, idx_arg = ts * 2, 0
            elif kind == "mid":
                rows_arg, idx_arg = ts * (slot + MIN_INTERIOR_TILES), slot + 2
            else:
                rows_arg, idx_arg = (slot + MIN_INTERIOR_TILES) * ts + valid, slot + MIN_INTERIOR_TILES
            bsi = ceil_div(rows_arg, self.builder.contract.block_size)
            sts = self.builder._tile_stages(
                self.ctx, self.owner0, rows_arg, idx_arg, False, self.ring, True, q, None,
                block_score_items=bsi, compact_ring=True,
            )
            self._raw_cache[ck] = sts
        return sts

    def tile_wg(self, q: int, kind: str, valid: int) -> dict[tuple[str, tuple[int, ...]], float]:
        wk = (q, kind, valid)
        wg = self._wg_cache.get(wk)
        if wg is None:
            wg = {}
            for st in self.raw_tile(q, kind, valid, 0):
                for res, val in st.work.items():
                    if val:
                        units = tuple(sorted(set(st.placement.get(res, ()))))
                        wg[(res, units)] = wg.get((res, units), 0.0) + float(val)
            self._wg_cache[wk] = wg
        return wg

    def prepared_tile(self, q: int, kind: str, valid: int, slot: int) -> tuple[tuple[Stage, Any], ...]:
        ck = (q, kind, valid, slot)
        out = self._prep_cache.get(ck)
        if out is None:
            remapped = []
            for st in self.raw_tile(q, kind, valid, slot):
                pl = {k: tuple(self.unit_maps[k][u] for u in units) for k, units in st.placement.items() if units and k in self.unit_maps}
                if self.ub_nonblocking:
                    acq, fr = (), ()
                else:
                    acq = tuple(
                        Allocation(a.name, a.pool, a.size, tuple(self.pool_unit_maps[a.pool][u] for u in (a.units or (0,))))
                        for a in st.acquire if a.pool in self.pool_unit_maps
                    )
                    fr = tuple(
                        Allocation(a.name, a.pool, a.size, tuple(self.pool_unit_maps[a.pool][u] for u in (a.units or (0,))))
                        for a in st.free if a.pool in self.pool_unit_maps
                    )
                st2 = replace(st, placement=pl, acquire=acq, free=fr, metadata={})
                remapped.append((st2, self.eng.prepared_stage(st2, acq, fr)))
            out = tuple(remapped)
            self._prep_cache[ck] = out
        return out

    def run_batch(
        self, reqs: Sequence[tuple[int, int, int]], *, need_sig_set: set[tuple[int, int, int]] | None = None,
    ) -> list[tuple[float, tuple | None, _RingWcWitness | None, _RingShiftWitness | None]]:
        if not reqs:
            return []
        sub_prep = getattr(self.eng, "_submit_prepared", None)
        noop = lambda x: x
        records = []
        for q, n_cnt, tv in reqs:
            idx_r = self.req_counter
            self.req_counter += 1
            start_ev = self.cur
            stage_tail: dict[str, Any] = {}
            tile_evs: list[dict[str, Any]] = []
            tile_retires: list[Any] = []
            all_evs: list[tuple[int, str, Any, dict[str, float], tuple]] = []
            need_sig = need_sig_set is None or (q, n_cnt, tv) in need_sig_set
            for ti in range(n_cnt):
                slot = ti % self.slots
                kind = "only" if n_cnt == 1 else ("head" if ti == 0 else ("tail" if ti == n_cnt - 1 else "mid"))
                valid_arg = tv if kind in ("only", "tail") else self.tile_size
                t_stages = self.prepared_tile(q, kind, valid_arg, slot)
                prev_snap = dict(stage_tail)
                slot_gate = tile_retires[ti - self.slots] if ti >= self.slots else None
                local: dict[str, Any] = {}
                consumed: set[str] = set()
                for st, prep in t_stages:
                    if st.after:
                        consumed.update(st.after)
                    deps = [local[a] for a in st.after]
                    if not st.after:
                        deps.append(slot_gate if slot_gate is not None else start_ev)
                    for p in st.previous:
                        if p in prev_snap:
                            deps.append(prev_snap[p])
                    for dname, lag in st.previous_lags:
                        tgt = ti - lag
                        if tgt >= 0 and dname in tile_evs[tgt]:
                            deps.append(tile_evs[tgt][dname])
                    if st.name in stage_tail:
                        deps.append(stage_tail[st.name])
                    nm = f"r{idx_r}_t{ti}_{st.name}"
                    ev = sub_prep(prep, nm, after=deps) if sub_prep is not None else st.submit(self.eng, nm, deps, noop, "", prepared=prep)
                    local[st.name] = stage_tail[st.name] = ev
                    if need_sig:
                        all_evs.append((ti, st.name, ev, st.work, tuple(deps)))
                tile_evs.append(local)
                sinks = [local[s[0].name] for s in t_stages if s[0].name not in consumed]
                tile_retires.append(sinks[0] if len(sinks) == 1 else self.eng.submit(f"r{idx_r}_t{ti}_ret", after=sinks))
            end_ev = tile_retires[-1]
            records.append((start_ev, end_ev, all_evs, tile_evs, n_cnt, need_sig))
            self.cur = end_ev
        self.eng.advance(until=(self.cur,))
        out = []
        for s_ev, e_ev, a_evs, t_evs, nc, need_sig in records:
            self._note_live_slots(t_evs)
            out.append(_ring_probe_signature(
                s_ev, e_ev, a_evs, t_evs, nc, self.probe_rates, self.vec_phys, self.fix_phys, self.hbm_phys,
                need_sig=need_sig,
            ))
        return out


def _ring_post_ho_interval_valid(
    siga: tuple | None, sigb: tuple | None, sha: _RingShiftWitness | None, shb: _RingShiftWitness | None,
) -> bool:
    """Return True iff pre-cube stages of tail tile are slack-absorbed before prev score_handoff."""
    if siga is None or sigb is None or sha is None or shb is None:
        return False
    if siga[1] != sigb[1]:
        return False
    tol = _COMPACT_TRACE_TOL
    return (
        sha.last_lo_end <= sha.prev_ho_end - tol
        and shb.last_lo_end <= shb.prev_ho_end - tol
        and sha.last_ksl_end < sha.prev_store_start - tol
        and shb.last_ksl_end < shb.prev_store_start - tol
        and sha.last_kl_end >= sha.prev_ksl_end - tol
        and abs(sha.prev_ho_end - shb.prev_ho_end) <= tol
    )


def _ring_wc_interval_valid(wca: _RingWcWitness | None, wcb: _RingWcWitness | None) -> bool:
    """Return True iff vector work-conservation + clean memory separation hold across [va, vb]."""
    if wca is None or wcb is None:
        return False
    return (
        abs(wca.vec_min_s - wcb.vec_min_s) <= _COMPACT_TRACE_TOL
        and wca.hbm_order == wcb.hbm_order
        and wca.ho_start + wcb.ho_dur <= wca.prev_vec_solo_end - _COMPACT_TRACE_TOL
        and wcb.ho_start + wcb.ho_dur <= wcb.prev_vec_solo_end - _COMPACT_TRACE_TOL
        and wca.prev_kd_end + wca.prev_store_dur <= wca.vec_max_e - _COMPACT_TRACE_TOL
        and wcb.prev_kd_end + wcb.prev_store_dur <= wcb.vec_max_e - _COMPACT_TRACE_TOL
    )


def _ring_shift_valid(
    res2_lo: tuple, res3_lo: tuple, res2_hi: tuple, res3_hi: tuple,
) -> float | None:
    """Verify exact n=2 -> n=3 rigid translation across [v_lo, v_hi] and return constant shift."""
    d2_lo, _, _, sh2_lo = res2_lo
    d3_lo, _, _, sh3_lo = res3_lo
    d2_hi, _, _, sh2_hi = res2_hi
    d3_hi, _, _, sh3_hi = res3_hi
    if not (sh2_lo and sh3_lo and sh2_hi and sh3_hi):
        return None
    tol = _COMPACT_TRACE_TOL
    if not (sh2_hi.last_lo_end <= sh2_hi.prev_ho_end - tol and sh2_hi.last_ksl_end < sh2_hi.prev_store_start - tol):
        return None
    if not (
        sh3_hi.last_lo_end <= sh3_hi.prev_ho_end - tol
        and sh3_hi.last_ksl_end < sh3_hi.prev_store_start - tol
        and sh3_hi.lag2_release_end <= sh3_hi.prev_ho_end + tol
    ):
        return None
    if sh2_lo.last_kl_end < sh2_lo.prev_ksl_end - tol:
        return None
    if abs(sh2_lo.prev_ho_end - sh2_hi.prev_ho_end) > tol or abs(sh3_lo.prev_ho_end - sh3_hi.prev_ho_end) > tol:
        return None
    shift = sh3_hi.prev_ho_end - sh2_hi.prev_ho_end
    rel_tol = _COMPACT_REL_TOL * max(1.0, abs(shift))
    if abs((d3_hi - d2_hi) - shift) > rel_tol or abs((d3_lo - d2_lo) - shift) > rel_tol:
        return None
    return shift


def _build_steady_lane_program(
    unit_group_work: dict[tuple[str, tuple[int, ...]], float],
    span_ms: float,
    slot_allocs: tuple[Allocation, ...],
) -> KernelProgram:
    """Build a conserved steady-state KernelProgram matching compact_periodic_pipeline layout."""
    by_res: dict[str, list[tuple[tuple[int, ...], float]]] = {}
    total_work: dict[str, float] = {}
    all_placement: dict[str, set[int]] = {}
    for (res, units), val in unit_group_work.items():
        if val <= 0.0:
            continue
        by_res.setdefault(res, []).append((units, val))
        total_work[res] = total_work.get(res, 0.0) + val
        if units:
            all_placement.setdefault(res, set()).update(units)
    if not total_work:
        return KernelProgram((
            Stage("setup", acquire=slot_allocs),
            Stage("steady_pipeline", {}, after=("setup",), latency=span_ms, free=slot_allocs),
        ))
    max_groups = max((len(v) for v in by_res.values()), default=1)
    if max_groups <= 1:
        caps = {k: v / span_ms for k, v in total_work.items()} if span_ms > 0.0 else {}
        placement = {k: tuple(sorted(u)) for k, u in all_placement.items() if k in total_work}
        return KernelProgram((
            Stage("setup", acquire=slot_allocs),
            Stage("steady_pipeline", total_work, after=("setup",), caps=caps,
                  placement=placement, coupled=True, free=slot_allocs),
        ))
    steady_stages: list[Stage] = []
    steady_names: list[str] = []
    for idx in range(max_groups):
        g_work: dict[str, float] = {}
        g_pl: dict[str, tuple[int, ...]] = {}
        g_caps: dict[str, float] = {}
        for key, groups in by_res.items():
            groups_sorted = sorted(groups, key=lambda x: x[0])
            if len(groups_sorted) == 1:
                units, val = groups_sorted[0]
                share = val / max_groups
            elif idx < len(groups_sorted):
                units, share = groups_sorted[idx]
            else:
                continue
            if share > 0.0:
                g_work[key] = share
                if units:
                    g_pl[key] = units
                if span_ms > 0.0:
                    g_caps[key] = share / span_ms
        name = f"steady_pipeline_{idx}"
        steady_names.append(name)
        steady_stages.append(Stage(
            name, g_work, after=("setup",), caps=g_caps, placement=g_pl, coupled=True,
        ))
    return KernelProgram((
        Stage("setup", acquire=slot_allocs),
        *steady_stages,
        Stage("steady_release", after=tuple(steady_names), free=slot_allocs),
    ))


def _remap_stages_for_probe(
    prog: KernelProgram,
    unit_maps: dict[str, dict[int, int]],
    pool_unit_maps: dict[str, dict[int, int]],
) -> KernelProgram:
    """Remap physical unit IDs onto an isolated single-owner probe Engine."""
    out: list[Stage] = []
    for st in prog.stages:
        nested = st.program
        if isinstance(nested, KernelProgram):
            nested = _remap_stages_for_probe(nested, unit_maps, pool_unit_maps)
        elif isinstance(nested, ParallelProgram):
            nested = ParallelProgram(tuple(
                _remap_stages_for_probe(br, unit_maps, pool_unit_maps)
                for br in nested.programs if isinstance(br, KernelProgram)
            ))
        pl = {
            k: tuple(unit_maps[k][u] for u in units)
            for k, units in st.placement.items() if units and k in unit_maps
        }
        acq = tuple(
            Allocation(a.name, a.pool, a.size, tuple(pool_unit_maps[a.pool][u] for u in (a.units or (0,))))
            for a in st.acquire if a.pool in pool_unit_maps
        )
        fr = tuple(
            Allocation(a.name, a.pool, a.size, tuple(pool_unit_maps[a.pool][u] for u in (a.units or (0,))))
            for a in st.free if a.pool in pool_unit_maps
        )
        out.append(replace(st, placement=pl, acquire=acq, free=fr, program=nested))
    return KernelProgram(tuple(out))


def _record_stage_alloc_peaks(prog: KernelProgram, peaks: dict[tuple[str, int], float]) -> None:
    """Record per-unit pool allocation peaks from a compacted KernelProgram."""
    for st in prog.stages:
        for alloc in st.acquire:
            for unit in alloc.units:
                key = (alloc.pool, unit)
                if float(alloc.size) > peaks.get(key, 0.0):
                    peaks[key] = float(alloc.size)


def _serial_stages_duration(ctx: RecipeContext, stages: Sequence[Stage]) -> float | None:
    """Exact 0-ULP isolated duration for a strictly serial, allocation-free, uncoupled chain."""
    dur, _ = _serial_stages_duration_and_argmax(ctx, stages)
    return dur


def _serial_stages_duration_and_argmax(
    ctx: RecipeContext, stages: Sequence[Stage], *, ignore_alloc: bool = False,
) -> tuple[float | None, tuple[str | None, ...] | None]:
    """Exact isolated duration plus per-stage unique bottleneck resource for convexity proofs."""
    phys_to_role = {phys: role for role, phys in ctx.resource_names.items()}
    total = 0.0
    argmax_list: list[str | None] = []
    for st in stages:
        if st.program is not None or st.coupled or (not ignore_alloc and (st.acquire or st.free)):
            return None, None
        dur = float(st.latency)
        winner: str | None = "__latency__" if dur > 0.0 else None
        tied = False
        for phys, amt in st.work.items():
            if not amt:
                continue
            units = st.placement.get(phys, ())
            declared = ctx.resource_units.get(phys_to_role.get(phys, ""), 1)
            rate = ctx.rates[phys] * (len(units) / declared) if units else ctx.rates[phys]
            cap = st.caps.get(phys)
            if cap is not None and cap < rate:
                rate = cap
            t_r = float(amt) / float(rate)
            if t_r > dur:
                dur = t_r
                winner = phys
                tied = False
            elif t_r == dur and winner is not None:
                tied = True
        total += dur
        argmax_list.append(None if tied else winner)
    return total, (None if any(w is None and bool(st.work) for w, st in zip(argmax_list, stages)) else tuple(argmax_list))


def _valid_affine_intervals(
    tile_size: int, score_align: int, block_size: int, has_tile_selection: bool,
) -> tuple[tuple[int, int], ...]:
    """Partition 1..tile_size at alignment, block_size, and power-of-two sort breakpoints."""
    cuts = {0, tile_size}
    if score_align > 1:
        for edge in range(score_align, tile_size, score_align):
            cuts.add(edge)
    if block_size > 1:
        for edge in range(block_size, tile_size, block_size):
            cuts.add(edge)
    if has_tile_selection:
        power = 1
        while power < tile_size:
            cuts.add(power)
            power *= 2
    ordered = sorted(cuts)
    return tuple((lo + 1, hi) for lo, hi in zip(ordered, ordered[1:]) if hi > lo)


def _phases_affine_match(
    p_lo: tuple[PhaseWork, ...],
    p_next: tuple[PhaseWork, ...],
    p_hi: tuple[PhaseWork, ...],
    span: int,
) -> bool:
    """Return True iff every PhaseWork matrix/resource value in p_hi matches exact affine extrapolation."""
    if not (len(p_lo) == len(p_next) == len(p_hi)):
        return False
    for a, b, c in zip(p_lo, p_next, p_hi):
        if a.name != b.name or a.name != c.name or a.aic != b.aic or a.aic != c.aic:
            return False
        if a.work.matrix.keys() != b.work.matrix.keys() or a.work.matrix.keys() != c.work.matrix.keys():
            return False
        if a.work.resources.keys() != b.work.resources.keys() or a.work.resources.keys() != c.work.resources.keys():
            return False
        for k, va in a.work.matrix.items():
            if c.work.matrix[k] != va + span * (b.work.matrix[k] - va):
                return False
        for k, va in a.work.resources.items():
            if c.work.resources[k] != va + span * (b.work.resources[k] - va):
                return False
    return True


def _time_programs_isolated(
    ctx: RecipeContext,
    programs: Sequence[KernelProgram],
) -> tuple[list[float], dict[tuple[str, int], float]]:
    """Run a batch of isolated single-owner KernelPrograms sequentially on one Engine."""
    if not programs:
        return [], {}
    res_units_used: dict[str, set[int]] = {}
    pool_units_used: dict[str, set[int]] = {}
    stack: list[KernelProgram] = list(programs)
    while stack:
        kp = stack.pop()
        for st in kp.stages:
            if isinstance(st.program, KernelProgram):
                stack.append(st.program)
            elif isinstance(st.program, ParallelProgram):
                for br in st.program.programs:
                    if isinstance(br, KernelProgram):
                        stack.append(br)
            for k, v in st.work.items():
                if v:
                    res_units_used.setdefault(k, set()).update(st.placement.get(k, ()))
            for a in (*st.acquire, *st.free):
                pool_units_used.setdefault(a.pool, set()).update(a.units or (0,))
    phys_to_role = {phys: role for role, phys in ctx.resource_names.items()}
    host = ctx.resource_names.get("host")
    unit_maps: dict[str, dict[int, int]] = {}
    resources: list[Resource] = []
    for k in sorted(res_units_used):
        used = sorted(res_units_used[k])
        declared = ctx.resource_units.get(phys_to_role.get(k, ""), 1)
        if used:
            unit_maps[k] = {u: idx for idx, u in enumerate(used)}
            probe_units = len(used)
            probe_rate = ctx.rates[k] * (probe_units / declared)
        else:
            unit_maps[k] = {}
            probe_units = 1
            probe_rate = ctx.rates[k]
        resources.append(Resource(k, probe_rate, policy="fifo" if k == host else "fair", units=probe_units))
    pool_phys_to_role = {phys: role for role, phys in ctx.pool_names.items()}
    pool_unit_maps: dict[str, dict[int, int]] = {}
    pool_unit_inv: dict[str, tuple[int, ...]] = {}
    pools: dict[str, float] = {}
    pool_units: dict[str, int] = {}
    for p in sorted(pool_units_used):
        p_units = sorted(pool_units_used[p]) or [0]
        pool_unit_maps[p] = {u: idx for idx, u in enumerate(p_units)}
        pool_unit_inv[p] = tuple(p_units)
        pools[p] = float(ctx.pool_capacities.get(pool_phys_to_role.get(p, ""), _UNDECLARED_POOL_CAPACITY_BYTES))
        pool_units[p] = len(p_units)
    engine = Engine(tuple(resources), pools=pools, pool_units=pool_units, backend="c")
    cursor = engine.submit("ready")
    boundaries: list[tuple[object, object]] = []
    for idx, kp in enumerate(programs):
        remapped = _remap_stages_for_probe(kp, unit_maps, pool_unit_maps)
        end = remapped.start(engine, f"b{idx}", cursor)
        boundaries.append((cursor, end))
        cursor = end
    engine.advance(until=(cursor,))
    times = [float(end.time) - float(start.time) for start, end in boundaries]
    peak_per_unit = engine.summary()["peak_allocated_per_unit"]
    peaks: dict[tuple[str, int], float] = {}
    for p, inv in pool_unit_inv.items():
        for local_u, phys_u in enumerate(inv):
            peak = float(peak_per_unit.get(f"{p}:unit{local_u}", 0.0))
            if peak > 0.0:
                peaks[(p, phys_u)] = peak
    return times, peaks


@dataclass(frozen=True, slots=True)
class _SparseIndexerProgramBuilder:
    contract: SparseIndexerContract
    lowering: Lowering
    owners: tuple[tuple[int, tuple[int, ...]], ...]
    l2_reuse: bool
    aic_read: str
    aiv_read: str
    aic_count: int
    aiv_count: int
    gm_offsets: tuple[int, int] | None = None
    score_stride_override: int | None = None

    @property
    def _msa_score_stride(self) -> int:
        return self.score_stride_override if self.score_stride_override is not None else self.contract.msa_score_stride

    @property
    def _effective_flush_period(self) -> int:
        c = self.contract
        g = self.lowering
        if g.score_path == "l0c->gm->ub" and g.tile_selection is not None:
            act_s1 = ceil_div(c.query_tokens, c.batch_size)
            small = act_s1 <= ARCH22_SMALL_QUERY_MAX and c.topk_items <= ARCH22_TOPK_LIMIT and not c.is_sparse_count_over_2k
            return ARCH22_FLUSH_BLOCKS if small else 1
        return g.flush_period

    @property
    def _uniform_scanned_rows(self) -> int:
        return _effective_scanned_rows(self.contract)

    @property
    def partition(self) -> S2Partition:
        return S2Partition(self._uniform_scanned_rows, self.lowering.tile_size, self.contract.s2_splits)

    @property
    def query_blocks(self) -> S1Partition:
        return S1Partition(self.contract.query_tokens, self.contract.batch_size, self.lowering.query_block_size)

    def owner_entry(self) -> tuple[PhaseWork, ...]:
        c = self.contract
        scales = c.index_heads * c.aiv_scale_bytes
        query = c.index_heads * c.cache_row_bytes - scales
        weights = c.index_heads * self.lowering.head_weight_item_bytes if c.has_head_weights else 0
        stages = [PhaseWork("query_load", Work(resources={"hbm": query, self.aic_read: query}), aic=True)]
        if scales:
            stages.append(PhaseWork("query_scale_load", Work(resources={"hbm": scales, self.aiv_read: scales})))
        if weights and self.lowering.score_path != "l0c->gm->ub":
            stages.append(PhaseWork("head_weight_load", Work(resources={"hbm": weights, self.aiv_read: weights}),
                                    metadata={"head_weight_bytes": weights}))
            if scales:
                stages.append(vector("prescale_head_weights", c.index_heads))
        return tuple(stages)

    def tile(self, rows: int, index: int, *, reuse: bool, final_owner: bool,
             queries: int, block_score_items: int | None = None) -> tuple[PhaseWork, ...]:
        c = self.contract
        g = self.lowering
        valid = min(g.tile_size, rows - index * g.tile_size)
        physical_rows = g.tile_size if g.gm_key_staging else valid
        heads = queries * c.index_heads
        scores = valid * heads
        score_bytes = g.handoff_bytes(valid, c.index_heads, queries)
        operand_bytes = c.cache_row_bytes - c.aiv_scale_bytes
        memory = "l2" if reuse else "hbm"
        score_to_gm = g.score_path == "l0c->gm->ub"
        if g.gm_key_staging:
            # The DSL gather repeats the last valid block to fill the tail tile.
            key = physical_rows * c.cache_row_bytes
            stages = [
                PhaseWork("key_gather", Work(resources={memory: key, self.aiv_read: key})),
                PhaseWork("key_stage_store", Work(resources={"hbm": key, "mte3": key}),
                          metadata={"aiv_subblocks": g.aivs_per_aic}),
                PhaseWork("key_stage_load", Work(resources={"hbm": key, self.aic_read: key}), True),
            ]
        else:
            key = valid * operand_bytes
            stages = [PhaseWork("key_load", Work(resources={memory: key, self.aic_read: key}), True)]
        if (scales := valid * c.aiv_scale_bytes):
            stages.append(PhaseWork("key_scale_load", Work(resources={memory: scales, self.aiv_read: scales})))
        if g.cube_head_reduce_fp16:
            dequant_l1_bytes = valid * heads * BF16_BYTES
            weight_ws_bytes = queries * c.index_heads * ARCH22_QLI_HEAD_REDUCE_M * BF16_BYTES
            reduced_score_bytes = queries * valid * FP32_BYTES
            weights = heads * g.head_weight_item_bytes if c.has_head_weights else 0
            stages.extend((
                PhaseWork("load_operands", Work(resources={"mte1": key + heads * operand_bytes}), True),
                PhaseWork("cube_scores", Work(matrix={c.matrix_dtype: 2 * physical_rows * heads * c.index_dim}), True),
                PhaseWork("score_dequant_l1", Work(resources={"fixpipe": dequant_l1_bytes}), True),
                PhaseWork("head_reduce_fp16", Work(
                    matrix={"fp16": 2 * queries * ARCH22_QLI_HEAD_REDUCE_M * c.index_heads * valid},
                    resources={"mte1": dequant_l1_bytes + weight_ws_bytes},
                ), True),
                PhaseWork("score_handoff", Work(resources={
                    "fixpipe": reduced_score_bytes, "hbm": reduced_score_bytes,
                }), True, {"route": g.score_path, "score_bytes": reduced_score_bytes}),
                PhaseWork("score_read", Work(resources={
                    "hbm": reduced_score_bytes + weights, self.aiv_read: reduced_score_bytes + weights,
                }), metadata={"head_weight_bytes": weights}),
                vector("key_descale", queries * valid),
            ))
            if g.tile_selection is not None:
                stages.extend(g.tile_selection(c, rows, index, valid, g.tile_size))
            return tuple(stages)
        stages.extend((
            PhaseWork("load_operands", Work(resources={"mte1": key + heads * operand_bytes}), True),
            PhaseWork("cube_scores", Work(matrix={c.matrix_dtype: 2 * physical_rows * heads * c.index_dim}), True),
            PhaseWork("score_handoff", Work(resources={
                "fixpipe": score_bytes, **({"hbm": score_bytes} if score_to_gm else {}),
            }), True, {"route": g.score_path, "score_bytes": score_bytes}),
        ))
        if score_to_gm:
            weights = heads * g.head_weight_item_bytes if c.has_head_weights else 0
            stages.append(PhaseWork("score_read", Work(resources={
                "hbm": score_bytes + weights, self.aiv_read: score_bytes + weights,
            }), metadata={"head_weight_bytes": weights}))
        msa = c.abi in MSA_ABIS
        score_heads = c.msa_score_heads if msa else 1
        if not msa:
            stages.append(vector("rectification", scores))
            if c.has_head_weights:
                stages.append(vector("weighting", scores))
            elif scales:
                stages.append(vector("query_descale", scores))
            stages.append(vector("head_reduction", scores - queries * valid))
            if scales:
                stages.append(vector("key_descale", queries * valid))
        elif score_heads < c.index_heads:
            stages.append(vector("head_maxima", scores - valid))
        candidates = ceil_div(valid, c.block_size)
        if c.block_size > 1:
            stages.append(vector("block_maxima", queries * (valid - candidates) * score_heads))
        if c.has_mask3_sort:
            stages.append(vector("mask3", queries * candidates))
        if msa:
            final_tile = final_owner and (index + 1) * g.tile_size >= rows
            total_items = c.score_items if block_score_items is None else block_score_items
            columns = candidates + (self._msa_score_stride - total_items if final_tile else 0)
            stages.append(self._msa_score_store(candidates, columns))
        elif g.gm_score_row or g.owner_score_row or not c.fused_topk:
            score_row = queries * candidates * (g.score_row_item_bytes if c.fused_topk else FP32_BYTES)
            stages.append(PhaseWork("score_row_store", Work(resources={"hbm": score_row, "mte3": score_row})))
        elif g.tile_selection is not None:
            stages.extend(g.tile_selection(c, rows, index, valid, g.tile_size))
        return tuple(stages)

    def _msa_score_store(self, valid: int, columns: int) -> PhaseWork:
        c = self.contract
        stride = self._msa_score_stride
        size = c.msa_score_heads * columns * FP32_BYTES
        return PhaseWork("score_row_store", Work(resources={"hbm": size, "mte3": size}),
                         metadata={"heads": c.msa_score_heads, "valid_items_per_head": valid,
                                   "score_stride": stride})

    def owner_exit(self, rows: int, partition: S2Partition | None = None) -> tuple[PhaseWork, ...]:
        c = self.contract
        g = self.lowering
        if not c.fused_topk or g.gm_score_row:
            return ()
        part = self.partition if partition is None else partition
        items = ceil_div(rows, c.block_size)
        stages = []
        if g.owner_score_row and (items >= c.topk_items or part.owners > 1):
            size = items * g.score_row_item_bytes
            stages.append(PhaseWork("local_score_row_load", Work(resources={"hbm": size, self.aiv_read: size})))
        if g.owner_selection is not None:
            stages.extend(g.owner_selection(c, items))
        if part.owners > 1:
            count, pairs, records = self._split_storage(rows)
            stages.append(PhaseWork("split_list_store", Work(resources={
                "hbm": pairs + records, "mte3": pairs + records,
            }), metadata={"pairs": count, "pair_bytes": pairs, "record_bytes": records}))
        return tuple(stages)

    def _split_storage(self, rows: int) -> tuple[int, int, int]:
        c = self.contract
        g = self.lowering
        if g.score_path == "l0c->gm->ub":
            count = c.arch22_retained_items
            return count, count * PAIR_BYTES, ARCH22_SPLIT_RECORD_BYTES
        if g.owner_score_row:
            count = align(c.topk_items, QLI_SPLIT_LIST_ALIGNMENT)
            return count, count * (g.score_row_item_bytes + INT32_BYTES), 0
        count = min(c.topk_items, ceil_div(rows, c.block_size))
        return count, count * PAIR_BYTES, 0

    def _split_reduction(self, partition: S2Partition | None = None) -> tuple[PhaseWork, ...]:
        part = self.partition if partition is None else partition
        pairs = pair_bytes = record_bytes = 0
        for rows, owners, _ in part.variants():
            count, payload, record = self._split_storage(rows)
            pairs += owners * count
            pair_bytes += owners * payload
            record_bytes += owners * record
        size = pair_bytes + record_bytes
        stages = [PhaseWork("split_list_load", Work(resources={"hbm": size, self.aiv_read: size}),
                            metadata={"pair_bytes": pair_bytes, "record_bytes": record_bytes})]
        merges = part.owners - 1
        if self.lowering.score_path != "l0c->gm->ub":
            return (*stages, vector("split_topk_merge", pairs, merges=merges))
        groups, tail = divmod(merges, MERGE_FAN_IN - 1)
        entries = groups * MERGE_FAN_IN + (tail + 1 if tail else 0)
        retained = self.contract.arch22_retained_items
        passes = groups + bool(tail)
        return (*stages,
                vector("split_topk_merge", entries * retained, merges=merges, mrg_passes=passes,
                       input_pair_bytes=entries * retained * PAIR_BYTES),
                vector("split_topk_copyback", passes * retained, vector_barriers=2 * passes,
                       pair_bytes=passes * retained * PAIR_BYTES))

    def query_exit(
        self, block_rows: int | None = None, partition: S2Partition | None = None,
    ) -> tuple[PhaseWork, ...]:
        c = self.contract
        g = self.lowering
        part = self.partition if partition is None else partition
        score_rows = self._uniform_scanned_rows if block_rows is None else block_rows
        score_items = ceil_div(score_rows, c.block_size)
        msa = c.abi in MSA_ABIS
        stages = []
        if msa and not score_items:
            stages.append(self._msa_score_store(0, self._msa_score_stride))
        elif not c.fused_topk and not score_items and c.score_items > 0:
            out_size = c.score_items * FP32_BYTES
            stages.append(PhaseWork("score_row_store", Work(resources={"hbm": out_size, "mte3": out_size})))
        if not c.fused_topk:
            return tuple(stages)
        score_heads = c.msa_score_heads if msa else 1
        needs_gm_select = score_items > c.topk_items if c.abi == REGION_ABI else bool(score_items)
        if g.gm_score_row and needs_gm_select:
            size = align(score_items, g.score_row_read_align) * score_heads * FP32_BYTES
            stages.append(PhaseWork("score_row_load", Work(resources={"hbm": size, self.aiv_read: size})))
            if g.owner_selection is not None:
                stages.extend(g.owner_selection(c, score_items))
        elif not g.gm_score_row and part.owners > 1:
            stages.extend(self._split_reduction(part))
        if c.has_mask3_sort and (c.abi != REGION_ABI or score_items > c.topk_items):
            stages.append(vector("index_sort", sort_ops(c.topk_items)))
        output_items = score_heads * c.topk_items
        valid_items = min(score_items, c.topk_items)
        size = output_items * INT32_BYTES
        stages.extend((
            vector("index_extract", output_items, valid_items_per_head=valid_items,
                   pair_bytes=score_heads * valid_items * (g.score_row_item_bytes + INT32_BYTES)),
            PhaseWork("index_store", Work(resources={"hbm": size, "mte3": size})),
        ))
        if c.abi == QSA_ABI:
            # Packing reads the live group IDs and writes the fixed compact row,
            # including the original-token tail and any sentinel slots.
            group_bytes = valid_items * INT32_BYTES
            packed_bytes = c.packed_index_items * INT32_BYTES
            stages.append(PhaseWork("index_pack", Work(resources={
                "vector": c.packed_index_items, "hbm": group_bytes + packed_bytes, "mte3": packed_bytes,
                **({self.aiv_read: group_bytes} if group_bytes else {}),
            }), metadata={"valid_groups": valid_items, "residual_tokens": c.residual_tokens}))
        if c.return_choice == MSA_RETURN_INDICES_VALUES:
            size = output_items * FP32_BYTES
            stages.append(PhaseWork("values_store", Work(resources={"hbm": size, "mte3": size})))
        return tuple(stages)

    @property
    def _has_varying_causal_rows(self) -> bool:
        return _has_varying_causal_rows(self.contract, self.lowering.query_block_size)

    def _block_geometry(self, block: int) -> tuple[int, int]:
        c = self.contract
        qb = self.lowering.query_block_size
        if not self._has_varying_causal_rows:
            return self.query_blocks.live_rows(block), self._uniform_scanned_rows
        rem = block
        for req_q, requests in self.query_blocks._request_groups():
            tiles = ceil_div(req_q, qb)
            group_blocks = tiles * requests
            if rem < group_blocks:
                local = rem % tiles
                start = local * qb
                live_q = min(qb, req_q - start)
                rows = _causal_block_rows(
                    req_q, start + live_q, c.scanned_rows, c.compress_ratio, c.residual_tokens,
                    exclude_current=(c.abi == REGION_ABI),
                )
                return live_q, rows
            rem -= group_blocks
        raise IndexError("S1 block outside query partition")

    def _tile_variants(self, rows: int) -> Iterator[tuple[int, int]]:
        # Interior tiles differ only at the periodic flush. Keep the leading
        # period (first retained list) and the final tile as separate classes.
        period = self._effective_flush_period
        tiles = ceil_div(rows, self.lowering.tile_size)
        first = min(tiles - 1, period)
        for index in range(first):
            yield index, 1
        interior = tiles - 1 - first
        if interior > 0:
            flushes, ordinary = divmod(interior, period)
            if period > 1:
                ordinary += flushes * (period - 1)
                if ordinary:
                    yield first, ordinary
            if flushes:
                yield first + period - 1, flushes
        yield tiles - 1, 1

    def _add_block_totals(
        self, add, entry: dict[str, Work], tiles: dict[str, Work],
        owner_exit: dict[str, Work], query_exit: dict[str, Work],
        entry_phases: tuple[PhaseWork, ...], tile_cache: dict,
        block_rows: int, live_q: int, weight: int,
    ) -> None:
        if not weight:
            return
        c = self.contract
        g = self.lowering
        period = self._effective_flush_period
        msa = c.abi in MSA_ABIS
        block_items = ceil_div(block_rows, c.block_size)
        part = S2Partition(block_rows, g.tile_size, c.s2_splits)
        for rows, owners, final_owner in part.variants():
            add(entry, entry_phases, weight * live_q * owners)
            for index, count in self._tile_variants(rows):
                valid = min(g.tile_size, rows - index * g.tile_size)
                last_tile = (index + 1) * g.tile_size >= rows
                key = (
                    valid, last_tile, final_owner, live_q,
                    index == 0, index < period, index % period,
                    block_items if (msa and final_owner and last_tile) else 0,
                )
                cached = tile_cache.get(key)
                if cached is None:
                    cached = self.tile(
                        rows, index, reuse=False, final_owner=final_owner,
                        queries=live_q, block_score_items=block_items,
                    )
                    tile_cache[key] = cached
                add(tiles, cached, weight * owners * count)
            add(owner_exit, self.owner_exit(rows, part), weight * live_q * owners)
        add(query_exit, self.query_exit(block_rows, part), weight * live_q)

    def _add_affine_selection(
        self, add, target: dict[str, Work], seg_lo: int, seg_hi: int,
        items_a: int, qb: int, items_d: int, lo_x: int, hi_x: int, mult: int,
    ) -> None:
        if seg_hi <= seg_lo:
            return
        g = self.lowering
        c = self.contract
        n = seg_hi - seg_lo
        if lo_x == hi_x:
            add(target, g.owner_selection(c, lo_x), mult * n)
            return
        p0 = g.owner_selection(c, lo_x)
        p1 = g.owner_selection(c, lo_x + 1)
        s = _sum_floor_range(seg_lo, seg_hi, items_a, qb, items_d)
        delta_x = s - lo_x * n
        for ph0, ph1 in zip(p0, p1):
            res = {
                role: (ph0.work.resources[role] * n + (ph1.work.resources[role] - ph0.work.resources[role]) * delta_x) * mult
                for role in ph0.work.resources
            }
            target[ph0.name] = target.get(ph0.name, Work()) + Work(resources=res)

    def _add_ramp_selection(
        self, add, target: dict[str, Work], lo: int, hi: int,
        items_a: int, qb: int, items_d: int, mult: int,
    ) -> None:
        g = self.lowering
        c = self.contract
        if g.owner_selection is None or hi <= lo:
            return
        if c.abi in QUANT_ABIS:
            m_topk = _first_ge(lo, hi, items_a, qb, items_d, c.topk_items)
            if m_topk >= hi:
                return
            k_lo = ceil_div((items_a + m_topk * qb) // items_d, RADIX_BINS)
            k_hi = ceil_div((items_a + (hi - 1) * qb) // items_d, RADIX_BINS)
            for k in range(k_lo, k_hi + 1):
                b_lo = max(m_topk, _first_ge(m_topk, hi, items_a, qb, items_d, (k - 1) * RADIX_BINS + 1))
                b_hi = _first_ge(m_topk, hi, items_a, qb, items_d, k * RADIX_BINS + 1)
                if b_hi > b_lo:
                    sample = (items_a + b_lo * qb) // items_d
                    add(target, g.owner_selection(c, sample), mult * (b_hi - b_lo))
            return
        x_lo = (items_a + lo * qb) // items_d
        x_hi = (items_a + (hi - 1) * qb) // items_d
        if c.abi == REGION_ABI:
            self._add_affine_selection(add, target, lo, hi, items_a, qb, items_d, x_lo, x_hi, mult)
            return
        if c.abi in MSA_ABIS:
            edge = 1
            while True:
                seg_x0 = 1 if edge == 1 else (edge // 2) + 1
                if seg_x0 > x_hi:
                    break
                if edge >= x_lo:
                    a_i = _first_ge(lo, hi, items_a, qb, items_d, seg_x0)
                    b_i = _first_ge(lo, hi, items_a, qb, items_d, min(edge, x_hi) + 1)
                    if b_i > a_i:
                        self._add_affine_selection(
                            add, target, a_i, b_i, items_a, qb, items_d,
                            max(seg_x0, x_lo), min(edge, x_hi), mult,
                        )
                edge *= 2
            return
        if c.abi == DSL_QSLI_ABI:
            cuts = [x_lo, x_hi + 1]
            if x_lo < c.topk_items + 1 <= x_hi:
                cuts.append(c.topk_items + 1)
            k_start = max(1, x_lo // DSL_TRUNK_ITEMS)
            k_end = (x_hi - 1) // DSL_TRUNK_ITEMS
            for k in range(k_start, k_end + 1):
                cut = k * DSL_TRUNK_ITEMS + 1
                if x_lo < cut <= x_hi:
                    cuts.append(cut)
            cuts = sorted(set(cuts))
            for seg_x0, seg_x1 in zip(cuts, cuts[1:]):
                a_i = _first_ge(lo, hi, items_a, qb, items_d, seg_x0)
                b_i = _first_ge(lo, hi, items_a, qb, items_d, seg_x1)
                if b_i > a_i:
                    self._add_affine_selection(
                        add, target, a_i, b_i, items_a, qb, items_d, seg_x0, seg_x1 - 1, mult,
                    )

    def _add_fast_causal_ramp(
        self, add, entry: dict[str, Work], tiles: dict[str, Work],
        owner_exit: dict[str, Work], query_exit: dict[str, Work],
        entry_phases: tuple[PhaseWork, ...], lo: int, hi: int,
        base: int, qb: int, step: int, req_count: int,
    ) -> None:
        c = self.contract
        g = self.lowering
        ts, splits, blk = g.tile_size, c.s2_splits, c.block_size
        t_a, t_d = base + step * (ts - 1), step * ts
        mid_s = _first_ge(lo, hi, t_a, qb, t_d, splits)
        total_owners = _sum_floor_range(lo, mid_s, t_a, qb, t_d) + (hi - mid_s) * splits
        add(entry, entry_phases, req_count * qb * total_owners)
        # Non-final tiles (period == 1) and final tiles of non-final owners.
        n_idx0 = n_idx1 = nf_idx1 = 0
        nf_idx0 = _sum_floor_range(lo, mid_s, t_a - t_d, qb, t_d)
        for owner_i in range(splits):
            oa, od = t_a + (splits - 1 - owner_i) * t_d, splits * t_d
            m2 = _first_ge(mid_s, hi, oa, qb, od, 2)
            m3 = _first_ge(mid_s, hi, oa, qb, od, MIN_INTERIOR_TILES)
            n_idx0 += hi - m2
            n_idx1 += _sum_floor_range(m3, hi, oa - 2 * od, qb, od)
            if owner_i < splits - 1:
                nf_idx0 += m2 - mid_s
                nf_idx1 += hi - m2
        for count, rows_arg, idx_arg in (
            (n_idx0, 2 * ts, 0), (n_idx1, MIN_INTERIOR_TILES * ts, 1), (nf_idx0, ts, 0), (nf_idx1, 2 * ts, 1),
        ):
            if count:
                add(tiles, self.tile(rows_arg, idx_arg, reuse=False, final_owner=False, queries=qb, block_score_items=0), req_count * count)
        # Final tile of final owner grouped by tail valid count in 1..ts.
        mid_t2 = _first_ge(lo, hi, t_a, qb, t_d, 2 * splits)
        self._accumulate_fast_ramp_tails(tiles, lo, mid_t2, hi, base, qb, step, req_count)
        items_a, items_d = base + step * (blk - 1), step * blk
        if c.abi in MSA_ABIS:
            sum_items = _sum_floor_range(lo, hi, items_a, qb, items_d)
            delta = req_count * c.msa_score_heads * sum_items * FP32_BYTES
            prev = tiles["score_row_store"].resources
            tiles["score_row_store"] = Work(resources={"hbm": prev["hbm"] - delta, "mte3": prev["mte3"] - delta})
        self._add_fast_causal_exits(add, owner_exit, query_exit, lo, hi, t_a, t_d, items_a, items_d, qb, mid_s, req_count)

    def _accumulate_fast_ramp_tails(
        self, tiles: dict[str, Work], lo: int, mid_t2: int, hi: int,
        base: int, qb: int, step: int, req_count: int,
    ) -> None:
        """Accumulate final-tile work across tail valid counts 1..ts via exact affine buckets."""
        c = self.contract
        g = self.lowering
        ts = g.tile_size
        intervals = _valid_affine_intervals(ts, g.score_align, c.block_size, g.tile_selection is not None)
        tail_mat: dict[str, dict[str, int]] = {}
        tail_res: dict[str, dict[str, int]] = {}

        def accum_phases(phases: tuple[PhaseWork, ...], scale: int) -> None:
            for ph in phases:
                if ph.work.matrix:
                    dst_m = tail_mat.setdefault(ph.name, {})
                    for k, val in ph.work.matrix.items():
                        dst_m[k] = dst_m.get(k, 0) + val * scale
                if ph.work.resources:
                    dst_r = tail_res.setdefault(ph.name, {})
                    for k, val in ph.work.resources.items():
                        dst_r[k] = dst_r.get(k, 0) + val * scale

        def accum_affine(
            p_a: tuple[PhaseWork, ...], p_a1: tuple[PhaseWork, ...], n_tot: int, dv_tot: int,
        ) -> None:
            for ph0, ph1 in zip(p_a, p_a1):
                if ph0.work.matrix:
                    dst_m = tail_mat.setdefault(ph0.name, {})
                    for k, v0 in ph0.work.matrix.items():
                        dst_m[k] = dst_m.get(k, 0) + (v0 * n_tot + (ph1.work.matrix[k] - v0) * dv_tot) * req_count
                if ph0.work.resources:
                    dst_r = tail_res.setdefault(ph0.name, {})
                    for k, v0 in ph0.work.resources.items():
                        dst_r[k] = dst_r.get(k, 0) + (v0 * n_tot + (ph1.work.resources[k] - v0) * dv_tot) * req_count

        for seg_lo, seg_hi, idx_arg, row_base in ((lo, mid_t2, 0, 0), (mid_t2, hi, 1, ts)):
            if seg_hi <= seg_lo:
                continue
            for v_lo, v_hi in intervals:
                counts = [
                    (v, cnt) for v in range(v_lo, v_hi + 1)
                    if (cnt := _count_floor_mod(seg_lo, seg_hi, base - step, qb, step, ts, v - 1))
                ]
                if not counts:
                    continue
                if len(counts) >= _MIN_AFFINE_POINTS:
                    v_a, v_b = counts[0][0], counts[-1][0]
                    p_a = self.tile(row_base + v_a, idx_arg, reuse=False, final_owner=True, queries=qb, block_score_items=0)
                    p_a1 = self.tile(row_base + v_a + 1, idx_arg, reuse=False, final_owner=True, queries=qb, block_score_items=0)
                    p_b = self.tile(row_base + v_b, idx_arg, reuse=False, final_owner=True, queries=qb, block_score_items=0)
                    if _phases_affine_match(p_a, p_a1, p_b, v_b - v_a):
                        n_tot = sum(cnt for _, cnt in counts)
                        dv_tot = sum((v - v_a) * cnt for v, cnt in counts)
                        accum_affine(p_a, p_a1, n_tot, dv_tot)
                        continue
                for v, cnt in counts:
                    accum_phases(
                        self.tile(row_base + v, idx_arg, reuse=False, final_owner=True, queries=qb, block_score_items=0),
                        req_count * cnt,
                    )
        for name in set(tail_mat) | set(tail_res):
            tiles[name] = tiles.get(name, Work()) + Work(
                matrix=tail_mat.get(name, {}), resources=tail_res.get(name, {}),
            )

    def _add_fast_causal_exits(
        self, add, owner_exit: dict[str, Work], query_exit: dict[str, Work],
        lo: int, hi: int, t_a: int, t_d: int, items_a: int, items_d: int,
        qb: int, mid_s: int, req_count: int,
    ) -> None:
        c = self.contract
        g = self.lowering
        mult = req_count * qb
        n = hi - lo
        if not c.fused_topk:
            return
        if c.s2_splits > 1:
            ts, splits = g.tile_size, c.s2_splits
            mid_o2 = _first_ge(lo, hi, t_a, qb, t_d, 2)
            split_owners = _sum_floor_range(mid_o2, mid_s, t_a, qb, t_d) + (hi - mid_s) * splits
            add(owner_exit, self.owner_exit(ts, S2Partition(2 * ts, ts, 2)), mult * split_owners)
            for k in range(2, splits):
                a_k = _first_ge(lo, hi, t_a, qb, t_d, k)
                b_k = _first_ge(lo, hi, t_a, qb, t_d, k + 1)
                if b_k > a_k:
                    add(query_exit, self._split_reduction(S2Partition(k * ts, ts, splits)), mult * (b_k - a_k))
            if hi > mid_s:
                add(query_exit, self._split_reduction(S2Partition(splits * ts, ts, splits)), mult * (hi - mid_s))
        elif not g.gm_score_row:
            if g.owner_score_row:
                m_topk = _first_ge(lo, hi, items_a, qb, items_d, c.topk_items)
                sum_load = _sum_floor_range(m_topk, hi, items_a, qb, items_d)
                size = sum_load * g.score_row_item_bytes
                if size:
                    add(owner_exit, (PhaseWork("local_score_row_load", Work(resources={"hbm": size, self.aiv_read: size})),), mult)
            self._add_ramp_selection(add, owner_exit, lo, hi, items_a, qb, items_d, mult)
        else:
            sel_lo = _first_ge(lo, hi, items_a, qb, items_d, c.topk_items + 1) if c.abi == REGION_ABI else lo
            if hi > sel_lo:
                align_r = g.score_row_read_align
                score_heads = c.msa_score_heads if c.abi in MSA_ABIS else 1
                sum_aligned = _sum_floor_range(sel_lo, hi, items_a + (align_r - 1) * items_d, qb, align_r * items_d) * align_r
                size = sum_aligned * score_heads * FP32_BYTES
                if size:
                    add(query_exit, (PhaseWork("score_row_load", Work(resources={"hbm": size, self.aiv_read: size})),), mult)
                self._add_ramp_selection(add, query_exit, sel_lo, hi, items_a, qb, items_d, mult)
        if c.has_mask3_sort:
            sort_lo = _first_ge(lo, hi, items_a, qb, items_d, c.topk_items + 1) if c.abi == REGION_ABI else lo
            if hi > sort_lo:
                add(query_exit, (vector("index_sort", sort_ops(c.topk_items)),), mult * (hi - sort_lo))
        score_heads = c.msa_score_heads if c.abi in MSA_ABIS else 1
        output_items = score_heads * c.topk_items
        out_bytes = output_items * INT32_BYTES
        add(query_exit, (vector("index_extract", output_items), PhaseWork("index_store", Work(resources={"hbm": out_bytes, "mte3": out_bytes}))), mult * n)
        if c.abi == QSA_ABI:
            m_topk = _first_ge(lo, hi, items_a, qb, items_d, c.topk_items)
            sum_valid = _sum_floor_range(lo, m_topk, items_a, qb, items_d) + (hi - m_topk) * c.topk_items
            group_b = sum_valid * INT32_BYTES
            packed_b = n * c.packed_index_items * INT32_BYTES
            add(query_exit, (PhaseWork("index_pack", Work(resources={
                "vector": n * c.packed_index_items, "hbm": group_b + packed_b, "mte3": packed_b,
                **({self.aiv_read: group_b} if group_b else {}),
            })),), mult)
        if c.return_choice == MSA_RETURN_INDICES_VALUES:
            val_b = output_items * FP32_BYTES
            add(query_exit, (PhaseWork("values_store", Work(resources={"hbm": val_b, "mte3": val_b})),), mult * n)

    def phase_totals(self) -> dict[str, Work]:
        entry, tiles, owner_exit, query_exit = {}, {}, {}, {}

        def add(totals: dict[str, Work], phases: tuple[PhaseWork, ...], count: int) -> None:
            if count:
                for phase in phases:
                    totals[phase.name] = totals.get(phase.name, Work()) + phase.work.scaled(count)

        def merge_buckets() -> dict[str, Work]:
            merged: dict[str, Work] = {}
            for bucket in (entry, tiles, owner_exit, query_exit):
                for name, work in bucket.items():
                    merged[name] = merged.get(name, Work()) + work
            return merged

        c = self.contract
        if not self._has_varying_causal_rows:
            for rows, owners, final_owner in self.partition.variants():
                add(entry, self.owner_entry(), c.query_tokens * owners)
                for index, count in self._tile_variants(rows):
                    for queries, blocks, reuse in self.query_blocks.variants(self.l2_reuse):
                        add(tiles, self.tile(rows, index, reuse=reuse, final_owner=final_owner, queries=queries),
                            blocks * owners * count)
                add(owner_exit, self.owner_exit(rows), c.query_tokens * owners)
            add(query_exit, self.query_exit(), c.query_tokens)
            return merge_buckets()

        g = self.lowering
        qb = g.query_block_size
        step = c.compress_ratio
        total_orig = c.scanned_rows * step + c.residual_tokens
        entry_phases = self.owner_entry()
        tile_cache: dict = {}
        fast_eligible = (
            self._effective_flush_period == 1
            and g.tile_size % c.block_size == 0
            and (c.s2_splits == 1 or (g.owner_selection is None and g.score_path == "l0c->gm->ub"))
        )
        is_region = c.abi == REGION_ABI
        for req_q, req_count in self.query_blocks._request_groups():
            full_blocks, rem_q = divmod(req_q, qb)
            if full_blocks:
                base = (max(0, total_orig - req_q) + qb - 1) if is_region else (total_orig - req_q + qb)
                lo = _first_ge(0, full_blocks, base, qb, step, 1)
                hi = _first_ge(lo, full_blocks, base, qb, step, c.scanned_rows)
                if lo:
                    self._add_block_totals(add, entry, tiles, owner_exit, query_exit, entry_phases, tile_cache, 0, qb, req_count * lo)
                if hi > lo:
                    if fast_eligible and (hi - lo) > g.tile_size:
                        self._add_fast_causal_ramp(add, entry, tiles, owner_exit, query_exit, entry_phases, lo, hi, base, qb, step, req_count)
                    else:
                        for local in range(lo, hi):
                            rows = (base + local * qb) // step
                            self._add_block_totals(add, entry, tiles, owner_exit, query_exit, entry_phases, tile_cache, rows, qb, req_count)
                if full_blocks > hi:
                    self._add_block_totals(add, entry, tiles, owner_exit, query_exit, entry_phases, tile_cache, c.scanned_rows, qb, req_count * (full_blocks - hi))
            if rem_q:
                tail_rows = _causal_block_rows(req_q, req_q, c.scanned_rows, step, c.residual_tokens, exclude_current=is_region)
                self._add_block_totals(add, entry, tiles, owner_exit, query_exit, entry_phases, tile_cache, tail_rows, rem_q, req_count)
        return merge_buckets()

    def _placement(self, ctx: RecipeContext, owner, phase: PhaseWork):
        aic, aivs = owner
        if phase.aic:
            return ctx.owned(aic, self.aic_count, (*phase.work.resources, "cube"))
        placement = {}
        for aiv in aivs:
            for name, units in ctx.owned(aiv, self.aiv_count, tuple(phase.work.resources)).items():
                placement[name] = tuple(dict.fromkeys((*placement.get(name, ()), *units)))
        return placement

    def _stages(self, ctx: RecipeContext, owner, phases: tuple[PhaseWork, ...],
                queries: int = 1) -> tuple[Stage, ...]:
        stages = []
        for phase in phases:
            work = phase.work.scaled(queries) if queries > 1 else phase.work
            stages.append(Stage(
                phase.name, ctx.bind(work),
                after=(stages[-1].name,) if stages else (),
                placement=self._placement(ctx, owner, phase),
                metadata={**phase.metadata, "query_rows": queries} if queries > 1 else phase.metadata,
            ))
        return tuple(stages)

    def _tile_stages(self, ctx: RecipeContext, owner, rows: int, index: int,
                     reuse: bool, ring: RingBuffer | None, final_owner: bool, queries: int,
                     key_start: int | None = None,
                     block_score_items: int | None = None,
                     *, compact_ring: bool = False) -> tuple[Stage, ...]:
        phases = self.tile(
            rows, index, reuse=reuse, final_owner=final_owner,
            queries=queries, block_score_items=block_score_items,
        )
        stages = self._stages(ctx, owner, phases)
        if key_start is not None:
            first, *rest = stages
            stages = (replace(first, metadata={**first.metadata, "key_gm_row": key_start + index * self.lowering.tile_size}), *rest)
        if ring is None:
            return stages
        slot = ring.slot(index)
        release = "score_release" if compact_ring else f"score_release_{slot}"
        dual_dst_ctl = int(self.lowering.handoff_item_bytes == FP32_BYTES)
        metadata = {"score_slot": slot, "score_layout": "row_major",
                    "dual_dst_ctl": dual_dst_ctl, "dual_destination": bool(dual_dst_ctl)}
        bound = []
        alloc = ()
        for stage in stages:
            if stage.name == "cube_scores":
                stage = replace(stage, previous=("score_handoff",))
            elif stage.name == "score_handoff":
                # Credit is returned only after all paired AIVs finish reading
                # the score. The tile window and explicit per-slot edge apply
                # even when two tail tiles retire in a different order.
                slot_bytes = self.lowering.score_slot_bytes
                alloc = tuple(
                    ctx.allocate(f"{ring.allocation}_{slot}_aiv{aiv}", "ub", slot_bytes, (aiv,))
                    for aiv in owner[1]
                ) if "ub" in ctx.pool_names else ()
                if compact_ring:
                    stage = replace(stage, previous=(), previous_lags=((release, ring.depth),),
                                    acquire=alloc, metadata={**stage.metadata, **metadata})
                else:
                    stage = replace(stage, previous=(release,), acquire=alloc,
                                    metadata={**stage.metadata, **metadata})
                bound.extend((
                    stage,
                    Stage("score_publish", after=(stage.name,), metadata={"score_slot": slot}),
                ))
                continue
            elif stage.name == "rectification":
                stage = replace(stage, after=("score_publish",))
            elif stage.name == "head_reduction":
                bound.append(stage)
                bound.append(Stage(release, after=(stage.name,), free=alloc,
                                   keep_empty=True, metadata={"score_slot": slot}))
                continue
            if bound and bound[-1].name == release:
                stage = replace(stage, after=(release,))
            bound.append(stage)
        return tuple(bound)

    def _owner_placement_remap(
        self, ctx: RecipeContext, src_owner, dst_owner,
        *, phys_filter: frozenset[str] | None = None, src_cache: dict | None = None,
    ) -> tuple[dict[tuple[str, tuple[int, ...]], tuple[int, ...]], dict[int, int]]:
        """Map (resource, unit_tuple) and AIV unit IDs from src_owner to dst_owner."""
        src_aic, src_aivs = src_owner
        dst_aic, dst_aivs = dst_owner
        pl_map: dict[tuple[str, tuple[int, ...]], tuple[int, ...]] = {}
        for role, phys in ctx.resource_names.items():
            if phys_filter is not None and phys not in phys_filter:
                continue
            ck = (src_owner, role, phys)
            cached = src_cache.get(ck) if src_cache is not None else None
            if cached is None:
                s_aic = tuple(sorted(ctx.owned(src_aic, self.aic_count, (role,)).get(phys, ())))
                s_aiv = tuple(sorted({u for aiv in src_aivs for u in ctx.owned(aiv, self.aiv_count, (role,)).get(phys, ())}))
                s_both = tuple(sorted({*s_aic, *s_aiv}))
                s_aiv0 = tuple(sorted(ctx.owned(src_aivs[0], self.aiv_count, (role,)).get(phys, ()))) if src_aivs else ()
                cached = (s_aic, s_aiv, s_both, s_aiv0)
                if src_cache is not None:
                    src_cache[ck] = cached
            s_aic, s_aiv, s_both, s_aiv0 = cached
            d_aic = tuple(sorted(ctx.owned(dst_aic, self.aic_count, (role,)).get(phys, ())))
            if s_aic:
                pl_map[(phys, s_aic)] = d_aic
            d_aiv = tuple(sorted({u for aiv in dst_aivs for u in ctx.owned(aiv, self.aiv_count, (role,)).get(phys, ())}))
            if s_aiv:
                pl_map[(phys, s_aiv)] = d_aiv
            d_both = tuple(sorted({*d_aic, *d_aiv}))
            if s_both:
                pl_map[(phys, s_both)] = d_both
            if s_aiv0:
                d_aiv0 = tuple(sorted(ctx.owned(dst_aivs[0], self.aiv_count, (role,)).get(phys, ())))
                pl_map[(phys, s_aiv0)] = d_aiv0
        aiv_map = dict(zip(src_aivs, dst_aivs, strict=True))
        return pl_map, aiv_map

    def _remap_owner_kernel(
        self, ctx: RecipeContext, prog: KernelProgram, src_owner, dst_owner,
        *, src_cache: dict | None = None,
    ) -> KernelProgram | None:
        """Remap a cached compacted KernelProgram from src_owner to dst_owner."""
        if src_owner == dst_owner:
            return prog
        used_phys: set[str] = set()
        stack: list[KernelProgram] = [prog]
        while stack:
            kp = stack.pop()
            for st in kp.stages:
                used_phys.update(st.placement)
                if isinstance(st.program, KernelProgram):
                    stack.append(st.program)
        pl_map, aiv_map = self._owner_placement_remap(
            ctx, src_owner, dst_owner, phys_filter=frozenset(used_phys), src_cache=src_cache,
        )
        out: list[Stage] = []
        for st in prog.stages:
            nested = st.program
            if isinstance(nested, KernelProgram):
                nested = self._remap_owner_kernel(ctx, nested, src_owner, dst_owner, src_cache=src_cache)
                if nested is None:
                    return None
            elif nested is not None:
                return None
            new_pl: dict[str, tuple[int, ...]] = {}
            for phys, units in st.placement.items():
                mapped = pl_map.get((phys, tuple(sorted(units))))
                if mapped is None:
                    return None
                new_pl[phys] = mapped
            new_acq: list[Allocation] = []
            for a in st.acquire:
                if not a.units or not all(u in aiv_map for u in a.units):
                    return None
                new_acq.append(Allocation(a.name, a.pool, a.size, tuple(sorted(aiv_map[u] for u in a.units))))
            new_fr: list[Allocation] = []
            for a in st.free:
                if not a.units or not all(u in aiv_map for u in a.units):
                    return None
                new_fr.append(Allocation(a.name, a.pool, a.size, tuple(sorted(aiv_map[u] for u in a.units))))
            out.append(replace(
                st, placement=new_pl, acquire=tuple(new_acq), free=tuple(new_fr), program=nested,
            ))
        return KernelProgram(tuple(out))

    def _serial_period_group_stages(
        self, ctx: RecipeContext, owner, rows: int, gidx: int, period: int, n_tiles: int,
        reuse: bool, final_owner: bool, queries: int, block_score_items: int | None,
    ) -> tuple[Stage, ...]:
        """Chain one flush-period group of strictly serial (slots==1) S2 tiles."""
        lo = gidx * period
        hi = min(n_tiles, lo + period)
        grouped: list[Stage] = []
        prev: str | None = None
        for sub, tidx in enumerate(range(lo, hi)):
            for st in self._tile_stages(
                ctx, owner, rows, tidx, reuse, None, final_owner, queries, None,
                block_score_items=block_score_items,
            ):
                nm = f"p{sub}_{st.name}"
                grouped.append(replace(st, name=nm, after=(prev,) if prev else ()))
                prev = nm
        return tuple(grouped)

    def _compact_s2_program(
        self, ctx: RecipeContext, owner, rows: int, reuse: bool, ring: RingBuffer | None,
        final_owner: bool, queries: int, block_score_items: int | None,
        *, compact_cache: dict | None = None, unroll_small: bool = False,
    ) -> KernelProgram | PipelineProgram:
        """Compact S2 tiles via periodic compaction (with per-owner remap caching)."""
        g = self.lowering
        n_tiles = ceil_div(rows, g.tile_size)
        if n_tiles <= 0:
            return KernelProgram(())
        slots = ring.depth if ring is not None else g.slots
        if n_tiles == 1:
            return KernelProgram(self._tile_stages(
                ctx, owner, rows, 0, reuse, ring, final_owner, queries, None,
                block_score_items=block_score_items,
            ))
        cache_key = (rows, reuse, final_owner, queries, block_score_items, unroll_small)
        if compact_cache is not None and cache_key in compact_cache:
            src_owner, src_prog = compact_cache[cache_key]
            remapped = self._remap_owner_kernel(ctx, src_prog, src_owner, owner)
            if remapped is not None:
                return remapped
        period = self._effective_flush_period
        if period == 1:
            def tile_fn(index: int) -> tuple[Stage, ...]:
                return self._tile_stages(
                    ctx, owner, rows, index, reuse, ring, final_owner, queries, None,
                    block_score_items=block_score_items, compact_ring=(ring is not None),
                )
            if n_tiles > COMPACT_TILE_THRESHOLD:
                prog: KernelProgram | PipelineProgram = compact_periodic_pipeline(
                    ctx, n_tiles, slots, tile_fn, head=1, tail=1, threshold=COMPACT_TILE_THRESHOLD,
                )
            else:
                prog = PipelineProgram(n_tiles, slots, tile_fn)
        else:
            n_groups = ceil_div(n_tiles, period)
            if n_groups > COMPACT_TILE_THRESHOLD and ring is None and slots == 1:
                def group_fn(gidx: int) -> tuple[Stage, ...]:
                    return self._serial_period_group_stages(
                        ctx, owner, rows, gidx, period, n_tiles, reuse, final_owner, queries, block_score_items,
                    )
                prog = compact_periodic_pipeline(
                    ctx, n_groups, 1, group_fn, head=1, tail=1, threshold=COMPACT_TILE_THRESHOLD,
                )
            else:
                prog = PipelineProgram(
                    n_tiles, slots,
                    lambda index: self._tile_stages(
                        ctx, owner, rows, index, reuse, ring, final_owner, queries, None,
                        block_score_items=block_score_items,
                    ),
                )
        if unroll_small and isinstance(prog, PipelineProgram):
            prog = _unroll_small_pipeline(prog)
        if compact_cache is not None and isinstance(prog, KernelProgram):
            compact_cache[cache_key] = (owner, prog)
        return prog

    def _owner_program(self, ctx: RecipeContext, owner, split: int, reuse: bool, queries: int, block: int,
                       partition: S2Partition | None = None, block_rows: int | None = None,
                       *, compact_cache: dict | None = None, unroll_small: bool = False) -> KernelProgram:
        part = self.partition if partition is None else partition
        rows = part.owner_rows(split)
        g = self.lowering
        block_score_items = None if block_rows is None else ceil_div(block_rows, self.contract.block_size)
        ring = RingBuffer(depth=g.slots, allocation=SCORE_SLOT_NAME) if g.aivs_per_aic > 1 else None
        entry = self._stages(ctx, owner, self.owner_entry(), queries)
        key_start = None
        if self.gm_offsets is not None:
            q_offset, kv_offset = self.gm_offsets
            q_offset += block * g.query_block_size
            entry = tuple(replace(stage, metadata={**stage.metadata, "query_gm_row": q_offset}) for stage in entry)
            key_start = kv_offset // self.contract.compress_ratio + part.owner_start(split)
            tiles: KernelProgram | PipelineProgram = PipelineProgram(
                ceil_div(rows, g.tile_size), ring.depth if ring is not None else g.slots,
                lambda index: self._tile_stages(ctx, owner, rows, index, reuse, ring,
                                                split == part.owners - 1, queries, key_start,
                                                block_score_items=block_score_items),
            )
        else:
            tiles = self._compact_s2_program(
                ctx, owner, rows, reuse, ring, split == part.owners - 1, queries, block_score_items,
                compact_cache=compact_cache, unroll_small=unroll_small,
            )
        body = Stage("score_tiles", after=(entry[-1].name,), program=tiles)
        selection_owner = (owner[0], owner[1][:1]) if g.gm_key_staging else owner
        end = self._stages(ctx, selection_owner, self.owner_exit(rows, part), queries)
        if end:
            end = (replace(end[0], after=(body.name,)), *end[1:])
        return KernelProgram((*entry, body, *end))

    def _query_program(self, ctx: RecipeContext, owner_index: int, block: int,
                       *, compact_cache: dict | None = None, unroll_small: bool = False) -> tuple[Stage, ...]:
        queries, block_rows = self._block_geometry(block)
        part = S2Partition(block_rows, self.lowering.tile_size, self.contract.s2_splits)
        split_count = part.owners
        concurrent = min(split_count, len(self.owners))
        reuse = self.l2_reuse and block > 0
        streams: list[KernelProgram | PipelineProgram] = []
        for lane, owner in enumerate(self.owners[owner_index:owner_index + concurrent]):
            n_splits = ceil_div(split_count - lane, concurrent)
            if n_splits == 1:
                streams.append(self._owner_program(
                    ctx, owner, lane, reuse, queries, block, partition=part, block_rows=block_rows,
                    compact_cache=compact_cache, unroll_small=unroll_small,
                ))
            else:
                streams.append(PipelineProgram(
                    n_splits, 1,
                    lambda index, lane=lane, owner=owner: (
                        Stage("s2_owner", program=self._owner_program(
                            ctx, owner, index * concurrent + lane,
                            reuse, queries, block, partition=part, block_rows=block_rows,
                            compact_cache=compact_cache, unroll_small=unroll_small)),
                    ),
                ))
        aic, aivs = self.owners[owner_index]
        selection_owner = (aic, aivs[:1] if self.lowering.gm_key_staging else aivs)
        exit_stages = self._stages(ctx, selection_owner, self.query_exit(block_rows, part), queries)
        if not streams:
            return exit_stages
        body_prog = streams[0] if len(streams) == 1 else ParallelProgram(tuple(streams))
        body = Stage("s2_owners", program=body_prog)
        if exit_stages:
            exit_stages = (replace(exit_stages[0], after=(body.name,)), *exit_stages[1:])
        return (body, *exit_stages)

    def _lanes_strictly_disjoint(self, ctx: RecipeContext, count: int) -> bool:
        """True iff all active lanes target pairwise-disjoint physical resource & pool units."""
        if count <= 1:
            return True
        if len(self.owners) < count:
            return False
        sample_block = self.query_blocks.count - 1
        queries, block_rows = self._block_geometry(sample_block)
        part = S2Partition(block_rows, self.lowering.tile_size, self.contract.s2_splits)
        if part.owners > 1:
            return False
        owner0 = self.owners[0]
        sample_stages: list[Stage] = [
            *self._stages(ctx, owner0, self.owner_entry(), queries),
            *self._stages(ctx, owner0, self.owner_exit(block_rows, part), queries),
            *self._stages(ctx, owner0, self.query_exit(block_rows, part), queries),
        ]
        if block_rows > 0:
            sample_stages.extend(self._tile_stages(
                ctx, owner0, block_rows, 0, False, None, True, queries, None,
                block_score_items=ceil_div(block_rows, self.contract.block_size),
            ))
        used_res: set[str] = set()
        for st in sample_stages:
            for k, v in st.work.items():
                if v:
                    if not st.placement.get(k):
                        return False
                    used_res.add(k)
        phys_to_role = {phys: role for role, phys in ctx.resource_names.items()}
        for phys in used_res:
            role = phys_to_role.get(phys)
            if role is None:
                return False
            seen: set[int] = set()
            for lane in range(count):
                aic, aivs = self.owners[lane]
                u_set = set(ctx.owned(aic, self.aic_count, (role,)).get(phys, ()))
                for aiv in aivs:
                    u_set.update(ctx.owned(aiv, self.aiv_count, (role,)).get(phys, ()))
                if not u_set or not seen.isdisjoint(u_set):
                    return False
                seen.update(u_set)
        seen_aiv: set[int] = set()
        for lane in range(count):
            aivs = set(self.owners[lane][1])
            if not seen_aiv.isdisjoint(aivs):
                return False
            seen_aiv.update(aivs)
        return True

    def _lane_block_multisets(self, blocks: int, count: int) -> list[dict[tuple[int, int], int]]:
        """Group each lane's assigned S1 blocks into (queries, block_rows) -> multiplicity."""
        c = self.contract
        qb = self.lowering.query_block_size
        lane_counts: list[dict[tuple[int, int], int]] = [{} for _ in range(count)]

        def add_repeated(offset: int, tiles: int, requests: int, per_req: tuple[tuple[int, int], ...]) -> None:
            rep_period = count // math.gcd(tiles, count)
            full_cycles, rem_reqs = divmod(requests, rep_period)
            for req_idx in range(min(requests, rep_period)):
                mult = full_cycles + (1 if req_idx < rem_reqs else 0)
                req_base = offset + req_idx * tiles
                for local, geom_key in enumerate(per_req):
                    bucket = lane_counts[(req_base + local) % count]
                    bucket[geom_key] = bucket.get(geom_key, 0) + mult

        if not self._has_varying_causal_rows:
            uniform_rows = self._uniform_scanned_rows
            offset = 0
            for req_q, requests in self.query_blocks._request_groups():
                tiles = ceil_div(req_q, qb)
                if req_q % qb == 0:
                    total_g = tiles * requests
                    for lane in range(count):
                        first = (lane - offset) % count
                        if first < total_g:
                            n_l = (total_g - 1 - first) // count + 1
                            key = (qb, uniform_rows)
                            lane_counts[lane][key] = lane_counts[lane].get(key, 0) + n_l
                    offset += total_g
                    continue
                per_req = tuple(
                    (min(qb, req_q - local * qb), uniform_rows) for local in range(tiles)
                )
                add_repeated(offset, tiles, requests, per_req)
                offset += tiles * requests
            return lane_counts
        is_region = c.abi == REGION_ABI
        offset = 0
        for req_q, requests in self.query_blocks._request_groups():
            tiles = ceil_div(req_q, qb)
            per_req = tuple(
                (
                    min(qb, req_q - local * qb),
                    _causal_block_rows(
                        req_q, min(req_q, (local + 1) * qb), c.scanned_rows,
                        c.compress_ratio, c.residual_tokens, exclude_current=is_region,
                    ),
                )
                for local in range(tiles)
            )
            add_repeated(offset, tiles, requests, per_req)
            offset += tiles * requests
        return lane_counts

    def _eval_serial_tail_family(
        self, ctx: RecipeContext, owner0, q: int, is_only: bool, vs: list[int],
        lookup,
        t_map: dict[tuple, float], w_map: dict[tuple, dict[tuple[str, tuple[int, ...]], float]],
    ) -> None:
        """Exact convexity-bisected timing and work for serial period==1 tail tiles."""
        g = self.lowering
        ts = g.tile_size
        idx_arg = 0 if is_only else 1
        row_base = 0 if is_only else ts
        tag = "tile_only" if is_only else "tile_tail"
        raw_cache: dict[int, tuple[PhaseWork, ...]] = {}
        arg_cache: dict[int, tuple[str | None, ...] | None] = {}

        def eval_v(v: int) -> None:
            key = (tag, q, v, 0)
            if key in t_map:
                return
            raw = raw_cache.get(v)
            if raw is None:
                raw = self.tile(row_base + v, idx_arg, reuse=False, final_owner=True, queries=q, block_score_items=0)
                raw_cache[v] = raw
            fast = _eval_serial_phases_fast(ctx, lookup, raw, queries=1)
            if fast is not None:
                dur, wg, amax = fast
            else:
                sts = self._stages(ctx, owner0, raw)
                wg = {}
                for st in sts:
                    for res, val in st.work.items():
                        if val:
                            units = tuple(sorted(set(st.placement.get(res, ()))))
                            wg[(res, units)] = wg.get((res, units), 0.0) + float(val)
                dur_opt, amax = _serial_stages_duration_and_argmax(ctx, sts)
                if dur_opt is None:
                    fb_t, _ = _time_programs_isolated(ctx, [KernelProgram(sts)])
                    dur, amax = fb_t[0], None
                else:
                    dur = dur_opt
            arg_cache[v] = amax
            t_map[key] = dur
            w_map[key] = wg

        def interp_segment(seg: list[int]) -> None:
            va, vb = seg[0], seg[-1]
            ta, tb = t_map[(tag, q, va, 0)], t_map[(tag, q, vb, 0)]
            wa, wb = w_map[(tag, q, va, 0)], w_map[(tag, q, vb, 0)]
            span = float(vb - va)
            for v in seg[1:-1]:
                alpha = float(v - va) / span
                t_map[(tag, q, v, 0)] = ta + alpha * (tb - ta)
                w_map[(tag, q, v, 0)] = {rk: wa[rk] + alpha * (wb[rk] - wa[rk]) for rk in wa}

        intervals = _valid_affine_intervals(ts, g.score_align, self.contract.block_size, g.tile_selection is not None)
        pos = 0
        n_vs = len(vs)
        for v_lo, v_hi in intervals:
            sub: list[int] = []
            while pos < n_vs and vs[pos] <= v_hi:
                if vs[pos] >= v_lo:
                    sub.append(vs[pos])
                pos += 1
            if not sub:
                continue
            if len(sub) < _MIN_AFFINE_POINTS:
                for v in sub:
                    eval_v(v)
                continue
            va, vb = sub[0], sub[-1]
            eval_v(va)
            eval_v(vb)
            raw_a1 = raw_cache.get(va + 1)
            if raw_a1 is None:
                raw_a1 = self.tile(row_base + va + 1, idx_arg, reuse=False, final_owner=True, queries=q, block_score_items=0)
                raw_cache[va + 1] = raw_a1
            if not _phases_affine_match(raw_cache[va], raw_a1, raw_cache[vb], vb - va):
                for v in sub:
                    eval_v(v)
                continue
            stack: list[list[int]] = [sub]
            while stack:
                seg = stack.pop()
                sa, sb = seg[0], seg[-1]
                ama, amb = arg_cache.get(sa), arg_cache.get(sb)
                if ama is not None and ama == amb and w_map[(tag, q, sa, 0)].keys() == w_map[(tag, q, sb, 0)].keys():
                    interp_segment(seg)
                    continue
                if len(seg) >= _MIN_AFFINE_POINTS:
                    mid = len(seg) // 2
                    eval_v(seg[mid])
                    stack.append(seg[mid:])
                    stack.append(seg[:mid + 1])

    def _eval_block_exits(
        self, ctx: RecipeContext, sel_owner0, distinct_blocks: set[tuple[int, int]],
        sel_lookup,
    ) -> dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]]:
        """Evaluate owner_exit + query_exit for each (q, rows) with fast PhaseWork arithmetic."""
        c = self.contract
        g = self.lowering
        const_exit_ok = (
            c.s2_splits == 1 and g.owner_selection is None and not g.gm_score_row
            and c.abi not in MSA_ABIS and c.abi not in {QSA_ABI, REGION_ABI} and c.fused_topk
        )
        const_exit: dict[int, tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        out: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        fallback_stages: dict[tuple[int, int], tuple[Stage, ...]] = {}
        for q, rows in distinct_blocks:
            if const_exit_ok and rows > 0:
                cached = const_exit.get(q)
                if cached is None:
                    part = S2Partition(rows, g.tile_size, c.s2_splits)
                    phases = self.query_exit(rows, part)
                    fast = _eval_serial_phases_fast(ctx, sel_lookup, phases, queries=q) if phases else (0.0, {}, ())
                    if fast is not None:
                        cached = (fast[0], fast[1])
                        const_exit[q] = cached
                if cached is not None:
                    out[(q, rows)] = cached
                    continue
            part = S2Partition(rows, g.tile_size, c.s2_splits)
            phases = (*self.owner_exit(rows, part), *self.query_exit(rows, part))
            if not phases:
                continue
            fast = _eval_serial_phases_fast(ctx, sel_lookup, phases, queries=q)
            if fast is not None:
                out[(q, rows)] = (fast[0], fast[1])
            else:
                ex_sts = self._stages(ctx, sel_owner0, phases, q)
                chained: list[Stage] = [replace(ex_sts[0], after=())]
                for st in ex_sts[1:]:
                    chained.append(replace(st, after=(chained[-1].name,)))
                fallback_stages[(q, rows)] = tuple(chained)
        if fallback_stages:
            keys = list(fallback_stages)
            fb_times, _ = _time_programs_isolated(ctx, [KernelProgram(fallback_stages[k]) for k in keys])
            for k, t_val in zip(keys, fb_times, strict=True):
                wg: dict[tuple[str, tuple[int, ...]], float] = {}
                for st in fallback_stages[k]:
                    for res, val in st.work.items():
                        if val:
                            units = tuple(sorted(set(st.placement.get(res, ()))))
                            wg[(res, units)] = wg.get((res, units), 0.0) + float(val)
                out[k] = (t_val, wg)
        return out

    def _eval_disjoint_serial_blocks(
        self, ctx: RecipeContext, distinct_blocks: set[tuple[int, int]],
    ) -> dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]]:
        """Exact isolated timing + work for strictly serial (slots==1, ring is None) blocks."""
        c = self.contract
        g = self.lowering
        owner0 = self.owners[0]
        sel_owner0 = (owner0[0], owner0[1][:1]) if g.gm_key_staging else owner0
        owner_lookup = _build_serial_phase_lookup(ctx, owner0, self.aic_count, self.aiv_count)
        sel_lookup = owner_lookup if sel_owner0 == owner0 else _build_serial_phase_lookup(ctx, sel_owner0, self.aic_count, self.aiv_count)
        period = self._effective_flush_period
        atom_stages: dict[tuple, tuple[Stage, ...]] = {}
        serial_tails: dict[tuple[int, bool], set[int]] = {}
        exit_eval = self._eval_block_exits(ctx, sel_owner0, distinct_blocks, sel_lookup)

        for q, rows in distinct_blocks:
            if ("entry", q) not in atom_stages:
                atom_stages[("entry", q)] = self._stages(ctx, owner0, self.owner_entry(), q)
            n_tiles = ceil_div(rows, g.tile_size)
            if n_tiles <= 0:
                continue
            bsi = ceil_div(rows, c.block_size)
            tail_valid = rows - (n_tiles - 1) * g.tile_size
            msa_k = bsi if c.abi in MSA_ABIS else 0
            if period == 1:
                if n_tiles == 1:
                    if msa_k == 0:
                        serial_tails.setdefault((q, True), set()).add(tail_valid)
                    elif ("tile_only", q, tail_valid, msa_k) not in atom_stages:
                        atom_stages[("tile_only", q, tail_valid, msa_k)] = self._tile_stages(
                            ctx, owner0, rows, 0, False, None, True, q, None, block_score_items=bsi,
                        )
                else:
                    if ("tile_head", q) not in atom_stages:
                        atom_stages[("tile_head", q)] = self._tile_stages(
                            ctx, owner0, g.tile_size * 2, 0, False, None, True, q, None, block_score_items=bsi,
                        )
                    if n_tiles > 2 and ("tile_steady", q) not in atom_stages:
                        atom_stages[("tile_steady", q)] = self._tile_stages(
                            ctx, owner0, g.tile_size * MIN_INTERIOR_TILES, 1, False, None, True, q, None, block_score_items=bsi,
                        )
                    if msa_k == 0:
                        serial_tails.setdefault((q, False), set()).add(tail_valid)
                    elif ("tile_tail", q, tail_valid, msa_k) not in atom_stages:
                        atom_stages[("tile_tail", q, tail_valid, msa_k)] = self._tile_stages(
                            ctx, owner0, rows, n_tiles - 1, False, None, True, q, None, block_score_items=bsi,
                        )
            else:
                n_groups = ceil_div(n_tiles, period)
                if n_groups == 1:
                    k = ("grp_only", q, n_tiles, tail_valid)
                    if k not in atom_stages:
                        atom_stages[k] = self._serial_period_group_stages(ctx, owner0, rows, 0, period, n_tiles, False, True, q, bsi)
                else:
                    if ("grp_head", q) not in atom_stages:
                        atom_stages[("grp_head", q)] = self._serial_period_group_stages(ctx, owner0, period * g.tile_size * 2, 0, period, period * 2, False, True, q, bsi)
                    if n_groups > 2 and ("grp_steady", q) not in atom_stages:
                        atom_stages[("grp_steady", q)] = self._serial_period_group_stages(ctx, owner0, period * g.tile_size * MIN_INTERIOR_TILES, 1, period, period * MIN_INTERIOR_TILES, False, True, q, bsi)
                    rem_tiles = n_tiles - (n_groups - 1) * period
                    tk = ("grp_tail", q, rem_tiles, tail_valid)
                    if tk not in atom_stages:
                        atom_stages[tk] = self._serial_period_group_stages(ctx, owner0, rows, n_groups - 1, period, n_tiles, False, True, q, bsi)

        t_map: dict[tuple, float] = {}
        w_map: dict[tuple, dict[tuple[str, tuple[int, ...]], float]] = {}
        fallback_keys: list[tuple] = []
        for k, sts in atom_stages.items():
            wg: dict[tuple[str, tuple[int, ...]], float] = {}
            for st in sts:
                for res, val in st.work.items():
                    if val:
                        units = tuple(sorted(set(st.placement.get(res, ()))))
                        wg[(res, units)] = wg.get((res, units), 0.0) + float(val)
            w_map[k] = wg
            fast_t = _serial_stages_duration(ctx, sts)
            if fast_t is not None:
                t_map[k] = fast_t
            else:
                fallback_keys.append(k)
        if fallback_keys:
            fb_times, _ = _time_programs_isolated(ctx, [KernelProgram(atom_stages[k]) for k in fallback_keys])
            for k, t_val in zip(fallback_keys, fb_times, strict=True):
                t_map[k] = t_val
        for (q, is_only), v_set in serial_tails.items():
            self._eval_serial_tail_family(ctx, owner0, q, is_only, sorted(v_set), owner_lookup, t_map, w_map)

        result: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        for q, rows in distinct_blocks:
            total_t = t_map[("entry", q)]
            wg_total = dict(w_map[("entry", q)])

            def acc(key: tuple, mult: int = 1) -> None:
                nonlocal total_t
                if mult <= 0 or key not in t_map:
                    return
                total_t += t_map[key] * mult
                for rk, rv in w_map[key].items():
                    wg_total[rk] = wg_total.get(rk, 0.0) + rv * mult

            ex_pair = exit_eval.get((q, rows))
            if ex_pair is not None:
                total_t += ex_pair[0]
                for rk, rv in ex_pair[1].items():
                    wg_total[rk] = wg_total.get(rk, 0.0) + rv
            n_tiles = ceil_div(rows, g.tile_size)
            if n_tiles > 0:
                bsi = ceil_div(rows, c.block_size)
                msa_k = bsi if c.abi in MSA_ABIS else 0
                tail_valid = rows - (n_tiles - 1) * g.tile_size
                if period == 1:
                    if n_tiles == 1:
                        acc(("tile_only", q, tail_valid, msa_k))
                    else:
                        acc(("tile_head", q))
                        acc(("tile_steady", q), n_tiles - 2)
                        acc(("tile_tail", q, tail_valid, msa_k))
                else:
                    n_groups = ceil_div(n_tiles, period)
                    if n_groups == 1:
                        acc(("grp_only", q, n_tiles, tail_valid))
                    else:
                        acc(("grp_head", q))
                        acc(("grp_steady", q), n_groups - 2)
                        acc(("grp_tail", q, n_tiles - (n_groups - 1) * period, tail_valid))
            result[(q, rows)] = (total_t, wg_total)
        return result

    def _solve_ring_q_probes(
        self, session: _RingProbeSession, q: int, n_to_tvs: dict[int, set[int]],
        cache_tv: dict[tuple[int, int, int], tuple[float, tuple, _RingWcWitness | None, _RingShiftWitness | None]],
    ) -> tuple[int, float] | None:
        """Discover steady slope and evaluate/bisect all required (q, n_base, tail_valid) probes."""
        g = self.lowering
        ts = g.tile_size
        slots = g.slots
        step = max(_COMPACT_STEP_MIN, slots)
        max_nt = max(n_to_tvs)
        min_tv = min(min(tvs) for tvs in n_to_tvs.values())
        parities = {nt % step for nt in n_to_tvs}

        def ensure_batch(
            reqs: Sequence[tuple[int, int, int]], *, need_sig_set: set[tuple[int, int, int]] | None = None,
        ) -> None:
            missing = [r for r in dict.fromkeys(reqs) if r not in cache_tv]
            if missing:
                for req, val in zip(missing, session.run_batch(missing, need_sig_set=need_sig_set), strict=True):
                    cache_tv[req] = val

        slope_entry: tuple[int, float] | None = None
        if slots == _RING_EVEN_BASE and max_nt >= _RING_PRE_SLOPE_MAX:
            s_reqs = [(q, _RING_EVEN_BASE, ts), (q, _RING_PRE_SLOPE_MAX, ts), (q, _RING_SLOPE_VERIFY_N, ts)]
            if 1 in parities:
                s_reqs.extend(((q, _RING_ODD_BASE, ts), (q, _RING_ODD_BASE + step, ts)))
            if min_tv != ts:
                s_reqs.extend(((q, _RING_EVEN_BASE, min_tv), (q, _RING_PRE_SLOPE_MAX, min_tv)))
                if 1 in parities:
                    s_reqs.extend(((q, _RING_ODD_BASE, min_tv), (q, _RING_ODD_BASE + step, min_tv)))
            sig_keep = {
                (q, _RING_EVEN_BASE, ts), (q, _RING_ODD_BASE, ts),
                (q, _RING_EVEN_BASE, min_tv), (q, _RING_ODD_BASE, min_tv),
            }
            ensure_batch(s_reqs, need_sig_set=sig_keep)
            dt_s = cache_tv[(q, _RING_SLOPE_VERIFY_N, ts)][0] - cache_tv[(q, _RING_PRE_SLOPE_MAX, ts)][0]
            tol = _COMPACT_REL_TOL * max(1.0, abs(dt_s))
            ok_even = (
                abs((cache_tv[(q, _RING_PRE_SLOPE_MAX, ts)][0] - cache_tv[(q, _RING_EVEN_BASE, ts)][0]) - dt_s) <= tol
                and abs((cache_tv[(q, _RING_PRE_SLOPE_MAX, min_tv)][0] - cache_tv[(q, _RING_EVEN_BASE, min_tv)][0]) - dt_s) <= tol
            )
            ok_odd = (1 not in parities) or (
                abs((cache_tv[(q, _RING_ODD_BASE + step, ts)][0] - cache_tv[(q, _RING_ODD_BASE, ts)][0]) - dt_s) <= tol
                and abs((cache_tv[(q, _RING_ODD_BASE + step, min_tv)][0] - cache_tv[(q, _RING_ODD_BASE, min_tv)][0]) - dt_s) <= tol
            )
            if ok_even and ok_odd:
                slope_entry = (_RING_EVEN_BASE, dt_s)
            elif ok_odd and max_nt >= _RING_SLOPE_VERIFY_N:
                ensure_batch(((q, _RING_SLOPE_VERIFY_N, min_tv),), need_sig_set=set())
                if abs((cache_tv[(q, _RING_SLOPE_VERIFY_N, min_tv)][0] - cache_tv[(q, _RING_PRE_SLOPE_MAX, min_tv)][0]) - dt_s) <= tol:
                    slope_entry = (_RING_ODD_BASE, dt_s)
        if slope_entry is None and max_nt >= _COMPACT_PROBE_BASE + step:
            n_probe = _COMPACT_PROBE_BASE + 2 * step + step + 2
            ensure_batch((
                (q, n_probe, ts), (q, n_probe + step, ts),
                (q, _COMPACT_PROBE_BASE, ts), (q, _COMPACT_PROBE_BASE + step, ts),
            ), need_sig_set=set())
            dt_s = cache_tv[(q, n_probe + step, ts)][0] - cache_tv[(q, n_probe, ts)][0]
            tol = _COMPACT_REL_TOL * max(1.0, abs(dt_s))
            short_dt = cache_tv[(q, _COMPACT_PROBE_BASE + step, ts)][0] - cache_tv[(q, _COMPACT_PROBE_BASE, ts)][0]
            slope_entry = (_COMPACT_PROBE_BASE if abs(short_dt - dt_s) <= tol else n_probe, dt_s)

        needed_nb: dict[int, set[int]] = {}
        for nt, tvs in n_to_tvs.items():
            if slope_entry is not None and nt >= slope_entry[0]:
                base_start = slope_entry[0]
                nb = base_start + ((nt - base_start) % step)
            else:
                nb = nt
            needed_nb.setdefault(nb, set()).update(tvs)

        c = self.contract
        affine_body = (
            c.block_size == 1 and g.tile_selection is None and not g.gm_key_staging
            and c.abi not in MSA_ABIS and g.score_path == "l0c->ub"
        )
        if not affine_body:
            ensure_batch([(q, nb, tv) for nb, tvs in sorted(needed_nb.items()) for tv in sorted(tvs)], need_sig_set=set())
            return slope_entry

        runs_by_nb: dict[int, list[list[int]]] = {}
        for nb, tvs in sorted(needed_nb.items()):
            s_tvs = sorted(tvs)
            runs = [s_tvs]
            if len(s_tvs) >= _RING_BISECT_SPLIT_MIN:
                hbs = [g.handoff_bytes(tv, c.index_heads, q) for tv in s_tvs]
                last_hb = hbs[-1]
                split_i = next((i for i, h in enumerate(hbs) if h == last_hb), 0)
                if 0 < split_i < len(s_tvs) - 1:
                    runs = [s_tvs[:split_i], s_tvs[split_i:]]
            runs_by_nb[nb] = runs

        init_reqs: list[tuple[int, int, int]] = []
        for nb, runs in runs_by_nb.items():
            for run in runs:
                if len(run) < _MIN_AFFINE_POINTS:
                    init_reqs.extend((q, nb, tv) for tv in run)
                else:
                    init_reqs.extend(((q, nb, run[0]), (q, nb, run[-1])))
        ensure_batch(init_reqs)

        shifted_odd: list[tuple[list[int], float]] = []
        intervals: list[tuple[int, list[int]]] = []
        for nb, runs in runs_by_nb.items():
            for run in runs:
                if len(run) < _MIN_AFFINE_POINTS:
                    continue
                if (
                    slots == _RING_EVEN_BASE and nb == _RING_ODD_BASE
                    and _RING_EVEN_BASE in needed_nb
                    and set(run).issubset(needed_nb[_RING_EVEN_BASE])
                    and (q, _RING_EVEN_BASE, run[0]) in cache_tv
                    and (q, _RING_EVEN_BASE, run[-1]) in cache_tv
                ):
                    sh = _ring_shift_valid(
                        cache_tv[(q, _RING_EVEN_BASE, run[0])], cache_tv[(q, _RING_ODD_BASE, run[0])],
                        cache_tv[(q, _RING_EVEN_BASE, run[-1])], cache_tv[(q, _RING_ODD_BASE, run[-1])],
                    )
                    if sh is not None:
                        shifted_odd.append((run, sh))
                        continue
                intervals.append((nb, run))

        while intervals:
            next_intervals: list[tuple[int, list[int]]] = []
            mid_reqs: list[tuple[int, int, int]] = []
            for nb, sub in intervals:
                va, vb = sub[0], sub[-1]
                da, siga, wca, sh_a = cache_tv[(q, nb, va)]
                db, sigb, wcb, sh_b = cache_tv[(q, nb, vb)]
                hb_eq = g.handoff_bytes(va, c.index_heads, q) == g.handoff_bytes(vb, c.index_heads, q)
                sig_match = (
                    siga is not None and sigb is not None
                    and (siga[0] == sigb[0] or _ring_post_ho_interval_valid(siga, sigb, sh_a, sh_b))
                )
                if (hb_eq and sig_match) or _ring_wc_interval_valid(wca, wcb):
                    span = float(vb - va)
                    for tv in sub[1:-1]:
                        cache_tv[(q, nb, tv)] = (da + (db - da) * (float(tv - va) / span), siga, wca, sh_a)
                else:
                    mid = len(sub) // 2
                    mid_reqs.append((q, nb, sub[mid]))
                    if mid + 1 >= _MIN_AFFINE_POINTS:
                        next_intervals.append((nb, sub[:mid + 1]))
                    if len(sub) - mid >= _MIN_AFFINE_POINTS:
                        next_intervals.append((nb, sub[mid:]))
            ensure_batch(mid_reqs)
            intervals = next_intervals

        for run, sh in shifted_odd:
            for tv in run[1:-1]:
                ev2 = cache_tv[(q, _RING_EVEN_BASE, tv)]
                cache_tv[(q, _RING_ODD_BASE, tv)] = (ev2[0] + sh, ev2[1], ev2[2], ev2[3])
        return slope_entry

    def _assemble_ring_block_results(
        self, session: _RingProbeSession, distinct_blocks: set[tuple[int, int]],
        entry_eval: dict[int, tuple[float, dict[tuple[str, tuple[int, ...]], float]]],
        exit_eval: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]],
        single_eval: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]],
        slope_by_q: dict[int, tuple[int, float] | None],
        cache_tv: dict[tuple[int, int, int], tuple[float, tuple | None, _RingWcWitness | None, _RingShiftWitness | None]],
    ) -> dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]]:
        """Combine entry, exit, single-tile, and sloped ring-tile evaluations per distinct block."""
        g = self.lowering
        step = max(_COMPACT_STEP_MIN, g.slots)
        result: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        for q, rows in distinct_blocks:
            e_t, e_w = entry_eval[q]
            total_t = e_t
            wg_total = dict(e_w)
            ex_pair = exit_eval.get((q, rows))
            if ex_pair is not None:
                total_t += ex_pair[0]
                for rk, rv in ex_pair[1].items():
                    wg_total[rk] = wg_total.get(rk, 0.0) + rv
            n_tiles = ceil_div(rows, g.tile_size)
            if n_tiles <= 0:
                result[(q, rows)] = (total_t, wg_total)
                continue
            tail_valid = rows - (n_tiles - 1) * g.tile_size
            if n_tiles == 1:
                s_t, s_w = single_eval[(q, tail_valid)]
                total_t += s_t
                for rk, rv in s_w.items():
                    wg_total[rk] = wg_total.get(rk, 0.0) + rv
                result[(q, rows)] = (total_t, wg_total)
                continue
            se = slope_by_q.get(q)
            if se is not None and n_tiles >= se[0]:
                nb = se[0] + ((n_tiles - se[0]) % step)
                total_t += cache_tv[(q, nb, tail_valid)][0] + ((n_tiles - nb) // step) * se[1]
            else:
                total_t += cache_tv[(q, n_tiles, tail_valid)][0]
            for w_src, mult in (
                (session.tile_wg(q, "head", g.tile_size), 1),
                (session.tile_wg(q, "mid", g.tile_size), n_tiles - 2),
                (session.tile_wg(q, "tail", tail_valid), 1),
            ):
                if mult <= 0:
                    continue
                for rk, rv in w_src.items():
                    wg_total[rk] = wg_total.get(rk, 0.0) + rv * mult
            result[(q, rows)] = (total_t, wg_total)
        return result

    def _eval_disjoint_ring_blocks(
        self, ctx: RecipeContext, distinct_blocks: set[tuple[int, int]],
    ) -> tuple[
        dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]],
        dict[tuple[str, int], float],
    ]:
        """Exact isolated Engine timing + work + UB peaks for ring-buffered (slots>1) blocks."""
        g = self.lowering
        owner0 = self.owners[0]
        sel_owner0 = (owner0[0], owner0[1][:1]) if g.gm_key_staging else owner0
        owner_lookup = _build_serial_phase_lookup(ctx, owner0, self.aic_count, self.aiv_count)
        sel_lookup = owner_lookup if sel_owner0 == owner0 else _build_serial_phase_lookup(ctx, sel_owner0, self.aic_count, self.aiv_count)
        ring = RingBuffer(depth=g.slots, allocation=SCORE_SLOT_NAME)
        entry_eval: dict[int, tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        exit_eval = self._eval_block_exits(ctx, sel_owner0, distinct_blocks, sel_lookup)
        by_q_multi: dict[int, dict[int, set[int]]] = {}
        single_tiles: list[tuple[int, int]] = []
        max_nt_overall = 0

        entry_phases = self.owner_entry()
        for q, rows in distinct_blocks:
            if q not in entry_eval:
                fast_e = _eval_serial_phases_fast(ctx, owner_lookup, entry_phases, queries=q)
                if fast_e is not None:
                    entry_eval[q] = (fast_e[0], fast_e[1])
                else:
                    sts = self._stages(ctx, owner0, entry_phases, q)
                    wg = {}
                    for st in sts:
                        for res, val in st.work.items():
                            if val:
                                units = tuple(sorted(set(st.placement.get(res, ()))))
                                wg[(res, units)] = wg.get((res, units), 0.0) + float(val)
                    d_e = _serial_stages_duration(ctx, sts)
                    entry_eval[q] = (d_e if d_e is not None else _time_programs_isolated(ctx, [KernelProgram(sts)])[0][0], wg)
            n_tiles = ceil_div(rows, g.tile_size)
            if n_tiles <= 0:
                continue
            if n_tiles > max_nt_overall:
                max_nt_overall = n_tiles
            tail_valid = rows - (n_tiles - 1) * g.tile_size
            if n_tiles == 1:
                single_tiles.append((q, tail_valid))
            else:
                by_q_multi.setdefault(q, {}).setdefault(n_tiles, set()).add(tail_valid)

        peaks_total: dict[tuple[str, int], float] = {}
        single_eval: dict[tuple[int, int], tuple[float, dict[tuple[str, tuple[int, ...]], float]]] = {}
        cache_tv: dict[tuple[int, int, int], tuple[float, tuple | None, _RingWcWitness | None, _RingShiftWitness | None]] = {}
        slope_by_q: dict[int, tuple[int, float] | None] = {}
        session = _RingProbeSession(self, ctx, owner0, ring)
        try:
            for q, tv in dict.fromkeys(single_tiles):
                if session.single_slot_fits:
                    raw = self.tile(tv, 0, reuse=False, final_owner=True, queries=q, block_score_items=ceil_div(tv, self.contract.block_size))
                    fast_s = _eval_serial_phases_fast(ctx, owner_lookup, raw, queries=1)
                    if fast_s is not None:
                        single_eval[(q, tv)] = (fast_s[0], fast_s[1])
                        continue
                d_s = session.run_batch([(q, 1, tv)], need_sig_set=set())[0][0]
                single_eval[(q, tv)] = (d_s, session.tile_wg(q, "only", tv))
            for q, n_to_tvs in sorted(by_q_multi.items()):
                slope_by_q[q] = self._solve_ring_q_probes(session, q, n_to_tvs, cache_tv)
            if max_nt_overall > 0 and "ub" in ctx.pool_names:
                ub_phys = ctx.pool_names["ub"]
                live_slots = session.max_live_slots if session.max_live_slots > 0 else 1
                peak_b = float(live_slots) * float(g.score_slot_bytes)
                if peak_b > 0.0:
                    for aiv in owner0[1]:
                        peaks_total[(ub_phys, aiv)] = peak_b
            result = self._assemble_ring_block_results(
                session, distinct_blocks, entry_eval, exit_eval, single_eval, slope_by_q, cache_tv,
            )
            return result, peaks_total
        finally:
            session.close()

    def _compact_disjoint_causal_lanes(
        self, ctx: RecipeContext, blocks: int, count: int,
    ) -> ParallelProgram | None:
        """Fold varying causal S1 ramps across strictly resource-disjoint lanes."""
        lane_multisets = self._lane_block_multisets(blocks, count)
        distinct_blocks = {key for bucket in lane_multisets for key in bucket}
        if not distinct_blocks:
            return ParallelProgram(())
        g = self.lowering
        owner0 = self.owners[0]
        if g.aivs_per_aic > 1:
            block_eval, peaks0 = self._eval_disjoint_ring_blocks(ctx, distinct_blocks)
        else:
            block_eval = self._eval_disjoint_serial_blocks(ctx, distinct_blocks)
            peaks0 = {}
        grouped_peaks0: dict[tuple[str, float], list[int]] = {}
        for (pool, u), sz in peaks0.items():
            grouped_peaks0.setdefault((pool, sz), []).append(u)
        allocs0 = tuple(
            Allocation(f"compact_{pool}_{idx}", pool, sz, tuple(sorted(units)))
            for idx, ((pool, sz), units) in enumerate(sorted(grouped_peaks0.items()))
        )
        branches: list[KernelProgram] = []
        remap_src_cache: dict = {}
        for lane in range(count):
            span_ms = 0.0
            wg_lane0: dict[tuple[str, tuple[int, ...]], float] = {}
            for key, mult in lane_multisets[lane].items():
                bt, bwg = block_eval[key]
                span_ms += bt * mult
                for rk, rv in bwg.items():
                    wg_lane0[rk] = wg_lane0.get(rk, 0.0) + rv * mult
            dst_owner = self.owners[lane]
            lane_kp0 = _build_steady_lane_program(wg_lane0, span_ms, allocs0)
            remapped = self._remap_owner_kernel(ctx, lane_kp0, owner0, dst_owner, src_cache=remap_src_cache)
            if remapped is None:
                return None
            branches.append(remapped)
        return ParallelProgram(tuple(branches))

    def __call__(self, ctx: RecipeContext) -> ParallelProgram | _DisjointOwnerProgram:
        blocks = self.query_blocks.count
        # Shared-prefix reuse is admitted only if the complete key stream
        # fits, with the first query block establishing residency before reuse.
        width = 1 if self.l2_reuse else max(1, len(self.owners) // max(1, self.partition.owners))
        count = min(blocks, width)
        owner_stride = max(1, self.partition.owners)
        compact_cache: dict = {}
        placed: ParallelProgram | None = None
        if (
            self.gm_offsets is None
            and count > 0
            and blocks > COMPACT_S1_THRESHOLD
        ):
            if (
                not self.l2_reuse
                and self.contract.s2_splits == 1
                and self._lanes_strictly_disjoint(ctx, count)
            ):
                placed = self._compact_disjoint_causal_lanes(ctx, blocks, count)
            elif (
                not self._has_varying_causal_rows
                and ceil_div(blocks, count) > COMPACT_S1_THRESHOLD
            ):
                specs = tuple(
                    PeriodicPipelineSpec(
                        ceil_div(blocks - lane, count), 1,
                        lambda index, lane=lane: self._query_program(
                            ctx, lane * owner_stride, index * count + lane,
                            compact_cache=compact_cache, unroll_small=True,
                        ),
                        head=1, tail=1, threshold=COMPACT_S1_THRESHOLD,
                    )
                    for lane in range(count)
                )
                lanes = compact_periodic_peer_group(ctx, specs, compactor=compact_periodic_pipeline)
                if all(isinstance(prog, KernelProgram) for prog in lanes):
                    placed = ParallelProgram(lanes)
        if placed is None:
            placed = ParallelProgram(tuple(
                PipelineProgram(
                    ceil_div(blocks - lane, count), 1,
                    lambda index, lane=lane: self._query_program(
                        ctx, lane * owner_stride, index * count + lane,
                        compact_cache=compact_cache,
                    ),
                )
                for lane in range(count)
            ))
        # The generic stream binder interprets placement units as lane-local
        # ordinals. These stages already target the lane's physical core IDs.
        if ctx.stream_owners is not None and ctx.stream_owners.isolation == "disjoint":
            return _DisjointOwnerProgram(placed)
        return placed


def build_plan(
    op: OpSpec, ctx: OperatorPlanningContext, contract: SparseIndexerContract,
    lowering: Lowering, owners: tuple[tuple[int, tuple[int, ...]], ...],
    sources: tuple[SourceRef, ...],
) -> OperatorPlan:
    if contract.abi in QUANT_ABIS and contract.cache_dtype == "bf16":
        raise unsupported("quant_abi_dtype", f"{contract.abi} requires a quantized cache_dtype, not 'bf16'")
    if contract.abi == LIGHTNING_V2_ABI and (
        contract.index_dim != DEFAULT_INDEX_DIM or contract.index_heads > LIGHTNING_V2_MAX_HEAD_GROUP
    ):
        raise unsupported(
            "lightning_v2_domain",
            f"{contract.abi} requires index_dim={DEFAULT_INDEX_DIM} and index_heads<={LIGHTNING_V2_MAX_HEAD_GROUP}",
        )
    if contract.abi == REGION_ABI and contract.index_dim != REGION_INDEX_DIM:
        raise ModelingError(f"sparse_indexer_region_requires_index_dim_{REGION_INDEX_DIM}:{contract.index_dim}")
    if not owners:
        raise unsupported("missing_owners", "Sparse index scoring needs reachable AIC and AIV owners")
    geometry = ctx.geometry
    hierarchy = getattr(geometry.physical_mechanisms, "memory_hierarchy", None)
    admission_view = ctx.admission_memory_view
    if admission_view is None:
        admission_view = getattr(geometry, "admission_memory_view", None)
    raw_l2 = int(getattr(hierarchy, "effective_l2_bytes", geometry.buffers.get("l2", 0)) or 0)
    l2_capacity = (
        int(resolve_usable_l2_bytes(admission_view, int(geometry.rank or 0), fallback_raw_l2=RawDieL2Bytes(raw_l2)))
        if "l2" in geometry.resource_units
        else 0
    )

    batch_msa_stride = contract.msa_score_stride if contract.abi in MSA_ABIS else None

    def bind(request, owners_, offsets=None):
        eff_rows = _effective_scanned_rows(request)
        uniform_rows = not _has_varying_causal_rows(request, lowering.query_block_size)
        reuse = (uniform_rows and request.shared_prefix and request.query_tokens > 1 and eff_rows > 0
                 and "l2" in geometry.resource_units
                 and eff_rows * request.cache_row_bytes <= l2_capacity)
        return _SparseIndexerProgramBuilder(
            request, lowering, owners_, reuse, read_role(geometry.resource_units),
            read_role(geometry.resource_units, aiv=0), ctx.datapath.aic_count, ctx.datapath.aiv_count,
            offsets, batch_msa_stride,
        )

    use_per_request = bool(
        ctx.requests
        or (contract.request_spans and not _spans_match_uniform_contract(contract))
    )
    if use_per_request:
        req_spans = tuple(_request_contract_spans(contract, ctx))
        builders, waves = [], []
        start = wave_start = 0
        for request, offsets in req_spans:
            if len(req_spans) == 1:
                lanes = len(owners)
            else:
                lanes = min(len(owners), max(1, S2Partition(
                    request.scanned_rows, lowering.tile_size, request.s2_splits,
                ).owners))
            if start + lanes > len(owners):
                waves.append((wave_start, len(builders)))
                wave_start, start = len(builders), 0
            builders.append(bind(request, owners[start:start + lanes], offsets if ctx.requests else None))
            start += lanes
        if wave_start < len(builders):
            waves.append((wave_start, len(builders)))

        program = partial(request_program, tuple(builders), tuple(waves))
    else:
        program = bind(contract, owners)
        builders = (program,)

    totals = {}
    for builder in builders:
        for name, work in builder.phase_totals().items():
            totals[name] = totals.get(name, Work()) + work
    phases = []
    total = Work()
    for name, work in totals.items():
        total += work
        items = tuple(WorkItem("cube", "flop", n, dtype) for dtype, n in work.matrix.items() if n)
        items += tuple(WorkItem(role, "op" if role == "vector" else "bytes", n)
                       for role, n in work.resources.items() if n)
        phases.append(PipelinePhase(name, (phases[-1].phase_id,) if phases else (), items))
    return OperatorPlan(
        work=total, program=program,
        metadata={
            "implementation": lowering.implementation, "abi": contract.abi,
            "arch_id": ctx.compute_arch.arch_id, "tiling": lowering.tiling,
            "s2_tile_size": lowering.tile_size, "score_path": lowering.score_path,
            "fused_topk": contract.fused_topk, "cache_row_bytes": contract.cache_row_bytes,
            "s2_splits": max((b.partition.owners for b in builders), default=0), "causal": contract.causal,
            "useful_flops": sum(b.contract.matrix_flops for b in builders),
            **sequence_layout_metadata(ctx, "TND"),
            **({"compress_ratio": contract.compress_ratio, "residual_tokens": contract.residual_tokens,
                "packed_index_items": contract.packed_index_items} if contract.abi == QSA_ABI else {}),
            **({"score_stride": contract.msa_score_stride,
                "score_workspace_bytes": sum(b.contract.msa_score_heads * b.contract.query_tokens
                * b._msa_score_stride * FP32_BYTES for b in builders)} if contract.abi in MSA_ABIS
                and contract.fused_topk else {}),
        },
        pipeline_spec=FusedPipelineSpec(FAMILY, lowering.implementation, tuple(phases), sources),
    )


def describe(op: OpSpec, ctx: OperatorPlanningContext, plan: OperatorPlan) -> FusedPipelineDescriptor:
    spec = plan.pipeline_spec
    return FusedPipelineDescriptor(
        ctx.occurrence, spec.family, spec.implementation, (op.op_id,), (),
        spec.phases, spec.sources, spec.repeats,
    )
