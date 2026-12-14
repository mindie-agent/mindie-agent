# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate caller indexer contracts and materialize their logical work."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
    SHARDED_QUANT_INDEXER_ABI,
    SHARDED_QUANT_INDEXER_CANN_ALIAS,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import StorageFormat
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
    _CACHE_ALIASES,
    ARCH22_TOPK_LIMIT,
    FAMILY,
    LIGHTNING_ABI,
    LIGHTNING_V2_ABI,
    V1_QK_DTYPES,
    _causal_active_queries,
    _causal_request_pairs,
    _kv_lens_to_spans,
    _normalize_dtype,
    _region_active_queries,
    _region_request_pairs,
    _span_scanned_rows,
    _spans_from_request_views,
    align,
    ceil_div,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    build_resource_work,
    parse_compute_precision,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import WireEncoder
from mindie_agent.sim.schema.stack import (
    expand_manager_block_ids,
    validate_index_cache_page_geometry,
)
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.schema.workload import RequestView

QLI_V2_ABI = cann_symbols.QuantLightningIndexerV2


UPSTREAM_QLI_ABI = "VllmQuantLightningIndexer"


UPSTREAM_QLI_ABIS = frozenset({UPSTREAM_QLI_ABI, "ascend_quant_lightning_indexer_v2", "npu_quant_lightning_indexer_v2"})


_SHARDED_QUANT_ABIS = frozenset({SHARDED_QUANT_INDEXER_ABI, SHARDED_QUANT_INDEXER_CANN_ALIAS})


QSA_ABI = cann_symbols.LightningIndexerQSA


MSA_ABI = cann_symbols.MsaIndexScore


MSA_V2_ABI = cann_symbols.MsaIndexScoreV2


REGION_ABI = "npu_indexer_region_score"


DSL_QSLI_ABI = "tilelang_dsl.quant_sparse_lightning_indexer"


MSA_ABIS = frozenset({MSA_ABI, MSA_V2_ABI})


_DENSE_V2_ABIS = frozenset({LIGHTNING_V2_ABI, cann_symbols.InnerLightningIndexerV2})


QUANT_ABIS = UPSTREAM_QLI_ABIS | _SHARDED_QUANT_ABIS | {
    QLI_V2_ABI, cann_symbols.InnerQuantLightningIndexer,
    PACKAGED_QUANT_LIGHTNING_INDEXER,
}


SUPPORTED_ABIS = MSA_ABIS | QUANT_ABIS | _DENSE_V2_ABIS | {LIGHTNING_ABI, QSA_ABI, REGION_ABI, DSL_QSLI_ABI}


_CACHE_DTYPES = frozenset({"bf16", "fp16", "fp8_e4m3", "int8", "mxfp4"})


V1_WEIGHT_DTYPES = frozenset({"bf16", "fp16", "fp32"})


V1_OUTPUT_DTYPE = "int32"


V1_LAYOUT_QUERY_SUPPORTED = frozenset({"TND", "BSND"})


V1_LAYOUT_KEY_SUPPORTED = frozenset({"PA_BSND", "TND", "BSND"})


V1_PAGE_SIZE_ALIGN = 16


V1_PAGE_SIZE_MAX = 1024


V1_SPARSE_MODE_NONE = 0


V1_SPARSE_MODE_CAUSAL = 3


V1_INVALID_SENTINEL = -1


BF16_BYTES = 2


FP32_BYTES = 4


INT32_BYTES = 4


MX_SCALE_GROUP = 32


MSA_SHORT_BLOCK = 16


MSA_SCORE_STRIDE_ALIGNMENT = 16


MSA_RETURN_INDICES_VALUES = 2


DEFAULT_S2_TILE = 512


def _integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"sparse_indexer_invalid_{name}:{value!r}")


def unsupported(code: str, message: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability=FAMILY, entry="sparse_indexer.build",
        code=f"sparse_indexer_{code}", message=message,
    )


def sparse_values_dtype(abi: str) -> Literal["bf16", "fp32"]:
    """Return the score output of an ABI that exposes sparse_values."""
    if abi in _DENSE_V2_ABIS | _SHARDED_QUANT_ABIS | {LIGHTNING_ABI}:
        return "fp32"
    if abi in UPSTREAM_QLI_ABIS | {
        QLI_V2_ABI, PACKAGED_QUANT_LIGHTNING_INDEXER,
        cann_symbols.QuantSparseLightningIndexer, PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
    }:
        return "bf16"
    raise unsupported("sparse_values_abi", f"{abi!r} has no declared sparse_values output")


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

    def normalized(self) -> SparseIndexerContract:
        fused_topk = self.fused_topk
        if self.abi in MSA_ABIS and self.return_choice is not None:
            fused_topk = self.return_choice != 0
        spans: list[tuple[int, int]] = []
        for span in self.request_spans:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                raise ModelingError(f"sparse_indexer_invalid_request_span:{span!r}")
            spans.append((span[0], span[1]))
        return replace(
            self, fused_topk=fused_topk, query_dtype=_normalize_dtype(self.query_dtype),
            head_weight_dtype=_normalize_dtype(self.head_weight_dtype),
            output_dtype=_normalize_dtype(self.output_dtype),
            request_spans=tuple(spans),
        )

    @property
    def effective_query_dtype(self) -> str:
        return self.query_dtype or self.cache_dtype

    @property
    def effective_head_weight_dtype(self) -> str:
        if self.head_weight_dtype:
            return self.head_weight_dtype
        if self.abi in _DENSE_V2_ABIS | {QSA_ABI, REGION_ABI}:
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

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "query_tokens": encode(self.query_tokens),
            "scanned_rows": encode(self.scanned_rows),
            "index_heads": encode(self.index_heads),
            "index_dim": encode(self.index_dim),
            "block_size": encode(self.block_size),
            "topk_items": encode(self.topk_items),
            "fused_topk": encode(self.fused_topk),
            "cache_dtype": encode(self.cache_dtype),
            "has_head_weights": encode(self.has_head_weights),
            "has_mask3_sort": encode(self.has_mask3_sort),
            "abi": encode(self.abi),
            "s2_splits": encode(self.s2_splits),
            "s2_tile_size": encode(self.s2_tile_size),
            "batch_size": encode(self.batch_size),
            "shared_prefix": encode(self.shared_prefix),
            "causal": encode(self.causal),
            "is_sparse_count_over_2k": encode(self.is_sparse_count_over_2k),
            "return_choice": encode(self.return_choice),
            "compress_ratio": encode(self.compress_ratio),
            "residual_tokens": encode(self.residual_tokens),
            "native_split_core": encode(self.native_split_core),
            "request_spans": encode(self.request_spans),
            "query_dtype": encode(self.query_dtype),
            "head_weight_dtype": encode(self.head_weight_dtype),
            "page_size": encode(self.page_size),
            "manager_block_size": encode(self.manager_block_size),
            "layout_query": encode(self.layout_query),
            "layout_key": encode(self.layout_key),
            "output_dtype": encode(self.output_dtype),
            "return_values": encode(self.return_values),
            "sparse_mode": encode(self.sparse_mode),
            "invalid_sentinel": encode(self.invalid_sentinel),
        }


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
    for name, value in (
        ("index_heads", contract.index_heads), ("index_dim", contract.index_dim),
        ("block_size", contract.block_size), ("topk_items", contract.topk_items),
        ("s2_splits", contract.s2_splits), ("s2_tile_size", contract.s2_tile_size),
        ("batch_size", contract.batch_size),
    ):
        _integer(name, value)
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
    if contract.return_values and not contract.fused_topk:
        raise ModelingError("sparse_indexer_return_values_requires_fused_topk")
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
    if contract.return_values and contract.output_dtype != V1_OUTPUT_DTYPE:
        raise ModelingError(f"sparse_indexer_return_values_requires_int32_indices:{contract.output_dtype}")
    if contract.abi in QUANT_ABIS | _DENSE_V2_ABIS and contract.has_head_weights is not True:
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


def _minimum_indexer_io(contract: SparseIndexerContract, value_item_bytes: int) -> tuple[float, float, float, float]:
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
    out_elem = (INT32_BYTES if contract.fused_topk else FP32_BYTES) + value_item_bytes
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


def _index_layout(value: str, default: StorageFormat) -> StorageFormat:
    if not value:
        return default
    match value:
        case "ND" | "NZ" | "FRACTAL_NZ" | "INT4PACK" | "BNSD" | "BSND" | "TND" | "PA_BSND" | "PA_BBND" | "PA_NZ":
            return value
        case _:
            raise ModelingError(f"sparse_indexer_unsupported_typed_layout:{value}")


def _kernel_spec(contract: SparseIndexerContract) -> SparseIndexerKernelSpec:
    return SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk" if contract.fused_topk else "lightning_indexer_score",
        batch_size=contract.batch_size, query_tokens=contract.query_tokens,
        scanned_rows=contract.scanned_rows, index_heads=contract.index_heads, index_dim=contract.index_dim,
        block_size=contract.block_size, page_size=contract.page_size,
        manager_block_size=contract.effective_manager_block_size, topk_items=contract.topk_items,
        fused_topk=contract.fused_topk, has_head_weights=contract.has_head_weights,
        has_mask3_sort=contract.has_mask3_sort,
        is_sparse_count_over_2k=contract.is_sparse_count_over_2k, shared_prefix=contract.shared_prefix,
        causal=contract.causal, compress_ratio=contract.compress_ratio, residual_tokens=contract.residual_tokens,
        s2_splits=contract.s2_splits, s2_tile_size=contract.s2_tile_size, native_split_core=contract.native_split_core,
        request_spans=contract.request_spans, query_dtype=parse_dtype_code(contract.effective_query_dtype),
        cache_dtype=parse_dtype_code(contract.cache_dtype),
        head_weight_dtype=parse_dtype_code(contract.effective_head_weight_dtype),
        output_dtype=parse_dtype_code(contract.output_dtype), layout_query=_index_layout(contract.layout_query, "TND"),
        layout_key=_index_layout(contract.layout_key, "PA_BSND"),
        return_values=contract.return_values or contract.return_choice == MSA_RETURN_INDICES_VALUES,
        sparse_mode=Slot.of(contract.effective_sparse_mode), invalid_sentinel=contract.invalid_sentinel,
        sort_dtype=Slot.of(parse_dtype_code(contract.output_dtype)) if contract.abi == LIGHTNING_ABI else EMPTY_SLOT,
    )


def _bridge_phase(phase: str) -> SsaBridgePhase:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify" | "draft_prefill" | "denoise_step"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _logical_role(phase: str) -> LogicalRole:
    bridged = _bridge_phase(phase)
    if bridged == "draft_prefill":
        return "draft"
    if bridged == "denoise_step":
        return "denoise"
    return bridged


def resolve_indexer_contract(
    contract: SparseIndexerContract,
    *,
    request_views: Sequence[RequestView] | None = None,
    kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> SparseIndexerContract:
    """Normalize, resolve per-request spans, and validate a ``SparseIndexerContract``."""
    contract = contract.normalized()
    if contract.cache_dtype in _CACHE_ALIASES:
        contract = replace(contract, cache_dtype=_CACHE_ALIASES[contract.cache_dtype])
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
                inferred = tuple((int(q_i), int(kv_i)) for q_i, kv_i in zip(query_lens, kv_lens, strict=True))
            else:
                inferred = _kv_lens_to_spans(contract.query_tokens, contract.batch_size, kv_lens)
                if contract.causal and any(q_i > kv_i > 0 for q_i, kv_i in inferred):
                    raise ModelingError(
                        "sparse_indexer_kv_lens_requires_query_lens"
                    )
            contract = replace(contract, request_spans=inferred)
    validate_contract(contract)
    return contract


def make_op_logical(
    contract: SparseIndexerContract, *, op_id: str, deps: tuple[str, ...] = (),
    stage: int = 0, layer: int = 0, requests: tuple[str, ...] = (),
    phase: str = "decode", source: SourceRef | None = None,
    request_views: Sequence[RequestView] | None = None, kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Emit one pure SSA sparse-indexer ``LogicalOpNode``."""
    contract = resolve_indexer_contract(
        contract, request_views=request_views, kv_lens=kv_lens, query_lens=query_lens,
    )
    items = contract.topk_items if contract.fused_topk else contract.score_items
    shape: tuple[int, ...] = (contract.query_tokens, items)
    storage_shape = shape
    provenance = EMPTY_PROVENANCE
    attention = OpAttentionContract()
    lowering = OpLoweringContract(native_kind=Slot.of(SymbolName(contract.abi)))
    ports = OpPortContract()
    quant = OpQuantContract()
    fusion = OpFusionContract()
    if contract.abi == LIGHTNING_ABI:
        quant = OpQuantContract(
            query_dtype=Slot.of(DTypeCode(contract.effective_query_dtype)),
            weight_dtype=Slot.of(DTypeCode(contract.effective_head_weight_dtype)) if contract.has_head_weights else EMPTY_SLOT,
            selection_output_dtype=Slot.of(DTypeCode(contract.output_dtype)),
        )
        attention = replace(
            attention, sparse_mode=Slot.of(contract.effective_sparse_mode),
            invalid_sentinel=Slot.of(contract.invalid_sentinel),
        )
        ports = OpPortContract(
            outputs=(PortName("sparse_indices"),),
            layout_query=Slot.of(op_enums.parse_tensor_layout(contract.layout_query)) if contract.layout_query else EMPTY_SLOT,
            layout_key=Slot.of(op_enums.parse_tensor_layout(contract.layout_key)) if contract.layout_key else EMPTY_SLOT,
        )
        if contract.fused_topk:
            fusion = OpFusionContract(fused_members=("index_scores", "index_topk"))
        if contract.page_size > 0:
            phys_pages = contract.physical_key_view_pages()
            attention = replace(
                attention, page_size=Slot.of(contract.page_size),
                manager_block_size=Slot.of(contract.effective_manager_block_size),
                block_table_columns=Slot.of(phys_pages),
            )
            lowering = replace(lowering, kernel_block_size=Slot.of(contract.page_size))
            provenance = OpaqueProvenance.from_diagnostic("pages_per_manager_block", str(contract.pages_per_manager_block))
            ports = replace(ports, tensor_inputs=(TensorGeometry(
                PortName("key"), dtype=Slot.of(DTypeCode(contract.cache_dtype)),
                shape=Slot.of((phys_pages, contract.page_size, 1, contract.index_dim)),
            ),))
    if contract.return_values:
        value_dtype = sparse_values_dtype(contract.abi)
        value_item_bytes = BF16_BYTES if value_dtype == "bf16" else FP32_BYTES
        ports = replace(
            ports, outputs=(PortName("sparse_indices"), PortName("sparse_values")),
            primary_output=Slot.of(PortName("sparse_indices")),
            tensor_outputs=(
                TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of(shape)),
                TensorGeometry(
                    PortName("sparse_values"), Slot.of(DTypeCode(value_dtype)), Slot.of(shape),
                    storage_bytes=Slot.of(contract.query_tokens * items * value_item_bytes),
                ),
            ),
        )
    if contract.request_spans and len(contract.request_spans) == contract.batch_size:
        q_base, q_rem = divmod(contract.query_tokens, contract.batch_size)
        if all(q_i == q_base + (1 if i < q_rem else 0) for i, (q_i, _) in enumerate(contract.request_spans)):
            attention = replace(attention, kv_lens=tuple(kv_i for _, kv_i in contract.request_spans))
    if contract.abi in MSA_ABIS:
        shape = (contract.msa_score_heads, *shape)
        storage_shape = shape if contract.fused_topk else (*shape[:-1], contract.msa_score_stride)
        msa_layout = TensorLayoutDeclaration(
            shape=Slot.of(storage_shape),
            storage_shape=Slot.of(storage_shape),
        )
        ports = replace(ports, output_layout=Slot.of(msa_layout))
        if contract.return_choice == MSA_RETURN_INDICES_VALUES:
            ports = replace(ports, tensor_outputs=(TensorGeometry(
                PortName("values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(shape),
                layout=Slot.of(msa_layout),
            ),))
    if source is not None:
        lowering = replace(lowering, native_source=Slot.of(DeclarationSource(
            name=contract.abi, repository=source.repository, revision=source.revision,
            path=source.relative_path, sha256=source.source_sha256,
        )))
        attention = replace(attention, scorer_geometry=Slot.of(AttentionIndexGeometry(
            query_rows=Slot.of(contract.query_tokens), context_rows=Slot.of(contract.scanned_rows),
            logical_heads=Slot.of(contract.index_heads), index_width=Slot.of(contract.index_dim),
            top_k=Slot.of(contract.topk_items), key_block_size=Slot.of(contract.block_size),
            kv_lengths=tuple(kv for _, kv in contract.request_spans),
        )))
    spec = _kernel_spec(contract)
    out_dt = DTypeCode.INT32 if contract.fused_topk else DTypeCode.FP32
    ssa = LogicalGraphBuilder(
        layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    q_val = ssa.input(
        "q", (contract.query_tokens, contract.index_heads, contract.index_dim),
        parse_dtype_code(contract.effective_query_dtype),
    )
    k_val = ssa.input(
        "k", (contract.scanned_rows, 1, contract.index_dim),
        parse_dtype_code(contract.cache_dtype),
    )
    msa_tensor_layout = (
        Slot.of(replace(TensorLayout.contiguous(shape), storage_shape=storage_shape))
        if contract.abi in MSA_ABIS else EMPTY_SLOT
    )
    ssa.sparse_indexer(
        q_val, k_val, kind="indexer", spec=spec, output_dtype=Slot.of(out_dt),
        output_layout=msa_tensor_layout, return_values=contract.return_values,
        values_dtype=(
            parse_dtype_code(sparse_values_dtype(contract.abi))
            if contract.return_values else DTypeCode.FP32
        ),
        msa_head_major=contract.abi in MSA_ABIS,
        name=op_id,
    )
    (emitted,) = ssa.emit_logical_nodes()
    logical_outputs = emitted.logical_outputs
    if contract.abi in MSA_ABIS and contract.return_choice == MSA_RETURN_INDICES_VALUES:
        val_bytes = contract.query_tokens * items * contract.msa_score_heads * FP32_BYTES
        logical_outputs = (*logical_outputs, TensorSpec("values", shape, DTypeCode.FP32, val_bytes))
    value_item_bytes = 0
    if contract.return_values:
        value_dtype = sparse_values_dtype(contract.abi)
        value_item_bytes = BF16_BYTES if value_dtype == "bf16" else FP32_BYTES
    hbm_bytes, mte2_bytes, mte3_bytes, vector_ops = _minimum_indexer_io(contract, value_item_bytes)
    mprec = parse_compute_precision(contract.matrix_dtype)
    idx_rw = build_resource_work(
        aic_flops=((mprec, float(contract.matrix_flops)),) if contract.matrix_flops > 0.0 else (),
        aiv_ops=float(vector_ops),
        mte2_aic_bytes=float(mte2_bytes),
        write_bytes=float(mte3_bytes),
        hbm_read_bytes=max(0.0, float(hbm_bytes) - float(mte3_bytes)),
        hbm_write_bytes=float(mte3_bytes),
    )
    lowering = replace(lowering, resource_work=Slot.of(idx_rw))
    return (replace(
        emitted,
        data_deps=deps,
        logical_outputs=logical_outputs,
        source_boundary="kernel",
        provenance=provenance,
        semantics=EMPTY_SLOT,
        ports=ports,
        quant=quant,
        execution=OpExecutionContract(
            attention=attention, lowering=lowering, fusion=fusion,
            kernels=Slot.of(KernelExecutionDeclarations(sparse_indexer=Slot.of(spec))),
        ),
    ),)
