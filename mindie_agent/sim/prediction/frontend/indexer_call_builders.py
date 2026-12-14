# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build direct and fused indexer call declarations."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict, Unpack

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
    MSA_ABI,
    MSA_V2_ABI,
    SparseIndexerContract,
    make_op_logical,
    resolve_indexer_contract,
)
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import FAMILY
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    class _IndexerGeometry(TypedDict, total=False):
        query_tokens: int
        scanned_rows: int
        index_heads: int
        index_dim: int
        block_size: int
        topk_items: int
        fused_topk: bool
        cache_dtype: str
        has_head_weights: bool
        has_mask3_sort: bool
        abi: str
        s2_splits: int
        s2_tile_size: int
        batch_size: int
        shared_prefix: bool
        causal: bool
        is_sparse_count_over_2k: bool
        return_choice: int | None
        compress_ratio: int
        residual_tokens: int
        native_split_core: bool
        request_spans: tuple[tuple[int, int], ...]
        query_dtype: str
        head_weight_dtype: str
        page_size: int
        manager_block_size: int
        layout_query: str
        layout_key: str
        output_dtype: str
        return_values: bool
        sparse_mode: int | None
        invalid_sentinel: int


def _resolve_kv_lens(
    kv_lens: Sequence[int] | None,
    query_lens: Sequence[int] | None,
    *,
    default_kv: int,
    has_spans: bool,
    request_views: Sequence[RequestView] | None,
) -> Sequence[int] | None:
    if kv_lens is not None or query_lens is None or has_spans or request_views is not None:
        return kv_lens
    return (int(default_kv),) * len(query_lens)


def _resolve_contract_args(
    contract: SparseIndexerContract | None,
    *,
    requests: tuple[str, ...],
    request_views: Sequence[RequestView] | None,
    kv_lens: Sequence[int] | None,
    query_lens: Sequence[int] | None,
    geometry: _IndexerGeometry,
) -> SparseIndexerContract:
    if contract is None:
        if geometry.get("abi") in {MSA_ABI, MSA_V2_ABI}:
            geometry.setdefault("has_head_weights", False)
        if geometry.get("abi") == MSA_ABI:
            geometry.setdefault("fused_topk", False)
        has_spans = bool(geometry.get("request_spans"))
        if "scanned_rows" in geometry:
            ratio = int(geometry["compress_ratio"]) if "compress_ratio" in geometry else 1
            residual = int(geometry["residual_tokens"]) if "residual_tokens" in geometry else 0
            default_kv = int(geometry["scanned_rows"]) * max(1, ratio) + residual
            kv_lens = _resolve_kv_lens(
                kv_lens, query_lens, default_kv=default_kv,
                has_spans=has_spans, request_views=request_views,
            )
        if "batch_size" not in geometry:
            inferred_batch = (
                len(requests) if requests
                else len(geometry["request_spans"]) if has_spans
                else (
                    sum(1 for req in request_views if not req.padding)
                    if request_views is not None else 0
                )
                or (len(kv_lens) if kv_lens is not None else 0)
                or (len(query_lens) if query_lens is not None else 0)
            )
            if inferred_batch > 0:
                geometry["batch_size"] = inferred_batch
        contract = SparseIndexerContract(**geometry)
    elif geometry:
        raise TypeError("sparse_indexer_contract_and_geometry_are_mutually_exclusive")
    else:
        default_kv = contract.scanned_rows * max(1, contract.compress_ratio) + contract.residual_tokens
        kv_lens = _resolve_kv_lens(
            kv_lens, query_lens, default_kv=default_kv,
            has_spans=bool(contract.request_spans), request_views=request_views,
        )
    return resolve_indexer_contract(
        contract, request_views=request_views, kv_lens=kv_lens, query_lens=query_lens,
    )


def make_indexer_node_logical(
    contract: SparseIndexerContract | None = None, *, op_id: str = FAMILY,
    deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode",
    request_views: Sequence[RequestView] | None = None, kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None, **geometry: Unpack[_IndexerGeometry],
) -> tuple[LogicalOpNode, ...]:
    """Emit a pure SSA sparse-indexer ``LogicalOpNode`` from a contract or geometry kwargs."""
    resolved = _resolve_contract_args(
        contract, requests=requests, request_views=request_views,
        kv_lens=kv_lens, query_lens=query_lens, geometry=geometry,
    )
    return make_op_logical(
        resolved, op_id=op_id, deps=deps, stage=stage, layer=layer,
        requests=requests, phase=phase,
    )
