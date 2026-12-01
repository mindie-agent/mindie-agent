# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public entry point for the governed sparse indexer operator family.

[Role] Resolve explicit architecture, caller ABI and score contract into one
  plan. Keep legacy scorer recipes and constructors on the same planning path.
[Invariants] Only this package selects its ISA strategies. ABI-specific
  work follows the tensor and route declarations of the selected strategy.
[Timeouts & Locks] Bounded dispatch and planning without I/O or locks.
[Side-Effect Policy] Returns plans and registry records without global writes.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

from ...mechanism import Geometry, OperatorPlan, PlannedRecipe
from ...results import OpOccurrence
from ..attention.common import with_sequence_context
from ..contracts import OperatorFamilySpec, OperatorPlanningContext, ResolvedOperator
from . import arch22 as _arch22
from . import arch35 as _arch35
from . import bf16_lightning
from .common import (
    DEFAULT_INDEX_DIM,
    FAMILY,
    LIGHTNING_INDEXER_QSA_RECIPE,
    MSA_ABI,
    MSA_INDEX_SCORE_RECIPE,
    MSA_INDEX_SCORE_V2_RECIPE,
    MSA_V2_ABI,
    QSA_ABI,
    QSA_OVERLAY_SOURCE,
    REGION_ABI,
    REGION_INDEX_DIM,
    SCORER_RECIPES,
    STEP5_REGION_SCORE_RECIPE,
    SparseIndexerContract,
    describe,
    make_op,
    unsupported,
)
from .leaf import SPARSE_INDEXER_LEAF

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = _arch22.SOURCES + _arch35.SOURCES

DEFAULT_MSA_HEADS = 4
DEFAULT_MSA_BLOCK = 128
DEFAULT_MSA_TOPK_BLOCKS = 17
DEFAULT_REGION_HEADS = 16
DEFAULT_REGION_BLOCK = 8
DEFAULT_REGION_TOPK = 256
DEFAULT_QSA_HEADS = 32
DEFAULT_QSA_RATIO = 4
DEFAULT_QSA_TOPK = 512

_STRATEGIES = {_arch22.ARCH_ID: _arch22.STRATEGY, _arch35.ARCH_ID: _arch35.STRATEGY}
_OWNED_RECIPES = frozenset({FAMILY, bf16_lightning.RECIPE, *SCORER_RECIPES.values()})
SortAllTrace = _arch22.SortAllTrace
FlushMergeTrace = _arch22.FlushMergeTrace
trace_sort_all = _arch22.trace_sort_all
trace_arch22_topk_flushes = _arch22.trace_arch22_topk_flushes


def build(op: OpSpec, geometry_or_ctx: Geometry | OperatorPlanningContext) -> OperatorPlan:
    """Build from the governed context or directly from physical geometry."""
    if op.recipe == bf16_lightning.RECIPE:
        return bf16_lightning._build(op, geometry_or_ctx)
    if isinstance(geometry_or_ctx, Geometry):
        geometry = geometry_or_ctx
        if geometry.datapath is None:
            raise unsupported("missing_datapath", f"{op.op_id} requires a declared indexer datapath")
        ctx = OperatorPlanningContext(
            occurrence=OpOccurrence(geometry.replica, op.stage, geometry.rank, op.op_id),
            geometry=geometry, datapath=geometry.datapath, stream_owners=geometry.stream_owners,
        )
    else:
        ctx = geometry_or_ctx
    ctx = with_sequence_context(op, ctx)
    strategy = _STRATEGIES.get(ctx.compute_arch.arch_id)
    if strategy is None:
        raise unsupported("architecture", f"No sparse indexer lowering for {ctx.compute_arch.arch_id}")
    return strategy.build(op, ctx)


def resolve_operator_plan(op: OpSpec, ctx: OperatorPlanningContext, /) -> ResolvedOperator:
    plan = build(op, ctx)
    if op.recipe == bf16_lightning.RECIPE:
        return ResolvedOperator(ctx.occurrence, op, plan, bf16_lightning.IMPLEMENTATION)
    descriptor = describe(op, ctx, plan)
    return ResolvedOperator(
        occurrence=ctx.occurrence, op=op, recipe=plan, implementation=descriptor.implementation,
        sources=descriptor.sources, descriptor=descriptor,
    )


def register_family() -> OperatorFamilySpec:
    return OperatorFamilySpec(
        name=FAMILY, families=frozenset({FAMILY, "indexer"}),
        owned_recipe_ids=_OWNED_RECIPES,
        resolve=resolve_operator_plan,
    )


def recipes() -> dict[str, PlannedRecipe]:
    """Expose all owned scorer IDs through the governed builder."""
    planner = PlannedRecipe(build)
    return dict.fromkeys(sorted(_OWNED_RECIPES), planner)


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


def make_indexer_op(
    contract: SparseIndexerContract | None = None, *, op_id: str = FAMILY,
    deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode",
    request_views: Sequence[RequestView] | None = None, kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None, **geometry,
) -> OpSpec:
    """Make an operator from a frozen contract or its named geometry fields."""
    if contract is None:
        if geometry.get("abi") in {MSA_ABI, MSA_V2_ABI}:
            geometry.setdefault("has_head_weights", False)
        if geometry.get("abi") == MSA_ABI:
            geometry.setdefault("fused_topk", False)
        has_spans = bool(geometry.get("request_spans"))
        if "scanned_rows" in geometry:
            default_kv = (
                int(geometry["scanned_rows"]) * max(1, int(geometry.get("compress_ratio", 1)))
                + int(geometry.get("residual_tokens", 0))
            )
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
    return make_op(contract, op_id=op_id, deps=deps, stage=stage, layer=layer,
                   requests=requests, phase=phase, request_views=request_views,
                   kv_lens=kv_lens, query_lens=query_lens)


def _scorer_op(contract: SparseIndexerContract, source, variant: str, **location) -> OpSpec:
    op = make_op(contract, recipe=SCORER_RECIPES[contract.abi], source=source, **location)
    metadata = dict(op.metadata)
    metadata["scorer_geometry"]["variant"] = variant
    return replace(op, metadata=tuple(sorted(metadata.items())))


def _batch(
    batch_size: int | None,
    requests: tuple[str, ...],
    queries: int,
    *,
    request_views: Sequence[RequestView] | None = None,
    request_spans: Sequence[tuple[int, int]] | None = None,
    kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> int:
    if batch_size is not None:
        return batch_size
    if requests:
        return len(requests)
    if request_spans:
        return len(request_spans)
    if request_views is not None:
        active = sum(1 for req in request_views if not req.padding)
        if active:
            return active
    if kv_lens is not None and len(kv_lens):
        return len(kv_lens)
    if query_lens is not None and len(query_lens):
        return len(query_lens)
    return max(1, queries)


def make_msa_index_score_op(
    *, op_id: str, deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode", query_tokens: int,
    context_tokens: int, index_heads: int = DEFAULT_MSA_HEADS,
    index_dim: int = DEFAULT_INDEX_DIM, block_size: int = DEFAULT_MSA_BLOCK,
    topk_blocks: int = DEFAULT_MSA_TOPK_BLOCKS, return_choice: int = 1,
    cache_dtype: str = "bf16", batch_size: int | None = None, shared_prefix: bool = False,
    request_views: Sequence[RequestView] | None = None,
    request_spans: Sequence[tuple[int, int]] | None = None,
    kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> OpSpec:
    fused = return_choice != 0
    spans = tuple(request_spans) if request_spans else ()
    kv_lens = _resolve_kv_lens(
        kv_lens, query_lens, default_kv=context_tokens,
        has_spans=bool(spans), request_views=request_views,
    )
    contract = SparseIndexerContract(
        query_tokens, context_tokens, index_heads, index_dim,
        block_size=block_size, topk_items=topk_blocks, fused_topk=fused, cache_dtype=cache_dtype,
        has_head_weights=False, abi=MSA_V2_ABI if fused else MSA_ABI,
        batch_size=_batch(
            batch_size, requests, query_tokens,
            request_views=request_views, request_spans=spans,
            kv_lens=kv_lens, query_lens=query_lens,
        ),
        shared_prefix=shared_prefix,
        return_choice=return_choice,
        request_spans=spans,
    )
    return _scorer_op(
        contract, _arch35.MSA_TOPK_SOURCE if fused else _arch35.MSA_SOURCE,
        "msa_v2" if fused else "msa_v1", op_id=op_id, deps=deps, stage=stage,
        layer=layer, requests=requests, phase=phase, request_views=request_views,
        kv_lens=kv_lens, query_lens=query_lens,
    )


def make_step5_region_score_op(
    *, op_id: str, deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode", query_tokens: int,
    context_tokens: int, index_heads: int = DEFAULT_REGION_HEADS,
    index_dim: int = REGION_INDEX_DIM, region_block_size: int = DEFAULT_REGION_BLOCK,
    topk_regions: int = DEFAULT_REGION_TOPK, batch_size: int | None = None,
    shared_prefix: bool = False,
    request_views: Sequence[RequestView] | None = None,
    request_spans: Sequence[tuple[int, int]] | None = None,
    kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> OpSpec:
    if type(region_block_size) is not int or region_block_size <= 0:
        raise ModelingError("sparse_indexer_invalid_region_block_size")
    if type(context_tokens) is not int or context_tokens < 0:
        raise ModelingError("sparse_indexer_invalid_context_tokens")
    if type(index_dim) is not int or index_dim != REGION_INDEX_DIM:
        raise ModelingError(f"sparse_indexer_region_requires_index_dim_{REGION_INDEX_DIM}:{index_dim}")
    scanned_rows, residual_tokens = divmod(context_tokens, region_block_size)
    spans = tuple(request_spans) if request_spans else ()
    kv_lens = _resolve_kv_lens(
        kv_lens, query_lens, default_kv=context_tokens,
        has_spans=bool(spans), request_views=request_views,
    )
    contract = SparseIndexerContract(
        query_tokens, scanned_rows, index_heads, index_dim,
        topk_items=topk_regions, cache_dtype="fp8_e4m3", has_mask3_sort=True,
        abi=REGION_ABI,
        batch_size=_batch(
            batch_size, requests, query_tokens,
            request_views=request_views, request_spans=spans,
            kv_lens=kv_lens, query_lens=query_lens,
        ),
        shared_prefix=shared_prefix,
        compress_ratio=region_block_size,
        residual_tokens=residual_tokens,
        request_spans=spans,
    )
    return _scorer_op(
        contract, _arch35.REGION_SOURCE, "step5_region_score",
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
        request_views=request_views, kv_lens=kv_lens, query_lens=query_lens,
    )


def make_lightning_indexer_qsa_op(
    *, op_id: str, deps: tuple[str, ...] = (), stage: int = 0, layer: int = 0,
    requests: tuple[str, ...] = (), phase: str = "decode", query_tokens: int,
    context_tokens: int, index_heads: int = DEFAULT_QSA_HEADS, index_dim: int = DEFAULT_INDEX_DIM,
    compress_ratio: int = DEFAULT_QSA_RATIO, block_topk: int = DEFAULT_QSA_TOPK, cache_dtype: str = "bf16",
    batch_size: int | None = None, shared_prefix: bool = False, has_head_weights: bool = True,
    request_views: Sequence[RequestView] | None = None,
    request_spans: Sequence[tuple[int, int]] | None = None,
    kv_lens: Sequence[int] | None = None,
    query_lens: Sequence[int] | None = None,
) -> OpSpec:
    if type(compress_ratio) is not int or compress_ratio <= 0:
        raise ModelingError("sparse_indexer_invalid_compress_ratio")
    scanned_rows, residual_tokens = divmod(context_tokens, compress_ratio)
    spans = tuple(request_spans) if request_spans else ()
    kv_lens = _resolve_kv_lens(
        kv_lens, query_lens, default_kv=context_tokens,
        has_spans=bool(spans), request_views=request_views,
    )
    contract = SparseIndexerContract(
        query_tokens, scanned_rows, index_heads, index_dim,
        topk_items=block_topk, cache_dtype=cache_dtype, has_head_weights=has_head_weights, abi=QSA_ABI,
        batch_size=_batch(
            batch_size, requests, query_tokens,
            request_views=request_views, request_spans=spans,
            kv_lens=kv_lens, query_lens=query_lens,
        ),
        shared_prefix=shared_prefix,
        compress_ratio=compress_ratio, residual_tokens=residual_tokens,
        request_spans=spans,
    )
    return _scorer_op(
        contract, _arch35.QSA_SOURCE if has_head_weights else QSA_OVERLAY_SOURCE,
        "qsa_lightning_indexer" if has_head_weights else "qsa_weight_free_overlay",
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
        request_views=request_views, kv_lens=kv_lens, query_lens=query_lens,
    )


__all__ = [
    "build", "resolve_operator_plan", "register_family", "SparseIndexerContract", "SPARSE_INDEXER_LEAF",
    "SortAllTrace", "FlushMergeTrace", "trace_sort_all", "trace_arch22_topk_flushes",
    "make_msa_index_score_op", "make_step5_region_score_op", "make_lightning_indexer_qsa_op",
    "make_indexer_op", "recipes", "MSA_INDEX_SCORE_RECIPE", "MSA_INDEX_SCORE_V2_RECIPE",
    "STEP5_REGION_SCORE_RECIPE", "LIGHTNING_INDEXER_QSA_RECIPE",
]
