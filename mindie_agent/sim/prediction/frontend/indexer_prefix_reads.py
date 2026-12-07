# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Annotate indexer calls with prefix reads and key reuse."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.prediction.prefix_reads import (
    CacheAccess,
    apply_prefix_read_plan,
    plan_prefix_reads,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.workload import RequestView

EMPTY_INDEX_ROWS = 0


MIN_COMPRESSION_RATIO = 1


RECIPE_NAME = "batch_prefix_indexer"


def apply_indexer_prefix_reads(
    op: OpSpec, *, views: Sequence[RequestView], rows_by_view: Sequence[int],
    shared_rows_by_view: Sequence[int], row_bytes: float, layer_index: int,
    runtime: Software | None, kernel_reuse: str = "tile", allow_recipe_rebind: bool = True,
    hbm_component: float | None = None,
    mte2_component: float | None = None,
    compression_ratio: int = MIN_COMPRESSION_RATIO,
    window_tokens: int = EMPTY_INDEX_ROWS,
) -> OpSpec:
    """Replace the precharged index-K components with their physical union."""
    if runtime is None or runtime.prefix_cache_mode != "shared":
        return op
    if compression_ratio < MIN_COMPRESSION_RATIO:
        raise ModelingError("index_prefix_compression_must_be_positive")
    if not len(views) == len(rows_by_view) == len(shared_rows_by_view):
        raise ModelingError("index_prefix_access_lengths_disagree")
    accesses = []
    for view, rows, shared in zip(views, rows_by_view, shared_rows_by_view, strict=True):
        if int(rows) <= 0:
            continue
        ranges = view.query_ranges
        q_tokens = (
            max(1, sum(int(end) - int(start) for start, end in ranges
                       if int(end) > int(start)))
            if ranges else max(1, int(view.q_len or 1))
        )
        raw_context = view.context
        context_tokens = (
            max(0, int(raw_context))
            if raw_context is not None
            else max(0, int(rows) - q_tokens)
        )
        physical_prefix = min(int(shared), int(rows))
        if view.prefix_tokens is not None:
            physical_prefix = min(
                physical_prefix,
                max(EMPTY_INDEX_ROWS, int(view.prefix_tokens)) // compression_ratio)
        accesses.append(CacheAccess(
            request_id=str(view.request_id),
            context_tokens=context_tokens,
            q_len=q_tokens,
            prefix_tokens=max(0, physical_prefix),
            prefix_key=canonical_prefix_cache_key(
                "shared", view.prefix_cache_key),
            row_bytes=float(row_bytes),
            layer=int(layer_index),
            component="index_k",
            logical_rows=int(rows),
            window_tokens=max(EMPTY_INDEX_ROWS, int(window_tokens)),
        ))
    read_mode = str(runtime.prefix_read_mode or "auto")
    plan = plan_prefix_reads(accesses, mode=read_mode, kernel_reuse=kernel_reuse)
    if mte2_component is not None:
        # A shared HBM fill does not eliminate independent owner refills.
        plan = replace(plan, l2_to_core_bytes=float(mte2_component))
    updated = apply_prefix_read_plan(
        op, plan, hbm_component=hbm_component,
        mte2_component=mte2_component)
    if allow_recipe_rebind and read_mode != "per_sequence" and plan.read_reuse_applied:
        updated = replace(updated, recipe=RECIPE_NAME)
    return updated
