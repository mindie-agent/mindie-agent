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

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTrafficPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.prefix_reads import (
    CacheAccess,
    PrefixReadPlan,
    plan_prefix_reads,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.workload import RequestView

EMPTY_INDEX_ROWS = 0


MIN_COMPRESSION_RATIO = 1


def apply_indexer_prefix_reads_logical(
    node: LogicalOpNode, *, views: Sequence[RequestView], rows_by_view: Sequence[int],
    shared_rows_by_view: Sequence[int], row_bytes: float, layer_index: int,
    runtime: Software | None, kernel_reuse: str = "tile",
    mte2_component: float | None = None,
    compression_ratio: int = MIN_COMPRESSION_RATIO,
    window_tokens: int = EMPTY_INDEX_ROWS,
) -> tuple[LogicalOpNode, PrefixReadPlan | None]:
    """Attach typed prefix-read reuse contracts onto a pure SSA indexer ``LogicalOpNode``."""
    if runtime is None or runtime.prefix_cache_mode != "shared":
        return node, None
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
    attention = node.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    updated = replace(
        node,
        execution=replace(
            node.execution,
            attention=replace(
                attention,
                cert_kv_hbm_read_bytes=(
                    Slot.of(plan.unique_hbm_bytes)
                    if plan.read_reuse_applied else attention.cert_kv_hbm_read_bytes
                ),
                attention_traffic_plan=Slot.of(replace(
                    traffic, cache_read_bytes=Slot.of(plan.l2_to_core_bytes),
                )),
            ),
        ),
    )
    return updated, plan
