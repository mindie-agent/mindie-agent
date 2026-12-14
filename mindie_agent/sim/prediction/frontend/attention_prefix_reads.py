# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Annotate attention calls with prefix reads and KV reuse."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTrafficPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.prefix_reads import (
    CacheAccess,
    PrefixReadPlan,
    plan_prefix_reads,
)
from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

RECIPE_NAME = "batch_prefix_attention"


def _view_query_tokens(view: RequestView) -> int:
    ranges = view.query_ranges
    if ranges:
        return max(1, sum(
            int(end) - int(start) for start, end in ranges if int(end) > int(start)))
    return max(1, int(view.q_len or 1))


def _with_prefix_traffic_logical(
    node: LogicalOpNode, external: float, core_reads: float,
) -> LogicalOpNode:
    attention = node.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    return replace(
        node,
        execution=replace(
            node.execution,
            attention=replace(
                attention,
                cert_kv_hbm_read_bytes=Slot.of(external),
                attention_traffic_plan=Slot.of(replace(traffic, cache_read_bytes=Slot.of(core_reads))),
            ),
        ),
    )


def annotate_sparse_prefix_unknown_logical(
    node: LogicalOpNode, runtime: Software | None,
) -> LogicalOpNode:
    """Record on a ``LogicalOpNode`` why dynamic sparse TopK skips key-read deduplication."""
    if runtime is None or runtime.prefix_cache_mode != "shared":
        return node
    return replace(
        node,
        provenance=node.provenance.with_entry("prefix_read_reason", "sparse_selected_rows_unknown"),
    )


def _plan_attention_prefix_reads(
    *, views: Sequence[RequestView], sweeps_by_view: Sequence[int],
    shared_sweeps_by_view: Sequence[int], row_bytes: float, layer_index: int,
    runtime: Software, kernel_reuse: str = "tile",
    unique_prefix_rows_by_view: Sequence[int] | None = None,
    unique_rows_by_view: Sequence[int] | None = None,
    shared_intervals_by_view: Sequence[tuple[tuple[int, int], ...]] | None = None,
    geometry: MemoryHierarchySpec | None = None,
) -> tuple[PrefixReadPlan, str]:
    prefix_caps = (
        tuple(int(value) for value in unique_prefix_rows_by_view)
        if unique_prefix_rows_by_view is not None else None
    )
    unique_caps = (
        tuple(int(value) for value in unique_rows_by_view)
        if unique_rows_by_view is not None else None
    )
    interval_caps = (
        tuple(tuple((int(lo), int(hi)) for lo, hi in item) for item in shared_intervals_by_view)
        if shared_intervals_by_view is not None else None
    )
    accesses: list[CacheAccess] = []
    for idx, (view, sweeps, shared) in enumerate(
        zip(views, sweeps_by_view, shared_sweeps_by_view, strict=True)
    ):
        if int(sweeps) <= 0:
            continue
        q_tokens = _view_query_tokens(view)
        raw_context = view.context
        context_tokens = (
            max(0, int(raw_context))
            if raw_context is not None
            else max(0, int(sweeps) - q_tokens)
        )
        physical_prefix = min(int(shared), int(sweeps))
        if prefix_caps is not None:
            physical_prefix = min(physical_prefix, max(0, prefix_caps[idx]))
        elif view.prefix_tokens is not None:
            physical_prefix = min(physical_prefix, max(0, int(view.prefix_tokens)))
        accesses.append(CacheAccess(
            request_id=str(view.request_id),
            context_tokens=context_tokens,
            q_len=q_tokens,
            prefix_tokens=max(0, physical_prefix),
            prefix_key=canonical_prefix_cache_key("shared", view.prefix_cache_key),
            row_bytes=float(row_bytes),
            layer=int(layer_index),
            component="kv",
            logical_rows=int(sweeps),
            unique_rows=0 if unique_caps is None else max(0, unique_caps[idx]),
            window_tokens=0,
            shared_intervals=() if interval_caps is None else interval_caps[idx],
        ))
    read_mode = str(runtime.prefix_read_mode or "auto")
    plan = plan_prefix_reads(accesses, mode=read_mode, kernel_reuse=kernel_reuse, geometry=geometry)
    return plan, read_mode


def apply_attention_prefix_reads_logical(
    node: LogicalOpNode, *, views: Sequence[RequestView], sweeps_by_view: Sequence[int],
    shared_sweeps_by_view: Sequence[int], row_bytes: float, layer_index: int,
    runtime: Software | None, kernel_reuse: str = "tile",
    kv_hbm_bytes: float | None = None,
    unique_prefix_rows_by_view: Sequence[int] | None = None,
    unique_rows_by_view: Sequence[int] | None = None,
    shared_intervals_by_view: Sequence[tuple[tuple[int, int], ...]] | None = None,
    geometry: MemoryHierarchySpec | None = None,
) -> tuple[LogicalOpNode, bool]:
    """Update typed prefix-read contracts directly on pure SSA ``LogicalOpNode``.

    Returns ``(updated_node, read_reuse_applied)``.
    """
    if runtime is None or runtime.prefix_cache_mode != "shared":
        return node, False
    plan, _ = _plan_attention_prefix_reads(
        views=views, sweeps_by_view=sweeps_by_view, shared_sweeps_by_view=shared_sweeps_by_view,
        row_bytes=row_bytes, layer_index=layer_index, runtime=runtime, kernel_reuse=kernel_reuse,
        unique_prefix_rows_by_view=unique_prefix_rows_by_view,
        unique_rows_by_view=unique_rows_by_view,
        shared_intervals_by_view=shared_intervals_by_view, geometry=geometry,
    )
    attention = node.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    cert_hbm = node.execution.memory.cert_hbm_bytes
    if plan.read_reuse_applied and cert_hbm.present:
        precharged = float(plan.logical_query_bytes) if kv_hbm_bytes is None else float(kv_hbm_bytes)
        adjusted = max(0.0, cert_hbm.value - precharged + float(plan.unique_hbm_bytes))
        cert_hbm = Slot.of(min(cert_hbm.value, adjusted))
    updated = replace(
        node,
        execution=replace(
            node.execution,
            attention=replace(
                attention,
                cert_kv_hbm_read_bytes=Slot.of(plan.unique_hbm_bytes)
                if plan.read_reuse_applied else attention.cert_kv_hbm_read_bytes,
                attention_traffic_plan=Slot.of(replace(
                    traffic, cache_read_bytes=Slot.of(plan.l2_to_core_bytes),
                )),
            ),
            memory=replace(node.execution.memory, cert_hbm_bytes=cert_hbm),
        ),
    )
    if plan.read_reuse_applied:
        updated = _with_prefix_traffic_logical(updated, plan.unique_hbm_bytes, plan.l2_to_core_bytes)
    return updated, bool(plan.read_reuse_applied)


def apply_sparse_prefix_reads_logical(
    node: LogicalOpNode, *, views: Sequence[RequestView], row_bytes: float, runtime: Software | None,
    hierarchy: MemoryHierarchySpec, kv_hbm_bytes: float, kv_mte2_bytes: float,
) -> tuple[LogicalOpNode, float | None]:
    """Bound unknown sparse selections on ``LogicalOpNode``; return ``(node, external_kv_bytes | None)``."""
    if ((runtime.prefix_cache_mode if runtime is not None else "private") != "shared"
            or (runtime.prefix_read_mode if runtime is not None else "auto") == "per_sequence"
            or is_raw_eager(runtime)):
        return annotate_sparse_prefix_unknown_logical(node, runtime), None
    shared: dict[str, int] = {}
    private = 0
    for view in views:
        if view.q_len <= 0 or view.padding:
            continue
        prefix = min(max(0, int(view.prefix_tokens)), int(view.context))
        key = canonical_prefix_cache_key("shared", view.prefix_cache_key)
        shared[key] = max(shared.get(key, 0), prefix)
        private += max(0, int(view.kv_len) - prefix)
    working_set = min(float(kv_mte2_bytes), (sum(shared.values()) + private) * row_bytes)
    retained = min(working_set, float(hierarchy.effective_l2_bytes))
    spill = max(0.0, 1.0 - retained / working_set) if working_set else 0.0
    external = min(float(kv_hbm_bytes), working_set + max(0.0, kv_mte2_bytes - working_set) * spill)
    updated = _with_prefix_traffic_logical(node, external, kv_mte2_bytes)
    return (
        replace(
            updated,
            provenance=updated.provenance.with_entry(
                "prefix_read_reason", "shared_sparse_candidate_working_set_with_l2_spill",
            ),
        ),
        external,
    )
