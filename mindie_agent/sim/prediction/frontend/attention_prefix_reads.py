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

from mindie_agent.sim.ir.op_contracts import AttentionTrafficPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.prefix_reads import (
    CacheAccess,
    apply_prefix_read_plan,
    plan_prefix_reads,
)
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

RECIPE_NAME = "batch_prefix_attention"


def select(op: OpSpec, runtime: Software | None) -> str | None:
    """Return the registered recipe name for an eligible shared-KV scan."""
    if (runtime.prefix_cache_mode if runtime is not None else "private") != "shared":
        return None
    if (runtime.prefix_read_mode if runtime is not None else "auto") == "per_sequence":
        return None
    attention = op.execution.attention
    traffic = attention.attention_traffic_plan
    if not (traffic.present and attention.cert_kv_hbm_read_bytes.present
            and traffic.value.cache_read_bytes.present
            and attention.cert_kv_hbm_read_bytes.value < traffic.value.cache_read_bytes.value):
        return None
    return RECIPE_NAME


def _view_query_tokens(view: RequestView) -> int:
    ranges = view.query_ranges
    if ranges:
        return max(1, sum(
            int(end) - int(start) for start, end in ranges if int(end) > int(start)))
    return max(1, int(view.q_len or 1))


def apply_attention_prefix_reads(
    op: OpSpec, *, views: Sequence[RequestView], sweeps_by_view: Sequence[int],
    shared_sweeps_by_view: Sequence[int], row_bytes: float, layer_index: int,
    runtime: Software | None, kernel_reuse: str = "tile", allow_recipe_rebind: bool = True,
    kv_hbm_bytes: float | None = None,
    kv_mte2_bytes: float | None = None,
    unique_prefix_rows_by_view: Sequence[int] | None = None,
    unique_rows_by_view: Sequence[int] | None = None,
    shared_intervals_by_view: Sequence[tuple[tuple[int, int], ...]] | None = None,
    geometry: MemoryHierarchySpec | None = None,
) -> OpSpec:
    """Replace the precharged KV components with their physical union."""
    if runtime is None or (runtime.prefix_cache_mode if runtime is not None else "private") != "shared":
        return op
    prefix_caps = (
        tuple(int(value) for value in unique_prefix_rows_by_view)
        if unique_prefix_rows_by_view is not None else None
    )
    unique_caps = (
        tuple(int(value) for value in unique_rows_by_view)
        if unique_rows_by_view is not None else None
    )
    interval_caps = (
        tuple(tuple((int(lo), int(hi)) for lo, hi in item)
              for item in shared_intervals_by_view)
        if shared_intervals_by_view is not None else None
    )
    accesses = []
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
            prefix_key=canonical_prefix_cache_key(
                "shared", view.prefix_cache_key),
            row_bytes=float(row_bytes),
            layer=int(layer_index),
            component="kv",
            logical_rows=int(sweeps),
            unique_rows=0 if unique_caps is None else max(0, unique_caps[idx]),
            window_tokens=0,
            shared_intervals=() if interval_caps is None else interval_caps[idx],
        ))
    read_mode = str((runtime.prefix_read_mode if runtime is not None else "auto") or "auto")
    plan = plan_prefix_reads(
        accesses, mode=read_mode, kernel_reuse=kernel_reuse, geometry=geometry
    )
    updated = apply_prefix_read_plan(
        op, plan, hbm_component=kv_hbm_bytes, mte2_component=kv_mte2_bytes)
    if plan.read_reuse_applied:
        updated = _with_prefix_traffic(updated, plan.unique_hbm_bytes, plan.l2_to_core_bytes)
        if allow_recipe_rebind and read_mode != "per_sequence":
            updated = replace(updated, recipe=RECIPE_NAME)
    return updated


def annotate_sparse_prefix_unknown(op: OpSpec, runtime: Software | None) -> OpSpec:
    """Record why dynamic sparse TopK skips key-read deduplication without row IDs."""
    if runtime is None or (runtime.prefix_cache_mode if runtime is not None else "private") != "shared":
        return op
    return replace(op, provenance=op.provenance.with_entry(
        "prefix_read_reason", "sparse_selected_rows_unknown"))


def _with_prefix_traffic(op: OpSpec, external: float, core_reads: float) -> OpSpec:
    attention = op.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    return op.with_execution(replace(op.execution, attention=replace(
        attention,
        cert_kv_hbm_read_bytes=Slot.of(external),
        attention_traffic_plan=Slot.of(replace(traffic, cache_read_bytes=Slot.of(core_reads))),
    )))


def apply_sparse_prefix_reads(
    op: OpSpec, *, views: Sequence[RequestView], row_bytes: float, runtime: Software | None,
    hierarchy: MemoryHierarchySpec, kv_hbm_bytes: float, kv_mte2_bytes: float,
) -> OpSpec:
    """Bound unknown selections by their physical shared/private KV union."""
    if ((runtime.prefix_cache_mode if runtime is not None else "private") != "shared"
            or (runtime.prefix_read_mode if runtime is not None else "auto") == "per_sequence"
            or is_raw_eager(runtime)):
        return annotate_sparse_prefix_unknown(op, runtime)
    shared: dict[str, int]
    shared, private = {}, 0
    for view in views:
        if view.q_len <= 0 or view.padding:
            continue
        prefix = min(max(0, int(view.prefix_tokens)), int(view.context))
        key = canonical_prefix_cache_key("shared", view.prefix_cache_key)
        shared[key] = max(shared.get(key, 0), prefix)
        private += max(0, int(view.kv_len) - prefix)
    # With no row IDs the complete candidate plane is a conservative union
    # bound. Never assume each query selects the same TopK rows.
    working_set = min(float(kv_mte2_bytes),
                      (sum(shared.values()) + private) * row_bytes)
    retained = min(working_set, float(hierarchy.effective_l2_bytes))
    spill = (max(0.0, 1.0 - retained / working_set)
             if working_set else 0.0)
    external = min(float(kv_hbm_bytes), working_set
                   + max(0.0, kv_mte2_bytes - working_set) * spill)
    updated = _with_prefix_traffic(op, external, kv_mte2_bytes)
    return replace(
        updated, hbm_bytes=op.hbm_bytes - kv_hbm_bytes + external,
        provenance=op.provenance.with_entry(
            "prefix_read_reason", "shared_sparse_candidate_working_set_with_l2_spill"),
    )
