# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Common attention geometry/dependency records for catalog lowering.

[Role]
  Exact causal/compressed pair oracles, typed collectives, legal TP widths and
  the shared AttentionResult record.

[Invariants]
  * Pair counts are exact integer sums, not fractional averages at boundaries.
  * MLA q_b/kv_b use local heads once; grouped output keeps its group axis.
  * Collective payloads are logical activation bytes.

[Timeouts & Locks]
  Pure arithmetic; no I/O or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mindie_agent.sim.catalog.cache import local_kv_heads as local_kv_heads
from mindie_agent.sim.catalog.ops import comm_op as comm_op
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

ZERO = 0
ONE = 1
ZERO_FLOAT = 0.0
PREFILL_PHASES = frozenset({"prefill", "draft_prefill"})


def min_positive(*bounds: int) -> int:
    """Minimum of positive bounds, or ``0`` when all bounds are unbounded/disabled."""
    positives = [int(bound) for bound in bounds if int(bound) > 0]
    return min(positives) if positives else 0


def active_dcp_degree(parallel: ParallelSpec, phase: str) -> int:
    """Effective KV-sharding DCP width for attention execution in ``phase``."""
    cp = parallel.cp
    if cp <= 1 or str(phase) in PREFILL_PHASES:
        return 1
    cp_plan = parallel.cp_plan
    if cp_plan in {"dcp", "pcp_dcp"}:
        return cp
    return 1


def store_dcp_degree(parallel: ParallelSpec, phase: str) -> int:
    """Effective KV-cache store sharding degree for ``phase``."""
    cp = parallel.cp
    if cp <= 1:
        return 1
    cp_plan = parallel.cp_plan
    if cp_plan == "dcp":
        return cp
    if cp_plan == "pcp_dcp":
        return 1 if str(phase) in PREFILL_PHASES else cp
    return 1


@dataclass
class AttentionResult:
    ops: list[OpSpec] = field(default_factory=list)
    last: str = ""
    output_ids: tuple[str, ...] = ()
    cache_store_id: Slot[str] = EMPTY_SLOT
    topk_id: Slot[str] = EMPTY_SLOT
    selected_rows: int = 0
    index_read_bytes: float = 0.0
    cache_write_rows: int = 0
    attention_outputs: tuple[str, ...] = ()
    index_store_id: Slot[str] = EMPTY_SLOT
    candidate_id: Slot[str] = EMPTY_SLOT


def _causal_pairs(q: int, context: int, window: int) -> float:
    """Exact sum_{i=1..q} min(context+i, window) (window<=0 means no window)."""
    q = max(0, int(q))
    context = max(0, int(context))
    if window <= 0:
        return q * context + q * (q + 1) / 2.0
    window = max(1, int(window))
    if context >= window:
        return float(q * window)
    full = min(q, window - context)
    partial = full * context + full * (full + 1) / 2.0
    return float(partial + (q - full) * window)


def _floor_sum(n: int, m: int, a: int, b: int) -> int:
    """sum_{i=0..n-1} floor((a*i+b)/m), non-negative arguments."""
    n, m, a, b = int(n), int(m), int(a), int(b)
    result = 0
    while True:
        if a >= m:
            result += (n - 1) * n * (a // m) // 2
            a %= m
        if b >= m:
            result += n * (b // m)
            b %= m
        y_max = a * n + b
        if y_max < m:
            return result
        n = y_max // m
        b = y_max % m
        m, a = a, m


def _long_selected_pairs(
    q: int, context: int, ratio: int, topk: int, *,
    noncausal: bool = False, kv_len: Slot[int] = EMPTY_SLOT,
) -> float:
    """Exact sum of selected compressed rows; ``topk<=0`` means no cap."""
    q = max(ZERO, int(q))
    context = max(ZERO, int(context))
    ratio = int(ratio)
    if ratio <= ZERO:
        return ZERO_FLOAT
    topk = int(topk)
    if noncausal:
        horizon = max(ZERO, kv_len.value_or(context + q))
        avail = horizon // ratio
        return float(q * (min(avail, topk) if topk > ZERO else avail))
    if topk <= ZERO:
        return float(_floor_sum(q, ratio, ONE, context + ONE))
    threshold = topk * ratio - context
    unsaturated = min(q, max(ZERO, threshold - ONE))
    floor_sum = _floor_sum(unsaturated, ratio, ONE, context + ONE)
    return float(floor_sum + (q - unsaturated) * topk)


def _requests(views: Sequence[RequestView]) -> tuple[str, ...]:
    return tuple(view.request_id for view in views)


def _allreduce(
    *, prefix: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec,
    mode: str, tokens: int, suffix: str = "attn",
) -> OpSpec:
    h = model.hidden_size
    return comm_op(
        op_id=f"{prefix}.tp_{suffix}", deps=deps, stage=stage, layer=layer,
        requests=requests, family="allreduce", phase=mode,
        recipe="catalog_tp_allreduce",
        dtype=model.activation_dtype,
        link_bytes=2.0 * (parallel.tp - 1) / parallel.tp * tokens * h
        * dtype_bytes(model.activation_dtype),
        shape=(tokens, h),
        sharding=OpShardingContract(collective=Slot.of('allreduce'), group_axis=Slot.of(AxisName('tp')), steps=Slot.of(2 * (parallel.tp - 1))),
    )


def _group_plan(plan: LayerPlan, parallel: ParallelSpec) -> tuple[bool, int]:
    groups = int(plan.o_groups)
    tp = max(1, parallel.tp)
    if groups <= 0 or plan.num_heads <= 0 or groups > plan.num_heads:
        return False, 1
    group_heads = plan.num_heads // groups
    local_heads = max(1, plan.num_heads // tp)
    if groups % tp == 0 and group_heads * (groups // tp) == local_heads:
        return True, groups // tp
    return False, groups

