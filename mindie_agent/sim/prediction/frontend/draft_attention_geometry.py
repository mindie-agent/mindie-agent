# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Limit draft attention views to their caller-declared cache extent."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import JsonNull, JsonValue
from mindie_agent.sim.schema.json_wire import wire_integer

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.workload import RequestView

DRAFT_SCOPES = frozenset({"draft", "mtp", "dspark", "standalone_draft"})


def _draft_kv_cap(
    plan: LayerPlan, model: ModelSpec | None, runtime: Software | None, mode: str,
) -> int:
    """Explicit draft KV length cap (never reads target max_position_embeddings)."""
    if mode not in {"draft", "draft_prefill"} and plan.scope not in DRAFT_SCOPES:
        return 0
    runtime_fields: tuple[tuple[str, JsonValue], ...] = runtime.metadata if runtime is not None else ()
    model_fields: tuple[tuple[str, JsonValue], ...] = model.metadata if model is not None else ()
    caps = (
        next((value for name, value in reversed(fields) if name == "draft_max_model_len"), JsonNull.NULL)
        for fields in (runtime_fields, model_fields)
    )
    candidates = [wire_integer(cap, "draft_context_cap_invalid:draft_max_model_len")
                  for cap in caps if cap is not JsonNull.NULL and cap]
    positive = [val for val in candidates if val > 0]
    return min(positive) if positive else 0


def _cap_draft_views(views: tuple[RequestView, ...], cap: int) -> tuple[RequestView, ...]:
    """Bound draft view contexts so draft attention never attends past its KV cap."""
    if cap <= 0 or not views:
        return views
    capped = []
    for view in views:
        if view.kv_len <= cap:
            capped.append(view)
            continue
        max_ctx = max(0, cap - int(view.logical_q_len))
        new_ctx = min(int(view.context), max_ctx)
        new_pref = min(int(view.prefix_tokens or 0), new_ctx)
        capped.append(replace(view, context=new_ctx, prefix_tokens=new_pref))
    return tuple(capped)
