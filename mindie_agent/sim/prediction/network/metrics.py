# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Metrics computed exclusively from request commit events.

[Role] Aggregate latency, throughput and request-level SLO outcomes.
[Invariants] Queue time is part of TTFT. Tokens credited by speculative batches
  share a commit time. Unserved requests remain in SLO denominators.
[Timeouts & Locks] O(requests) storage, no token history, I/O or locks.
[Side-Effect Policy] Does not change request progress or model parameters.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias, TypeGuard

from mindie_agent.sim.ir.total_values import JsonNull
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree
from mindie_agent.sim.schema.model import SloSpec
from mindie_agent.sim.schema.scenario_contracts import (
    evaluate_macro_wall_trigger as evaluate_macro_wall_trigger,
)

_P90_QUANTILE = 0.9
_P99_QUANTILE = 0.99
_GIB_BYTES = 1024 * 1024 * 1024

if TYPE_CHECKING:
    from ..scheduler.progress import Progress


def distribution(values: Sequence[float]) -> dict[str, float | None]:
    ordered = sorted(values)

    def percentile(fraction: float) -> float | None:
        if not ordered:
            return None
        index = fraction * (len(ordered) - 1)
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return {
        "count": len(ordered), "mean": sum(ordered) / len(ordered) if ordered else None,
        "min": ordered[0] if ordered else None,
        "p50": percentile(0.5), "p90": percentile(_P90_QUANTILE), "p99": percentile(_P99_QUANTILE),
        "max": ordered[-1] if ordered else None,
    }


# Replay rows can also carry integer-keyed diagnostics.
_ServingValue: TypeAlias = (
    JsonNull | bool | int | float | str | None | Sequence["_ServingValue"]
    | Mapping[str, "_ServingValue"] | Mapping[int, "_ServingValue"]
)


def _has_itl_max(value: _ServingValue) -> TypeGuard[Mapping[str, _ServingValue]]:
    return isinstance(value, Mapping) and "max_ms" in value


def _number(value: _ServingValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise ModelingError(f"serving_metric_requires_number:{value!r}")


def _latency(value: _ServingValue) -> int | float | None:
    return None if value is None else _number(value)


def summarize(
    rows: Sequence[Mapping[str, _ServingValue]], slo: SloSpec, *, now_ms: float | None = None,
) -> dict[str, JsonTree]:
    served = [row for row in rows if row["status"] == "served"]
    start = min((_number(row["arrival_ms"]) for row in rows), default=0)
    finish = max((_number(row.get("last_token_abs_ms") or row.get("finish_ms") or start) for row in rows), default=start)
    finish = max(finish, now_ms if now_ms is not None else finish)
    seconds = (finish - start) / 1000
    tokens = sum(_number(row["generated_tokens"]) for row in rows)
    configured = {
        key: limit.value for key, limit in (
            ("ttft_ms", slo.ttft_ms), ("tpot_ms", slo.tpot_ms),
            ("itl_ms", slo.itl_ms), ("e2e_ms", slo.e2e_ms),
        ) if limit.present
    }
    passing: list[Mapping[str, _ServingValue]] = []
    failures: dict[str, list[str]] = {}
    for row in rows:
        reasons = [] if row["status"] == "served" else ["unserved"]
        for key, limit in configured.items():
            if key == "itl_ms":
                itl = row["itl"]
                if not _has_itl_max(itl):
                    raise KeyError("max_ms")
                value = _latency(itl["max_ms"])
            else:
                value = _latency(row[key])
            # A one-token response has no inter-token interval.
            if value is None and key in {"itl_ms", "tpot_ms"} and row["output_tokens"] == 1:
                continue
            if value is None or value > limit:
                reasons.append(key)
        if not reasons:
            passing.append(row)
        else:
            request_id = row["request_id"]
            if not isinstance(request_id, str):
                raise ModelingError("serving_metric_requires_request_id")
            failures[request_id] = reasons
    return {
        **{key: distribution([_number(row[key]) for row in rows if row[key] is not None])
           for key in ("ttft_ms", "tpot_ms", "e2e_ms")},
        "makespan_ms": finish - start, "window_start_ms": start, "window_end_ms": finish,
        "total_requests": len(rows), "served_requests": len(served),
        "unserved_requests": len(rows) - len(served),
        "output_tokens": tokens, "output_tps": tokens / seconds if seconds > 0 else None,
        "request_tps": len(served) / seconds if seconds > 0 else None,
        "slo": {
            "limits": configured, "passing_requests": len(passing) if configured else None,
            "passing_fraction": len(passing) / len(rows) if configured and rows else None,
            "goodput_tps": (sum(_number(row["generated_tokens"]) for row in passing) / seconds
                            if configured and seconds > 0 else None),
            "failures": failures if configured else {},
        },
    }


def serving_boundaries(
    states: Iterable[Progress], slo: SloSpec, *, host_results: bool = False,
    client_delivery: bool = False,
) -> tuple[list[dict[str, JsonTree]], dict[str, JsonTree]]:
    """Keep output event windows separate from the legacy scheduler window."""
    rows: list[dict[str, JsonTree]] = [dict(state.to_dict()) for state in states]
    metrics: dict[str, JsonTree] = {"device_token_commit": summarize(rows, slo)}
    fields = ("generated_tokens", "first_token_abs_ms", "last_token_abs_ms", "finish_ms",
              "ttft_ms", "tpot_ms", "e2e_ms", "status", "itl")
    boundaries: list[dict[str, JsonTree]] = [{} for _ in rows]
    for enabled, boundary, delivery in (
        (host_results, "host_result_ready", (state.host_result.row(state) for state in states)),
        (client_delivery, "client_delivery", (state.client_delivery.row(state) for state in states)),
    ):
        if not enabled:
            continue
        delivered = list(delivery)
        metrics[boundary] = summarize(delivered, slo)
        for row, output, fields_by_boundary in zip(rows, delivered, boundaries, strict=True):
            fields_by_boundary[boundary] = {key: output[key] for key in fields}
            row["boundaries"] = fields_by_boundary
    return rows, metrics
