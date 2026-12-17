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
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree, project_json, wire_mapping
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


def _number(value: _ServingValue) -> int | float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    raise ModelingError(f"serving_metric_requires_number:{value!r}")


def _latency(value: _ServingValue) -> Slot[float]:
    if value is None or value is JsonNull.NULL:
        return EMPTY_SLOT
    return Slot.of(_number(value))


@dataclass(frozen=True, slots=True)
class _ServingRow:
    request_id: str
    served: bool
    arrival_ms: float
    end_ms: Slot[float]
    generated_tokens: float
    output_tokens: float
    ttft: Slot[float]
    tpot: Slot[float]
    e2e: Slot[float]
    itl_max: Slot[float]

    @classmethod
    def from_wire(
        cls, require_itl: bool, /, *, status: _ServingValue, request_id: _ServingValue,
        arrival_ms: _ServingValue, generated_tokens: _ServingValue, output_tokens: _ServingValue,
        ttft_ms: _ServingValue, tpot_ms: _ServingValue, e2e_ms: _ServingValue,
        last_token_abs_ms: _ServingValue = None, finish_ms: _ServingValue = None,
        itl: _ServingValue = None, **_diagnostics: _ServingValue,
    ) -> _ServingRow:
        if not isinstance(request_id, str):
            raise ModelingError("serving_metric_requires_request_id")
        end = _latency(last_token_abs_ms)
        itl_max: Slot[float] = EMPTY_SLOT
        if require_itl:
            intervals = wire_mapping(project_json(itl), "serving_itl_mapping_required")
            itl_max = _latency(intervals["max_ms"])
        return cls(
            request_id, status == "served", _number(arrival_ms), end if end.present else _latency(finish_ms),
            _number(generated_tokens), _number(output_tokens),
            _latency(ttft_ms), _latency(tpot_ms), _latency(e2e_ms), itl_max,
        )

    def failures(self, slo: SloSpec) -> list[str]:
        reasons = [] if self.served else ["unserved"]
        for key, limit, value in (
            ("ttft_ms", slo.ttft_ms, self.ttft), ("tpot_ms", slo.tpot_ms, self.tpot),
            ("itl_ms", slo.itl_ms, self.itl_max), ("e2e_ms", slo.e2e_ms, self.e2e),
        ):
            if not limit.present:
                continue
            # A one-token response has no inter-token interval.
            if not value.present and key in {"itl_ms", "tpot_ms"} and self.output_tokens == 1:
                continue
            if not value.present or value.value > limit.value:
                reasons.append(key)
        return reasons


def summarize(
    rows: Sequence[Mapping[str, _ServingValue]], slo: SloSpec, *, now_ms: float | None = None,
) -> dict[str, JsonTree]:
    requests = tuple(_ServingRow.from_wire(slo.itl_ms.present, **row) for row in rows)
    served = sum(row.served for row in requests)
    start = min((row.arrival_ms for row in requests), default=0)
    finish = max((row.end_ms.value_or(start) for row in requests), default=start)
    if now_ms is not None:
        finish = max(finish, now_ms)
    seconds = (finish - start) / 1000
    tokens = sum(row.generated_tokens for row in requests)
    configured = {
        key: limit.value for key, limit in (
            ("ttft_ms", slo.ttft_ms), ("tpot_ms", slo.tpot_ms),
            ("itl_ms", slo.itl_ms), ("e2e_ms", slo.e2e_ms),
        ) if limit.present
    }
    passing: list[_ServingRow] = []
    failures: dict[str, list[str]] = {}
    for row in requests:
        if reasons := row.failures(slo):
            failures[row.request_id] = reasons
        else:
            passing.append(row)
    return {
        "ttft_ms": distribution([row.ttft.value for row in requests if row.ttft.present]),
        "tpot_ms": distribution([row.tpot.value for row in requests if row.tpot.present]),
        "e2e_ms": distribution([row.e2e.value for row in requests if row.e2e.present]),
        "makespan_ms": finish - start, "window_start_ms": start, "window_end_ms": finish,
        "total_requests": len(rows), "served_requests": served,
        "unserved_requests": len(rows) - served,
        "output_tokens": tokens, "output_tps": tokens / seconds if seconds > 0 else None,
        "request_tps": served / seconds if seconds > 0 else None,
        "slo": {
            "limits": configured, "passing_requests": len(passing) if configured else None,
            "passing_fraction": len(passing) / len(rows) if configured and rows else None,
            "goodput_tps": (sum(row.generated_tokens for row in passing) / seconds
                            if configured and seconds > 0 else None),
            "failures": failures if configured else {},
        },
    }


def serving_boundaries(
    states: Iterable[Progress], slo: SloSpec, *, host_results: bool = False,
    client_delivery: bool = False,
) -> tuple[list[dict[str, JsonTree]], dict[str, JsonTree]]:
    """Keep output event windows separate from the legacy scheduler window."""
    states = tuple(states)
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
