# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read profiler evidence at its declared boundary and convert to microseconds."""

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from decimal import Decimal
from math import isfinite
from pathlib import Path

from mindie_agent.sim.ir.leaf_linkage import CoreType
from mindie_agent.sim.observations.captures import kernel_rows
from mindie_agent.sim.observations.subgraph_parity import iter_trace_view_events

from .contracts import CaptureAccounting, ObservedKernel

OBSERVATION_SCHEMAS = frozenset({"mindie-bench-observation/1", "mindie-bench-observation/2"})

_CORES: dict[str, CoreType] = {
    "AI_CORE": "AIC", "AIC": "AIC", "AI_VECTOR_CORE": "AIV", "AIV": "AIV",
    "MIX_AIC": "MIX", "MIX_AIV": "MIX", "MIX": "MIX", "HCCL": "HCCL",
    "AI_CPU": "AICPU", "AICPU": "AICPU", "LAUNCH": "LAUNCH",
}


def observation_schema(row: Mapping[str, object]) -> object:
    return row.get("schema") or row.get("schema_version")


def normalize_observation_row_us(row: Mapping[str, object], *, expected_boundary: str) -> float | None:
    if (observation_schema(row) not in OBSERVATION_SCHEMAS
        or row.get("qualified") is not True or row.get("validated") is False
        or row.get("record_type") not in (None, "observation") or row.get("status") not in (None, "ok")
        or row.get("timing_mode") in (None, "", "host_fallback")
        or row.get("timer_source") == "perf_counter_host_fallback"
        or row.get("boundary") != expected_boundary):
        return None
    return observation_duration_us(row)


def observation_duration_us(row: Mapping[str, object]) -> float | None:
    """Convert the two published timing fields for an already admitted row."""
    ms = row.get("duration_ms")
    value = row.get("duration_us") if ms is None else ms
    if type(value) not in (float, int):
        return None
    duration = float(value) * (1000.0 if ms is not None else 1.0)
    return duration if isfinite(duration) and duration > 0 else None


def read_observation_durations(path: Path, *, expected_boundary: str) -> Iterator[float]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                duration = normalize_observation_row_us(json.loads(line), expected_boundary=expected_boundary)
                if duration is not None:
                    yield duration


def read_kernel_details(path: Path) -> tuple[ObservedKernel, ...]:
    rows = (
        ObservedKernel(row.name, row.kind, _CORES.get(row.core.strip().upper()), row.start_ns,
                       row.duration_ns / 1000, None if row.wait_ns is None else row.wait_ns / 1000,
                       row.input_shapes)
        for row in kernel_rows(path)
    )
    return tuple(sorted(rows, key=lambda row: row.start_ns))


def associate_trace_regions(path: Path, kernels: tuple[ObservedKernel, ...]) -> tuple[ObservedKernel, ...]:
    """Attach explicit semantic region annotations on matching complete trace events."""
    regions = {}
    for event in iter_trace_view_events(path):
        region = (event.get("args") or {}).get("semantic_region_id")
        if event.get("ph") == "X" and region:
            key = (event["name"], round(Decimal(str(event["ts"])) * 1000))
            if key in regions and regions[key] != region:
                raise ValueError(f"ambiguous_trace_region:{key}")
            regions[key] = region
    return tuple(replace(row, region_id=regions.get((row.name, row.start_ns), row.region_id)) for row in kernels)


def decode_accounting(row: Mapping) -> CaptureAccounting:
    def required(key: str) -> float:
        value = float(row[key]) * 1000
        if not isfinite(value) or value < 0:
            raise ValueError(f"invalid_profiler_accounting:{key}")
        return value

    def optional(key: str) -> float | None:
        return None if row.get(key) is None else required(key)

    return CaptureAccounting(
        required("observed_event_span_ms"), required("device_busy_union_ms"),
        required("device_activity_sum_ms"), required("exposed_comm_ms"), required("device_uncovered_ms"),
        optional("host_dispatch_gap_ms"), optional("largest_internal_bubble_ms"),
        row.get("underfeed_bubble_ratio"), optional("exposed_aicpu_ms"), row.get("aicpu_exposed_ratio"),
        tuple(sorted((name, float(value) * 1000) for name, value in (row.get("block_union_ms") or {}).items())),
    )
