# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validation for the native worker artifact and shared-memory counters."""

from collections.abc import Mapping

from mindie_agent.profiler.sources.errors import ProfilerSchemaError


def worker_counter(row: Mapping[str, object], field: str, *, source: str,
                   optional: bool = False) -> int | None:
    if optional and field not in row:
        return None
    value = row.get(field)
    if type(value) is not int or not 0 <= value < 2**64:
        raise ProfilerSchemaError(f"{source}: missing or invalid {field}")
    return value


def validate_worker_summary(payload: object, *, source: str) -> None:
    """Check the interval accounting required by fast and L0 capture."""
    if not isinstance(payload, Mapping):
        raise ProfilerSchemaError(f"{source}: expected worker summary object")
    operators = payload.get("operators")
    if (not isinstance(operators, list) or len(operators) > 4096
            or any(not isinstance(row, Mapping) for row in operators)):
        raise ProfilerSchemaError(f"{source}: invalid worker operator table")
    interval_count = worker_counter(payload, "interval_count", source=source)
    # A legacy empty window can be reported without timing measurements.
    if interval_count == 0 and not operators and not any(
        field in payload for field in (
            "device_busy_union_ns", "observed_event_span_ns", "exposed_comm_ns", "device_uncovered_ns",
        )
    ):
        return
    busy = worker_counter(payload, "device_busy_union_ns", source=source)
    span = worker_counter(payload, "observed_event_span_ns", source=source)
    comm = worker_counter(payload, "exposed_comm_ns", source=source)
    uncovered = worker_counter(payload, "device_uncovered_ns", source=source)
    if busy > span or comm > busy or uncovered != span - busy:
        raise ProfilerSchemaError(f"{source}: inconsistent worker interval totals")
    for index, operator in enumerate(operators):
        for field in ("count", "total_ns"):
            worker_counter(operator, field, source=f"{source}: operators[{index}]")
