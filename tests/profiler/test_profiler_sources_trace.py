# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 tests for streaming Chrome Trace JSON."""

from __future__ import annotations

import json

import pytest

from mindie_agent.profiler.sources.events import ProfilerSchemaError
from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events


def _events(count: int = 4) -> list[dict]:
    return [
        {
            "name": f"kernel_{index}",
            "cat": "kernel",
            "ph": "X",
            "ts": index * 10,
            "dur": 5,
            "pid": 1,
            "tid": 2,
        }
        for index in range(count)
    ]


def test_streams_array_root_across_chunk_boundary(tmp_path):
    events = _events()
    events[1]["name"] = "cross_" + ("x" * 5000)
    trace = tmp_path / "trace_view.json"
    trace.write_text(json.dumps(events), encoding="utf-8")

    parsed = list(iter_trace_events(trace))
    assert [event["name"] for event in parsed] == [event["name"] for event in events]


def test_streams_object_root_with_metadata_before_trace_events(tmp_path):
    trace = tmp_path / "trace_view.json"
    trace.write_text(
        json.dumps({"displayTimeUnit": "ns", "traceEvents": _events(3), "other": {"a": [1, 2]}}),
        encoding="utf-8",
    )
    parsed = list(iter_trace_events(trace))
    assert [event["name"] for event in parsed] == ["kernel_0", "kernel_1", "kernel_2"]


def test_malformed_trace_is_an_explicit_schema_error(tmp_path):
    trace = tmp_path / "trace_view.json"
    trace.write_text('[{"name": "a"},', encoding="utf-8")
    with pytest.raises(ProfilerSchemaError):
        list(iter_trace_events(trace))
