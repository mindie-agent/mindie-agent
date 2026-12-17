# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline Ascend profiling analysis, segmentation, ACLGraph DAG, PMU supply, structure mapping, and reporting."""

from __future__ import annotations

from mindie_agent import profiler

__all__ = (
    "ABBAArm",
    "ABBAWorst",
    "CallerRun",
    "DeviceSample",
    "EventSliceError",
    "EventSliceSpec",
    "KernelExpectation",
    "MaxRankSample",
    "confirm_abba",
    "max_rank_samples",
    "slice_event_records",
    "CYCLE_RING_SCHEMA",
    "CycleRing",
    "CycleLane",
    "CycleRecord",
    "CycleRingError",
    "TraceOverflowError",
    "CycleSpan",
    "LaneTiming",
    "CycleAnalysis",
    "decode_cycle_ring",
    "lane_id",
    "cycle_delta",
    "analyze_cycle_ring",
    "export_cycle_trace",
)


def __getattr__(name: str) -> object:
    """Reuse the public lazy registry without importing analysis engines eagerly."""
    if name not in __all__:
        raise AttributeError(name)
    return getattr(profiler, name)
