# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent little-endian producer vectors for the target timer ABI."""

from __future__ import annotations

import json
import struct
from dataclasses import replace

import pytest
from mindie_agent.profiler import (
    CycleRingError,
    TraceOverflowError,
    analyze_cycle_ring,
    cycle_delta,
    decode_cycle_ring,
    export_cycle_trace,
    lane_id,
)

# Values well above the exact integral range of a double.
_BASE = 2**60 + 1
_STRIDE = 128 + 8 * 32


def _buffer(*, coarse: bool = False) -> bytearray:
    data = bytearray(b"\xa5" * (96 * _STRIDE))
    for lane in range(96):
        # Lane 0 works longest, lane 3 finishes last among AIC, AIV1 ends later.
        start = 25 if lane == 3 else 0
        end = {0: 110, 3: 120, 95: 240}.get(lane, 100)
        records = [(30, 50, 0, 0, 0)]
        if lane == 3:
            records = (
                [(25, 90, 2, 0, 0), (75, 95, 2, 1, 0)]
                if coarse
                else [
                    (25, 30, 0, 0, 0),
                    (30, 35, 1, 0, 0),
                    (35, 40, 2, 2, 7),
                    (42, 52, 2, 0, 0),
                    (60, 65, 3, 0, 0),
                    (70, 80, 2, 3, 7),
                    (80, 90, 3, 1, 0),
                    (95, 110, 3, 0, 0),
                ]
            )
        offset = lane * _STRIDE
        struct.pack_into(
            "<12IQQ",
            data,
            offset,
            0x3152434D,
            1,
            4,
            lane // 3,
            lane % 3,
            lane,
            int(not coarse),
            8,
            len(records),
            0,
            1_000_000_000,
            19,
            _BASE + start,
            _BASE + end,
        )
        for slot, (left, right, phase, kind, token) in enumerate(records):
            struct.pack_into(
                "<QQIIII",
                data,
                offset + 128 + slot * 32,
                _BASE + left,
                _BASE + right,
                phase,
                kind,
                token,
                slot,
            )
    return data


def test_full_binary_json_roundtrip_and_last_aic_partition() -> None:
    ring = decode_cycle_ring(bytes(_buffer()))
    assert ring.schema == "mindie-cycle-ring/1"
    assert (ring.rank, ring.launch_id, ring.mode, ring.layout) == (4, 19, "fine", "MIX_AIC_1_2")
    assert ring.coverage_scope == "full_kernel_engines"
    assert [lane_id(i, role) for i in range(32) for role in ("AIC", "AIV0", "AIV1")] == list(
        range(96)
    )
    assert ring.lanes[95].engine_role == "AIV1"
    assert decode_cycle_ring(ring.to_json()) == decode_cycle_ring(ring.to_json().encode()) == ring
    result = analyze_cycle_ring(ring)
    assert result.aic_aiv_work_overlap_ticks == 20
    path = result.critical_path
    assert path is not None and path.lane_id == 3 and path.engine_role == "AIC"
    assert (path.work_only_ticks, path.wait_ticks, path.in_flight_ticks) == (45, 20, 15)
    assert path.with_wait_ticks == 80 and path.unattributed_ticks == 15
    assert path.phase_overlap_ticks == 5
    assert dict(path.exclusive_phase_ticks) == {
        "head": 5,
        "launch": 5,
        "gmm_window": 40,
        "tail": 25,
    }
    assert (
        sum(dict(path.exclusive_phase_ticks).values()) + path.phase_overlap_ticks
        == path.with_wait_ticks
    )
    (paired,) = [span for span in path.spans if span.kind == "async"]
    assert (paired.start_tick, paired.end_tick, paired.token) == (_BASE + 35, _BASE + 80, 7)


def test_coarse_envelopes_and_exposed_wait() -> None:
    ring = decode_cycle_ring(bytes(_buffer(coarse=True)))
    critical = analyze_cycle_ring(ring).critical_path
    assert critical is not None and ring.mode == "coarse"
    assert critical.work_only_ticks == 65
    assert critical.with_wait_ticks == 70 and critical.wait_ticks == 5
    assert critical.phase_overlap_ticks == critical.in_flight_ticks == 0
    assert critical.exclusive_phase_ticks == (("gmm_window", 70),)


def test_trace_is_rank_local_and_preserves_exact_ticks() -> None:
    ring = decode_cycle_ring(bytes(_buffer()))
    trace = json.loads(export_cycle_trace(ring))
    assert trace["coverage_scope"] == "full_kernel_engines"
    assert trace["clock_domain"] == "rank_local"
    assert {e["tid"] for e in trace["traceEvents"] if e["ph"] == "M"} == set(range(96))
    (event,) = [e for e in trace["traceEvents"] if e.get("cat") == "async"]
    assert (event["pid"], event["tid"], event["name"]) == (4, 3, "gmm_window")
    assert (event["ts"], event["dur"]) == (0.035, 0.045)
    assert event["args"]["start_tick"] == str(_BASE + 35)
    assert cycle_delta(_BASE, _BASE + 1, start_rank=4, end_rank=4) == 1
    with pytest.raises(CycleRingError, match="cross-rank"):
        cycle_delta(_BASE, _BASE + 1, start_rank=3, end_rank=4)


def test_subset_cannot_establish_a_final_aic() -> None:
    full = decode_cycle_ring(bytes(_buffer()))
    with pytest.raises(CycleRingError, match="96 engines"):
        replace(full, lanes=full.lanes[:6])
    subset = replace(full, lanes=full.lanes[:6], coverage_scope="observed_biu_subset_only")
    assert analyze_cycle_ring(subset).critical_path is None
    assert json.loads(export_cycle_trace(subset))["coverage_scope"] == "observed_biu_subset_only"


@pytest.mark.parametrize(
    ("offset", "value", "message"),
    [
        (0, 0, "header"),
        (4, 2, "header"),
        (8, 7, "cross-rank"),
        (12, 0, "lane_id"),
        (16, 1, "lane_id"),
        (20, 1, "header"),
        (24, 2, "header"),
        (28, 9, "header"),
        (40, 0, "header"),
        (44, 21, "mixed launch"),
        (128 + 20, 4, "enum"),
        (128 + 28, 4, "sequence"),
        (128 + 5 * 32 + 24, 8, "drain"),
        (128 + 5 * 32 + 20, 2, "duplicate"),
    ],
)
def test_corrupt_lane_headers_and_async_pairs(offset: int, value: int, message: str) -> None:
    raw = _buffer()
    struct.pack_into("<I", raw, 3 * _STRIDE + offset, value)
    with pytest.raises(CycleRingError, match=message):
        decode_cycle_ring(bytes(raw))


@pytest.mark.parametrize(("offset", "value"), [(36, 1), (32, 9)])
def test_reject_overflow_before_decoding_overwritten_slots(offset: int, value: int) -> None:
    raw = _buffer()
    struct.pack_into("<I", raw, _STRIDE * 95 + offset, value)
    struct.pack_into("<I", raw, _STRIDE * 95 + 128 + 28, 433)
    with pytest.raises(TraceOverflowError, match="overflow_invalid"):
        decode_cycle_ring(bytes(raw))


def test_json_strict_lanes_types_and_counts() -> None:
    doc = json.loads(decode_cycle_ring(bytes(_buffer())).to_json())
    doc["lanes"][3]["dropped_events"] = 1
    with pytest.raises(TraceOverflowError):
        decode_cycle_ring(doc)
    doc["lanes"][3]["dropped_events"] = 0
    doc["lanes"][3]["lane_id"] = 1  # Accidental per-engine task ratio indexing.
    with pytest.raises(CycleRingError, match="lane_id"):
        decode_cycle_ring(doc)
    doc["lanes"][3]["lane_id"] = 3
    doc["lanes"][3]["records"][0]["start_tick"] = True
    with pytest.raises(CycleRingError, match="unsigned"):
        decode_cycle_ring(doc)
    doc["lanes"][3]["records"][0]["start_tick"] = _BASE + 25
    doc["lanes"][3]["rank"] = 5
    with pytest.raises(CycleRingError, match="exact"):
        decode_cycle_ring(doc)
    with pytest.raises(CycleRingError, match="truncated"):
        decode_cycle_ring(bytes(_buffer())[:-1])


def test_reject_incomplete_or_coarse_duplicate_ranges() -> None:
    fine = json.loads(decode_cycle_ring(bytes(_buffer())).to_json())
    del fine["lanes"][3]["records"][5:]
    with pytest.raises(CycleRingError, match="undrained"):
        decode_cycle_ring(fine)
    coarse = json.loads(decode_cycle_ring(bytes(_buffer(coarse=True))).to_json())
    coarse["lanes"][3]["records"][1]["kind"] = "work"
    with pytest.raises(CycleRingError, match="one coarse"):
        decode_cycle_ring(coarse)


@pytest.mark.parametrize("payload", ['{"rank":0,"rank":1}', '{"rank":NaN}', b'{"rank":'])
def test_invalid_json_uses_the_profiler_cycle_error(payload: str | bytes) -> None:
    with pytest.raises(CycleRingError, match="invalid cycle ring JSON"):
        decode_cycle_ring(payload)


def test_async_tokens_can_overlap_and_be_reused_only_after_drain() -> None:
    ring = decode_cycle_ring(bytes(_buffer()))
    final = ring.lanes[3]
    pairs = (
        (25, 27, "submit", 1),
        (30, 31, "submit", 2),
        (33, 37, "drain", 2),
        (40, 45, "drain", 1),
        (45, 47, "submit", 1),
        (50, 54, "drain", 1),
    )
    records = tuple(
        replace(
            final.records[i],
            start_tick=_BASE + start,
            end_tick=_BASE + stop,
            phase_id=2,
            kind=kind,
            token=token,
        )
        for i, (start, stop, kind, token) in enumerate(pairs)
    )
    updated = replace(
        ring, lanes=(*ring.lanes[:3], replace(final, records=records), *ring.lanes[4:])
    )
    path = analyze_cycle_ring(updated).critical_path
    assert path is not None and path.with_wait_ticks == 29 and path.phase_overlap_ticks == 0
    assert path.exclusive_phase_ticks == (("gmm_window", 29),)
    assert (path.work_only_ticks, path.wait_ticks, path.in_flight_ticks) == (5, 13, 11)
    assert [(span.token, span.end_tick - span.start_tick) for span in path.spans] == [
        (1, 20),
        (2, 7),
        (1, 9),
    ]
