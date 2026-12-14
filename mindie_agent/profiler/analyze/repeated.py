# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Find recurring runs of small compute calls in the existing device projection."""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TypedDict

_MIN_RUN_CALLS = 16
_MAX_RUNS = 4
_MAX_NAME_BYTES = 160
_MAX_NAMES = 8192
_MAX_STREAM_BYTES = 64
_MAX_STREAMS = 4096
_HEAD_NAMES = 2
_NS_PER_MS = 1_000_000
_MEDIAN_QUANTILE = 0.5
_MISSING = 0


class RepeatedSequence(TypedDict):
    """An exact same-stream compute-name sequence, without a dependency or savings claim."""

    calls_per_occurrence: int
    occurrences: int
    cycle_count: int
    distinct_names: int
    total_ms: float
    first_start_ns: int
    first_end_ns: int
    first_stream_id: str
    head_names: list[str]
    last_name: str


@dataclass(slots=True)
class _Run:
    start: int
    end: int
    names: array[int] = field(default_factory=lambda: array("H"))
    duration: int = 0


@dataclass(slots=True)
class _Evidence:
    start: int
    end: int
    stream: int
    occurrences: int = 0
    duration: int = 0
    cycles: int = 0
    last_cycle: int = -1


def _record(
    hits: dict[bytes, _Evidence], stream: int, run: _Run, cycle: int,
) -> None:
    if len(run.names) < _MIN_RUN_CALLS:
        return
    key = run.names.tobytes()
    hit = hits.setdefault(key, _Evidence(run.start, run.end, stream))
    if run.start < hit.start:
        hit.start, hit.end, hit.stream = run.start, run.end, stream
    hit.occurrences += 1
    hit.duration += run.duration
    if hit.last_cycle != cycle:
        hit.cycles += 1
        hit.last_cycle = cycle


class RepeatedCalls:
    """Retain ordered timestamps and small IDs, never a second copy of the trace."""

    def __init__(self) -> None:
        self._starts = array("q")
        self._ends = array("q")
        self._unscoped = array("q")
        self._streams = array("I")
        self._keys = array("H")
        self._stream_ids: dict[int | str, int] = {}
        self._names: dict[str, int] = {"": _MISSING}

    def add(self, start_ns: int, end_ns: int, stream: int | str | None, name: str) -> None:
        """Consume the positive-duration device scan in start order. Missing names break runs."""
        if stream is None or stream == "":
            self._unscoped.append(start_ns)
            return
        sid = self._stream_ids.get(stream)
        if sid is None:
            oversized = isinstance(stream, str) and (
                len(stream) > _MAX_STREAM_BYTES or len(stream.encode()) > _MAX_STREAM_BYTES
            )
            if oversized or len(self._stream_ids) >= _MAX_STREAMS:
                self._unscoped.append(start_ns)
                return
            sid = self._stream_ids[stream] = len(self._stream_ids)
        key = self._names.get(name)
        if key is None:
            if len(self._names) < _MAX_NAMES and len(name) <= _MAX_NAME_BYTES and len(name.encode()) <= _MAX_NAME_BYTES:
                key = self._names[name] = len(self._names)
            else:
                key = _MISSING
        self._starts.append(start_ns)
        self._ends.append(end_ns)
        self._streams.append(sid)
        self._keys.append(key)

    def _rows(
        self, cycles: Sequence[tuple[int, int]],
    ) -> Iterator[tuple[int, Iterator[tuple[int, int, int, int]]]]:
        # Slice views of the ordered scan. No task objects or cycle-sized list copies.
        starts, ends = memoryview(self._starts), memoryview(self._ends)
        streams, keys = memoryview(self._streams), memoryview(self._keys)
        for start, end in cycles:
            rows = slice(bisect_left(self._starts, start), bisect_left(self._starts, end))
            yield end, zip(starts[rows], ends[rows], streams[rows], keys[rows], strict=True)

    def _short_names(self, cycles: Sequence[tuple[int, int]]) -> tuple[set[int], float]:
        # Use a name's mean to avoid splitting the same chain differently on minor timing jitter.
        # The cutoff is the call-weighted median of those means in the selected cycles only.
        durations = [0] * len(self._names)
        counts = [0] * len(self._names)
        for limit, rows in self._rows(cycles):
            for start, end, _, key in rows:
                if key != _MISSING and end <= limit:
                    counts[key] += 1
                    durations[key] += end - start
        means = {key: durations[key] / n for key, n in enumerate(counts) if n}
        if not means:
            return set(), 0.0
        midpoint = sum(counts) * _MEDIAN_QUANTILE
        seen = 0
        cutoff = 0.0
        for key in sorted(means, key=means.__getitem__):
            cutoff = means[key]
            seen += counts[key]
            if seen >= midpoint:
                break
        longest = max(means.values())
        return {key for key, value in means.items() if value <= cutoff and value < longest}, cutoff

    def preview(self, cycles: Sequence[tuple[int, int]]) -> list[RepeatedSequence]:
        """Match maximal disjoint runs within ordered, non-overlapping primary cycles."""
        if len(cycles) < 2 or not self._starts:
            return []
        # An unassigned call could interrupt any stream. Never bridge it by omission.
        if self._unscoped and any(
            bisect_left(self._unscoped, a) < bisect_left(self._unscoped, b) for a, b in cycles
        ):
            return []
        short, gap = self._short_names(cycles)
        if not short:
            return []
        hits: dict[bytes, _Evidence] = {}
        for cycle, (limit, rows) in enumerate(self._rows(cycles)):
            active: dict[int, _Run] = {}
            for start, end, stream, key in rows:
                run = active.get(stream)
                keep = key in short and end <= limit
                if run and (not keep or not 0 <= start - run.end <= gap):
                    _record(hits, stream, run, cycle)
                    del active[stream]
                    run = None
                if keep:
                    if run is None:
                        run = active[stream] = _Run(start, end)
                    run.names.append(key)
                    run.duration += end - start
                    run.end = end
            for stream, run in active.items():
                _record(hits, stream, run, cycle)

        names, streams = list(self._names), list(self._stream_ids)
        repeated = [(key, hit) for key, hit in hits.items() if hit.cycles > 1]
        repeated.sort(key=lambda pair: (-pair[1].duration, pair[1].start))
        result: list[RepeatedSequence] = []
        for packed, hit in repeated[:_MAX_RUNS]:
            ids = array("H", packed)
            result.append({
                "calls_per_occurrence": len(ids), "occurrences": hit.occurrences,
                "cycle_count": hit.cycles, "distinct_names": len(set(ids)),
                "total_ms": hit.duration / _NS_PER_MS, "first_start_ns": hit.start,
                "first_end_ns": hit.end, "first_stream_id": str(streams[hit.stream]),
                "head_names": [names[i] for i in ids[:_HEAD_NAMES]], "last_name": names[ids[-1]],
            })
        return result
