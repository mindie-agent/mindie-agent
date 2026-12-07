# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact periodic and strided byte-run coalescing, residency splitting and overlap.

[Role] Coalesce adjacent equal-stride address runs and evaluate exact residency
  and overlap queries without expanding large coprime common periods.
[Invariants] Output byte sets are exact and pairwise disjoint across warm/cold
  classifications; sparse residency intersections stay O(sparse rows) in memory.
[Timeouts & Locks] Pure bounded in-memory arithmetic; no I/O, threads or locks.
[Side-Effect Policy] Pure value transformations with zero global mutation.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Sequence
from dataclasses import replace
from heapq import merge
from itertools import groupby
from math import gcd, lcm
from typing import TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from ._periodic_stream import (
    _MAX_EXPLICIT_SECTOR_INTERVALS,
    AddressRun,
    PeriodicSectorRun,
    _ceil_div,
)
from ._periodic_stream import (
    _measure_periodic_combo as _measure_periodic_combo,
)
from .memory_physics import SectorCoverage

_Label = TypeVar("_Label", bound=Hashable)
_Classification = TypeVar("_Classification")
_WARM_RESIDENCY = Slot.of(True)
_COLD_RESIDENCY = Slot.of(False)


def _range_run(lo: int, hi: int) -> AddressRun:
    return AddressRun(lo, 1, hi - lo, hi - lo)


def _run_end(run: AddressRun | PeriodicSectorRun) -> int:
    return run.base_byte + (run.rows - 1) * run.stride_bytes + run.row_bytes


def _coverage_runs(coverage: SectorCoverage) -> Iterator[AddressRun]:
    yield from (_range_run(lo, hi) for lo, hi in coverage.intervals)
    for run in coverage.periodic:
        # A sector-aligned phase repeats after the row's byte offset realigns.
        phase_rows = run.sector_bytes // gcd(run.sector_bytes, run.stride_bytes)
        stride = phase_rows * run.stride_bytes
        for phase in range(min(phase_rows, run.rows)):
            lo, hi = run._row_bounds(phase)
            rows = (run.rows - 1 - phase) // phase_rows + 1
            yield AddressRun(lo, rows, hi - lo, stride)


def _coalesce_runs(runs: Iterable[AddressRun]) -> tuple[AddressRun, ...]:
    """Merge overlapping single spans and adjacent equal-stride periodic runs."""
    compacted: list[AddressRun] = []
    multi_tails: dict[tuple[int, int, int], int] = {}
    def run_key(item: AddressRun) -> tuple[int, int, int]:
        return item.base_byte, item.stride_bytes, item.row_bytes

    for run in sorted(runs, key=run_key):
        if not run.rows or not run.row_bytes:
            continue
        if run.rows == 1 or run.stride_bytes <= run.row_bytes:
            run = _range_run(run.base_byte, _run_end(run))
        if run.rows > 1:
            chain_key = (run.row_bytes, run.stride_bytes, run.base_byte)
            prev_idx = multi_tails.pop(chain_key, None)
            if prev_idx is not None:
                prev = compacted[prev_idx]
                merged = replace(prev, rows=prev.rows + run.rows)
                compacted[prev_idx] = merged
                multi_tails[(merged.row_bytes, merged.stride_bytes,
                             merged.base_byte + merged.rows * merged.stride_bytes)] = prev_idx
                continue
        if compacted:
            previous = compacted[-1]
            if previous.rows == 1 and run.rows == 1 and run.base_byte <= _run_end(previous):
                compacted[-1] = _range_run(previous.base_byte, max(_run_end(previous), _run_end(run)))
                continue
            stride = previous.stride_bytes if previous.rows > 1 else run.stride_bytes
            if (max(previous.rows, run.rows) > 1 and previous.row_bytes == run.row_bytes
                    and (run.rows == 1 or run.stride_bytes == stride)
                    and previous.base_byte + previous.rows * stride == run.base_byte):
                if previous.rows > 1:
                    multi_tails.pop((previous.row_bytes, previous.stride_bytes,
                                     previous.base_byte + previous.rows * previous.stride_bytes), None)
                merged = replace(previous, rows=previous.rows + run.rows, stride_bytes=stride)
                compacted[-1] = merged
                multi_tails[(merged.row_bytes, merged.stride_bytes,
                             merged.base_byte + merged.rows * merged.stride_bytes)] = len(compacted) - 1
                continue
        idx = len(compacted)
        compacted.append(run)
        if run.rows > 1:
            multi_tails[(run.row_bytes, run.stride_bytes,
                         run.base_byte + run.rows * run.stride_bytes)] = idx
    return tuple(compacted)


def _edge_offset(event: tuple[int, _Label, int]) -> int:
    return event[0]


def _sweep(
    events: Iterable[tuple[int, _Label, int]],
) -> Iterator[tuple[int, int, Counter[_Label]]]:
    """Yield consecutive byte spans with the labels active throughout each span."""
    active: Counter[_Label] = Counter()
    previous = 0
    for offset, changes in groupby(events, key=_edge_offset):
        if active and offset > previous:
            yield previous, offset, active
        for _, label, delta in changes:
            active[label] += delta
            if not active[label]:
                del active[label]
        previous = offset


def _window_rows(run: AddressRun | PeriodicSectorRun, lo: int, hi: int) -> range:
    return range(max(0, (lo - run.base_byte - run.row_bytes) // run.stride_bytes + 1),
                 min(run.rows, _ceil_div(hi - run.base_byte, run.stride_bytes)))


def _row_events(
    run: AddressRun, label: _Label, lo: int, hi: int,
) -> Iterator[tuple[int, _Label, int]]:
    for row in _window_rows(run, lo, hi):
        start = run.base_byte + row * run.stride_bytes
        yield max(lo, start), label, 1
        yield min(hi, start + run.row_bytes), label, -1


def _classified_spans(
    events: Iterable[tuple[int, _Label, int]],
    classify: Callable[[Collection[_Label]], Slot[_Classification]],
) -> Iterator[tuple[int, int, _Classification]]:
    previous = None
    for lo, hi, active in _sweep(events):
        state = classify(active)
        if previous is not None and previous[1] == lo and state.present and previous[2] == state.value:
            previous = previous[0], hi, state.value
            continue
        if previous is not None:
            yield previous
        previous = (lo, hi, state.value) if state.present else None
    if previous is not None:
        yield previous


def _partition_runs(
    tagged_runs: Iterable[tuple[AddressRun, _Label]],
    classify: Callable[[Collection[_Label]], Slot[_Classification]],
) -> Iterator[tuple[_Classification, AddressRun]]:
    """Apply a byte-set operation across repeating spans without expanding their rows."""
    events: list[tuple[int, tuple[AddressRun, _Label], int]] = []
    for run, label in dict.fromkeys(tagged_runs, True):
        end = _run_end(run)
        if run.rows == 1 or run.stride_bytes <= run.row_bytes:
            run = _range_run(run.base_byte, end)
        events.extend(((run.base_byte, (run, label), 1), (end, (run, label), -1)))
    for lo, hi, active in _sweep(sorted(events, key=_edge_offset)):
        if all(run.rows == 1 for run, _ in active):
            state = classify({label for _, label in active})
            if state.present:
                yield state.value, _range_run(lo, hi)
            continue
        # Each active run repeats over its bounding span. Only one common
        # period needs scanning, with the final repeat clipped to the span.
        period = lcm(*(run.stride_bytes for run, _ in active if run.rows > 1))
        end = min(hi, lo + period)
        streams = (_row_events(run, label, lo, end) for run, label in active)
        for begin, finish, classified in _classified_spans(merge(*streams, key=_edge_offset), classify):
            rows = (hi - finish) // period + 1
            width = finish - begin
            yield classified, AddressRun(begin, rows, width, period) if rows > 1 else _range_run(begin, finish)
            if (tail := hi - (begin + rows * period)) > 0:
                yield classified, _range_run(hi - tail, hi)


def _sparse_window(
    run: AddressRun | PeriodicSectorRun, masks: Sequence[AddressRun | PeriodicSectorRun],
) -> bool:
    if run.rows <= 1 or run.stride_bytes <= run.row_bytes:
        return False
    period = lcm(run.stride_bytes, *(r.stride_bytes for r in masks if r.rows > 1))
    rows = sum(len(_window_rows(mask, run.base_byte, _run_end(run))) for mask in masks)
    return min(run.rows, period // run.stride_bytes) > max(_MAX_EXPLICIT_SECTOR_INTERVALS, rows)


def _disjoint_periodic(runs: Sequence[PeriodicSectorRun]) -> bool:
    if len(runs) <= 1:
        return True
    ordered = sorted(runs, key=PeriodicSectorRun._bounds)
    return all(left._bounds()[1] <= right._bounds()[0] for left, right in zip(ordered, ordered[1:]))


def _coalesce_periodic_runs(runs: tuple[PeriodicSectorRun, ...]) -> tuple[PeriodicSectorRun, ...]:
    """Merge consecutive identical-geometry periodic runs into one descriptor."""
    if len(runs) <= 1:
        return runs
    def run_key(run: PeriodicSectorRun) -> tuple[int, int, int, int]:
        return run.stride_bytes, run.row_bytes, run.sector_bytes, run.base_byte

    ordered = sorted(runs, key=run_key)
    merged = [ordered[0]]
    for run in ordered[1:]:
        prev = merged[-1]
        if (prev.stride_bytes == run.stride_bytes > 0
                and prev.row_bytes == run.row_bytes
                and prev.sector_bytes == run.sector_bytes
                and prev.base_byte + prev.rows * prev.stride_bytes == run.base_byte):
            merged[-1] = replace(prev, rows=prev.rows + run.rows)
        else:
            merged.append(run)
    return tuple(merged)


def _two_color_periodic(
    runs: Sequence[PeriodicSectorRun],
) -> Slot[tuple[tuple[PeriodicSectorRun, ...], tuple[PeriodicSectorRun, ...]]]:
    """Partition periodic runs into at most two mutually bounding-disjoint groups."""
    ordered = sorted(runs, key=PeriodicSectorRun._bounds)
    group_a: list[PeriodicSectorRun] = []
    group_b: list[PeriodicSectorRun] = []
    end_a = -1
    end_b = -1
    for run in ordered:
        lo, hi = run._bounds()
        if hi <= lo:
            continue
        if lo >= end_a:
            group_a.append(run)
            end_a = hi
        elif lo >= end_b:
            group_b.append(run)
            end_b = hi
        else:
            return EMPTY_SLOT
    return Slot.of((tuple(group_a), tuple(group_b)))



def _prune_periodic_subruns(runs: tuple[PeriodicSectorRun, ...]) -> tuple[PeriodicSectorRun, ...]:
    """Drop periodic descriptors completely covered by another run in O(N log N)."""
    unique = tuple(dict.fromkeys(runs, True))
    if len(unique) <= 1:
        return unique
    groups: dict[tuple[int, int, int, int], list[PeriodicSectorRun]] = defaultdict(list)
    kept: set[PeriodicSectorRun] = set()
    for run in unique:
        if run.stride_bytes <= 0:
            kept.add(run)
        else:
            key = (run.stride_bytes, run.row_bytes, run.sector_bytes, run.base_byte % run.stride_bytes)
            groups[key].append(run)
    for grp in groups.values():
        if len(grp) == 1:
            kept.add(grp[0])
            continue
        grp.sort(key=lambda r: (r.base_byte, -r.rows))
        max_end = -1
        for run in grp:
            end = run.base_byte + run.rows * run.stride_bytes
            if end > max_end:
                kept.add(run)
                max_end = end
    return tuple(run for run in unique if run in kept)


def _all_covered_by(subs: Sequence[PeriodicSectorRun], sups: Sequence[PeriodicSectorRun]) -> bool:
    """True when every run in ``subs`` is a subrun of some run in ``sups`` in O(N log M)."""
    sup_set = set(sups)
    groups: dict[tuple[int, int, int, int], list[PeriodicSectorRun]] = defaultdict(list)
    for sup in sups:
        if sup.stride_bytes > 0:
            key = (sup.stride_bytes, sup.row_bytes, sup.sector_bytes, sup.base_byte % sup.stride_bytes)
            groups[key].append(sup)
    indexed: dict[tuple[int, int, int, int], tuple[list[int], list[int]]] = {}
    for key, grp in groups.items():
        grp.sort(key=lambda r: (r.base_byte, -r.rows))
        bases: list[int] = []
        prefix_ends: list[int] = []
        best = -1
        for r in grp:
            bases.append(r.base_byte)
            end = r.base_byte + r.rows * r.stride_bytes
            if end > best:
                best = end
            prefix_ends.append(best)
        indexed[key] = (bases, prefix_ends)
    for sub in subs:
        if sub in sup_set:
            continue
        if sub.stride_bytes <= 0:
            return False
        key = (sub.stride_bytes, sub.row_bytes, sub.sector_bytes, sub.base_byte % sub.stride_bytes)
        table = indexed.get(key)
        if table is None:
            return False
        bases, prefix_ends = table
        pos = bisect_right(bases, sub.base_byte) - 1
        if pos < 0 or prefix_ends[pos] < sub.base_byte + sub.rows * sub.stride_bytes:
            return False
    return True


def _intersecting_bounds(
    a_runs: Sequence[PeriodicSectorRun], b_runs: Sequence[PeriodicSectorRun],
) -> tuple[PeriodicSectorRun, ...]:
    """Return runs in ``a_runs`` whose bounding box overlaps any run in ``b_runs`` in O(N log M)."""
    if not a_runs or not b_runs:
        return ()
    def start(bounds: tuple[int, int]) -> int:
        return bounds[0]

    b_bounds = sorted((r._bounds() for r in b_runs), key=start)
    b_los = [pair[0] for pair in b_bounds]
    prefix_his: list[int] = []
    max_hi = -1
    for _, hi in b_bounds:
        if hi > max_hi:
            max_hi = hi
        prefix_his.append(max_hi)
    out = []
    for run in a_runs:
        a_lo, a_hi = run._bounds()
        pos = bisect_left(b_los, a_hi) - 1
        if pos >= 0 and prefix_his[pos] > a_lo:
            out.append(run)
    return tuple(out)


def _coverage_overlap(left: SectorCoverage, right: SectorCoverage) -> int:
    if left.empty or right.empty:
        return 0
    left_c = _prune_periodic_subruns(_coalesce_periodic_runs(left.periodic)) if left.periodic else ()
    right_c = _prune_periodic_subruns(_coalesce_periodic_runs(right.periodic)) if right.periodic else ()
    if not left.intervals and left_c and _all_covered_by(left_c, right_c):
        return _merged_bytes(SectorCoverage((), left_c))
    if not right.intervals and right_c and _all_covered_by(right_c, left_c):
        return _merged_bytes(SectorCoverage((), right_c))
    if not left.intervals and not right.intervals and left_c and right_c:
        left_p = _intersecting_bounds(left_c, right_c)
        if not left_p:
            return 0
        right_p = _intersecting_bounds(right_c, left_p)
        if not right_p:
            return 0
        if len(left_p) == 1 and len(right_p) == 1:
            if left_p[0] == right_p[0]:
                return left_p[0].total_bytes()
            dense, sparse = left_p[0], right_p[0]
            if dense.stride_bytes > sparse.stride_bytes:
                dense, sparse = sparse, dense
            d_lo, d_hi = dense._bounds()
            s_lo, s_hi = sparse._bounds()
            if d_hi <= s_lo or s_hi <= d_lo:
                return 0
            if sparse.stride_bytes >= sparse.row_bytes + sparse.sector_bytes and _sparse_window(dense, (sparse,)):
                rows = _window_rows(sparse, d_lo - sparse.sector_bytes, d_hi + sparse.sector_bytes)
                return sum(dense.overlap_with_interval(*sparse._row_bounds(row)) for row in rows)
        elif _disjoint_periodic(left_p) and len(left_p) > 1:
            return sum(
                _coverage_overlap(SectorCoverage((), (l,)), SectorCoverage((), right_p))
                for l in left_p
            )
        elif _disjoint_periodic(right_p) and len(right_p) > 1:
            return sum(
                _coverage_overlap(SectorCoverage((), left_p), SectorCoverage((), (r,)))
                for r in right_p
            )
    return left.overlap_bytes(right)


def _merged_bytes(coverage: SectorCoverage) -> int:
    if coverage.periodic:
        runs = _prune_periodic_subruns(_coalesce_periodic_runs(coverage.periodic))
        if not coverage.intervals:
            if len(runs) == 1:
                return runs[0].total_bytes()
            colored = _two_color_periodic(runs)
            if colored.present:
                group_a, group_b = colored.value
                total = sum(r.total_bytes() for r in group_a) + sum(r.total_bytes() for r in group_b)
                if group_a and group_b:
                    total -= sum(
                        _coverage_overlap(SectorCoverage((), (a,)), SectorCoverage((), (b,)))
                        for a in group_a for b in group_b
                    )
                return total
        elif _disjoint_periodic(runs):
            ivs = coverage.intervals
            return sum(hi - lo for lo, hi in ivs) + sum(
                max(0, r.total_bytes() - sum(r.overlap_with_interval(lo, hi) for lo, hi in ivs))
                for r in runs
            )
    return coverage.measure_bytes()


def _clip_rows(run: AddressRun, lo: int, hi: int) -> Iterator[AddressRun]:
    rows = _window_rows(run, lo, hi)
    if rows and hi > lo:
        first = run.base_byte + rows.start * run.stride_bytes
        yield _range_run(max(lo, first), min(hi, first + run.row_bytes))
        if len(rows) > 2:
            yield replace(run, base_byte=first + run.stride_bytes, rows=len(rows) - 2)
        if len(rows) > 1:
            last = run.base_byte + (rows.stop - 1) * run.stride_bytes
            yield _range_run(last, min(hi, last + run.row_bytes))


def _disjoint_components(runs: tuple[AddressRun, ...]) -> tuple[tuple[AddressRun, ...], ...]:
    def run_bounds(item: AddressRun) -> tuple[int, int]:
        return item.base_byte, _run_end(item)

    ordered = sorted(runs, key=run_bounds)
    components: list[tuple[AddressRun, ...]] = []
    group = [ordered[0]]
    limit = _run_end(ordered[0])
    for run in ordered[1:]:
        if run.base_byte >= limit:
            components.append(tuple(group))
            group = [run]
            limit = _run_end(run)
        else:
            group.append(run)
            limit = max(limit, _run_end(run))
    components.append(tuple(group))
    return tuple(components)


def _sparse_residency_run(
    run: AddressRun, masks: tuple[AddressRun, ...],
) -> Iterator[tuple[bool, AddressRun]]:
    lo, hi = run.base_byte, _run_end(run)
    streams = (_row_events(mask, True, lo, hi) for mask in masks)
    for begin, end, _ in _classified_spans(
        merge(*streams, key=_edge_offset),
        lambda active: _WARM_RESIDENCY if active else _COLD_RESIDENCY,
    ):
        warm = tuple(_clip_rows(run, begin, end))
        if not warm:
            continue
        yield from ((False, part) for part in _clip_rows(run, lo, begin))
        yield from ((True, part) for part in warm)
        lo = end
    yield from ((False, part) for part in _clip_rows(run, lo, hi))


def _residency_runs(
    data: Iterable[AddressRun], masks: Iterable[AddressRun],
) -> Iterator[tuple[bool, AddressRun]]:
    data_runs = _coalesce_runs(data)
    mask_runs = _coalesce_runs(masks)
    if not data_runs:
        return
    if not mask_runs:
        yield from ((False, run) for run in data_runs)
        return
    for component in _disjoint_components(data_runs):
        if len(component) == 1:
            run = component[0]
            if _sparse_window(run, mask_runs):
                yield from _sparse_residency_run(run, mask_runs)
            else:
                yield from _partition_runs(
                    ((run, False), *((m, True) for m in mask_runs)),
                    _classify_residency,
                )
            continue
        if any(_sparse_window(run, mask_runs) for run in component):
            clean = _coalesce_runs(
                run for _, run in _partition_runs(((r, True) for r in component), lambda _: _WARM_RESIDENCY)
            )
            for run in clean:
                if _sparse_window(run, mask_runs):
                    yield from _sparse_residency_run(run, mask_runs)
                else:
                    yield from _partition_runs(
                        ((run, False), *((m, True) for m in mask_runs)),
                        _classify_residency,
                    )
        else:
            yield from _partition_runs(
                (*((r, False) for r in component), *((m, True) for m in mask_runs)),
                _classify_residency,
            )


def _classify_residency(labels: Collection[bool]) -> Slot[bool]:
    if False not in labels:
        return EMPTY_SLOT
    return _WARM_RESIDENCY if True in labels else _COLD_RESIDENCY


__all__ = [
    "_classified_spans",
    "_clip_rows",
    "_coalesce_runs",
    "_coverage_overlap",
    "_coverage_runs",
    "_measure_periodic_combo",
    "_merged_bytes",
    "_partition_runs",
    "_range_run",
    "_residency_runs",
    "_row_events",
    "_run_end",
    "_sparse_window",
    "_sweep",
    "_window_rows",
]
