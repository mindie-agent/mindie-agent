# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Match empirical regimes to physical job geometry, never to the observed trace time."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil as round_up
from math import floor
from typing import Literal, NamedTuple

from .calibration import CONTENTION, GATHER, RAGGED, SEGMENTS, Pair, Record
from .domain import NS, ceil
from .hardware import QuantileEnvelope


class SparseRead(NamedTuple):
    row_bytes: int
    selected_rows: int
    pool_rows: int


@dataclass(frozen=True, slots=True)
class Site:
    """Geometry retained at the producer, before rank and layer aggregation."""

    reads: tuple[SparseRead, ...] = ()
    ranks: int = 0
    calls: int = 1
    groups: int = 0
    tokens: int = 0
    pipes: tuple[str, ...] = ()
    solo_ns: int = 0

    def report(self) -> Record:
        return {
            "reads": [list(x) for x in self.reads],
            "ranks": self.ranks,
            "calls": self.calls,
            "groups": self.groups,
            "tokens": self.tokens,
            "pipes": list(self.pipes),
            "solo_ns": self.solo_ns,
        }


class Retained(NamedTuple):
    size: int
    retention: Pair


@dataclass(frozen=True, slots=True)
class Coupling:
    """Two empirical endpoints. Optimistic evaluation never reads these fields."""

    reads: tuple[Retained, ...] = ()
    slowdown: Pair = (1000, 1000)
    network: Pair = (0, 0)
    startup: Pair = (0, 0)
    inclusive: Pair = (0, 0)
    dispatch: Pair = (0, 0)
    matched: tuple[tuple[str, int], ...] = ()

    def report(self) -> Record:
        return {
            "reads": [[x.size, *x.retention] for x in self.reads],
            "slowdown_vs_max_per_mille_p50": self.slowdown[0],
            "slowdown_vs_max_per_mille_tail": self.slowdown[1],
            "network_bytes_per_s": list(self.network),
            "startup_ns": list(self.startup),
            "inclusive_ns": list(self.inclusive),
            "dispatch_ns": list(self.dispatch),
            "matched": [list(x) for x in self.matched],
        }

    def price(
        self,
        i: int,
        base: int,
        branch: int,
        rates: tuple[int, ...],
        work: tuple[tuple[int, int], ...],
    ) -> int:
        if i == 0 or not self.matched:
            return base
        j = i - 1
        if self.reads:
            units = dict(work)
            # A retained fraction t/1000 is exactly a rate r*t/1000. Round
            # the added byte demand upward, never charge dense bytes twice.
            extra = sum(ceil(b * (1000 - t[j]), t[j]) for b, t in self.reads)
            barriers = sum(units.get(k, 0) * rates[k] for k in (13, 14))
            return max(base, ceil((units[0] + extra) * NS, rates[0]) + barriers)
        if self.network[j]:
            units = dict(work)
            wire = ceil(units[1] * NS, min(rates[1], self.network[j]))
            # The base service already includes the P18 startup. Whole-call
            # measurements constrain this total without a second startup.
            return max(base, wire + self.startup[j], self.inclusive[j])
        return max(base, ceil(branch * self.slowdown[j], 1000)) + self.dispatch[j]


NO_SITE = Site()
EMPTY = Coupling()
_COLLECTIVES = {
    "exchange": "all_gather",
    "dispatch": "all_to_all",
    "combine": "all_to_all",
    "ulysses": "all_to_all",
    "reduce_scatter": "reduce_scatter",
    "all_reduce": "all_reduce",
}
Pipe = Literal["cube", "vector", "copy", "hccl"]


def pipe(work: tuple[tuple[int, int], ...], end_cube: int) -> Pipe:
    lanes = dict(work)
    if any(15 <= k < end_cube for k in lanes):
        return "cube"
    if 1 in lanes:
        return "hccl"
    if 2 in lanes or 3 in lanes:
        return "copy"
    return "vector"


def _network(table: QuantileEnvelope, op: str, site: Site, size: int) -> Coupling:
    overlay = table.calibration
    if not overlay:
        return EMPTY
    scope = table.fabric_scope
    rows = [
        (i, s)
        for i, s in enumerate(overlay.segments)
        if s.collective == _COLLECTIVES[op]
        and s.ranks == site.ranks
        and (scope == "table" or s.scope == scope)
    ]
    # A generic link is the upper envelope of compatible measured links.
    # Keep the neighbouring smaller whole-message times as a floor. A
    # larger bin's faster rate cannot erase already observed startup time.
    boundaries = [s.message_bytes for _, s in rows if s.message_bytes >= size]
    if not boundaries:
        return EMPTY
    cut = min(boundaries)
    bucket = [(k, s) for k, s in rows if s.message_bytes == cut]
    low = min(s.message_bytes for _, s in rows)
    prior = [(k, s) for k, s in rows if s.message_bytes <= max(low, size)]
    q = {"p50": 0, "p95": 1, "p99": 2}[table.latency_quantile]

    def link(e: int) -> int:
        return min(
            floor(s.message_bytes * NS / s.inclusive_ns[2])
            if e == 2 and s.inclusive_ns[2]
            else s.rates[min(e, 1)]
            for _, s in bucket
        )

    median = link(0)
    rate = q if any(s.inclusive_ns[0] for _, s in bucket) else int(table.rate_quantile != "p50")
    startup = (
        site.calls * max(s.startup[0] for _, s in bucket),
        site.calls * max(s.startup[int(q > 0)] for _, s in bucket),
    )
    scoped = [
        dict(m.quantiles)
        for m in overlay.scoped_startups
        if any(m.metric == f"{s.scope}.ranks{site.ranks}.startup_ns" for _, s in bucket)
    ]

    def wall(e: int) -> int:
        launch = [round_up(points["p50" if not e else table.latency_quantile]) for points in scoped]
        return site.calls * max([s.inclusive_ns[e] for _, s in prior] + launch)

    return Coupling(
        network=(median, min(median, link(rate))),
        startup=startup,
        inclusive=(wall(0), wall(q)),
        matched=tuple((SEGMENTS, k) for k, _ in bucket),
    )


def match(
    table: QuantileEnvelope,
    op: str,
    site: Site,
    work: tuple[tuple[int, int], ...],
    shapes: tuple[tuple[int, int, int], ...] = (),
) -> Coupling:
    overlay = table.calibration
    if not overlay:
        return EMPTY
    tail = 0 if table.latency_quantile == "p50" else 1
    slow = 0 if table.rate_quantile == "p50" else 1
    if op in ("attention", "selection", "lookup") and site.reads:
        reads = []
        ids = []
        for width, selected, pool in site.reads:
            candidates = [
                (g.selected_rows, g.pool_rows, g.retention, k, g)
                for k, g in enumerate(overlay.gathers)
                if g.row_bytes == width and g.selected_rows >= selected and g.pool_rows >= pool
            ]
            if candidates:
                _, _, _, k, g = min(candidates)
                reads.append(Retained(width * selected, (g.retention[0], g.retention[slow])))
                ids.append((GATHER, k))
        if sum(x.size for x in reads) > dict(work).get(0, 0):
            raise ValueError("gather bytes exceed the job HBM demand")
        return Coupling(reads=tuple(reads), matched=tuple(ids))
    if op == "parallel" and site.pipes:
        # Distinguish two simultaneous cubes from a cube and a vector.
        compatible = [
            (abs(c.solo_ns - site.solo_ns), c.shape_tag, k, c)
            for k, c in enumerate(overlay.contentions)
            if c.pipes == site.pipes
        ]
        if compatible:
            _, _, k, c = min(compatible)
            return Coupling(slowdown=(c.slowdown[0], c.slowdown[tail]), matched=((CONTENTION, k),))
    if op in _COLLECTIVES and site.ranks > 1:
        return _network(table, op, site, ceil(dict(work)[1], site.calls))
    if op == "routed" and site.groups > 1:
        modes = {table.lanes[k].name for k, _ in work}
        nk = {(n, k) for _, n, k in shapes}
        bins = [
            (d.tokens, k, d)
            for k, d in enumerate(overlay.dispatches)
            if d.groups == site.groups
            and d.tokens * site.calls >= site.tokens
            and (not d.dtype or "cube." + d.dtype in modes)
            and (not d.shape or d.shape[1:] in nk)
        ]
        if bins:
            cut = min(x for x, _, _ in bins)
            # The exact expert histogram is unknown for an interval plan.
            # Use the upper envelope over matching measured skews.
            bucket = [(k, d) for n, k, d in bins if n == cut]
            return Coupling(
                dispatch=(
                    site.calls * max(d.extra[0] for _, d in bucket),
                    site.calls * max(d.extra[tail] for _, d in bucket),
                ),
                matched=tuple((RAGGED, k) for k, _ in bucket),
            )
    return EMPTY
