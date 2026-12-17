# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Factor complete rank grids and partition one or two ordered layer streams."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate, product
from math import isqrt

from .domain import Grid, Mesh, Mode, Problem, Search
from .graph import Graph, Kind


@cache
def divisors(n: int) -> tuple[int, ...]:
    small = [d for d in range(1, isqrt(n) + 1) if not n % d]
    return (*small, *(n // d for d in reversed(small) if d * d != n))


_ALL = Grid()


def meshes(devices: int, layers: int, grid: Grid = _ALL, *, moe: bool = True) -> Iterator[Mesh]:
    """PCP extends the TP×DP plane. DCP reuses it. An EP bank may span planes."""

    def widths(n: int, allowed: tuple[int, ...]) -> Iterator[int]:
        return (w for w in divisors(n) if not allowed or w in allowed)

    for pp in widths(devices, grid.pp):
        if pp > layers or grid.cuts and len(grid.cuts) != pp - 1:
            continue
        width = devices // pp
        for tp in widths(width, grid.tp):
            for dp in widths(width // tp, grid.dp):
                plane = tp * dp
                pcp = width // plane
                if grid.pcp and pcp not in grid.pcp:
                    continue
                for dcp in widths(tp * pcp, grid.dcp):
                    for ep in widths(width, grid.ep):
                        for etp in widths(width // ep, grid.etp):
                            bank = ep * etp
                            if moe:
                                if bank % tp or (plane % bank and bank % plane):
                                    continue
                            elif bank != 1:
                                continue
                            yield Mesh(tp, dp, pcp, dcp, ep, etp, pp, grid.cuts)


@dataclass(frozen=True, slots=True)
class Topology:
    mode: Mode
    prefill: Mesh
    decode: Mesh

    @property
    def split(self) -> bool:
        return self.mode == "disaggregated"


def _grid(m: Mesh) -> Grid:
    return Grid((m.tp,), (m.dp,), (m.pcp,), (m.dcp,), (m.ep,), (m.etp,), (m.pp,), m.cuts)


def restrict(q: Problem, t: Topology) -> Problem:
    if t.split:
        search = Search(
            deployments=(t.mode,),
            prefill_devices=(t.prefill.devices,),
            prefill=_grid(t.prefill),
            decode=_grid(t.decode),
            bandwidths=q.search.bandwidths,
        )
    else:
        search = Search(mesh=_grid(t.prefill), bandwidths=q.search.bandwidths)
    return replace(q, search=search)


def topologies(problem: Problem) -> Iterator[Topology]:
    search = problem.search
    n = problem.hw.devices

    def pool(devices: int, grid: Grid) -> Iterator[Mesh]:
        return meshes(devices, len(problem.graph.layers), grid, moe="moe" in problem.graph.traits)

    for mode in search.deployments:
        if mode == "colocated":
            for mesh in pool(n, search.mesh):
                yield Topology(mode, mesh, mesh)
        else:
            for p in search.prefill_devices or range(1, n):
                for a, b in product(pool(p, search.prefill), pool(n - p, search.decode)):
                    yield Topology(mode, a, b)


@dataclass(frozen=True, slots=True)
class Span:
    """One logical tensor travels as far as its last consumer."""

    owner: int
    last: int
    kind: Kind


@dataclass(frozen=True, slots=True)
class Links:
    optimistic: tuple[Span, ...]
    robust: tuple[Span, ...]
    uncertain: tuple[int, ...]
    exact: bool


def dependencies(graph: Graph, assume: frozenset[str]) -> Links:
    """For full writer masks, nearest achieves the minimum at every cut.

    In reverse consumer order, assign each reader the earliest unused writer.
    At any cut this realizes min(earlier writers, later readers) distinct
    crossings simultaneously. For arbitrary restricted source sets, count
    compulsory links below and the union of all possible links above.
    """
    writers: dict[Kind, list[int]] = {}
    links: dict[tuple[int, Kind], int] = {}
    choices: list[tuple[int, Kind, tuple[int, ...]]] = []
    exact = True
    for i, layer in enumerate(graph.layers):
        for e in layer.edges:
            if e.owner == i:
                writers.setdefault(e.kind, []).append(i)
            elif e.owners and not (e.kind == "selection" and "nearest_full_index" in assume):
                src = tuple(sorted((e.owner, *e.owners)))
                choices.append((i, e.kind, src))
                exact &= src == tuple(writers[e.kind])
            else:
                owner = max((e.owner, *e.owners)) if e.owners else e.owner
                links[owner, e.kind] = i
    exact &= not {k for _, k, _ in choices}.intersection(k for _, k in links)
    low, high = links.copy(), links.copy()
    for i, kind, group in reversed(choices):
        if exact:
            low.setdefault((group[-1], kind), i)
            for owner in group:
                if (owner, kind) not in high:
                    high[owner, kind] = i
                    break
        else:
            for owner in group:
                high[owner, kind] = max(i, high.get((owner, kind), 0))

    def spans(last: dict[tuple[int, Kind], int]) -> tuple[Span, ...]:
        return tuple(Span(a, b, k) for (a, k), b in sorted(last.items()))

    return Links(spans(low), spans(high), tuple(sorted({i for i, _, _ in choices})), exact)


def boundaries(n: int, residual: int, edges: Sequence[tuple[Span, int]]) -> tuple[int, ...]:
    """Difference array. Each (producer, kind, cut) contributes exactly once."""
    delta = [0] * n
    for span, size in edges:
        delta[span.owner] += size
        delta[span.last] -= size
    return tuple(residual + x for x in accumulate(delta[:-1]))


@dataclass(frozen=True, slots=True)
class Partition:
    cuts: tuple[int, ...]
    peak: int
    wire: int


def partition(
    resident: Sequence[int],
    scratch: Sequence[int],
    wire: Sequence[int],
    pp: int,
    capacity: int,
    cuts: tuple[int, ...] = (),
) -> Partition:
    """Minimize boundary bytes, then peak HBM, subject to a hard HBM limit.

    Infeasible budgets return the least attainable peak and its cheapest
    partition, so a capacity exclusion is valid for every legal cut set.
    """
    n = len(resident)
    if not (1 <= pp <= n and len(scratch) == n and len(wire) == n - 1):
        raise ValueError("invalid partition dimensions")
    if min((*resident, *scratch, *wire, capacity)) < 0:
        raise ValueError("negative partition cost")
    if cuts or pp in (1, n):
        if not cuts and pp == n:
            cuts = tuple(range(1, n))
        ends = (0, *cuts, n)
        if len(cuts) != pp - 1 or any(a >= b for a, b in zip(ends[:-1], ends[1:], strict=True)):
            raise ValueError("invalid locked cuts")
        peak = max(
            sum(resident[a:b]) + max(scratch[a:b]) for a, b in zip(ends[:-1], ends[1:], strict=True)
        )
        return Partition(cuts, peak, sum(wire[j - 1] for j in cuts))

    if pp == 2:
        # The general recurrence has one internal cut. Prefix and suffix
        # scratch maxima make every possible two-stage partition O(1).
        suffix = list(accumulate(reversed(scratch), max))[::-1]
        total = sum(resident)
        used = temp = 0
        choices = []
        for j in range(1, n):
            used += resident[j - 1]
            temp = max(temp, scratch[j - 1])
            peak = max(used + temp, total - used + suffix[j])
            choices.append((max(capacity, peak), wire[j - 1], peak, j))
        _, traffic, peak, pos = min(choices)
        return Partition((pos,), peak, traffic)

    def fits(cap: int) -> bool:
        # Taking the longest fitting prefix uses the fewest nonempty stages
        # because sum(resident)+max(scratch) is monotone under interval inclusion.
        count, used, temp = 1, 0, 0
        for x, y in zip(resident, scratch, strict=True):
            if x + y > cap:
                return False
            if used + x + max(temp, y) > cap:
                count += 1
                used = temp = 0
            used += x
            temp = max(temp, y)
        return count <= pp

    if not fits(capacity):
        hi = sum(resident) + max(scratch)
        while capacity + 1 < hi:
            mid = (capacity + hi) // 2
            if fits(mid):
                hi = mid
            else:
                capacity = mid
        capacity = hi

    # Prefix state is (cost at internal cuts, largest stage, path).
    prev: dict[int, tuple[int, int, tuple[int, ...]]] = {}
    temp = used = 0
    for j in range(1, n - pp + 2):
        used += resident[j - 1]
        temp = max(temp, scratch[j - 1])
        if used + temp > capacity:
            break
        prev[j] = (0, used + temp, ())
    for k in range(2, pp + 1):
        current: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        for end in range(n if k == pp else k, n - pp + k + 1):
            temp = used = 0
            for start in range(end - 1, k - 2, -1):
                used += resident[start]
                temp = max(temp, scratch[start])
                if used + temp > capacity:
                    break
                if start in prev:
                    cost, peak, path = prev[start]
                    candidate = (
                        cost + (wire[start - 1] if start else 0),
                        max(peak, used + temp),
                        (*path, start) if start else path,
                    )
                    if end not in current or candidate < current[end]:
                        current[end] = candidate
        prev = current
    cost, peak, path = prev[n]
    return Partition(path, peak, cost)
