# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay identical per-rank DAGs at empirical port rates, preserving all joins."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import lcm

from .algebra import Ledger, Op
from .coupling import EMPTY, NO_SITE, Coupling, Site, match, pipe
from .domain import NS, ceil
from .graph import Record
from .hardware import MODES, QuantileEnvelope, baseline

# Stable positions in the service vector, also checked by the Lean exporter.
FABRIC, START, BARRIER, SYNC, CUBE = 1, 12, 13, 14, 15
Workload = tuple[tuple[int, int], ...]
Times = tuple[int, int, int]
Geometry = tuple[tuple[int, int, int], ...]
Launches = tuple[tuple[int, int, int, int, int], ...]


@dataclass(frozen=True, slots=True)
class Clock:
    rates: tuple[int, ...]
    end_cube: int
    tick: int
    factors: tuple[int, ...]

    @classmethod
    def build(cls, rates: tuple[int, ...], end_cube: int) -> Clock:
        tick = lcm(*rates[CUBE:end_cube])
        return cls(rates, end_cube, tick, tuple(tick // v for v in rates[CUBE:end_cube]))

    def change(self, lane: int, value: int) -> Clock:
        return Clock.build(self.rates[:lane] + (value,) + self.rates[lane + 1 :], self.end_cube)

    def charge(self, work: Workload, fixed: int = 0, *, join: bool = False) -> int:
        """Common Cube denominator, independent bandwidths, serialized round startups."""
        fabric = cube = extra = 0
        port = fixed
        for k, n in work:
            if k == FABRIC:
                fabric += ceil(n * NS, self.rates[k])
            elif k == START:
                fabric += n * self.rates[k]
            elif k in (BARRIER, SYNC):
                if not join:
                    extra += n * self.rates[k]
            elif CUBE <= k < self.end_cube:
                cube += n * self.factors[k - CUBE]
            else:
                port = max(port, ceil(n * NS, self.rates[k]))
        return max(fabric, port, ceil(cube * NS, self.tick)) + extra


@dataclass(frozen=True, slots=True)
class Operation:
    op: Op
    children: tuple[int, ...]
    work: Workload
    fixed: int
    times: Times
    mask: int
    shapes: Geometry
    routed: Launches
    site: Site
    coupling: Coupling
    before: Times

    def report(self) -> Record:
        return {
            "op": self.op,
            "children": list(self.children),
            "work": [list(x) for x in self.work],
            "fixed_ns": self.fixed,
            "scenario_ns": list(self.times),
            "matrices_mnk": [list(x) for x in self.shapes],
            "expert_issues": [list(x) for x in self.routed],
            "before_ns": list(self.before),
            **({"site": self.site.report()} if self.site != NO_SITE else {}),
            **({"coupling": self.coupling.report()} if self.coupling.matched else {}),
        }


@lru_cache(maxsize=32)
def clocks(table: QuantileEnvelope) -> tuple[Clock, Clock, Clock]:
    """Missing lanes stay at the hard boundary *only* for conditional sensitivity."""
    end = CUBE + sum(b.name.startswith("cube.") for b in table.lanes)
    hard = tuple(b.optimistic for b in table.lanes)
    med = tuple(b.median if b.median is not None else b.optimistic for b in table.lanes)
    tail = tuple(
        b.conservative if b.conservative is not None else b.optimistic for b in table.lanes
    )
    return Clock.build(hard, end), Clock.build(med, end), Clock.build(tail, end)


def aggregate(operations: Iterable[Operation]) -> Workload:
    amounts: Counter[int] = Counter()
    for child in operations:
        amounts.update(dict(child.work))
    return tuple(sorted(amounts.items()))


class Schedule:
    """Intern jobs only once across candidate topologies and workload endpoints."""

    def __init__(self, table: QuantileEnvelope) -> None:
        self.table = table
        self.clocks = clocks(table)
        self.original = baseline(table)
        self.before = clocks(self.original)
        if self.clocks[0] != self.before[0]:
            raise ValueError("calibration changed a certified physical service")
        self.indices = {lane.name: i for i, lane in enumerate(table.lanes)}
        self.gaps = sum(1 << i for i, lane in enumerate(table.lanes) if lane.conservative is None)
        self.nodes: list[Operation] = []
        self._sources: dict[Ledger, dict[int, int]] = {}
        self._ids: dict[
            tuple[Op, tuple[int, ...], Workload, int, Geometry, Launches, Site], int
        ] = {}

    def project(self, dag: Ledger, root: int) -> int:
        ids = self._sources.setdefault(dag, {})
        if root in ids:
            return ids[root]
        job = dag.jobs[root]
        w = job.load
        if job.children:
            children = tuple(self.project(dag, k) for k in job.children)
            idx = self.intern(job.op, children)
        else:
            ports = (
                w.hbm,
                w.fabric,
                w.ingress,
                w.egress,
                w.dequant_bytes,
                w.mte1_bytes,
                w.mte2_bytes,
                w.mte3_bytes,
                w.fixpipe_bytes,
                w.mte1_input_bytes,
                w.mte2_vector_bytes,
                w.fixpipe_input_bytes,
                w.rounds,
                int(bool(w.effective_cube_ops)),
                int(bool(w.egress)),
            )
            units = {k: n for k, n in enumerate(ports) if n}
            shapes = []
            routed = []
            if job.extra[0]:
                units[self.indices["cube.bf16"]] = 2 * job.extra[0]
            for term_id in job.terms:
                term = dag.terms[term_id]
                if term.effective_cube_ops:
                    code = self.indices["cube." + MODES[term.mode]]
                    units[code] = units.get(code, 0) + term.effective_cube_ops
                    shapes.append((term.calls, term.rows, term.cols))
                    if job.op == "routed" and dag.routing_law:
                        routed.append(
                            (term.copies, term.reads, term.tail_calls, term.tail_reads, code)
                        )
            idx = self.intern(
                job.op,
                (),
                tuple(sorted(units.items())),
                w.fixed_ns,
                tuple(shapes),
                tuple(routed),
                job.site,
            )
        if self.nodes[idx].times[0] != job.ns:
            raise ValueError(f"physical and repriced DAG disagree at {job.op} {root}")
        ids[root] = idx
        return idx

    def intern(
        self,
        op: Op,
        children: tuple[int, ...],
        work: Workload = (),
        fixed: int = 0,
        shapes: Geometry = (),
        routed: Launches = (),
        site: Site = NO_SITE,
    ) -> int:
        key = op, children, work, fixed, shapes, routed, site
        if key in self._ids:
            return self._ids[key]
        if children:
            work = aggregate(self.nodes[k] for k in children)
        mask = sum(1 << i for i, _ in work)

        if op == "parallel":
            pipes = tuple(
                sorted(pipe(self.nodes[k].work, self.clocks[0].end_cube) for k in children)
            )
            site = Site(pipes=pipes, solo_ns=max(self.nodes[k].times[0] for k in children))
        effect = match(self.table, op, site, work, shapes)

        def cost(i: int, *, original: bool = False) -> int:
            clock = (self.before if original else self.clocks)[i]
            prices = [
                (self.nodes[k].before if original else self.nodes[k].times)[i] for k in children
            ]
            if op == "serial":
                return sum(prices)
            port = clock.charge(work, fixed, join=bool(children))
            branch = max(prices, default=0)
            return (EMPTY if original else effect).price(
                i, max(port, branch), branch, clock.rates, work
            )

        times = cost(0), cost(1), cost(2)
        before = (
            (times[0], cost(1, original=True), cost(2, original=True))
            if self.table.calibration
            else times
        )
        if not (
            times[0] <= times[1] <= times[2] and before[1] <= times[1] and before[2] <= times[2]
        ):
            raise ValueError(f"nonmonotone prices on {op}")
        idx = len(self.nodes)
        self._ids[key] = idx
        self.nodes.append(
            Operation(op, children, work, fixed, times, mask, shapes, routed, site, effect, before)
        )
        return idx

    def missing(self, mask: int) -> tuple[str, ...]:
        bits = mask & self.gaps
        return tuple(b.name for k, b in enumerate(self.table.lanes) if (1 << k) & bits)

    def at(
        self, root: int, clock: Clock, memo: dict[int, int], *, changed: int = -1, level: int = 2
    ) -> int:
        """Evaluate a counterfactual, reusing subgraphs untouched by changed ports."""
        job = self.nodes[root]
        if not job.mask & changed:
            return job.times[level]
        if root not in memo:
            children = [self.at(i, clock, memo, changed=changed, level=level) for i in job.children]
            if job.op == "serial":
                price = sum(children)
            else:
                price = clock.charge(job.work, job.fixed, join=bool(children))
                branch = max(children, default=0)
                price = job.coupling.price(level, max(price, branch), branch, clock.rates, job.work)
            memo[root] = price
        return memo[root]
