# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pointwise SLOs, break-even thresholds and the empirical decision lattice."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from .decision import Engine, Plan, Trial
from .domain import NS, Policy, Problem
from .graph import Record
from .service import Clock, Schedule
from .tails import TIERS, Commits, commits, ratio
from .uncertainty import Scenarios

Verdict = Literal["robust_witness", "quantile_sensitive", "open", "excluded"]
VERDICTS: tuple[Verdict, ...] = ("robust_witness", "quantile_sensitive", "open", "excluded")
Cost = tuple[int, int, int, Fraction]


@dataclass(frozen=True, slots=True)
class Budget:
    prefill: int
    decode: int
    a: int
    b: int
    window: int

    def fits(self, p: int, d: int) -> bool:
        return p <= self.prefill and d <= self.decode and self.a * p + self.b * d <= self.window


def budget(q: Problem, split: bool, tokens: Fraction) -> Budget:
    w, s = q.work, q.slo
    a, b = tokens.as_integer_ratio()
    pt = w.input_tokens * w.batch
    dt = a * w.batch
    pre = min(s.ttft_ns, pt * NS // s.prefill_tps) if s.prefill_tps else s.ttft_ns
    dec = s.tpot_ns * a // b if w.output_tokens > 1 else 0
    if s.decode_tps:
        dec = min(dec, dt * NS // (s.decode_tps * b))
    if not split and s.simultaneous and w.output_tokens > 1:
        return Budget(pre, dec, s.prefill_tps * dt, s.decode_tps * pt * b, pt * dt * NS)
    return Budget(pre, dec, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class Point:
    level: int
    trial: Trial
    roots: tuple[int, int]
    baseline: int
    tokens: Fraction
    limits: Budget
    prefill_ns: int
    decode_ns: int
    fits_capacity: bool
    mask: int
    envelope_roots: tuple[int, ...] = ()

    @property
    def cost(self) -> Cost:
        return self.trial.hbm, self.trial.host, self.prefill_ns, self.decode_ns / self.tokens

    @property
    def fits(self) -> bool:
        return self.fits_capacity and self.limits.fits(self.prefill_ns, self.decode_ns)

    def report(self, schedule: Schedule) -> Record:
        partial = bool(self.level and self.mask & schedule.gaps)
        times: Record = {
            "prefill_ns": self.prefill_ns,
            "decode_ns": self.decode_ns,
            "tpot_ns": ratio(self.decode_ns / self.tokens),
            "fits": self.fits,
        }
        return {
            "roots": list(self.roots),
            **({"envelope_roots": list(self.envelope_roots)} if self.envelope_roots else {}),
            "baseline_job": self.baseline,
            "hbm_bytes": self.trial.hbm,
            "host_bytes": self.trial.host,
            "commits": ratio(self.tokens),
            "capacity_ok": self.fits_capacity,
            "timing": None if partial else times,
            "conditional_at_missing_floors": times if partial else None,
        }

    def reprice(self, dag: Schedule, clock: Clock, changed: int) -> tuple[int, int]:
        memo: dict[int, int] = {}

        def cost(i: int) -> int:
            return dag.at(i, clock, memo, changed=changed, level=self.level)

        p, d = map(cost, self.roots)
        if self.envelope_roots:
            left, right = map(cost, self.envelope_roots)
            p, d = max(p, left), max(d, right)
        return p, d


def first_true(lo: int, hi: int, check: Callable[[int], bool]) -> int:
    """The predicate is monotone on [lo, hi]. Return hi+1 if unsatisfiable."""
    stop = hi + 1
    while lo < stop:
        mid = (lo + stop) // 2
        if check(mid):
            stop = mid
        else:
            lo = mid + 1
    return lo


def issue_point(
    q: Problem, dag: Schedule, engine: Engine, t: Trial, baseline: int, level: int, tokens: Fraction
) -> Point:
    p, d = (dag.project(engine.dag, x.job) for x in (t.prefill, t.decode))
    a, b = dag.nodes[p], dag.nodes[d]
    capacity = t.hbm <= q.hw.hbm_bytes and (q.hw.host_bytes is None or t.host <= q.hw.host_bytes)
    return Point(
        level,
        t,
        (p, d),
        dag.project(engine.dag, baseline),
        tokens,
        budget(q, t.split, tokens),
        a.times[level],
        b.times[level],
        capacity,
        a.mask | b.mask,
    )


@dataclass(frozen=True, slots=True)
class Assessment:
    plan: Plan
    points: tuple[Point, Point, Point]
    accepted: Commits
    missing: tuple[str, ...]
    lanes: tuple[str, ...]

    @property
    def status(self) -> Verdict:
        if not self.points[0].fits:
            return "excluded"
        if self.missing or self.lanes:
            return "open"
        return "robust_witness" if self.points[2].fits else "quantile_sensitive"


def evaluate(
    s: Scenarios, engines: tuple[Engine, Engine, Engine], dag: Schedule, row: Plan
) -> Assessment:
    q = s.physical
    t = row.value
    policy = Policy.from_validated_axes(row.features)
    fixed = q.work.accepted_per_mille
    accepted = commits(
        q.proposed, policy.drafts, q.work.batch, 1000 if fixed is None else fixed, s.acceptance
    )
    opt = issue_point(q, dag, engines[0], t, row.baseline, 0, accepted.optimistic)
    pending = set(row.missing)
    mesh = row.mesh
    if not s.fixed_work:
        # Hold placement fixed over the entire distribution.
        mesh = replace(
            mesh,
            prefill=replace(mesh.prefill, cuts=t.prefill.cuts),
            decode=replace(mesh.decode, cuts=t.decode.cuts),
        )

    def endpoint(index: int) -> Point:
        engine = engines[index]
        if s.fixed_work:
            trial, baseline = t, row.baseline
        else:
            trial, baseline = engine.trial(mesh, policy, False)
            pending.update(engine.missing(trial, policy, row.robust is not None))
        return issue_point(q, dag, engine, trial, baseline, index, accepted.points[index])

    mid, cons = endpoint(1), endpoint(2)
    if dag.table.calibration and mid.roots != cons.roots:
        # A smaller message may be in a measured regime that the larger
        # one leaves. Evaluate BOTH legal shapes at the tail service level.
        # The hull never assigns the smaller regime to an unmeasured shape.
        pre, dec = (dag.nodes[j].times[2] for j in mid.roots)
        cons = replace(
            cons,
            prefill_ns=max(cons.prefill_ns, pre),
            decode_ns=max(cons.decode_ns, dec),
            mask=cons.mask | mid.mask,
            envelope_roots=mid.roots,
        )
    if not (
        opt.prefill_ns <= mid.prefill_ns <= cons.prefill_ns
        and opt.decode_ns <= mid.decode_ns <= cons.decode_ns
        and opt.tokens >= mid.tokens >= cons.tokens
    ):
        raise ValueError(f"nonmonotone workload endpoints at plan {row.id}")
    lanes = dag.missing(opt.mask | mid.mask | cons.mask)
    return Assessment(row, (opt, mid, cons), accepted, tuple(sorted(pending)), lanes)


def _mtp(s: Scenarios, assessment: Assessment, dag: Schedule) -> list[Record]:
    a = assessment.accepted
    if not a.drafts:
        return []
    rows: list[Record] = []
    for i, point in enumerate(assessment.points):
        base = dag.nodes[point.baseline].times[i]
        if not base:
            raise ValueError("missing speculation baseline")

        def tokens_at(p: int, i: int = i) -> Fraction:
            if s.acceptance is None:
                tokens = a.base + Fraction(a.drafts * p, 1000)
            else:
                bound = commits(a.base, a.drafts, a.batch, 0, replace(s.acceptance, low=p, high=p))
                tokens = bound.conservative if i == 2 else bound.expected_low
            return tokens

        def gain(
            p: int,
            point: Point = point,
            base: int = base,
            proposal: Callable[[int], Fraction] = tokens_at,
        ) -> bool:
            return point.decode_ns < base * proposal(p)

        def meets(
            p: int, point: Point = point, proposal: Callable[[int], Fraction] = tokens_at
        ) -> bool:
            return point.fits_capacity and budget(s.physical, point.trial.split, proposal(p)).fits(
                point.prefill_ns, point.decode_ns
            )

        bound = first_true(0, 1000, gain)
        rows.append(
            {
                "tier": TIERS[i],
                "baseline_ns": base,
                "minimum_per_mille": bound,
                "minimum_slo_per_mille": first_true(0, 1000, meets),
                "possible": bound <= 1000,
                "positive_gain": point.decode_ns < base * point.tokens,
                "conditional": bool(i and (dag.nodes[point.baseline].mask | point.mask) & dag.gaps),
            }
        )
    return rows


def rate_switches(point: Point, dag: Schedule) -> list[Record]:
    """Single-lane reversals, holding the remaining conservative services fixed."""
    if not point.fits_capacity:
        return []
    peak, _, tail = dag.clocks
    switches = []
    for k, lane in enumerate(dag.table.lanes):
        if not point.mask & (1 << k):
            continue
        high, low = peak.rates[k], tail.rates[k]
        missing = lane.conservative is None
        latency = lane.source.latency
        if point.fits and not missing:
            continue

        def fits(x: int, k: int = k) -> bool:
            return point.limits.fits(*point.reprice(dag, tail.change(k, x), 1 << k))

        if not fits(high):
            continue
        if latency:
            limit = max(point.limits.prefill, point.limits.decode) + 1 if missing else low
            boundary = first_true(high, limit, lambda x: not fits(x)) - 1
        else:
            boundary = first_true(1 if missing else low, high, fits)
        value: Record = {
            "lane": lane.name,
            "primitive": lane.source.key,
            "threshold": boundary,
            "direction": "at_most_ns" if latency else "at_least_per_s",
            "percent_of_peak": None if latency else ratio(Fraction(100 * boundary, high)),
            "conditional": bool(point.mask & dag.gaps & ~(1 << k)),
            "observed_quantile": lane.conservative,
        }
        switches.append(value)
    return switches


def _joint_recovery(point: Point, dag: Schedule) -> int:
    """Least per-mille movement of all ports from their tails toward the peak."""
    if not point.fits_capacity:
        return 1001
    hard, _, tail = dag.clocks

    def fits(p: int) -> bool:
        rates = tuple(
            (x * (1000 - p) + y * p) // 1000 for x, y in zip(tail.rates, hard.rates, strict=True)
        )
        return point.limits.fits(*point.reprice(dag, Clock.build(rates, hard.end_cube), -1))

    return first_true(0, 1000, fits)


def _cohort(point: Point, dag: Schedule, movement: int) -> list[Record]:
    """A deletion-minimal joint repair at the certified interpolation boundary.

    Each member is necessary with the other selected services fixed. There may
    be other such sets. The measurement queue must preserve this dependency.
    """
    hard, _, tail = dag.clocks
    rates = list(tail.rates)
    for k, (x, y) in enumerate(zip(tail.rates, hard.rates, strict=True)):
        if point.mask & (1 << k):
            rates[k] = (x * (1000 - movement) + y * movement) // 1000

    def fits() -> bool:
        clock = Clock.build(tuple(rates), hard.end_cube)
        return point.limits.fits(*point.reprice(dag, clock, -1))

    if not fits():
        raise ValueError("infeasible joint recovery")
    result = []
    for k, base in enumerate(tail.rates):
        target = rates[k]
        if target == base:
            continue
        rates[k] = base
        if not fits():
            rates[k] = target
            band = dag.table.lanes[k]
            result.append(
                {
                    "lane": band.name,
                    "primitive": band.source.key,
                    "target": target,
                    "observed_quantile": base,
                    "direction": "at_most_ns" if band.source.latency else "at_least_per_s",
                }
            )
    return result


def thresholds(s: Scenarios, assessment: Assessment, dag: Schedule) -> Record:
    point = assessment.points[2]
    if assessment.status == "excluded":
        return {}
    result: Record = {"mtp": _mtp(s, assessment, dag)}
    if not point.fits or assessment.lanes:
        single = rate_switches(point, dag)
        movement = _joint_recovery(point, dag)
        result["single_lane"] = single
        result["joint_recovery_per_mille"] = movement
        if assessment.status == "quantile_sensitive" and not single and 0 < movement <= 1000:
            result["joint_lanes"] = _cohort(point, dag, movement)
    return result
