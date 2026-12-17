# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact binomial factorial-moment bounds for routing and prefix acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import ceil, perm
from typing import Literal

from .graph import Record

Tier = Literal["optimistic", "median", "conservative"]
TIERS: tuple[Tier, ...] = ("optimistic", "median", "conservative")


def ratio(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


@dataclass(frozen=True, slots=True)
class BinomialBound:
    trials: int
    probability: Fraction
    risk: Fraction
    upper: int
    order: int

    def report(self) -> Record:
        return {
            "trials": self.trials,
            "probability": ratio(self.probability),
            "risk": ratio(self.risk),
            "upper": self.upper,
            "order": self.order,
        }


def _order(n: int, p: Fraction, k: int) -> int:
    # For X >= k, E[(X)_m] / (k)_m bounds the tail. The ratio of
    # consecutive bounds is (n-m)*p/(k-m). Capping m only weakens the bound.
    if k > n:
        return 0
    a, b = p.as_integer_ratio()
    if a == b or k * b <= n * a:
        return 0
    return min(256, k, (k * b - n * a + b - a - 1) // (b - a))


@lru_cache(maxsize=8192, typed=True)
def binomial_upper(n: int, p: Fraction, risk: Fraction) -> BinomialBound:
    """Return u with Pr[X > u] <= risk for n independent Bernoulli(p) trials.

    The factorial moment test also holds for independent probabilities <= p.
    A zero order denotes the deterministic cap. No logarithm or real-valued
    special function is needed, even for a million routed jobs.
    """
    if (
        type(n) is not int
        or n < 0
        or type(p) not in (int, Fraction)
        or not 0 <= p <= 1
        or type(risk) is not Fraction
        or not 0 < risk < 1
    ):
        raise ValueError("invalid binomial trials, probability or risk")
    a, b = p.as_integer_ratio()
    r, s = risk.as_integer_ratio()
    lo, hi = -1, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        k = mid + 1
        m = _order(n, p, k)
        if m and perm(n, m) * a**m * s <= perm(k, m) * b**m * r:
            hi = mid
        else:
            lo = mid
    # The confidence bound can be below the mean for rare failures.
    # Widen it to include the central scenario without changing its guarantee.
    hi = max(hi, ceil(n * p))
    return BinomialBound(n, p, risk, hi, _order(n, p, hi + 1))


@dataclass(frozen=True, slots=True)
class RoutingLaw:
    """A hot component mixed with uniform cold traffic, per assignment."""

    hot_per_mille: int
    risk: Fraction
    waves: int
    tier: Tier

    def __post_init__(self) -> None:
        if (
            type(self.hot_per_mille) is not int
            or not 0 <= self.hot_per_mille <= 1000
            or type(self.risk) is not Fraction
            or not 0 < self.risk < 1
            or type(self.waves) is not int
            or self.waves < 1
            or self.tier not in TIERS
        ):
            raise ValueError("invalid routing law")


@dataclass(frozen=True, slots=True)
class RankTail:
    jobs: int
    ep: int
    replicas: int
    eplb: bool
    hot_per_mille: int
    events: int
    banks: int
    chunks: int
    cap: BinomialBound

    def peak(self, tier: Tier) -> int:
        if tier == "optimistic":
            return (self.jobs + self.ep - 1) // self.ep
        if tier == "median":
            return ceil(self.jobs * self.cap.probability)
        return self.cap.upper

    def report(self) -> Record:
        return {
            "jobs": self.jobs,
            "ep": self.ep,
            "replicas": self.replicas,
            "eplb": self.eplb,
            "hot_per_mille": self.hot_per_mille,
            "events": self.events,
            "banks": self.banks,
            "chunks": self.chunks,
            "peak_hits": [self.peak(t) for t in TIERS],
            "bound": self.cap.report(),
        }


@lru_cache(maxsize=8192, typed=True)
def rank_tail(
    jobs: int, ep: int, copies: int, eplb: bool, law: RoutingLaw, banks: int = 1, chunks: int = 1
) -> RankTail:
    if type(eplb) is not bool or any(
        type(x) is not int or x <= 0 for x in (jobs, ep, copies, banks, chunks)
    ):
        raise ValueError("nonempty routing domain required")
    # Extra replicas cannot create another physical rank. EPLB redistributes
    # the cold component to equalize residual rank capacity, when possible.
    replicas = min(copies, ep)
    hot = Fraction(law.hot_per_mille, 1000)
    mass = max(Fraction(1, ep), hot / replicas) if eplb else hot / replicas + (1 - hot) / ep
    events = law.waves * banks * chunks * ep
    cap = binomial_upper(jobs, mass, law.risk / events)
    return RankTail(jobs, ep, replicas, eplb, law.hot_per_mille, events, banks, chunks, cap)


def expected_drafts(drafts: int, p: Fraction) -> Fraction:
    """A rejected position stops the sequence, so position j needs j successes."""
    if p == 1:
        return Fraction(drafts)
    return p * (1 - p**drafts) / (1 - p)


@dataclass(frozen=True, slots=True)
class Acceptance:
    low: int
    high: int
    risk: Fraction

    def __post_init__(self) -> None:
        if (
            type(self.low) is not int
            or type(self.high) is not int
            or not 0 <= self.low <= self.high <= 1000
            or type(self.risk) is not Fraction
            or not 0 < self.risk < 1
        ):
            raise ValueError("invalid acceptance interval or risk")


@dataclass(frozen=True, slots=True)
class Commits:
    base: int
    drafts: int
    batch: int
    expected_low: Fraction
    expected_high: Fraction
    optimistic: Fraction
    median: Fraction
    conservative: Fraction
    failures: tuple[BinomialBound, ...]

    @property
    def points(self) -> tuple[Fraction, Fraction, Fraction]:
        return self.optimistic, self.median, self.conservative

    def report(self) -> Record:
        return {
            "base": self.base,
            "drafts": self.drafts,
            "batch": self.batch,
            "expected": [ratio(self.expected_low), ratio(self.expected_high)],
            "tokens_per_request": [ratio(x) for x in self.points],
            "failed_prefixes": [f.report() for f in self.failures],
        }


@lru_cache(maxsize=4096, typed=True)
def commits(base: int, drafts: int, batch: int, fixed: int, law: Acceptance | None) -> Commits:
    if (
        any(type(x) is not int for x in (base, batch, drafts, fixed))
        or min(base, batch) < 1
        or drafts < 0
        or not 0 <= fixed <= 1000
    ):
        raise ValueError("invalid draft geometry or fixed acceptance")
    if law is None or not drafts:
        point = base + Fraction(drafts * fixed, 1000)
        return Commits(base, drafts, batch, point, point, point, point, point, ())
    low, high = Fraction(law.low, 1000), Fraction(law.high, 1000)
    # Requests are independent. The nested failure events *within* a
    # request need no independence assumption for the union bound.
    failures = tuple(
        binomial_upper(batch, 1 - low**j, law.risk / drafts) for j in range(1, drafts + 1)
    )
    return Commits(
        base,
        drafts,
        batch,
        base + expected_drafts(drafts, low),
        base + expected_drafts(drafts, high),
        Fraction(base + (drafts if law.high else 0)),
        base + expected_drafts(drafts, (low + high) / 2),
        base + Fraction(sum(batch - f.upper for f in failures), batch),
        failures,
    )
