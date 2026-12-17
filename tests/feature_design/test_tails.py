# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent small-state enumerations for the rational tail contracts."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import comb, perm

import pytest
from mindie_agent.feature_design.api import (
    Acceptance,
    RoutingLaw,
    binomial_upper,
    commits,
    rank_tail,
)
from mindie_agent.feature_design.tails import TIERS

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("risk", [Fraction(1, 2), Fraction(1, 100), Fraction(1, 1000)])
@pytest.mark.parametrize(
    "p", [Fraction(0), Fraction(1, 31), Fraction(1, 3), Fraction(23, 25), Fraction(1)]
)
def test_binomial_tail_against_full_mass(p: Fraction, risk: Fraction) -> None:
    for n in range(25):
        b = binomial_upper(n, p, risk)
        tail = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(b.upper + 1, n + 1))
        assert tail <= risk and n * p <= b.upper <= n
        if b.upper < n:
            assert 1 <= b.order <= b.upper + 1
            assert perm(n, b.order) * p**b.order <= perm(b.upper + 1, b.order) * risk
        else:
            assert b.order == 0
        # Exhaustively minimize over admissible thresholds and all moment orders.
        optimal = min(
            [n]
            + [
                u
                for u in range(n)
                if u >= n * p
                and any(perm(n, m) * p**m <= perm(u + 1, m) * risk for m in range(1, u + 2))
            ]
        )
        assert b.upper == optimal


def test_million_assignments_have_no_float_roundoff() -> None:
    n = 10**6
    p = Fraction(17, 4096)
    bounds = [binomial_upper(n, p, Fraction(1, 10**q)) for q in (1, 3, 6, 15, 30)]
    assert [b.upper for b in bounds] == sorted(b.upper for b in bounds)
    for b in bounds:
        assert 0 < b.order <= 256 and b.upper < 2 * n * p
        assert perm(n, b.order) * p**b.order <= perm(b.upper + 1, b.order) * b.risk


def test_hotspot_distribution_and_union_over_ranks_banks_and_launches() -> None:
    law = RoutingLaw(240, Fraction(1, 1000), 78, "conservative")
    replicas = [rank_tail(8192, 32, c, False, law, 2, 5) for c in (1, 2, 4, 8)]
    balanced = rank_tail(8192, 32, 8, True, law, 2, 5)
    assert balanced.cap.probability == Fraction(1, 32)
    for x in replicas:
        assert x.cap.probability == Fraction(240, 1000 * x.replicas) + Fraction(760, 32000)
        assert x.events == 78 * 2 * 5 * 32
        assert x.cap.risk * x.events == law.risk
        assert x.peak("optimistic") == 256 <= x.peak("median") <= x.cap.upper <= x.jobs
    assert all(
        x.cap.upper > y.cap.upper for x, y in zip(replicas, [*replicas[1:], balanced], strict=True)
    )
    assert rank_tail(8192, 32, 64, False, law).replicas == 32


@pytest.mark.parametrize("eplb", [False, True])
def test_multinomial_joint_peak_including_the_deterministic_cap(eplb: bool) -> None:
    law = RoutingLaw(100, Fraction(1, 5), 1, "conservative")
    peak = rank_tail(7, 3, 1, eplb, law)
    probs = [peak.cap.probability] + [(1 - peak.cap.probability) / 2] * 2
    total = Fraction(0)
    for pattern in product(range(3), repeat=7):
        if max(pattern.count(i) for i in range(3)) > peak.cap.upper:
            weight = Fraction(1)
            for rank in pattern:
                weight *= probs[rank]
            total += weight
    assert total <= law.risk
    one = rank_tail(7, 1, 1, eplb, law)
    assert [one.peak(x) for x in TIERS] == [7, 7, 7]


def test_stopping_acceptance_bounds_and_nested_prefixes() -> None:
    law = Acceptance(750, 950, Fraction(1, 100))
    c = commits(1, 3, 2048, 0, law)
    assert c.expected_low == sum(Fraction(3, 4) ** i for i in range(4))
    assert c.expected_high == sum(Fraction(19, 20) ** i for i in range(4))
    assert c.median == sum(Fraction(17, 20) ** i for i in range(4))
    assert c.optimistic == 4 and 1 < c.conservative < c.expected_low
    assert c.conservative == 1 + Fraction(sum(c.batch - b.upper for b in c.failures), c.batch)
    assert sum(b.risk for b in c.failures) == law.risk
    for i, b in enumerate(c.failures, 1):
        assert b.probability == 1 - Fraction(3, 4) ** i
    assert commits(1, 3, 4, 750, None).points == (Fraction(13, 4),) * 3
    for p in (0, 1000):
        bound = commits(1, 3, 1, 0, Acceptance(p, p, law.risk))
        assert bound.points == (Fraction(1 + 3 * (p // 1000)),) * 3


def test_submitted_token_lower_bound_against_enumerated_batch() -> None:
    law = Acceptance(980, 990, Fraction(1, 5))
    c = commits(1, 2, 5, 0, law)
    p = Fraction(49, 50)
    prob = [1 - p, p * (1 - p), p * p]
    total = Fraction(0)
    for accepted in product(range(3), repeat=5):
        if 5 + sum(accepted) < c.conservative * 5:
            weight = Fraction(1)
            for length in accepted:
                weight *= prob[length]
            total += weight
    assert 0 < total <= law.risk and c.conservative > 1


def test_invalid_risks_and_indices_fail_closed() -> None:
    for r in (Fraction(0), Fraction(-1, 100), Fraction(1)):
        with pytest.raises(ValueError, match="risk"):
            binomial_upper(1, Fraction(1, 2), r)
        with pytest.raises(ValueError, match="acceptance"):
            Acceptance(0, 1000, r)
    with pytest.raises(ValueError, match="routing"):
        RoutingLaw(1001, Fraction(1, 2), 1, "median")
    with pytest.raises(ValueError, match="domain"):
        rank_tail(2, 1, 0, False, RoutingLaw(0, Fraction(1, 2), 1, "median"))
    with pytest.raises(ValueError, match="draft"):
        commits(1, 2, 0, 0, None)
