# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Common feature projections, marginal constraints and the four-cost Pareto order."""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from functools import lru_cache
from typing import cast

from .decision import Plan
from .domain import Choice, Mesh, mechanisms

Cost = tuple[int, int, int, Fraction]
Atom = int | str | bool
Sets = dict[str, set[Atom]]


@lru_cache(maxsize=4096)
def dimensions(prefill: Mesh, decode: Mesh) -> Choice:
    return {
        side + "." + key: value
        for side, m in (("prefill", prefill), ("decode", decode))
        for key, value in (
            ("tp", m.tp),
            ("dp", m.dp),
            ("pp", m.pp),
            ("pcp", m.pcp),
            ("dcp", m.dcp),
            ("ep", m.ep),
            ("etp", m.etp),
        )
    }


def axes(row: Plan) -> Choice:
    return (
        row.changes
        | mechanisms(row.features)
        | row.projections
        | dimensions(row.mesh.prefill, row.mesh.decode)
    )


def frontier(prices: Iterable[Cost]) -> list[Cost]:
    # Each preceding point has no larger HBM. Unique prices only, IDs stay grouped.
    front: list[Cost] = []
    for point in sorted(prices):
        if not any(
            x[0] <= point[0] and x[1] <= point[1] and x[2] <= point[2] and x[3] <= point[3]
            for x in front
        ):
            front.append(point)
    return front


def marginals(
    full_sets: Sets, live_sets: Sets
) -> tuple[Choice, dict[str, int], dict[str, list[Atom]]]:
    forced: Choice = {}
    minima: dict[str, int] = {}
    alternatives: dict[str, list[Atom]] = {}
    if live_sets:
        for key, full in full_sets.items():
            if len(full) == 1:
                continue
            seen = live_sets[key]
            if len(seen) == 1:
                forced[key] = next(iter(seen))
            if 1 < len(seen) < len(full):
                alternatives[key] = sorted(seen)
            if all(type(x) is int for x in full) and min(cast(set[int], seen)) > min(
                cast(set[int], full)
            ):
                minima[key] = min(cast(set[int], seen))
    return forced, minima, alternatives
