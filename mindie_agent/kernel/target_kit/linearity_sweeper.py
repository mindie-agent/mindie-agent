# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""2D (context x batch) linearity sweep harness feeding LinearityEnvelopeGate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from mindie_agent.contracts.kernel import LinearityEnvelopeGate, LinearityPoint
from mindie_agent.kernel.evaluate import MIN_LINEARITY_NEIGHBOR_RATIO, evaluate_linearity


@dataclass(frozen=True, slots=True)
class LinearitySweepSummary:
    gate: LinearityEnvelopeGate
    points: tuple[LinearityPoint, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "gate": asdict(self.gate),
            "points": [asdict(p) for p in self.points],
        }


def build_2d_grid(
    contexts: Sequence[int],
    batches: Sequence[int],
    *,
    boundary_neighbors: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[int, int], ...]:
    """Build a deterministic deduplicated 2D (context, batch) coordinate grid including tile/switch boundaries."""
    if not contexts or not batches:
        raise ValueError("nonempty contexts and batches required")
    coords: set[tuple[int, int]] = set()
    for ctx in contexts:
        for bs in batches:
            if type(ctx) is not int or ctx < 0 or type(bs) is not int or bs < 1:
                raise ValueError(f"invalid (context, batch) grid point: ({ctx!r}, {bs!r})")
            coords.add((ctx, bs))
    for ctx, bs in boundary_neighbors:
        if type(ctx) is not int or ctx < 0 or type(bs) is not int or bs < 1:
            raise ValueError(f"invalid boundary neighbor point: ({ctx!r}, {bs!r})")
        coords.add((ctx, bs))
    return tuple(sorted(coords))


def run_linearity_sweep(
    grid: Sequence[tuple[int, int]],
    measure_fn: Callable[[int, int], LinearityPoint],
    *,
    min_neighbor_ratio: float = MIN_LINEARITY_NEIGHBOR_RATIO,
) -> LinearitySweepSummary:
    """Measure every (context, batch) point and evaluate the 2D linearity envelope gate."""
    points = tuple(measure_fn(ctx, bs) for ctx, bs in grid)
    gate = evaluate_linearity(points, min_neighbor_ratio=min_neighbor_ratio)
    return LinearitySweepSummary(gate=gate, points=points)
