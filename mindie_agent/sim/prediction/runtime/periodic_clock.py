# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact clock and service-counter advancement for the periodic replay engine.

[Role] Apply repeated binary64 updates without multiplication drift.
[Invariants] Preserve per-step rounding and the first representable positive time step.
[Timeouts & Locks] Pure arithmetic on bounded cycle counts.
[Side-Effect Policy] Return new values without publishing candidate counter changes.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

_BINARY64_EXACT_INT_LIMIT = 1 << 53
_BINARY64_DYADIC_DEN_LIMIT = 1 << 500


def _advance_periodic_clock_single_step(now: float, dt: float, cycles: int) -> float:
    """Exact binary64 repeated addition ``now + dt`` (with nextafter on underflow) in O(log cycles)."""
    if dt <= 0.0 or cycles <= 0:
        return now
    rem = int(cycles)
    while rem > 0:
        if now == 0.0:
            now = dt
            rem -= 1
            continue
        _, exp = math.frexp(now)
        next_binade = math.ldexp(1.0, exp)
        one = now + dt
        if one == now:
            one = math.nextafter(now, math.inf)
        if one >= next_binade or rem == 1:
            now = one
            rem -= 1
            continue
        two = one + dt
        if two == one:
            two = math.nextafter(one, math.inf)
        d1 = one - now
        d2 = two - one
        if d1 <= 0.0 or d1 != d2 or two >= next_binade:
            now = one
            rem -= 1
            continue
        jump = min(rem, int((next_binade - now) // d1))
        while jump > 1 and now + jump * d1 >= next_binade:
            jump -= 1
        if jump <= 1:
            now = one
            rem -= 1
        else:
            now = now + jump * d1
            rem -= jump
    return now


def _advance_periodic_clock_exact(now: float, steps: tuple[float, ...], cycles: int) -> float:
    """Bit-exact periodic clock advance avoiding O(cycles) loops for large skip counts."""
    if cycles <= 0 or not steps:
        return now
    if all(dt >= 0.0 and math.isfinite(dt) for dt in steps) and now >= 0.0 and math.isfinite(now):
        now_num, now_den = now.as_integer_ratio()
        ratios = [dt.as_integer_ratio() for dt in steps]
        max_den = max(now_den, *(den for _, den in ratios))
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_now = now_num * (max_den // now_den)
            i_sum = sum(num * (max_den // den) for num, den in ratios)
            i_end = i_now + i_sum * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
        if len(steps) == 1:
            return _advance_periodic_clock_single_step(now, steps[0], cycles)
    from ..engine_periodic.frontier import _advance_periodic_clock
    return _advance_periodic_clock(now, steps, cycles)


def _add_binary64_repeated(acc: float, step: float, cycles: int) -> float:
    """Exact binary64 sequential addition ``for _ in range(cycles): acc += step`` in O(log cycles)."""
    if step == 0.0 or cycles <= 0:
        return acc
    if not (math.isfinite(acc) and math.isfinite(step)):
        return acc + step * cycles
    if acc >= 0.0 and step > 0.0:
        acc_num, acc_den = acc.as_integer_ratio()
        step_num, step_den = step.as_integer_ratio()
        max_den = acc_den if acc_den >= step_den else step_den
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_end = acc_num * (max_den // acc_den) + step_num * (max_den // step_den) * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
        rem = int(cycles)
        while rem > 0:
            if acc == 0.0:
                acc = step
                rem -= 1
                continue
            _, exp = math.frexp(acc)
            next_binade = math.ldexp(1.0, exp)
            one = acc + step
            if one == acc:
                return acc
            if one >= next_binade or rem == 1:
                acc = one
                rem -= 1
                continue
            two = one + step
            d1 = one - acc
            d2 = two - one
            if d1 <= 0.0 or d1 != d2 or two >= next_binade:
                acc = one
                rem -= 1
                continue
            jump = min(rem, int((next_binade - acc) // d1))
            while jump > 1 and acc + jump * d1 >= next_binade:
                jump -= 1
            if jump <= 1:
                acc = one
                rem -= 1
            else:
                acc = acc + jump * d1
                rem -= jump
        return acc
    for _ in range(cycles):
        acc += step
    return acc


def _add_binary64_step_sequence(acc: float, steps: tuple[float, ...], cycles: int) -> float:
    """Exact binary64 sequential addition of ``steps`` repeated ``cycles`` times."""
    if cycles <= 0 or not steps:
        return acc
    if len(steps) == 1:
        return _add_binary64_repeated(acc, steps[0], cycles)
    if acc >= 0.0 and math.isfinite(acc) and all(v >= 0.0 and math.isfinite(v) for v in steps):
        acc_num, acc_den = acc.as_integer_ratio()
        ratios = [v.as_integer_ratio() for v in steps]
        max_den = max(acc_den, *(den for _, den in ratios))
        if max_den <= _BINARY64_DYADIC_DEN_LIMIT:
            i_acc = acc_num * (max_den // acc_den)
            i_sum = sum(num * (max_den // den) for num, den in ratios)
            i_end = i_acc + i_sum * cycles
            if i_end <= _BINARY64_EXACT_INT_LIMIT:
                return i_end / max_den
    for _ in range(cycles):
        for v in steps:
            acc += v
    return acc


def _max_cycles_within_stop(now: float, steps: tuple[float, ...], period: float, max_cycles: int, stop_at: float) -> int:
    """Largest ``c in 0..max_cycles`` whose exact binary64 clock advance stays ``<= stop_at``."""
    if max_cycles <= 0 or stop_at <= now:
        return 0
    if math.isinf(stop_at):
        return max_cycles

    def _clock_after(c: int) -> float:
        return _advance_periodic_clock_exact(now, steps, c) if steps else _add_binary64_repeated(now, period, c)

    if _clock_after(max_cycles) <= stop_at:
        return max_cycles
    lo, hi = 0, max_cycles
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _clock_after(mid) <= stop_at:
            lo = mid
        else:
            hi = mid - 1
    return lo


def advance_counters(
    current: Mapping[str, float], delta: Mapping[str, float], steps: Mapping[str, tuple[float, ...]],
    cycles: int, *, installed_only: bool,
) -> dict[str, float]:
    """Calculate the candidate update without mutating live counters before the L2 commit."""
    updated: dict[str, float] = {}
    for key, increment in delta.items():
        if key in current:
            base = current[key]
        elif installed_only:
            continue
        else:
            base = 0.0
        updated[key] = (
            _add_binary64_step_sequence(base, steps[key], cycles)
            if key in steps else _add_binary64_repeated(base, float(increment), cycles)
        )
    return updated
