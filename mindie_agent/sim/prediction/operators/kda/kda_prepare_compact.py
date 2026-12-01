# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded owner runs for the selected KDA Prepare phase program.

[Role] Compress repeated source phases while retaining owner-local nominal time.
[Invariants] The shared Engine computes finite isolated nominal schedules.
  Cached values depend only on geometry, physical rates and ownership.
  Main execution retains physical work, per-unit shares and the global gate
  barrier. External contention is coupled fluid progress, not discrete replay.
[Timeouts & Locks] Bounded 64-entry scalar cache; nominal execution is lazy.
[Side-Effect Policy] No observations, file I/O, hardware or persistent state.
"""
import math
from collections import OrderedDict
from typing import Literal

from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.operators.vector.mixed_core import placement
from mindie_agent.sim.prediction.program import KernelProgram, Stage

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"

_NOMINAL = OrderedDict()
_DMA_ROLES = ("mte2", "mte2_aic", "mte2_aiv", "mte3", "fixpipe")


def can_compact(context) -> bool:
    """Allow fluid owner-run folding only when shared HBM cannot saturate."""
    hbm_name = context.resource_names.get("hbm")
    if not hbm_name:
        return True
    hbm_rate = float(context.rates.get(hbm_name, 0.0))
    if hbm_rate <= 0.0:
        return False
    for mode_key, target in context.service_modes.items():
        if mode_key in (hbm_name, "hbm"):
            return False
        if isinstance(target, (tuple, list)) and target and target[0] in (hbm_name, "hbm"):
            return False
    die_dma_rate = sum(
        float(context.rates.get(context.resource_names[role], 0.0))
        for role in _DMA_ROLES
        if role in context.resource_names
    )
    return die_dma_rate <= hbm_rate


def signature(context):
    return (context.core_count, *(tuple(sorted(value.items())) for value in (
        context.resource_names, context.rates, context.resource_units,
        context.compute_peaks, context.service_modes)))


def owner_placement(context, core, lanes):
    groups = [placement(context, core, lane) for lane in lanes]
    resources = set().union(*(group.keys() for group in groups))
    result = []
    for resource in sorted(resources):
        union = sorted(set().union(*(set(group.get(resource, ())) for group in groups)))
        result.append((resource, tuple(tuple(union.index(unit) for unit in
                           group.get(resource, ())) for group in groups)))
    return tuple(result)


def nominal(key, program, context):
    if key not in _NOMINAL:
        units = {name: context.resource_units[role]
                 for role, name in context.resource_names.items()}
        engine = Engine(tuple(Resource(name, rate, units=units[name])
                              for name, rate in context.rates.items()
                              if name in units))
        ready = engine.submit("ready")
        end = program.start(engine, "nominal", ready)
        engine.advance(until=(end,))
        _NOMINAL[key] = engine.now
        if len(_NOMINAL) > 64:
            _NOMINAL.popitem(last=False)
    _NOMINAL.move_to_end(key)
    return _NOMINAL[key]


def ledger(program):
    """Enumerate one finite template, retaining each physical unit's share."""
    work, shares, unplaced = {}, {}, set()

    def collect(stages):
        for stage in stages:
            for resource, amount in stage.work.items():
                work[resource] = work.get(resource, 0) + amount
                units = stage.placement.get(resource, ())
                if not units:
                    unplaced.add(resource)
                else:
                    for unit in units:
                        key = resource, unit
                        shares[key] = shares.get(key, 0) + amount / len(units)
            if stage.program is not None:
                child = stage.program
                if isinstance(child, KernelProgram):
                    collect(child.stages)
                else:
                    raise ValueError("kda_prepare_compact_template_must_be_finite")

    collect(program.stages)
    owned = {}
    for resource in work:
        values = [(unit, amount) for (name, unit), amount in shares.items()
                  if name == resource and amount]
        if not values:
            continue
        if resource in unplaced or not all(
                math.isclose(amount, values[0][1], rel_tol=1e-12)
                for _, amount in values):
            raise ValueError("kda_prepare_compact_requires_uniform_owner_partition")
        owned[resource] = tuple(sorted(unit for unit, _ in values))
    return work, owned


def owner_run(name, work, owned, elapsed):
    return KernelProgram((Stage(
        name, work, placement=owned, coupled=True,
        caps={key: amount / elapsed for key, amount in work.items() if amount}
        if elapsed else {}),))


def _has_competing_work(engine: Engine) -> bool:
    if engine.allocations:
        return True
    return any(
        bool(task.remaining) or bool(task.acquire) or bool(task.free)
        for task in engine._tasks.values()
    )


class _GuardedCompactProgram:
    """Use fluid owner-runs only when the Engine has no competing resource work."""

    def __init__(self, compact_builder, literal_builder):
        self._compact_builder = compact_builder
        self._literal_builder = literal_builder

    def start(self, engine, name, ready, *, owner=""):
        complete = engine.future(f"{name}:compact_guard_complete")

        def launch(_event):
            chosen = (
                self._literal_builder()
                if _has_competing_work(engine)
                else self._compact_builder()
            )
            end = chosen.start(engine, name, ready, owner=owner)
            engine.on_complete(end, lambda _done: engine.resolve(complete))

        engine.submit(
            f"{name}:compact_guard",
            after=(ready,),
            on_complete=launch,
            owner=owner,
            native_hook=True,
        )
        return complete


def guarded_program(compact_builder, literal_builder):
    """Select compact owner-runs only when isolated on the Engine."""
    return _GuardedCompactProgram(compact_builder, literal_builder)
