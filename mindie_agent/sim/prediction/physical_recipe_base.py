# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared finite-stage lowering for the five physical mechanism classes.

[Role] Partition an operator's declared resource demand into named physical
  phases and bounded tile pipelines without changing its total work.
[Invariants] Every phase consumes only the resources assigned to it; the sum of
  issued stage work equals the declared plan work per physical resource. A tile
  is a finite occurrence, never a steady-state throughput claim.
[Timeouts & Locks] Bounded phase/tile counts, no I/O or locks.
[Side-Effect Policy] Returns immutable programs and submits only through the
  caller's Engine.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Never, Protocol, TypeVar, runtime_checkable

from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec, Work

from .mechanism import Geometry, OperatorPlan
from .program.binding import RecipeContext
from .program.pipeline import PipelineProgram
from .program.stages import KernelProgram, Program, Stage

MAX_TILES = 64
MIN_TILE_BYTES = 4096
DEFAULT_PIPELINE_SLOTS = 2
IO_HBM_CATEGORY = "hbm"
_NO_PHASE_DEPENDENCIES: tuple[()] = ()


@dataclass(frozen=True)
class Phase:
    name: str
    weights: Mapping[str, float]
    after: tuple[str, ...] = _NO_PHASE_DEPENDENCIES


def _fraction(value: float, total: float) -> float:
    return 0.0 if total <= 0.0 else float(value) / float(total)


def work_from_op(op: OpSpec) -> Work:
    """Recover the declared physical work without re-pricing the operator."""
    return Work.from_op(op)


#: Canonical phase category for each declared physical resource role.  Both
#: split MTE2 read pipes belong to one ``mte2`` phase category because they
#: serve the same operand-fetch phases, but each pipe conserves its own work.
CATEGORY_BY_ROLE = MappingProxyType({
    "hbm": "hbm",
    "cube": "cube",
    "vector": "vector",
    "mte2": "mte2",
    "mte2_aic": "mte2",
    "mte2_aiv": "mte2",
    "mte3": "mte3",
    "link": "link",
    "mte1": "mte1",
    "mte1_l0a": "mte1",
    "mte1_l0b": "mte1",
    "fixpipe": "fixpipe",
})


_TOPOLOGY_LINK_TOKENS = frozenset({"link", "port", "switch", "ub_inj"})


def _category(role: str) -> str | None:
    """One canonical phase category per physical resource, or ``None``."""
    if role in CATEGORY_BY_ROLE:
        return CATEGORY_BY_ROLE[role]
    for prefix, category in (("memory@", "hbm"), ("matrix@", "cube"),
                             ("mte2", "mte2"), ("mte3", "mte3"),
                             ("vector", "vector"), ("link", "link"),
                             ("mte1", "mte1"), ("fixpipe", "fixpipe")):
        if role.startswith(prefix):
            return category
    # Topology-owned link resources carry a namespace and endpoint identity
    # (``<scope>:link:...``, ``port:...``, ``switch:...``, ``ub_inj:...``);
    # their category is the topology link token, not the caller's namespace.
    tokens = role.split(":")
    if any(tok in _TOPOLOGY_LINK_TOKENS for tok in tokens):
        return "link"
    return None


@runtime_checkable
class _OperatorFamily(Protocol):
    @property
    def family(self) -> str: ...


@runtime_checkable
class _OperatorRecipe(Protocol):
    @property
    def recipe(self) -> str: ...


@runtime_checkable
class _HbmTraffic(Protocol):
    @property
    def hbm_bytes(self) -> float: ...


@runtime_checkable
class _Mte2Traffic(Protocol):
    @property
    def mte2_bytes(self) -> float: ...


@runtime_checkable
class _Mte3Traffic(Protocol):
    @property
    def mte3_bytes(self) -> float: ...


def _unmodeled(context: RecipeContext, reason: str, name: str) -> Never:
    op = context.op
    family = str(op.family) if isinstance(op, (OpSpec, _OperatorFamily)) else ""
    recipe = str(op.recipe) if isinstance(op, (OpSpec, _OperatorRecipe)) else ""
    raise ModelingError(
        f"unmodeled_operator_mechanism:{family}:{recipe}:{reason}:{name}")


def _resource_categories(context: RecipeContext) -> dict[str, str]:
    """Map every nonzero declared resource to exactly one phase category."""
    by_name: dict[str, str] = {}
    for role, name in dict(context.resource_names).items():
        category = _category(str(role))
        previous = by_name.get(str(name))
        if category is None:
            continue
        if previous is not None and previous != category:
            _unmodeled(context, "resource_category_conflict", str(name))
        by_name[str(name)] = category
    result: dict[str, str] = {}
    for name, value in dict(context.work).items():
        if float(value) <= 0.0:
            continue
        key = str(name)
        if key.startswith("host") or key.startswith("scheduler@"):
            # Host submission latency is not a device pipe and is owned by the
            # Engine's submission boundary, not by a device phase.
            continue
        category = by_name.get(key) or _category(key)
        if category is None:
            _unmodeled(context, "uncategorized_resource", key)
        result[key] = category
    return result


def _phase_amounts(context: RecipeContext, phases: Sequence[Phase]) -> list[dict[str, float]]:
    """Allocate each physical resource independently across declared phases.

    ``W[s, r] = W[r] * alpha[s, c(r)] / sum_j alpha[j, c(r)]``.  The per-name
    loop is deliberately outside the phase loop: two directed links or two
    split read pipes keep their own work, so congestion and conservation are
    per physical resource rather than an equal share of a category total.
    """
    categories = _resource_categories(context)
    result: list[dict[str, float]] = [{} for _phase in phases]
    for name, category in categories.items():
        total = float(context.work[name])
        if total <= 0.0:
            continue
        weights = [max(0.0, float(phase.weights.get(category, 0.0)))
                   for phase in phases]
        denominator = math.fsum(weights)
        if denominator <= 0.0:
            _unmodeled(context, "resource_without_consuming_phase", name)
        positive = [index for index, weight in enumerate(weights)
                    if weight > 0.0]
        last = positive[-1]
        allocated = 0.0
        for index, weight in enumerate(weights):
            if index == last:
                amount = total - allocated
            elif weight <= 0.0:
                amount = 0.0
            else:
                amount = total * weight / denominator
            allocated += amount
            if amount > 0.0:
                result[index][name] = result[index].get(name, 0.0) + amount
    return result


def _phase_caps(
    context: RecipeContext,
    amounts: Sequence[Mapping[str, float]],
    *,
    pipelined: bool = False,
    tile_index: int | None = None,
    tile_count: int = 1,
) -> list[dict[str, float]]:
    """Bind sustainable Stage.caps without inflating declared physical Work."""
    service_caps = context.service_caps
    if not service_caps:
        return [{} for _ in amounts]
    totals: dict[str, float] = {}
    phase_indices: dict[str, list[int]] = {}
    for idx, amount in enumerate(amounts):
        for name, value in amount.items():
            if value > 0.0 and name in service_caps:
                totals[name] = totals.get(name, 0.0) + float(value)
                phase_indices.setdefault(name, []).append(idx)
    result: list[dict[str, float]] = []
    for idx, amount in enumerate(amounts):
        share: dict[str, float] | None = None
        if pipelined:
            share = {}
            for name, value in amount.items():
                if value <= 0.0 or name not in service_caps:
                    continue
                idxs = phase_indices.get(name, ())
                if len(idxs) <= 1 or totals.get(name, 0.0) <= 0.0:
                    continue
                # PipelineProgram serializes same-name stages across tiles.
                # Tile 0's earliest phase and tile (count-1)'s latest phase run
                # solo on this resource, while interior tiles overlap at exact C.
                if tile_index == 0 and idx == idxs[0]:
                    continue
                if tile_index is not None and tile_index == tile_count - 1 and idx == idxs[-1]:
                    continue
                share[name] = float(value) / totals[name]
        result.append(context.stage_caps_for(amount, share=share))
    return result


def phased_program(context: RecipeContext, phases: Sequence[Phase], *,
                   minimum_ms: float | None = None) -> KernelProgram:
    """Lower named phases with explicit dependencies and conserved work."""
    if not phases:
        return KernelProgram((Stage("empty", keep_empty=True),),
                             minimum_ms=(context.minimum_ms
                                         if minimum_ms is None else minimum_ms))
    amounts = _phase_amounts(context, phases)
    phase_caps = _phase_caps(context, amounts, pipelined=False)
    stages = []
    for phase, amount, caps in zip(phases, amounts, phase_caps, strict=True):
        work = {name: value for name, value in amount.items()
                if value > 0.0}
        stages.append(Stage(phase.name, work, after=phase.after,
                            caps=caps, keep_empty=True))
    return KernelProgram(tuple(stages),
                         minimum_ms=(context.minimum_ms
                                     if minimum_ms is None else minimum_ms))


def _tile_count(context: RecipeContext, *, cap: int = MAX_TILES) -> int:
    op = context.op
    effective_aiv = int(context.effective_aiv_cores or 0)
    units = effective_aiv or int(context.resource_units.get(
        "vector", max(1, context.core_count)))
    bytes_to_cover = max(float(op.mte2_bytes or 0.0) if isinstance(op, (OpSpec, _Mte2Traffic)) else 0.0,
                         float(op.hbm_bytes or 0.0) if isinstance(op, (OpSpec, _HbmTraffic)) else 0.0)
    needed = max(1, int(math.ceil(bytes_to_cover / MIN_TILE_BYTES)))
    return max(1, min(cap, units, needed))


def tiled_phased_program(context: RecipeContext, phases: Sequence[Phase], *,
                         slots: int = DEFAULT_PIPELINE_SLOTS, cap: int = MAX_TILES) -> KernelProgram:
    """Run the same phase DAG as a bounded finite tile pipeline."""
    count = _tile_count(context, cap=cap)
    if count <= 1:
        setup_ms = float(context.setup_ms or 0.0)
        body = phased_program(context, phases, minimum_ms=0.0 if setup_ms > 0.0 else None)
        if setup_ms > 0.0:
            return KernelProgram(
                (Stage("setup", latency=setup_ms),
                 Stage("tiles", after=("setup",), program=Slot.of(body))),
                minimum_ms=context.minimum_ms,
            )
        return body
    amounts = _phase_amounts(context, phases)
    eff_slots = max(1, int(slots))
    pipelined = eff_slots > 1
    head_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=0, tile_count=count)
    mid_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=1, tile_count=count)
    tail_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=count - 1, tile_count=count)

    def tile(index: int) -> list[Stage]:
        tile_caps = head_caps if index == 0 else (tail_caps if index == count - 1 else mid_caps)
        stages = []
        for phase, amount, caps in zip(phases, amounts, tile_caps, strict=True):
            start = float(index) / count
            end = float(index + 1) / count
            work = {name: value * (end - start)
                    for name, value in amount.items()
                    if value > 0.0}
            stages.append(Stage(phase.name, work, after=phase.after,
                                caps=caps, keep_empty=True))
        return stages

    pipeline = PipelineProgram(count, eff_slots, tile,
                               minimum_ms=context.minimum_ms)
    return KernelProgram((Stage("setup", latency=context.setup_ms),
                          Stage("tiles", after=("setup",), program=Slot.of(pipeline))),
                         minimum_ms=context.minimum_ms)


def io_weight(context: RecipeContext, category: str) -> float:
    """Fraction of HBM traffic that is a payload read or write."""
    op = context.op
    total = float(op.hbm_bytes or 0.0) if isinstance(op, (OpSpec, _HbmTraffic)) else 0.0
    if total <= 0.0:
        return 1.0
    write = float(op.mte3_bytes or 0.0) if isinstance(op, (OpSpec, _Mte3Traffic)) else 0.0
    if category == IO_HBM_CATEGORY:
        return 1.0
    if category == "hbm_write":
        return min(1.0, max(0.0, write / total))
    return min(1.0, max(0.0, (total - write) / total))


class _PhysicalRecipe(Protocol):
    def lower(self, context: RecipeContext, /) -> Program: ...


def build_plan(recipe: _PhysicalRecipe, op: OpSpec, geometry: Geometry) -> OperatorPlan:
    """Expose the canonical plan before a lowering context exists."""
    del geometry
    work = work_from_op(op)
    return OperatorPlan(work, recipe.lower)


_Mechanism = TypeVar("_Mechanism")


def require_mechanism(value: _Mechanism | None, name: str) -> _Mechanism:
    if value is None:
        raise ModelingError(f"physical_mechanism_required:{name}")
    return value
