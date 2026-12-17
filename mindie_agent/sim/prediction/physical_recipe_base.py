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
from typing import Never, Protocol, TypeAlias

from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import Work

from .mechanism import Geometry, OperatorPlan
from .program.binding import RecipeContext
from .program.pipeline import PipelineProgram
from .program.stages import KernelProgram, Program, Stage
from .values.iteration_work import is_structural_iteration_node, iteration_resource_work

_RecipeOp: TypeAlias = LogicalOpNode | PhysicalKernelOp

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


def _work_from_logical(node: LogicalOpNode) -> Work:
    if is_structural_iteration_node(node):
        return Work()
    terms = iteration_resource_work(node)
    matrix: dict[str, float] = {}
    for dtype, amount in terms.aic_flops:
        if amount:
            matrix[str(dtype)] = matrix.get(str(dtype), 0.0) + float(amount)
    resources = {
        role: float(amount)
        for role, amount in (
            ("hbm", terms.total_hbm_bytes), ("mte2_aic", terms.mte2_aic_bytes),
            ("mte2_aiv", terms.mte2_aiv_bytes), ("mte3", terms.mte3_bytes),
            ("vector", terms.total_aiv_ops), ("link", terms.hccl_bytes or node.sharding.wire_bytes.value_or(0.0)),
            ("mte1", terms.mte1_bytes or node.execution.memory.mte1_bytes.value_or(0.0)),
            ("fixpipe", terms.fixpipe_bytes or node.quant.fixpipe_bytes.value_or(0.0)),
            ("l2", terms.l2_bytes), ("aicpu", terms.aicpu_ms),
        )
        if amount
    }
    for term in terms.extended:
        if term.amount:
            resources[term.pipe] = resources.get(term.pipe, 0.0) + float(term.amount)
    return Work(matrix, resources)


def _physical_io_bytes(op: PhysicalKernelOp) -> tuple[float, float]:
    return (
        float(sum(t.physical_bytes + t.scale_bytes for t in op.inputs)),
        float(sum(t.physical_bytes + t.scale_bytes for t in op.outputs)),
    )


def _work_from_physical(op: PhysicalKernelOp) -> Work:
    aic, aiv = kernel_work_totals(op)
    read_b, write_b = _physical_io_bytes(op)
    matrix = {op.inputs[0].dtype.value if op.inputs else "bf16": float(aic)} if aic else {}
    resources = {
        role: value for role, value in (
            ("hbm", read_b + write_b), ("mte2", read_b), ("mte3", write_b), ("vector", float(aiv)),
        ) if value > 0.0
    }
    return Work(matrix, resources)


def work_from_op(op: _RecipeOp) -> Work:
    """Recover the declared physical work without re-pricing the operator."""
    match op:
        case LogicalOpNode():
            return _work_from_logical(op)
        case PhysicalKernelOp():
            return _work_from_physical(op)


CATEGORY_BY_ROLE = MappingProxyType({
    "hbm": "hbm", "cube": "cube", "vector": "vector",
    "mte2": "mte2", "mte2_aic": "mte2", "mte2_aiv": "mte2",
    "mte3": "mte3", "link": "link",
    "mte1": "mte1", "mte1_l0a": "mte1", "mte1_l0b": "mte1", "fixpipe": "fixpipe",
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


def _unmodeled(context: RecipeContext, reason: str, name: str) -> Never:
    match context.op:
        case LogicalOpNode() as op:
            family, label = str(op.semantic_kind), op.execution.lowering.implementation.value_or("")
        case PhysicalKernelOp() as op:
            family, label = str(op.family), op.abi_binding.abi_id
        case _:
            family, label = "", ""
    raise ModelingError(
        f"unmodeled_operator_mechanism:{family}:{label}:{reason}:{name}")


def _resource_categories(context: RecipeContext) -> dict[str, str]:
    """Map every nonzero declared resource to exactly one phase category."""
    by_name: dict[str, str] = {}
    for role, name in dict(context.resource_names).items():
        category = _category(str(role))
        if category is None:
            continue
        key = str(name)
        if key in by_name and by_name[key] != category:
            _unmodeled(context, "resource_category_conflict", key)
        by_name[key] = category
    result: dict[str, str] = {}
    for name, value in dict(context.work).items():
        key = str(name)
        if float(value) <= 0.0 or key.startswith(("host", "scheduler@")):
            continue
        category = by_name.get(key) or _category(key)
        if category is None:
            _unmodeled(context, "uncategorized_resource", key)
        result[key] = category
    return result


def _phase_amounts(context: RecipeContext, phases: Sequence[Phase]) -> list[dict[str, float]]:
    """Allocate each physical resource independently across declared phases."""
    categories = _resource_categories(context)
    result: list[dict[str, float]] = [{} for _phase in phases]
    for name, category in categories.items():
        total = float(context.work[name])
        if total <= 0.0:
            continue
        weights = [max(0.0, float(phase.weights.get(category, 0.0))) for phase in phases]
        denominator = math.fsum(weights)
        if denominator <= 0.0:
            _unmodeled(context, "resource_without_consuming_phase", name)
        last = max(i for i, w in enumerate(weights) if w > 0.0)
        allocated = 0.0
        for index, weight in enumerate(weights):
            amount = (total - allocated) if index == last else (0.0 if weight <= 0.0 else total * weight / denominator)
            allocated += amount
            if amount > 0.0:
                result[index][name] = result[index].get(name, 0.0) + amount
    return result


def _phase_caps(
    context: RecipeContext, amounts: Sequence[Mapping[str, float]], *,
    pipelined: bool = False, tile_index: int | None = None, tile_count: int = 1,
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
        share: dict[str, float] | None = {} if pipelined else None
        if share is not None:
            for name, value in amount.items():
                if value <= 0.0 or name not in service_caps or name not in phase_indices or name not in totals:
                    continue
                idxs = phase_indices[name]
                if len(idxs) <= 1 or totals[name] <= 0.0:
                    continue
                if (tile_index == 0 and idx == idxs[0]) or (tile_index == tile_count - 1 and idx == idxs[-1]):
                    continue
                share[name] = float(value) / totals[name]
        result.append(context.stage_caps_for(amount, share=share))
    return result


def phased_program(context: RecipeContext, phases: Sequence[Phase], *,
                   minimum_ms: float | None = None) -> KernelProgram:
    """Lower named phases with explicit dependencies and conserved work."""
    min_ms = context.minimum_ms if minimum_ms is None else minimum_ms
    if not phases:
        return KernelProgram((Stage("empty", keep_empty=True),), minimum_ms=min_ms)
    amounts = _phase_amounts(context, phases)
    phase_caps = _phase_caps(context, amounts, pipelined=False)
    stages = tuple(
        Stage(phase.name, {name: val for name, val in amount.items() if val > 0.0},
              after=phase.after, caps=caps, keep_empty=True)
        for phase, amount, caps in zip(phases, amounts, phase_caps, strict=True)
    )
    return KernelProgram(stages, minimum_ms=min_ms)


def _work_category_total(context: RecipeContext, target: str) -> float:
    by_name = {str(name): _category(str(role)) for role, name in context.resource_names.items()}
    return math.fsum(
        float(val) for name, val in context.work.items()
        if float(val) > 0.0 and (by_name.get(str(name)) or _category(str(name))) == target
    )


def _context_traffic(context: RecipeContext) -> tuple[float, float, float]:
    match context.op:
        case LogicalOpNode() as op:
            if is_structural_iteration_node(op):
                return 0.0, 0.0, 0.0
            t = op.execution.lowering.resource_work.value_or(ResourceWorkTerms())
            return (
                t.total_hbm_bytes or _work_category_total(context, "hbm"),
                (t.mte2_aic_bytes + t.mte2_aiv_bytes) or _work_category_total(context, "mte2"),
                t.mte3_bytes or _work_category_total(context, "mte3"),
            )
        case PhysicalKernelOp() as op:
            read_b, write_b = _physical_io_bytes(op)
            return (
                _work_category_total(context, "hbm") or (read_b + write_b),
                _work_category_total(context, "mte2") or read_b,
                _work_category_total(context, "mte3") or write_b,
            )
        case _:
            return 0.0, 0.0, 0.0


def _tile_count(context: RecipeContext, *, cap: int = MAX_TILES) -> int:
    units = int(context.effective_aiv_cores or 0) or int(context.resource_units.get("vector", max(1, context.core_count)))
    hbm, mte2, _ = _context_traffic(context)
    return max(1, min(cap, units, max(1, int(math.ceil(max(mte2, hbm) / MIN_TILE_BYTES)))))


def tiled_phased_program(context: RecipeContext, phases: Sequence[Phase], *,
                         slots: int = DEFAULT_PIPELINE_SLOTS, cap: int = MAX_TILES) -> KernelProgram:
    """Run the same phase DAG as a bounded finite tile pipeline."""
    count = _tile_count(context, cap=cap)
    if count <= 1:
        setup_ms = float(context.setup_ms or 0.0)
        body = phased_program(context, phases, minimum_ms=0.0 if setup_ms > 0.0 else None)
        if setup_ms > 0.0:
            return KernelProgram(
                (Stage("setup", latency=setup_ms), Stage("tiles", after=("setup",), program=Slot.of(body))),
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
        share = float(index + 1) / count - float(index) / count
        return [
            Stage(phase.name, {name: val * share for name, val in amount.items() if val > 0.0},
                  after=phase.after, caps=caps, keep_empty=True)
            for phase, amount, caps in zip(phases, amounts, tile_caps, strict=True)
        ]

    pipeline = PipelineProgram(count, eff_slots, tile, minimum_ms=context.minimum_ms)
    return KernelProgram(
        (Stage("setup", latency=context.setup_ms), Stage("tiles", after=("setup",), program=Slot.of(pipeline))),
        minimum_ms=context.minimum_ms,
    )


def io_weight(context: RecipeContext, category: str) -> float:
    """Fraction of HBM traffic that is a payload read or write."""
    total, _, write = _context_traffic(context)
    if total <= 0.0 or category == IO_HBM_CATEGORY:
        return 1.0
    if category == "hbm_write":
        return min(1.0, max(0.0, write / total))
    return min(1.0, max(0.0, (total - write) / total))


class _PhysicalRecipe(Protocol):
    def lower(self, context: RecipeContext, /) -> Program: ...


def build_plan(recipe: _PhysicalRecipe, op: _RecipeOp, geometry: Geometry) -> OperatorPlan:
    """Expose the canonical plan before a lowering context exists."""
    del geometry
    return OperatorPlan(work_from_op(op), recipe.lower)
