# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Materialize prefetch leases on the selected operator sequence.

[Role] Derive prefetch hardware limits and bind copy and release recipes.
[Invariants] A settled copy moves bytes from the consumer to the prefetch.
  Its L1 allocation stays live until both operations complete.
[Timeouts & Locks] Finite in-memory graph rewriting; no locks.
[Side-Effect Policy] Returns new operator tuples and private recipe books.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpMemoryContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution.weight_prefetch import PrefetchDecision
from mindie_agent.sim.prediction.fusion.pool import (
    PoolHolder,
    PrefetchPoolProgram,
    ReleasePoolProgram,
    ReplayProgramBook,
    register_recipe,
    units_for_pool,
)
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan, PlannedRecipe
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.operators import (
    OpSpec,
    Work,
    full_operand_ports,
    replace_input_ports,
    rewritten_dependencies,
)


@dataclass(frozen=True)
class HardwareProfile:
    """Per-die HBM bandwidth and L1 prefetch unit count."""

    hbm_bytes_per_ms: float
    prefetch_units: int

    def __post_init__(self) -> None:
        if self.hbm_bytes_per_ms <= 0 or not math.isfinite(self.hbm_bytes_per_ms):
            raise ValueError("hardware_rate_invalid:hbm_bytes_per_ms")
        if self.prefetch_units < 1:
            raise ValueError("hardware_capacity_invalid")

    @classmethod
    def from_die(cls, die: Device) -> HardwareProfile:
        if "l1" not in dict(die.buffers):
            raise ValueError(f"prefetch_l1_pool_required:{die.rank}")
        return cls(
            hbm_bytes_per_ms=die.total_rate("hbm") / 1000,
            prefetch_units=die.pool_units("l1"),
        )


@dataclass(frozen=True, slots=True)
class _PrefetchHolder:
    prefetch_id: str
    holder: PoolHolder


@dataclass(frozen=True, slots=True)
class CanonicalPlan:
    ops: tuple[OpSpec, ...]
    book: ReplayProgramBook
    holders: tuple[_PrefetchHolder, ...] = ()

    @property
    def pool_holders(self) -> tuple[tuple[str, PoolHolder], ...]:
        return tuple((entry.prefetch_id, entry.holder) for entry in self.holders)


@dataclass(frozen=True)
class PrefetchRewrite:
    ops: tuple[OpSpec, ...]
    recipe: PlannedRecipe


def _prefetch_recipe(decision: PrefetchDecision, holder: PoolHolder,
                     amount: int) -> PlannedRecipe:
    work = Work(resources={"hbm": float(amount)})

    def program(context: RecipeContext) -> PrefetchPoolProgram:
        names = context.resource_names
        pools = dict(context.pool_names)
        return PrefetchPoolProgram(
            holder, float(amount), units_for_pool(context, "l1"),
            caps={names["hbm"]: float(decision.spare_bytes_per_ms)},
            priority=decision.priority, work_resource=names["hbm"],
            pool_name=pools.get("l1", "l1"))

    def build(op: OpSpec, geometry: Geometry) -> OperatorPlan:
        del op, geometry
        return OperatorPlan(work, program)

    return PlannedRecipe(build)


def _release_recipe(holder: PoolHolder) -> PlannedRecipe:
    def program(context: RecipeContext) -> ReleasePoolProgram:
        # The release must resolve the same per-(replica, stage) physical pool
        # namespace the copy acquired; a bare holder lookup would free a peer
        # replica's grant in a shared DP/PP Engine.
        pools = dict(context.pool_names)
        return ReleasePoolProgram(holder, str(pools.get("l1", "l1")))

    def build(op: OpSpec, geometry: Geometry) -> OperatorPlan:
        del op, geometry
        return OperatorPlan(Work(), program)

    return PlannedRecipe(build)


def add_prefetch(plan: CanonicalPlan, decision: PrefetchDecision,
                 hardware: HardwareProfile) -> tuple[CanonicalPlan, str] | None:
    """Add a low-priority prefetch and its consumer-completion pool release."""
    consumer = next((op for op in plan.ops if op.op_id == decision.op_id), None)
    if consumer is None:
        return None
    if not 0 < decision.target_bytes <= min(decision.weight_bytes, consumer.hbm_bytes):
        raise ValueError(f"prefetch_weight_access_exceeded:{consumer.op_id}")
    prefetch_id = f"prefetch_W_{decision.op_id}"
    release_id = f"release_W_{decision.op_id}"
    existing = {op.op_id for op in plan.ops}
    if prefetch_id in existing or release_id in existing:
        return None
    holder = PoolHolder(prefetch_id)
    raw_layout = str(consumer.layout or "contiguous").strip().lower()
    if raw_layout == "fractal_nz":
        prefetch_layout = "nz"
    elif raw_layout in {"contiguous", "nd", "nz", "strided", "view"}:
        prefetch_layout = raw_layout
    else:
        prefetch_layout = "contiguous"
    pool_execution = OpExecutionContract(memory=OpMemoryContract(pointer_stable=Slot.of(True)))
    prefetch = OpSpec(
        op_id=prefetch_id, family="prefetch", phase=consumer.phase,
        stage=consumer.stage, layer=consumer.layer, requests=(),
        semantic_shape=(1,), local_shape=(1,), padded_shape=(1,), launch_shape=(1,),
        hbm_bytes=float(decision.target_bytes),
        dtype=consumer.dtype, layout=prefetch_layout, recipe=prefetch_id,
        coverage="analytical_prototype", stream="prefetch",
        execution=pool_execution,
    )
    release = OpSpec(
        op_id=release_id, family="release", phase=consumer.phase,
        stage=consumer.stage, layer=consumer.layer, requests=(),
        semantic_shape=(1,), local_shape=(1,), padded_shape=(1,), launch_shape=(1,),
        # Hold the L1 grant until both the consumer kernel and the producer
        # copy have retired; the consumer alone can outlive a delayed copy.
        deps=(consumer.op_id, prefetch_id), recipe=release_id, coverage="pool_release",
        dtype=consumer.dtype, layout=prefetch_layout, stream=consumer.stream or "main",
        execution=pool_execution,
    )
    book = register_recipe(plan.book, prefetch_id,
                           _prefetch_recipe(decision, holder, decision.target_bytes))
    book = register_recipe(book, release_id, _release_recipe(holder))
    index = next(i for i, item in enumerate(plan.ops) if item.op_id == consumer.op_id)
    before = plan.ops[:index]
    after = plan.ops[index + 1:]
    ops = (*before, prefetch, consumer, release, *after)
    updated = replace(plan, ops=ops, book=book,
                      holders=(*plan.holders, _PrefetchHolder(prefetch_id, holder)))
    return updated, prefetch_id


def settle_prefetch_rewrite(plan: CanonicalPlan, decision: PrefetchDecision,
                            prefetch_id: str, completed_bytes: int) -> PrefetchRewrite | None:
    done = max(0, min(int(completed_bytes), int(decision.target_bytes)))
    if done <= 0:
        return None
    prefetch = next((op for op in plan.ops if op.op_id == prefetch_id), None)
    consumer = next((op for op in plan.ops if op.op_id == decision.op_id), None)
    if prefetch is None or consumer is None:
        return None
    if done > min(decision.weight_bytes, consumer.hbm_bytes):
        raise ValueError("prefetch_exceeds_consumer_weight_access")
    holders = dict(plan.pool_holders)
    holder = holders.get(prefetch_id)
    if holder is None:
        raise ValueError("prefetch_pool_holder_missing")
    lowering = consumer.execution.lowering
    work = lowering.resource_work.value_or(ResourceWorkTerms())
    work = replace(work, mte1_bytes=work.mte1_bytes + done)
    lowering = replace(lowering, resource_work=Slot.of(work))
    # The prefetch id is a scheduling dependency, but appending it to a
    # deduplicated ``deps`` tuple must not regroup or delete the consumer's
    # positional data operands.  Materialize the complete sequence first.
    by_name = {op.op_id: op for op in plan.ops}
    positions = full_operand_ports(consumer, by_name)
    entries = (*positions, (prefetch_id, f"{prefetch_id}:out"))
    scheduled = (*rewritten_dependencies(consumer, positions, {}, by_name),
                 prefetch_id)
    consumer = replace(
        consumer, hbm_bytes=float(consumer.hbm_bytes - done),
        execution=replace(consumer.execution, lowering=lowering),
        ports=replace_input_ports(consumer.ports, entries),
        deps=tuple({dep: None for dep in scheduled}))
    ops = []
    for op in plan.ops:
        if op.op_id == consumer.op_id:
            ops.append(consumer)
        elif op.op_id == prefetch_id:
            ops.append(replace(op, hbm_bytes=float(done)))
        else:
            ops.append(op)
    return PrefetchRewrite(tuple(ops), _prefetch_recipe(decision, holder, done))


def apply_prefetch_rewrite(plan: CanonicalPlan,
                           rewrite: PrefetchRewrite, prefetch_id: str) -> CanonicalPlan:
    book = register_recipe(plan.book, prefetch_id, rewrite.recipe)
    return replace(plan, ops=rewrite.ops, book=book)
