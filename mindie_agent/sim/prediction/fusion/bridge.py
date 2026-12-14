# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Materialize prefetch leases natively on SSA ``LogicalOpNode`` graphs.

[Role] Derive prefetch hardware limits and bind copy/release SSA subgraph
  rewrites through ``ir/graph_rewriter.replace_subgraph_nodes`` and private
  ``ReplayProgramBook`` registrations.
[Invariants] A settled copy moves bytes from the consumer to the prefetch.
  Its L1 allocation stays live until both operations complete. Pure SSA core
  performs zero recipe-string dispatch.
[Timeouts & Locks] Finite in-memory graph rewriting; no locks.
[Side-Effect Policy] Returns new node/operator tuples and private recipe books.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_optional_dtype_code
from mindie_agent.sim.ir.graph_rewriter import replace_subgraph_nodes
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, PortBindingRecord
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import Slot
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
from mindie_agent.sim.prediction.values.uses import _node_input_ports
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.operators import Work

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.execution.weight_prefetch import PrefetchDecision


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
class LogicalPrefetchPlan:
    """SSA ``LogicalOpNode`` plan with private replay recipe book and L1 pool holders."""

    nodes: tuple[LogicalOpNode, ...]
    book: ReplayProgramBook
    holders: tuple[_PrefetchHolder, ...] = ()

    @property
    def pool_holders(self) -> tuple[tuple[str, PoolHolder], ...]:
        return tuple((entry.prefetch_id, entry.holder) for entry in self.holders)


@dataclass(frozen=True, slots=True)
class _LogicalPrefetchRewrite:
    """Settled SSA prefetch rewrite carrying updated nodes and pool binding."""

    nodes: tuple[LogicalOpNode, ...]
    binding: PlannedRecipe


def _pool_name_l1(context: RecipeContext) -> str:
    pools = dict(context.pool_names)
    resolved = pools.get("l1")
    return "l1" if resolved is None else str(resolved)


def _prefetch_recipe(decision: PrefetchDecision, holder: PoolHolder, amount: int) -> PlannedRecipe:
    work = Work(resources={"hbm": float(amount)})

    def program(context: RecipeContext) -> PrefetchPoolProgram:
        names = context.resource_names
        return PrefetchPoolProgram(
            holder, float(amount), units_for_pool(context, "l1"),
            caps={names["hbm"]: float(decision.spare_bytes_per_ms)},
            priority=decision.priority, work_resource=names["hbm"],
            pool_name=_pool_name_l1(context),
        )

    def build(op: LogicalOpNode, geometry: Geometry) -> OperatorPlan:
        del op, geometry
        return OperatorPlan(work, program)

    return PlannedRecipe.from_logical(build)


def _release_recipe(holder: PoolHolder) -> PlannedRecipe:
    def program(context: RecipeContext) -> ReleasePoolProgram:
        # Resolve the same per-(replica, stage) physical pool namespace acquired by the copy.
        return ReleasePoolProgram(holder, _pool_name_l1(context))

    def build(op: LogicalOpNode, geometry: Geometry) -> OperatorPlan:
        del op, geometry
        return OperatorPlan(Work(), program)

    return PlannedRecipe.from_logical(build)


def _consumer_hbm_budget(
    consumer: LogicalOpNode, decision: PrefetchDecision, override_hbm_bytes: float | None,
) -> float:
    if override_hbm_bytes is not None:
        return float(override_hbm_bytes)
    work_slot = consumer.execution.lowering.resource_work
    if work_slot.present and work_slot.value.hbm_read_bytes > 0:
        return float(work_slot.value.hbm_read_bytes)
    return float(decision.weight_bytes)


def _resolve_prefetch_dtype(consumer: LogicalOpNode, dtype_hint: str) -> DTypeCode:
    if consumer.logical_outputs:
        return consumer.logical_outputs[0].dtype
    parsed = parse_optional_dtype_code(dtype_hint) if dtype_hint else ""
    return parsed if isinstance(parsed, DTypeCode) else DTypeCode.BF16


def add_prefetch_logical(
    plan: LogicalPrefetchPlan,
    decision: PrefetchDecision,
    hardware: HardwareProfile,
    *,
    _consumer_hbm_bytes: float | None = None,
    _dtype_hint: str = "",
) -> tuple[LogicalPrefetchPlan, str] | None:
    """Splice a low-priority SSA prefetch and consumer-completion release via ``ir/graph_rewriter``."""
    del hardware
    consumer = next((node for node in plan.nodes if node.op_id == decision.op_id), None)
    if consumer is None:
        return None
    consumer_hbm = _consumer_hbm_budget(consumer, decision, _consumer_hbm_bytes)
    if not 0 < decision.target_bytes <= min(decision.weight_bytes, consumer_hbm):
        raise ValueError(f"prefetch_weight_access_exceeded:{consumer.op_id}")
    prefetch_id = f"prefetch_W_{decision.op_id}"
    release_id = f"release_W_{decision.op_id}"
    existing = {node.op_id for node in plan.nodes}
    if prefetch_id in existing or release_id in existing:
        return None
    holder = PoolHolder(prefetch_id)
    pf_dtype = _resolve_prefetch_dtype(consumer, _dtype_hint)
    mem = OpMemoryContract(pointer_stable=Slot.of(True))
    prefetch_node = LogicalOpNode(
        op_id=prefetch_id, semantic_kind="prefetch", layer_idx=consumer.layer_idx, role=consumer.role,
        logical_inputs=(),
        logical_outputs=(TensorSpec(f"{prefetch_id}:out", (1,), pf_dtype, int(decision.target_bytes)),),
        data_deps=(), control_deps=(), quant_role="none",
        execution=OpExecutionContract(
            memory=mem,
            lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(hbm_read_bytes=float(decision.target_bytes)))),
        ),
        stage=consumer.stage, stream="prefetch",
    )
    release_stream = consumer.stream if consumer.stream else "main"
    release_node = LogicalOpNode(
        op_id=release_id, semantic_kind="release", layer_idx=consumer.layer_idx, role=consumer.role,
        logical_inputs=(), logical_outputs=(),
        data_deps=(),
        # Hold the L1 grant until both the consumer kernel and the producer copy have retired.
        control_deps=(consumer.op_id, prefetch_id),
        quant_role="none",
        ports=OpPortContract(control_edges=Slot.of((
            ControlEdgeRecord(NodeId(consumer.op_id)), ControlEdgeRecord(NodeId(prefetch_id)),
        ))),
        execution=OpExecutionContract(memory=mem),
        stage=consumer.stage, stream=release_stream,
    )
    nodes, _ = replace_subgraph_nodes(
        plan.nodes, (NodeId(consumer.op_id),), (prefetch_node, consumer, release_node), {},
        preserve_shape=False, preserve_dtype=False,
    )
    book = register_recipe(plan.book, prefetch_id, _prefetch_recipe(decision, holder, decision.target_bytes))
    book = register_recipe(book, release_id, _release_recipe(holder))
    updated = replace(plan, nodes=nodes, book=book, holders=(*plan.holders, _PrefetchHolder(prefetch_id, holder)))
    return updated, prefetch_id


def _settle_prefetch_rewrite_logical(
    plan: LogicalPrefetchPlan,
    decision: PrefetchDecision,
    prefetch_id: str,
    completed_bytes: int,
    *,
    _consumer_hbm_bytes: float | None = None,
    _positions: tuple[tuple[str, str], ...] | None = None,
    _scheduled: tuple[str, ...] | None = None,
) -> _LogicalPrefetchRewrite | None:
    """Settle completed prefetch bytes on SSA consumer and prefetch nodes via ``ir/graph_rewriter``."""
    done = max(0, min(int(completed_bytes), int(decision.target_bytes)))
    if done <= 0:
        return None
    prefetch = next((node for node in plan.nodes if node.op_id == prefetch_id), None)
    consumer = next((node for node in plan.nodes if node.op_id == decision.op_id), None)
    if prefetch is None or consumer is None:
        return None
    consumer_hbm = _consumer_hbm_budget(consumer, decision, _consumer_hbm_bytes)
    if done > min(decision.weight_bytes, consumer_hbm):
        raise ValueError("prefetch_exceeds_consumer_weight_access")
    holder = next((item for pid, item in plan.pool_holders if pid == prefetch_id), None)
    if holder is None:
        raise ValueError("prefetch_pool_holder_missing")
    lowering = consumer.execution.lowering
    work = lowering.resource_work.value_or(ResourceWorkTerms())
    if _consumer_hbm_bytes is None and work.hbm_read_bytes > 0:
        work = replace(work, mte1_bytes=work.mte1_bytes + done, hbm_read_bytes=max(0.0, work.hbm_read_bytes - done))
    else:
        work = replace(work, mte1_bytes=work.mte1_bytes + done)
    lowering = replace(lowering, resource_work=Slot.of(work))
    base_positions = _positions if _positions is not None else _node_input_ports(consumer)
    entries = (*base_positions, (prefetch_id, f"{prefetch_id}:out"))
    bindings = tuple(PortBindingRecord(NodeId(dep), PortName(port)) for dep, port in entries)
    base_deps = _scheduled if _scheduled is not None else consumer.data_deps
    scheduled = tuple(dict.fromkeys((*base_deps, prefetch_id), True))
    producers = (
        tuple((idx, dep, port) for idx, (dep, port) in enumerate(entries))
        if consumer.input_producers else ()
    )
    updated_consumer = replace(
        consumer,
        execution=replace(consumer.execution, lowering=lowering),
        ports=replace(consumer.ports, input_bindings=Slot.of(bindings)),
        data_deps=scheduled,
        input_producers=producers,
    )
    pf_work = prefetch.execution.lowering.resource_work.value_or(ResourceWorkTerms())
    pf_lowering = replace(
        prefetch.execution.lowering,
        resource_work=Slot.of(replace(pf_work, hbm_read_bytes=float(done))),
    )
    pf_outputs = (
        tuple(replace(spec, logical_bytes=int(done)) for spec in prefetch.logical_outputs)
        if prefetch.logical_outputs else prefetch.logical_outputs
    )
    updated_prefetch = replace(
        prefetch,
        logical_outputs=pf_outputs,
        execution=replace(prefetch.execution, lowering=pf_lowering),
    )
    nodes, _ = replace_subgraph_nodes(
        plan.nodes, (NodeId(prefetch_id),), (updated_prefetch,), {},
        preserve_shape=False, preserve_dtype=False,
    )
    nodes, _ = replace_subgraph_nodes(
        nodes, (NodeId(consumer.op_id),), (updated_consumer,), {},
        preserve_shape=False, preserve_dtype=False,
    )
    return _LogicalPrefetchRewrite(nodes, _prefetch_recipe(decision, holder, done))


def _apply_prefetch_rewrite_logical(
    plan: LogicalPrefetchPlan, rewrite: _LogicalPrefetchRewrite, prefetch_id: str,
) -> LogicalPrefetchPlan:
    """Apply a settled SSA prefetch rewrite to ``plan`` and register its updated binding."""
    book = register_recipe(plan.book, prefetch_id, rewrite.binding)
    return replace(plan, nodes=rewrite.nodes, book=book)
