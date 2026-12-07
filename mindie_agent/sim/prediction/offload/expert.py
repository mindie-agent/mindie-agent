# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Routed expert fetch scheduling.

[Role] Derive per-layer expert traffic and schedule each DDR fetch.
[Invariants] Catalog weight terms retain their existing rank ownership.
[Timeouts & Locks] Bounded by model layers and operator metadata. No waits or locks.
[Side-Effect Policy] Submits work to the caller's engine.
"""
from __future__ import annotations

from dataclasses import replace
from math import pow
from typing import Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.catalog.weight_terms import term_bytes
from mindie_agent.sim.catalog.weights import layer_weight_terms
from mindie_agent.sim.ir.bindings import domain_id_text
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec

from .policy import _host_ddr_work, _OffloadExecution, _submit_offload_transfer


class _ExpertLayer(TypedDict):
    layer: int
    stage: int
    num_experts: int
    top_k: int
    local_experts_per_rank: int
    one_expert_bytes_per_rank: float
    routed_expert_bytes_per_rank: float
    active_experts_per_rank: float
    ddr_bytes: float


class _MoeGeometry(TypedDict):
    layers: list[_ExpertLayer]
    stage_routed_bytes: list[float]


def _moe_geometry(parsed: CaseSpec, memory: Memory, batch_tokens: int) -> _MoeGeometry:
    """Derive routed-expert bytes from the same weight terms that own HBM."""
    parallel = parsed.runtime.parallel
    quant = parsed.model.quant.value_or(QuantSpec("bf16"))
    stage_routed = [0.0] * max(1, parallel.pp)
    layers: list[_ExpertLayer] = []
    for plan in parsed.model.layer_plans:
        if plan.ffn != "moe" or int(plan.num_experts) <= 0 or int(plan.moe_intermediate_size) <= 0:
            continue
        routed_bytes = float(sum(
            term_bytes(term, quant, parallel, parsed.machine.ranks_per_node)
            for term in layer_weight_terms(plan, parsed.model) if term.category == "routed_expert"))
        local_experts = max(1, (int(plan.num_experts) + max(1, int(parallel.ep)) - 1) // max(1, int(parallel.ep)))
        stage = memory.layer_stage[plan.index] if plan.index < len(memory.layer_stage) else 0
        stage_routed[stage] += routed_bytes
        layers.append({
            "layer": int(plan.index), "stage": int(stage),
            "num_experts": int(plan.num_experts), "top_k": int(plan.top_k),
            "local_experts_per_rank": int(local_experts),
            "one_expert_bytes_per_rank": float(routed_bytes / local_experts),
            "routed_expert_bytes_per_rank": float(routed_bytes),
            "active_experts_per_rank": _active_experts_per_rank(
                int(plan.num_experts), int(plan.top_k), batch_tokens, parallel.ep),
            "ddr_bytes": 0.0,
        })
    return {"layers": layers, "stage_routed_bytes": stage_routed}


def _expected_active_experts(num_experts: int, batch_tokens: int, top_k: int) -> float:
    if num_experts <= 0 or batch_tokens <= 0 or top_k <= 0:
        return 0.0
    k = min(int(num_experts), int(top_k))
    if k >= num_experts:
        return float(num_experts)
    miss_per_token = 1.0 - float(k) / float(num_experts)
    expected = float(num_experts) * (1.0 - pow(miss_per_token, batch_tokens))
    return min(float(num_experts), max(0.0, expected))


def _active_experts_per_rank(num_experts: int, top_k: int, batch_tokens: int, ep: int) -> float:
    return _expected_active_experts(num_experts, batch_tokens, top_k) / float(max(1, ep))


def is_routed_expert_entry_op(op: OpSpec) -> bool:
    if op.layer < 0:
        return False
    recipes = {"grouped_gate_up", "balanced_grouped_gate_up", "grouped_expert_gemm"}
    matrix = op.execution.matrix
    return (
        op.family == "grouped_gemm" or op.recipe in recipes
        or matrix.present and domain_id_text(matrix.value.quant_category) == "routed_expert"
        or bool(recipes.intersection(op.execution.fusion.member_recipes))
        or any(domain_id_text(phase.family) == "grouped_gemm" for phase in op.execution.fusion.fusion_phases)
    )


def _resolve_active_experts_from_op(op: OpSpec | None) -> float | None:
    if op is None:
        return None
    moe = op.execution.moe
    lowering = op.execution.lowering
    if moe.expected_active_experts.present:
        return moe.expected_active_experts.value
    if lowering.matrix_groups.present:
        return float(lowering.matrix_groups.value)
    if lowering.matrix_group_rows:
        return float(sum(rows > 0 for rows in lowering.matrix_group_rows))
    if moe.routing_realization.present:
        return float(moe.routing_realization.value.active_experts_per_rank)
    return None


class _Groups(Protocol):
    def groups(self, axis: str, replica: int, stage: int) -> tuple[tuple[int, ...], ...]: ...


@runtime_checkable
class _TopologyOwner(Protocol):
    @property
    def topology(self) -> _Groups: ...


def _ep_rank_indices_for_stage(
    execution: _OffloadExecution, replica: int, stage: int, stage_dies: tuple[Device, ...], ep_count: int,
) -> dict[int, int]:
    """Map physical die ranks to their rank within the expert partition."""
    mapping: dict[int, int] = {}
    if isinstance(execution, _TopologyOwner):
        for group in execution.topology.groups("ep", replica, stage):
            mapping.update((rank, pos) for pos, rank in enumerate(group))
    return {die.rank: mapping.get(die.rank, idx) % ep_count for idx, die in enumerate(stage_dies)}


def _offloaded_experts(experts: tuple[int, ...], ratio: float) -> frozenset[int]:
    """Place the configured whole-expert quota evenly across the local bank."""
    size = len(experts)
    quota = round(size * ratio)
    return frozenset(expert for index, expert in enumerate(experts)
                     if ((index + 1) * quota + size // 2) // size > (index * quota + size // 2) // size)


def schedule_expert_layer_offload(
    execution: _OffloadExecution, prefix: str, replica: int, stage: int, layer: int,
    valid_tokens: int, input_ready: Event, op: OpSpec | None = None,
) -> Event | None:
    """Fetch whole missed experts from the worker-local offload placement."""
    policy = execution.offload_policy
    if policy is None or policy.expert_ddr_ratio <= 0:
        return None
    case = execution.case
    layers = case.model.layer_plans
    if not 0 <= layer < len(layers) or layers[layer].ffn != "moe":
        return None
    plan = layers[layer]
    expert_count = plan.num_experts
    if expert_count <= 0:
        return None
    parallel = case.runtime.parallel
    quant = case.model.quant.value_or(QuantSpec("bf16"))
    terms = tuple(term for term in layer_weight_terms(plan, case.model) if term.category == "routed_expert")
    ledger = op.execution.moe.assignment_ledger if op is not None else Slot.empty()
    rows = ledger.value.rank_expert_rows if ledger.present else ()
    ep = len(rows) or max(1, parallel.ep)
    active_override = _resolve_active_experts_from_op(op)
    active_count = round(active_override if active_override is not None else
                         _active_experts_per_rank(expert_count, plan.top_k, valid_tokens, ep))
    placement = ledger.value.expert_placement if ledger.present else "strided_ep"

    def miss_bytes(rank: int) -> float:
        experts: tuple[int, ...]
        if ep > expert_count:
            experts = (rank % expert_count,)
        elif placement == "contiguous_ep":
            quotient, remainder = divmod(expert_count, ep)
            start = rank * quotient + min(rank, remainder)
            experts = tuple(range(start, start + quotient + (rank < remainder)))
        else:
            experts = tuple(range(rank, expert_count, ep))
        offloaded = _offloaded_experts(experts, policy.expert_ddr_ratio)
        active = (tuple(expert for expert, count in zip(experts, rows[rank], strict=True) if count > 0)
                  if rank < len(rows) else experts[:active_count])
        misses = tuple(expert for expert in active if expert in offloaded)
        # A hit retains the entire expert in the local working set.
        misses = misses[round(len(misses) * policy.mtp_ffn_hit_rate):]
        return sum(
            term_bytes(replace(term, resident_count=Slot.of(1), expert_ids=(expert,)),
                       quant, parallel, case.machine.ranks_per_node)
            for expert in misses for term in terms
        )

    stage_dies = execution.stage_dies.get((replica, stage), ())
    ranks = _ep_rank_indices_for_stage(execution, replica, stage, stage_dies, ep)
    by_ep = {rank: miss_bytes(rank) for rank in (set(ranks.values()) if ranks else {0})}
    rank_ddr_bytes: dict[int | None, float] = {rank: by_ep[index] for rank, index in ranks.items()}
    ddr_bytes = max(by_ep.values())
    if ddr_bytes <= 0:
        return None
    work = _host_ddr_work(
        execution, replica, stage, "h2d", ddr_bytes, rank_ddr_bytes=rank_ddr_bytes,
    )
    return _submit_offload_transfer(
        execution.engine, f"{prefix}:s{stage}.l{layer}:expert_ddr_offload", work,
        after=(input_ready,), latency_us=policy.ddr_startup_latency_us("h2d"),
        owner=f"replica:{replica}", coupled=len(work) > 1,
    )
