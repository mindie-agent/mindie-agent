# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Qualify observed prepared operands and dispatch against sealed intent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil

from ...contracts.codec import CODEC
from ...contracts.ir import (
    AbiAttribute,
    Boundary,
    CommPayload,
    DispatchProof,
    ExecutionPlan,
    Group,
    MeasurementProvenance,
    OpMeasurement,
    Presence,
    RaggedGeometry,
    RealizedBinding,
    SubgraphOpNode,
    TensorSlot,
    TimedLeaf,
)
from ..sources.events import ProfilerUsageError


@dataclass(frozen=True, slots=True)
class ObservedDescriptor:
    slots: tuple[TensorSlot, ...]
    attributes: tuple[AbiAttribute, ...]
    ragged: RaggedGeometry | None
    simulated: bool
    comm: CommPayload | None = None


@dataclass(frozen=True, slots=True)
class PreparedOp:
    describe_allocated: Callable[[], ObservedDescriptor]
    launch: Callable[[], object]


@dataclass(frozen=True, slots=True)
class LaunchScope:
    trace_and_synchronize: Callable[[Callable[[], object]], DispatchProof]


@dataclass(frozen=True, slots=True)
class RepeatReceipt:
    rank_samples_ns: tuple[tuple[int, tuple[int, ...]], ...]
    cache_partition: str
    observed_hbm_bytes: int | None
    legacy_work_bytes: int | None


def require_silicon(simulated: bool) -> None:
    if simulated:
        raise ProfilerUsageError("bench_simulated_measurement_forbidden")


def _canonical_aliases(slots: tuple[TensorSlot, ...]) -> tuple[TensorSlot, ...]:
    aliases: dict[str, str] = {}
    return tuple(replace(slot, tensors=tuple(
        replace(tensor, storage_id=aliases.setdefault(tensor.storage_id, str(len(aliases))))
        for tensor in slot.tensors
    )) if slot.tensors is not None else slot for slot in slots)


def _validate_descriptor(op: SubgraphOpNode, observed: ObservedDescriptor) -> None:
    require_silicon(observed.simulated)
    if any(slot.presence in (Presence.MISSING, Presence.INVALID) for slot in observed.slots):
        raise ProfilerUsageError(f"bench_unobserved_abi_slot: {op.op_id}")
    if _canonical_aliases(observed.slots) != _canonical_aliases(op.tensor_slots):
        raise ProfilerUsageError(f"bench_realized_tensor_slot_mismatch: {op.op_id}")
    if (observed.attributes, observed.ragged, observed.comm) != (op.attributes, op.ragged, op.comm):
        raise ProfilerUsageError(f"bench_realized_attribute_mismatch: {op.op_id}")


def prequalify(op: SubgraphOpNode, prepared: PreparedOp, environment: MeasurementProvenance) -> ObservedDescriptor:
    observed = prepared.describe_allocated()
    _validate_descriptor(op, observed)
    owners = {tensor.storage_id: tensor.storage_bytes for slot in observed.slots for tensor in slot.tensors or ()}
    free_bytes = environment.free_hbm_bytes_before
    if free_bytes is not None and sum(owners.values()) > free_bytes:
        raise ProfilerUsageError(f"bench_vram_budget_exceeded: {op.op_id}")
    return observed


def observe_dispatch(op: SubgraphOpNode, prepared: PreparedOp, scope: LaunchScope) -> DispatchProof:
    proof = scope.trace_and_synchronize(prepared.launch)
    _validate_dispatch(op, proof)
    return proof


def _validate_dispatch(op: SubgraphOpNode, proof: DispatchProof) -> None:
    binding = op.binding
    if binding is None or not proof.trace_id or not proof.numerics_passed:
        raise ProfilerUsageError(f"bench_unverified_dispatch: {op.op_id}")
    if (proof.loaded_binary_sha256, proof.provider_build, proof.symbols_in_order) != (
        binding.source_sha256, binding.build, binding.launches,
    ):
        raise ProfilerUsageError(f"bench_realized_dispatch_mismatch: {op.op_id}")
    if op.boundary is Boundary.KERNEL and (
        not proof.preallocated_outputs or proof.allocations_inside_boundary != 0
    ):
        raise ProfilerUsageError(f"bench_kernel_boundary_allocates: {op.op_id}")


def qualify_binding(
    op: SubgraphOpNode, descriptor: ObservedDescriptor, dispatch: DispatchProof, group: Group | None,
) -> RealizedBinding:
    _validate_descriptor(op, descriptor)
    _validate_dispatch(op, dispatch)
    if (group is None) != (op.comm is None):
        raise ProfilerUsageError(f"bench_realized_group_mismatch: {op.op_id}")
    if op.comm is not None and op.comm.group_intent.selection == "explicit" and (
        group.ordered_ranks != op.comm.group_intent.ordered_ranks
    ):
        raise ProfilerUsageError(f"bench_realized_group_mismatch: {op.op_id}")
    return RealizedBinding(op_id=op.op_id, slots=_canonical_aliases(descriptor.slots),
                           attributes=descriptor.attributes, ragged=descriptor.ragged,
                           proof=dispatch, group=group, comm=descriptor.comm)


def qualify_measurement(
    plan: ExecutionPlan, leaf: TimedLeaf, bound: tuple[RealizedBinding, ...],
    repeats: RepeatReceipt, env: MeasurementProvenance,
) -> OpMeasurement:
    if leaf not in plan.timed_leaves or tuple(binding.op_id for binding in bound) != leaf.timed_op_ids:
        raise ProfilerUsageError("bench_measurement_cut_mismatch")
    if any(binding.group is not None and binding.group.id != leaf.group_id for binding in bound):
        raise ProfilerUsageError("bench_measurement_group_mismatch")
    if tuple(rank for rank, _ in repeats.rank_samples_ns) != leaf.member_ranks:
        raise ProfilerUsageError("bench_measurement_membership_mismatch")
    samples = tuple(max(row) for row in zip(*(samples for _, samples in repeats.rank_samples_ns), strict=True))
    ordered = sorted(samples)
    if not ordered or ordered[0] <= 0:
        raise ProfilerUsageError("bench_measurement_invalid_repeat")
    return OpMeasurement(
        case_sha256=plan.case_sha256, execution_sha256=CODEC.digest("profiler-execution-plan", plan),
        env_sha256=env.environment_sha256, leaf=leaf, realized=bound, samples_ns=samples,
        p50_ns=ordered[ceil(len(ordered) * 0.5) - 1], p90_ns=ordered[ceil(len(ordered) * 0.9) - 1],
        cache_partition=repeats.cache_partition, source="silicon",
        timing_protocol_sha256=CODEC.digest("profiler-timing-protocol", plan.timing), provenance=env,
        payload_bytes=sum(binding.comm.logical_link_payload_bytes for binding in bound if binding.comm is not None),
        observed_hbm_bytes=repeats.observed_hbm_bytes, legacy_work_bytes=repeats.legacy_work_bytes,
    )
