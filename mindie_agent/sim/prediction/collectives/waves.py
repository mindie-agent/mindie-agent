# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded executable startup waves for generic all-to-all collectives.

[Role]
  Realize the declared startup model as an executable physical schedule: each
  wave owns a contiguous, balanced range of cyclic peer offsets, all sends in a
  wave start concurrently (bounded by the declared per-rank inflight window),
  and a rank enters its next wave only after its own sends and receives for the
  previous wave complete.  Every hop delay and all peer payloads are preserved.

[Invariants]
  * ``S`` in ``[1, G-1]`` partitions all ``G-1`` offsets exactly once; ``S=G-1``
    recovers serial peer phases and ``S=1`` permits all-peer concurrency.
  * No global barrier is introduced; only per-rank wave completion is a
    dependency.  Routing, framing, useful/wire bytes and receive caps are the
    existing topology ones.
  * Explicit ``steps`` controls ``S``; a source-bound recipe wins and is never
    silently replaced by this generic program.
  * Inflight work is bounded by the declared window and lazy offset iteration;
    no unlimited fabric bandwidth is invented.

[Timeouts & Locks]
  Pure construction plus Engine event submission; no I/O or locks.

[Side-Effect Policy]
  Submits causal Engine work only; returns immutable plan/program records.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypeVar, overload, runtime_checkable

from mindie_agent.sim.ir.domain_types import AxisName, CommunicatorId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_SHARDING_CONTRACT,
    OpShardingContract,
    PeerTrafficRow,
)
from mindie_agent.sim.ir.op_contracts import PeerTraffic as PeerTrafficDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.engine_types import (
    Event,
    EventCallback,
    TaskSubmissionFields,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import MessageFlow
from mindie_agent.sim.schema.json_wire import normalize_json

from .peer_traffic import PeerTraffic
from .ring_pairwise import (
    _collective_family_of,
    _collective_semantics,
    _CollectiveOp,
    _joint_complete,
    _physical_collective_spec,
    _ready_by_rank,
    _start_plan_groups,
)
from .transport import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    CollectiveTopologySpec,
    TopologySource,
    TransportOptions,
    _OnCompletion,
)

_RecipeValue = TypeVar("_RecipeValue")


if TYPE_CHECKING:
    from ..engine import Engine
    from ..program.binding import Recipe, RecipeContext
    from ..program.stages import KernelProgram
    from ..runtime.stage import ProgramRuntime

REL_TOL = 1e-12
ABS_TOL = 1e-9
OFFSET_FIRST = 1
DEFAULT_MAX_INFLIGHT: int | None = None
ALLTOALL_FAMILIES = frozenset({"alltoall", "alltoallv"})
NONLEGACY_STARTUP_MODES = frozenset({"ring", "log2", "concurrent", "topology"})
_BOUND_STATES = frozenset({"bound_measured", "bound_implementation"})


def _physical_peer_matrix(op: PhysicalKernelOp) -> Sequence[Sequence[float]]:
    spec = _physical_collective_spec(op)
    if spec is not None and spec.payload_matrix_bytes:
        return spec.payload_matrix_bytes
    sem = _collective_semantics(op)
    return sem.peer_bytes_matrix if (sem is not None and sem.peer_bytes_matrix) else ()


def collective_family(op: _CollectiveOp) -> str:
    return _collective_family_of(op)


def _collective_op_id(op: _CollectiveOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        return op.occurrence_key[3]
    return op.op_id


def _collective_stage(op: _CollectiveOp) -> int:
    if isinstance(op, PhysicalKernelOp):
        return op.occurrence_key[1]
    return op.sharding.source_stage.value_or(op.stage)


def _physical_sharding(op: PhysicalKernelOp) -> OpShardingContract:
    sem, spec = _collective_semantics(op), _physical_collective_spec(op)
    if sem is None and spec is None and not op.hccl_group.present:
        return EMPTY_OP_SHARDING_CONTRACT
    axis_name = spec.comm_axis if spec is not None else (sem.comm_domain if sem is not None else "")
    axis_slot = Slot.of(AxisName(axis_name)) if axis_name else EMPTY_SLOT
    coll_slot = (
        Slot.of(sem.collective_kind) if sem is not None
        else (Slot.of(spec.collective) if spec is not None else EMPTY_SLOT)
    )
    ranks = op.hccl_group.value.ranks if op.hccl_group.present else (sem.ordered_group_ranks if sem is not None else ())
    comm_id = (
        Slot.of(CommunicatorId(op.hccl_group.value.group_id))
        if op.hccl_group.present and op.hccl_group.value.group_id
        else EMPTY_SLOT
    )
    raw_matrix = _physical_peer_matrix(op)
    peer_slot = Slot.of(PeerTrafficDeclaration(
        model=Slot.of("matrix"),
        rows=tuple(
            PeerTrafficRow(r_idx, tuple(0.0 if c_idx == r_idx else float(v) for c_idx, v in enumerate(row)))
            for r_idx, row in enumerate(raw_matrix)
        ),
    )) if raw_matrix else EMPTY_SLOT
    return OpShardingContract(
        comm_axis=axis_slot, group_axis=axis_slot, collective=coll_slot,
        collective_id=comm_id, source_stage=Slot.of(op.occurrence_key[1]),
        group_ranks=ranks, peer_traffic=peer_slot,
    )


def _collective_sharding(op: _CollectiveOp) -> OpShardingContract:
    if isinstance(op, PhysicalKernelOp):
        return _physical_sharding(op)
    return op.sharding


def _physical_link_bytes(op: PhysicalKernelOp) -> float:
    raw_matrix = _physical_peer_matrix(op)
    if raw_matrix:
        return max((math.fsum(float(v) for c, v in enumerate(row) if c != r) for r, row in enumerate(raw_matrix)), default=0.0)
    spec = _physical_collective_spec(op)
    if spec is None:
        return 0.0
    api = float(spec.payload_bytes)
    if api <= 0.0:
        return float(max(spec.send_counts)) if (spec.collective == "alltoallv" and spec.send_counts) else 0.0
    sem = _collective_semantics(op)
    group_len = len(op.hccl_group.value.ranks) if op.hccl_group.present else (len(sem.ordered_group_ranks) if sem is not None else 0)
    if spec.collective == "allreduce":
        return (api * 2.0 * float(group_len - 1) / float(group_len)) if group_len > 1 else 0.0
    if spec.collective in {"reduce_scatter", "alltoall"}:
        return (api * float(group_len - 1) / float(group_len)) if group_len > 1 else 0.0
    if spec.collective == "allgather":
        return (api * float(group_len - 1)) if group_len > 1 else 0.0
    return api


def _logical_link_bytes(op: LogicalOpNode) -> float:
    if op.sharding.wire_bytes.present:
        return float(op.sharding.wire_bytes.value)
    rw = op.execution.lowering.resource_work
    return float(rw.value.hccl_bytes) if rw.present else 0.0


def _collective_link_bytes(op: _CollectiveOp) -> float:
    if isinstance(op, PhysicalKernelOp):
        return _physical_link_bytes(op)
    return _logical_link_bytes(op)


def _collective_api_bytes(op: _CollectiveOp) -> Slot[float]:
    if isinstance(op, PhysicalKernelOp):
        spec = _physical_collective_spec(op)
        return Slot.of(float(spec.payload_bytes)) if (spec is not None and spec.payload_bytes > 0) else EMPTY_SLOT
    return op.execution.memory.api_bytes_per_rank


def _physical_local_copy_bytes(op: PhysicalKernelOp) -> Slot[float]:
    raw_matrix = _physical_peer_matrix(op)
    diags = {float(row[i]) for i, row in enumerate(raw_matrix) if i < len(row)}
    if len(diags) == 1:
        val = next(iter(diags))
        if val > 0.0:
            return Slot.of(val)
    return EMPTY_SLOT


def _collective_local_copy_bytes(op: _CollectiveOp) -> Slot[float]:
    if isinstance(op, PhysicalKernelOp):
        return _physical_local_copy_bytes(op)
    return op.execution.memory.local_copy_bytes


def _collective_axis_default(op: _CollectiveOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        spec = _physical_collective_spec(op)
        if spec is not None:
            return spec.comm_axis
        sem = _collective_semantics(op)
        return sem.comm_domain if sem is not None else ""
    sem = _collective_semantics(op)
    return sem.comm_domain if sem is not None else ("pp" if op.sharding.destination_stage.present else "")


def _collective_is_megamoe(op: _CollectiveOp) -> bool:
    if isinstance(op, PhysicalKernelOp):
        return op.fused_expert_geometry.present
    return op.execution.moe.megamoe_geometry.present


def validate_wave_rounds(group_size: int, rounds: int) -> int:
    """Validate ``S`` against the nonempty cyclic-offset range."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ModelingError(f"collective_group_size_invalid:{group_size}")
    if isinstance(rounds, bool) or not isinstance(rounds, int):
        raise ModelingError(f"communication_round_count_invalid:{rounds}")
    if group_size <= 1 or rounds < 1 or rounds > group_size - 1:
        raise ModelingError(f"communication_round_count_invalid:{rounds}")
    return int(rounds)


def wave_ranges(group_size: int, rounds: int) -> tuple[tuple[int, int], ...]:
    """Contiguous balanced inclusive cyclic-offset ranges, one per wave."""
    validate_wave_rounds(group_size, rounds)
    offsets = group_size - 1
    return tuple(
        (OFFSET_FIRST + wave * offsets // rounds,
         (wave + 1) * offsets // rounds)
        for wave in range(rounds)
    )


def wave_offsets(group_size: int, rounds: int) -> Iterator[tuple[int, int]]:
    """Lazily iterate ``(wave, offset)`` pairs in ascending offset order."""
    for wave, (start, end) in enumerate(wave_ranges(group_size, rounds)):
        for offset in range(start, end + 1):
            yield wave, offset


@runtime_checkable
class _SourceBoundRecipe(Protocol):
    @property
    def source_bound(self) -> bool: ...


@runtime_checkable
class _NativeRecipe(Protocol):
    @property
    def native(self) -> bool: ...


@runtime_checkable
class _AlgorithmRecipe(Protocol):
    @property
    def algorithm(self) -> str | None: ...


def _source_bound(recipe: _RecipeValue) -> bool:
    return isinstance(recipe, _SourceBoundRecipe) and recipe.source_bound


def _is_native(recipe: _RecipeValue) -> bool:
    return isinstance(recipe, _NativeRecipe) and recipe.native


def _recipe_algorithm(recipe: _RecipeValue) -> str | None:
    return recipe.algorithm if isinstance(recipe, _AlgorithmRecipe) else None


@overload
def startup_waves_recipe(op: _CollectiveOp, recipe: Recipe, runtime_mode: str) -> Recipe: ...


@overload
def startup_waves_recipe(op: _CollectiveOp, recipe: Recipe | None, runtime_mode: str) -> Recipe | None: ...


def startup_waves_recipe(op: _CollectiveOp, recipe: Recipe | None, runtime_mode: str) -> Recipe | None:
    """Resolve the same generic replacement before and after preparation."""
    if (not _source_bound(recipe)
            and not _is_native(recipe)
            and not _recipe_algorithm(recipe)
            and startup_waves_selected(op, runtime_mode)):
        return RECIPE
    return recipe


def _is_bound_collective(op: _CollectiveOp) -> bool:
    if isinstance(op, PhysicalKernelOp):
        return op.abi_binding.binding_origin != "ideal_hardware_primitive"
    lowering = op.execution.lowering
    if op.source_boundary or lowering.implementation.value_or("") or lowering.selection.present:
        return True
    return bool(
        lowering.abi_id.value_or("")
        or (lowering.binding_state.present and lowering.binding_state.value in _BOUND_STATES)
    )


def startup_waves_selected(op: _CollectiveOp, runtime_mode: str) -> bool:
    """True for an unbound generic all-to-all in a wave startup mode."""
    if _is_bound_collective(op):
        return False
    if collective_family(op).strip().lower() not in ALLTOALL_FAMILIES:
        return False
    mode = runtime_mode.strip().lower()
    return ("concurrent" if mode == "direct" else mode) in NONLEGACY_STARTUP_MODES

@dataclass(frozen=True)
class _WaveGroupFields:
    ranks: tuple[int, ...]
    volumes: tuple[tuple[int, float], ...]
    startup_rounds: int
    topology: CollectiveTopologySpec = field(repr=False)
    peer_traffic: PeerTraffic | None = field(default=None, repr=False)
    max_inflight_per_rank: int | None = DEFAULT_MAX_INFLIGHT
    chunk_bytes: float | None = None
    hop_startup_us: float = 0.0
    receive_capacity_bytes_per_peer: float | None = None
    receive_buffer_id: str | None = None
    max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS


@dataclass(frozen=True, init=False)
class WaveGroup(_WaveGroupFields):
    """One all-to-all group executed as bounded startup waves."""

    def __init__(
        self, ranks: tuple[int, ...], volumes: tuple[tuple[int, float], ...], startup_rounds: int,
        topology: CollectiveTopologySpec | TopologySource, peer_traffic: PeerTraffic | None = None,
        max_inflight_per_rank: int | None = DEFAULT_MAX_INFLIGHT, chunk_bytes: float | None = None,
        hop_startup_us: float = 0.0,
        receive_capacity_bytes_per_peer: float | None = None, receive_buffer_id: str | None = None,
        max_physical_chunks: int | None = DEFAULT_MAX_PHYSICAL_CHUNKS,
    ) -> None:
        _WaveGroupFields.__init__(
            self,
            ranks, volumes, startup_rounds, CollectiveTopologySpec.snapshot(topology), peer_traffic,
            max_inflight_per_rank, chunk_bytes, hop_startup_us, receive_capacity_bytes_per_peer,
            receive_buffer_id, max_physical_chunks,
        )

    @property
    def _uses_chunked_transport(self) -> bool:
        return (
            self.chunk_bytes is not None
            or bool(self.hop_startup_us)
            or self.receive_capacity_bytes_per_peer is not None
        )

    def _submit_chunked_peer(
        self, engine: Engine, prefix: str, source: int, destination: int, payload: float,
        ready: Event, dest_ready: Event, *, owner: str,
        on_send_done: EventCallback, on_recv_done: EventCallback,
    ) -> None:
        recv_cap = (
            {destination: self.receive_capacity_bytes_per_peer}
            if self.receive_capacity_bytes_per_peer is not None else None
        )
        recv_buf = None
        if self.receive_capacity_bytes_per_peer is not None:
            buf_id = (
                self.receive_buffer_id
                or f"{self.topology.namespace}peer:{source}>{destination}"
            )
            recv_buf = {destination: buf_id}
        plan = self.topology.transport_plan(
            (MessageFlow(source, destination, payload),),
            chunk_bytes=self.chunk_bytes,
            hop_startup_us=self.hop_startup_us,
            receive_capacity_bytes=recv_cap,
            receive_buffer_id=recv_buf,
            max_physical_chunks=self.max_physical_chunks,
        )
        run = plan.start(
            engine, prefix, {source: ready, destination: dest_ready}, owner=owner,
        )
        engine.submit(
            prefix + ":sent",
            after=(run.send_completions[0],),
            owner=owner,
            on_complete=on_send_done,
            native_hook=True,
        )
        engine.submit(
            prefix + ":received",
            after=(run.completions[0], dest_ready),
            owner=owner,
            on_complete=on_recv_done,
            native_hook=True,
        )

    def _payload(self, source_index: int, destination_index: int, count: int) -> float:
        if self.peer_traffic is not None:
            return self.peer_traffic.payload(source_index, destination_index)
        if count <= 1:
            return 0.0
        return dict(self.volumes)[self.ranks[source_index]] / (count - 1)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        initial = _ready_by_rank(self.ranks, ready_by_rank)
        count = len(self.ranks)
        if count <= 1 or not any(dict(self.volumes).values()):
            return initial
        rounds = validate_wave_rounds(count, self.startup_rounds)
        if self.peer_traffic is not None:
            if self.peer_traffic.size != count:
                raise ModelingError("pairwise_collective_peer_group_size_mismatch")
            for index, rank in enumerate(self.ranks):
                if not math.isclose(
                        self.peer_traffic.row_total(index),
                        dict(self.volumes)[rank], rel_tol=REL_TOL, abs_tol=ABS_TOL):
                    raise ModelingError(
                        f"pairwise_collective_peer_row_total_mismatch:{rank}")
        waves = wave_ranges(count, rounds)
        complete = {rank: engine.future(f"{name}:rank{rank}:complete")
                    for rank in self.ranks}
        wave_index = [0] * count
        send_pending = [0] * count
        recv_pending = [0] * count
        pending: list[dict[int, int]] = [{} for _ in range(count)]
        queued: list[list[int]] = [[] for _ in range(count)]
        window = self.max_inflight_per_rank

        def parse_wave(index: int) -> tuple[int, int]:
            return waves[wave_index[index]]

        def retire(index: int) -> None:
            if wave_index[index] >= len(waves):
                event = complete[self.ranks[index]]
                if not event.done:
                    engine.resolve(event)

        def enter_next(index: int) -> None:
            if queued[index] or send_pending[index] or recv_pending[index]:
                return
            wave_index[index] += 1
            if wave_index[index] >= len(waves):
                retire(index)
                return
            begin(index)

        def deliver(_event: Event, /, *, index: int, wave: int) -> None:
            if wave < wave_index[index]:
                raise ModelingError("startup_wave_receive_wave_regressed")
            if wave > wave_index[index]:
                pending[index][wave] = pending[index].get(wave, 0) + 1
                return
            recv_pending[index] -= 1
            if recv_pending[index] < 0:
                raise ModelingError("startup_wave_receive_underflow")
            if recv_pending[index] == 0:
                pending[index].pop(wave, None)
            enter_next(index)

        def send_done(_event: Event, /, *, index: int) -> None:
            send_pending[index] -= 1
            if send_pending[index] < 0:
                raise ModelingError("startup_wave_send_underflow")
            if window is None or send_pending[index] < window:
                issue(index)
            enter_next(index)

        def issue(index: int) -> None:
            if not queued[index]:
                return
            send_pending[index] += 1
            source = self.ranks[index]
            wave = wave_index[index]
            offset = queued[index].pop(0)
            destination_index = (index + offset) % count
            destination = self.ranks[destination_index]
            payload = self._payload(index, destination_index, count)
            prefix = f"{name}:rank{source}:wave{wave}:offset{offset}"
            dependencies = [initial[source]]
            if payload:
                dependencies.append(initial[destination])
            ready = engine.submit(
                prefix + ":ready", after=tuple(dependencies), owner=owner,
                metadata=TaskSubmissionFields({"source_rank": source,
                          "destination_rank": destination,
                          "wave": wave, "offset": offset}))
            dispatched: EventCallback = partial(send_done, index=index)
            delivered: EventCallback = partial(deliver, index=destination_index, wave=wave)
            if payload and self._uses_chunked_transport:
                self._submit_chunked_peer(
                    engine, prefix, source, destination, payload,
                    ready, initial[destination], owner=owner,
                    on_send_done=dispatched,
                    on_recv_done=delivered,
                )
                return
            received_after = []
            no_hops = True
            if payload:
                message = self.topology.route_message(MessageFlow(source, destination, payload))
                previous = ready
                for hop_index, hop in enumerate(message.hops):
                    completion: _OnCompletion = {"on_complete": dispatched} if hop_index == 0 else {}
                    service = engine.submit(
                        f"{prefix}:hop{hop_index}:service", hop.demand,
                        after=(previous,), owner=owner, coupled=True,
                        native_hook=hop_index == 0, **completion,
                    )
                    previous = engine.submit(
                        f"{prefix}:hop{hop_index}:arrival", after=(service,),
                        latency=hop.latency_ms, owner=owner)
                received_after.append(previous)
                no_hops = not message.hops
            if no_hops:
                engine.submit(prefix + ":done", after=(ready,), owner=owner, on_complete=dispatched, native_hook=True)
            engine.submit(
                prefix + ":received",
                after=tuple(received_after) + (initial[destination],),
                owner=owner,
                on_complete=delivered,
                native_hook=True,
            )

        def begin(index: int) -> None:
            start, end = parse_wave(index)
            offsets = tuple(range(start, end + 1))
            recv_pending[index] = len(offsets) - int(
                pending[index].pop(wave_index[index], 0))
            queued[index] = list(offsets)
            if recv_pending[index] < 0:
                raise ModelingError("startup_wave_receive_underflow")
            limit = len(offsets) if window is None else min(window, len(offsets))
            for _ in range(limit):
                issue(index)
            enter_next(index)

        for index in range(count):
            begin(index)
        return complete


@dataclass(frozen=True)
class WavePlan:
    family: str
    groups: tuple[WaveGroup, ...]
    startup_rounds: int | None = None

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({rank for group in self.groups for rank in group.ranks}))

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)

        events = self.start_participants(
            engine, name, {rank: ready for rank in self.ranks}, owner=owner)
        return _joint_complete(engine, name, events.values(), ready, owner)

    def start_participants(
        self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
    ) -> dict[int, Event]:
        return _start_plan_groups(self.groups, self.ranks, engine, name, ready_by_rank, owner=owner, error_prefix="startup_waves")

    def validate_path_model(self, path_model: str | None) -> None:
        if path_model is not None:
            raise ModelingError(
                f"startup_waves_path_model_unsupported:{path_model}")


def _require_wave_plan(plan: _RecipeValue) -> WavePlan:
    if isinstance(plan, WavePlan):
        return plan
    raise ModelingError("startup_waves_requires_wave_plan")


@dataclass(frozen=True)
class StartupWaves:
    """Generic executable recipe for a declared nonlegacy startup model."""

    algorithm = "startup_waves"

    def lower(self, context: RecipeContext) -> KernelProgram:
        from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage

        if any(amount for role, amount in context.native_work.items()
               if role != "link"):
            raise ModelingError("startup_waves_requires_transport_only_work")
        if context.collective_plan is None:
            if not context.native_work.get("link"):
                return KernelProgram((), minimum_ms=context.minimum_ms)
            raise ModelingError("startup_waves_requires_bound_topology")
        plan = _require_wave_plan(context.collective_plan())
        rounds = plan.startup_rounds
        if rounds is None:
            raise ModelingError("startup_waves_requires_resolved_startup_rounds")
        raw_options = context.transport_options
        options = (
            raw_options if isinstance(raw_options, TransportOptions)
            else TransportOptions.from_mapping(normalize_json(raw_options))
        )

        hop_startup = Slot.of(options.hop_startup_us) if options.hop_startup_us else EMPTY_SLOT
        groups = tuple(
            WaveGroup(
                group.ranks, group.volumes, rounds, group.topology,
                peer_traffic=group.peer_traffic,
                max_inflight_per_rank=(options.max_inflight_per_rank.value
                                       if options.max_inflight_per_rank.present else group.max_inflight_per_rank),
                chunk_bytes=options.chunk_bytes.value if options.chunk_bytes.present else group.chunk_bytes,
                hop_startup_us=hop_startup.value_or(group.hop_startup_us),
                receive_capacity_bytes_per_peer=(options.receive_capacity_bytes_per_peer.value
                                                 if options.receive_capacity_bytes_per_peer.present
                                                 else group.receive_capacity_bytes_per_peer),
                receive_buffer_id=(options.receive_buffer_id.value if options.receive_buffer_id.present
                                   else group.receive_buffer_id),
                max_physical_chunks=(
                    (options.max_physical_chunks.value if options.max_physical_chunks.present else None)
                    if raw_options is not None
                    else group.max_physical_chunks
                ),
            )
            for group in plan.groups
        )
        return KernelProgram(
            (Stage("startup_waves", program=Slot.of(WavePlan(
                plan.family, groups, rounds))),),
            minimum_ms=context.minimum_ms)


RECIPE = StartupWaves()
