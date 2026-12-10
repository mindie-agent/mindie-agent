# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical P/D transfer and handoff contracts.

[Role] Validate transfer regions, endpoint ownership and release dependencies.
[Invariants] Source readiness, destination grant and consumer release are distinct.
[Timeouts & Locks] Validation is bounded by the declared transfer and event records.
[Side-Effect Policy] Constructs handoff records and dependency lists in memory.
"""
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.ir.workload_distribution import HandoffDemand
from mindie_agent.sim.prediction.runtime.contracts import (
    AllocationBinding,
    AllocationKey,
    Event,
    OccurrenceKey,
    PoolKey,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import MessageFlow
from mindie_agent.sim.schema.json_wire import WireEncoder

_Input = TypeVar("_Input")
_Interval = tuple[int, int] | tuple[()]
_Work = Mapping[str, float] | Iterable[tuple[str, float]]
_RankBytes = Mapping[int, int] | Iterable[tuple[int, int]]
_RankBuffers = Mapping[int, str] | Iterable[tuple[int, str]]
_ReleaseEvents = Mapping[int, Event | Sequence[Event]] | Event | Sequence[Event]
_ReceiveRank = tuple[str, int, int]
_ReceivePool = tuple[int, int, tuple[int, ...]]
_UINT64_MAX = (1 << 64) - 1


def _non_negative_number(value: _Input, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelingError(f"{label}_invalid:{value}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ModelingError(f"{label}_invalid:{value}")
    return result


def _strict_positive_int(value: _Input, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelingError(f"{label}_invalid:{value}")
    return value


@dataclass(frozen=True, slots=True)
class PDTransfer:
    """One directed physical-rank shard inside a request handoff."""

    source_rank: int
    destination_rank: int
    payload_bytes: int
    source_stage: int = 0
    destination_stage: int = 0
    source_layers: tuple[int, ...] = ()
    destination_layers: tuple[int, ...] = ()
    component: str = "kv"
    source_version: int = 0
    destination_version: int = 0
    source_heads: _Interval = ()
    destination_heads: _Interval = ()
    source_token_span: _Interval = ()
    destination_token_span: _Interval = ()
    producer: str = ""
    output: str = ""
    #: Physical destination domain.  ``hbm`` is a decode NPU receive buffer;
    #: ``host`` is the shared Host DRAM copy made once by the SFA RD2H
    #: connector.  A host transfer still names the decode rank whose replica
    #: owns that host buffer, but it does not consume that rank's HBM footprint.
    destination_tier: str = "hbm"
    source_storage: str = ""
    destination_storage: str = ""
    #: Half-open bounds in each storage. Each row covers ``row_bytes`` bytes
    #: at the respective stride within its bound.
    source_byte_range: _Interval = ()
    destination_byte_range: _Interval = ()
    source_scope: str = ""
    destination_scope: str = ""
    row_count: int = 1
    source_stride_bytes: int = 0
    destination_stride_bytes: int = 0
    tokens_per_row: int = 1
    rail_id: int | str | None = None

    @property
    def row_bytes(self) -> int:
        return self.payload_bytes // self.row_count

    @property
    def transport_bytes(self) -> int:
        return self.payload_bytes

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "source_rank": self.source_rank,
            "destination_rank": self.destination_rank,
            "payload_bytes": self.payload_bytes,
            "transport_bytes": self.transport_bytes,
            "source_stage": self.source_stage,
            "destination_stage": self.destination_stage,
            "source_layers": encode(self.source_layers),
            "destination_layers": encode(self.destination_layers),
            "component": self.component,
            "source_version": self.source_version,
            "destination_version": self.destination_version,
            "source_heads": encode(self.source_heads),
            "destination_heads": encode(self.destination_heads),
            "source_token_span": encode(self.source_token_span),
            "destination_token_span": encode(self.destination_token_span),
            "producer": self.producer,
            "output": self.output,
            "destination_tier": self.destination_tier,
            "source_storage": self.source_storage,
            "destination_storage": self.destination_storage,
            "source_byte_range": encode(self.source_byte_range),
            "destination_byte_range": encode(self.destination_byte_range),
            "row_count": self.row_count,
            "row_bytes": self.row_bytes,
            "source_stride_bytes": self.source_stride_bytes,
            "destination_stride_bytes": self.destination_stride_bytes,
            "source_scope": self.source_scope,
            "destination_scope": self.destination_scope,
            "tokens_per_row": self.tokens_per_row,
            **({"rail_id": self.rail_id} if self.rail_id is not None else {}),
        }

    def __post_init__(self) -> None:
        if (isinstance(self.source_rank, bool)
                or not isinstance(self.source_rank, int)
                or isinstance(self.destination_rank, bool)
                or not isinstance(self.destination_rank, int)):
            raise ModelingError("pd_transfer_requires_integer_ranks")
        _strict_positive_int(self.payload_bytes, "pd_transfer_payload_requires_positive_int_bytes")
        _strict_positive_int(self.row_count, "pd_transfer_row_count")
        _strict_positive_int(self.tokens_per_row, "pd_transfer_tokens_per_row")
        if self.payload_bytes > _UINT64_MAX or self.payload_bytes % self.row_count:
            raise ModelingError("pd_transfer_invalid_row_payload")
        for stride in (self.source_stride_bytes, self.destination_stride_bytes):
            if (type(stride) is not int or not 0 <= stride <= _UINT64_MAX
                    or (self.row_count > 1 and stride < self.row_bytes)):
                raise ModelingError("pd_transfer_invalid_row_stride")
        for name, value in (
            ("source_stage", self.source_stage), ("destination_stage", self.destination_stage),
            ("source_version", self.source_version), ("destination_version", self.destination_version),
        ):
            _validate_nonnegative_int(value, name)
        for name, layers in (
            ("source_layers", self.source_layers), ("destination_layers", self.destination_layers),
        ):
            _validate_layers(layers, name)
        _validate_text(self.component, "component", nonempty=True)
        for name, span in (
            ("source_heads", self.source_heads), ("destination_heads", self.destination_heads),
            ("source_token_span", self.source_token_span),
            ("destination_token_span", self.destination_token_span),
        ):
            if span:
                _validate_interval(span, name)
        if self.destination_tier not in {"hbm", "host"}:
            raise ModelingError(
                f"pd_transfer_destination_tier_invalid:{self.destination_tier}")
        for name, text in (
            ("producer", self.producer), ("output", self.output),
            ("source_storage", self.source_storage), ("destination_storage", self.destination_storage),
            ("source_scope", self.source_scope), ("destination_scope", self.destination_scope),
        ):
            _validate_text(text, name)
        for name, bounds, stride in (
            ("source_byte_range", self.source_byte_range, self.source_stride_bytes),
            ("destination_byte_range", self.destination_byte_range, self.destination_stride_bytes),
        ):
            if bounds:
                extent = self.row_bytes + (self.row_count - 1) * stride
                _validate_interval(bounds, name, extent=extent)


def _validate_nonnegative_int(value: _Input, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"pd_transfer_{name}_invalid")


def _validate_layers(values: tuple[int, ...], name: str) -> None:
    _validate_tuple(values, name)
    for value in values:
        _validate_nonnegative_int(value, name)


def _validate_tuple(value: _Input, name: str) -> None:
    if not isinstance(value, tuple):
        raise ModelingError(f"pd_transfer_{name}_invalid")


def _validate_text(value: _Input, name: str, *, nonempty: bool = False) -> None:
    if not isinstance(value, str) or (nonempty and not value):
        raise ModelingError(f"pd_transfer_{name}_invalid")


def _validate_interval(span: tuple[int, int], name: str, *, extent: int | None = None) -> None:
    _validate_tuple(span, name)
    if len(span) != 2:
        raise ModelingError(f"pd_transfer_{name}_invalid")
    lo, hi = span
    _validate_nonnegative_int(lo, name)
    _validate_nonnegative_int(hi, name)
    if lo > hi or (extent is not None and (hi > _UINT64_MAX or hi - lo != extent)):
        raise ModelingError(f"pd_transfer_{name}_invalid")


@dataclass(frozen=True, slots=True)
class PDPortWork:
    resource: str
    amount: float


@dataclass(frozen=True, slots=True)
class _PDHandoffFields:
    request_id: str
    transfers: tuple[PDTransfer, ...]
    memory_demands: tuple[PDPortWork, ...] = ()
    receive_capacity_bytes: tuple[tuple[int, int], ...] = ()
    receive_buffer_ids: tuple[tuple[int, str], ...] = ()
    receive_pool_capacity_bytes: tuple[tuple[int, int], ...] = ()
    receive_host_bytes: tuple[tuple[int, int], ...] = ()
    demand: HandoffDemand | None = None


class PDHandoff(_PDHandoffFields):
    """Actual request/rank/stage/chunk/destination-receive binding.

    ``transfers`` own the directed physical shards.  ``receive_capacity_bytes``
    and ``receive_buffer_ids`` bind each destination rank to the decode pool's
    physical receive allocation; no global endpoint is invented.  ``memory_work``
    carries the prefill/decode stage HBM demands separately from wire payload.
    A transfer with ``destination_tier == "host"`` is the single SFA RD2H copy
    into shared Host DRAM: it is real wire/source work but not that rank's HBM
    receive footprint.  C (pool budget) and F (this call's footprint) therefore
    stay separate for both HBM and host domains.
    """

    __slots__ = ()

    def __init__(
        self,
        request_id: str,
        transfers: tuple[PDTransfer, ...],
        memory_work: tuple[tuple[str, float], ...] | None = None,
        receive_capacity_bytes: tuple[tuple[int, int], ...] = (),
        receive_buffer_ids: tuple[tuple[int, str], ...] = (),
        receive_pool_capacity_bytes: tuple[tuple[int, int], ...] = (),
        receive_host_bytes: tuple[tuple[int, int], ...] = (),
        demand: HandoffDemand | None = None,
        *,
        memory_demands: tuple[PDPortWork, ...] = (),
    ) -> None:
        if memory_work is not None:
            memory_demands = tuple(PDPortWork(resource, amount) for resource, amount in memory_work)
        _PDHandoffFields.__init__(
            self, request_id, transfers, memory_demands, receive_capacity_bytes, receive_buffer_ids,
            receive_pool_capacity_bytes, receive_host_bytes, demand,
        )
        self.__post_init__()

    @property
    def memory_work(self) -> tuple[tuple[str, float], ...]:
        return tuple((row.resource, row.amount) for row in self.memory_demands)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ModelingError("pd_handoff_requires_request_id")
        if any(not isinstance(item, PDTransfer) for item in self.transfers):
            raise ModelingError("pd_handoff_transfer_record_invalid")
        if self.demand is not None and (
            not isinstance(self.demand, HandoffDemand)
            or self.demand.request_id != self.request_id
            or self.demand.receive_storage not in ("alias_final", "staging")
            or self.demand.kv_transfer_bytes + self.demand.mandatory_terminal_state_bytes
            != sum(item.payload_bytes for item in self.transfers)
        ):
            raise ModelingError(f"pd_handoff_demand_mismatch:{self.request_id}")
        if not self.transfers:
            return
        totals: defaultdict[int, int] = defaultdict(int)
        host_totals: defaultdict[int, int] = defaultdict(int)
        for item in self.transfers:
            if item.destination_tier == "host":
                host_totals[item.destination_rank] += item.transport_bytes
            else:
                totals[item.destination_rank] += item.transport_bytes
        capacities = dict(self.receive_capacity_bytes)
        if len(capacities) != len(self.receive_capacity_bytes):
            raise ModelingError("pd_handoff_duplicate_receive_capacity")
        for rank, value in capacities.items():
            if (isinstance(rank, bool) or not isinstance(rank, int)
                    or isinstance(value, bool) or not isinstance(value, int)
                    or value <= 0):
                raise ModelingError(
                    f"pd_handoff_receive_capacity_invalid:{rank}:{value}")
        buffers = dict(self.receive_buffer_ids)
        if len(buffers) != len(self.receive_buffer_ids):
            raise ModelingError("pd_handoff_duplicate_receive_buffer")
        for rank, buffer_id in buffers.items():
            if (isinstance(rank, bool) or not isinstance(rank, int)
                    or not isinstance(buffer_id, str) or not buffer_id):
                raise ModelingError(
                    f"pd_handoff_receive_buffer_invalid:{rank}:{buffer_id}")
        for rank, value in capacities.items():
            if rank not in totals:
                raise ModelingError(f"pd_handoff_capacity_without_destination:{rank}")
            if value < totals[rank]:
                raise ModelingError(
                    "pd_handoff_receive_capacity_below_physical_shard:"
                    f"{rank}:{value}<{totals[rank]}")
        pool_capacities = dict(self.receive_pool_capacity_bytes)
        if len(pool_capacities) != len(self.receive_pool_capacity_bytes):
            raise ModelingError("pd_handoff_duplicate_pool_capacity")
        for rank, value in pool_capacities.items():
            if rank not in capacities:
                raise ModelingError(
                    f"pd_handoff_pool_capacity_without_destination:{rank}")
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ModelingError(
                    f"pd_handoff_pool_capacity_invalid:{rank}:{value}")
            # C may legitimately be smaller than this call's F: that is a
            # real backpressure fact, not a record error.  The whole-message
            # submit refuses it with zero issue in submit_handoff().
        seen_resources: set[str] = set()
        for key, amount in self.memory_work:
            if key in seen_resources:
                raise ModelingError(f"pd_duplicate_physical_port:{key}")
            seen_resources.add(key)
            if not isinstance(key, str) or not key:
                raise ModelingError("pd_handoff_memory_resource_invalid")
            if not math.isfinite(amount) or amount < 0:
                raise ModelingError(
                    f"pd_handoff_memory_work_invalid:{key}:{amount}")
        host_capacity = dict(self.receive_host_bytes)
        if len(host_capacity) != len(self.receive_host_bytes):
            raise ModelingError("pd_handoff_duplicate_host_capacity")
        for rank, value in host_capacity.items():
            if (isinstance(rank, bool) or not isinstance(rank, int)
                    or isinstance(value, bool) or not isinstance(value, int)
                    or value <= 0):
                raise ModelingError(
                    f"pd_handoff_host_capacity_invalid:{rank}:{value}")
            if rank not in host_totals:
                raise ModelingError(
                    f"pd_handoff_host_capacity_without_host_transfer:{rank}")
            if value < host_totals[rank]:
                raise ModelingError(
                    "pd_handoff_host_capacity_below_host_shard:"
                    f"{rank}:{value}<{host_totals[rank]}")

    @classmethod
    def build(
        cls, request_id: str, transfers: Iterable[PDTransfer], *, memory_work: _Work = (),
        receive_capacity_bytes: _RankBytes | None = None,
        receive_buffer_ids: _RankBuffers | None = None,
        receive_pool_capacity_bytes: _RankBytes | None = None,
        receive_host_bytes: _RankBytes | None = None,
        demand: HandoffDemand | None = None,
    ) -> "PDHandoff":
        transfers = tuple(transfers)
        totals: defaultdict[int, int] = defaultdict(int)
        host_totals: defaultdict[int, int] = defaultdict(int)
        for item in transfers:
            if item.destination_tier == "host":
                host_totals[item.destination_rank] += item.transport_bytes
            else:
                totals[item.destination_rank] += item.transport_bytes
        if receive_capacity_bytes is None:
            capacity = tuple(sorted(totals.items()))
        elif isinstance(receive_capacity_bytes, Mapping):
            capacity = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_receive_capacity"))
                for rank, value in receive_capacity_bytes.items()))
        else:
            capacity = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_receive_capacity"))
                for rank, value in receive_capacity_bytes))
        if receive_buffer_ids is None:
            buffers = tuple((rank, f"pd:{request_id}:rank{rank}")
                            for rank in sorted(totals))
        elif isinstance(receive_buffer_ids, Mapping):
            buffers = tuple(sorted(
                (int(rank), str(value)) for rank, value in receive_buffer_ids.items()))
        else:
            buffers = tuple(sorted(
                (int(rank), str(value)) for rank, value in receive_buffer_ids))
        memory: tuple[tuple[str, float], ...] = (tuple(memory_work.items()) if isinstance(memory_work, Mapping)
                  else tuple(memory_work))
        if receive_pool_capacity_bytes is None:
            buf_map = dict(buffers)
            grouped_cap: defaultdict[str, int] = defaultdict(int)
            for rank, value in capacity:
                buf_id = buf_map.get(rank, f"{request_id}:rank{rank}")
                grouped_cap[buf_id] += value
            pool_capacity = tuple(
                (rank, grouped_cap[buf_map.get(rank, f"{request_id}:rank{rank}")])
                for rank, _value in capacity
            )
        elif isinstance(receive_pool_capacity_bytes, Mapping):
            pool_capacity = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_pool_capacity"))
                for rank, value in receive_pool_capacity_bytes.items()))
        else:
            pool_capacity = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_pool_capacity"))
                for rank, value in receive_pool_capacity_bytes))
        if receive_host_bytes is None:
            host = tuple(sorted(host_totals.items()))
        elif isinstance(receive_host_bytes, Mapping):
            host = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_host_capacity"))
                for rank, value in receive_host_bytes.items()))
        else:
            host = tuple(sorted(
                (int(rank), _strict_positive_int(value, "pd_handoff_host_capacity"))
                for rank, value in receive_host_bytes))
        return cls(str(request_id), transfers, memory, capacity, buffers,
                   pool_capacity, host, demand)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted({item.source_rank for item in self.transfers}
                            | {item.destination_rank for item in self.transfers}))

    def flows(self) -> tuple[MessageFlow, ...]:
        return tuple(
            MessageFlow(item.source_rank, item.destination_rank, float(item.transport_bytes),
                        rail_id=Slot.of(item.rail_id) if item.rail_id is not None else EMPTY_SLOT)
            for item in self.transfers
        )

    def hbm_transfers(self) -> tuple[PDTransfer, ...]:
        return tuple(item for item in self.transfers
                     if item.destination_tier == "hbm")

    def host_transfers(self) -> tuple[PDTransfer, ...]:
        return tuple(item for item in self.transfers
                     if item.destination_tier == "host")

    def source_ledger_bindings(
        self, domain: str, ready: Mapping[int, Event],
    ) -> dict[int, tuple[AllocationBinding, ...]]:
        """Bind the declared source planes and generations to the prefill ledger."""
        planes: defaultdict[int, set[tuple[str, tuple[int, ...], str, int]]] = defaultdict(set)
        for transfer in self.transfers:
            planes[transfer.source_rank].add((
                transfer.source_storage or self.request_id, transfer.source_layers,
                transfer.component, transfer.source_version,
            ))
        return {
            rank: tuple(
                AllocationBinding(
                    key=AllocationKey(
                        occurrence=OccurrenceKey(
                            runtime_uid=ready[rank].runtime_uid, launch=ready[rank].sequence,
                            rank=rank, op_id=self.request_id,
                        ),
                        scope_kind="pd_source", scope_ordinal=0, symbol=index, generation=generation,
                    ),
                    pool=PoolKey(physical_domain=domain, rank=rank, tier="hbm", name="pd_source"),
                    storage=f"{storage}:{layers}:{component}", amount=0, access="read", acquire=False,
                )
                for index, (storage, layers, component, generation) in enumerate(sorted(items))
            )
            for rank, items in planes.items()
        }

    def capacity_for(self, rank: int) -> float | None:
        for destination, value in self.receive_capacity_bytes:
            if destination == rank:
                return float(value)
        return None

    def resolved_receive_pools(self) -> tuple[dict[int, _ReceiveRank], dict[str, _ReceivePool]]:
        """Return per-destination bindings and per-pool aggregate footprints."""
        capacities = dict(self.receive_capacity_bytes)
        pool_capacities = dict(self.receive_pool_capacity_bytes)
        buffers = dict(self.receive_buffer_ids)
        per_rank: dict[int, _ReceiveRank] = {}
        by_buffer: dict[str, _ReceivePool] = {}
        for destination, footprint in sorted(capacities.items()):
            buffer_id = buffers.get(
                destination, f"{self.request_id}:rank{destination}")
            pool_cap = pool_capacities.get(destination, footprint)
            per_rank[destination] = (buffer_id, int(footprint), int(pool_cap))
            total, first_capacity, ranks = by_buffer.get(buffer_id, (0, pool_cap, ()))
            by_buffer[buffer_id] = (total + footprint, first_capacity, (*ranks, destination))
        return per_rank, by_buffer


def _normalize_releases(release_events: _ReleaseEvents | None) -> dict[int, tuple[Event, ...]] | None:
    """Return destination release events keyed by transport endpoint rank."""
    if release_events is None:
        return None
    items: Iterable[tuple[int, Event | Sequence[Event]]]
    if isinstance(release_events, Mapping):
        items = release_events.items()
    else:
        items = ((1, release_events),)
    return {int(rank): (value,) if isinstance(value, Event) else tuple(value)
            for rank, value in items}


@dataclass(frozen=True, slots=True)
class PDLayerHandoff:
    """An ordered encoder or prefill publication and its receiving device service."""

    handoff: PDHandoff
    published: Event
    granted: Event
    receiver_ready: Event
    receive_work: tuple[PDPortWork, ...]


def circular_kv_transfers(
    key: PDTransfer, value: PDTransfer, *, capacity: int, offset: int,
) -> tuple[PDTransfer, ...]:
    """Split a circular source copy into descriptor ranges for the K and V planes."""
    if (type(capacity) is not int or type(offset) is not int or not 0 <= offset < capacity
            or key.component != "gqa_k" or value.component != "gqa_v"):
        raise ModelingError("pd_invalid_circular_kv_copy")
    transfers: list[PDTransfer] = []
    for plane in (key, value):
        if (plane.row_count != 1 or plane.payload_bytes > capacity
                or not plane.source_byte_range or not plane.destination_byte_range):
            raise ModelingError(f"pd_invalid_circular_kv_plane:{plane.component}")
        base = plane.source_byte_range[0]
        destination = plane.destination_byte_range[0]
        first = min(plane.payload_bytes, capacity - offset)
        for source_offset, count in ((offset, first), (0, plane.payload_bytes - first)):
            if count:
                transfers.append(replace(
                    plane, payload_bytes=count,
                    source_byte_range=(base + source_offset, base + source_offset + count),
                    destination_byte_range=(destination, destination + count),
                ))
                destination += count
    return tuple(transfers)
