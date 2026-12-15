# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical connector service for P/D handoffs.

[Role] Submit causal transfers and account for wire, memory and receiver residency.
[Invariants] Source HBM reads, wire transmission, and post-propagation destination HBM
  writes stream causally per chunk; receive buffers share one physical Engine pool per
  buffer id; simultaneous live reservations and arrivals/consumptions conserve bytes.
[Timeouts & Locks] Chunk issuance is bounded. All waits are virtual Engine events.
[Side-Effect Policy] Submits Engine tasks and updates connector counters only after preflight.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

from mindie_agent.sim.ir.bindings import FabricPortKey
from mindie_agent.sim.ir.total_values import JsonNull, Slot
from mindie_agent.sim.prediction.runtime.contracts import AllocationKey
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.prediction.runtime.ledger import Ledger
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Link
from mindie_agent.sim.schema.hardware_links import MessageFlow
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonValue,
    PlainJsonValue,
    is_wire_null,
    plain_json_object,
    wire_mapping,
)
from mindie_agent.sim.schema.stack_contracts import PdKvTransferSpec

from ..collectives.plans import _TopologyPlansMixin
from ..collectives.transport import FabricTopologySpec, TransportPlan, chunk_size_at
from ..communication import RoutedHop, RoutedMessage
from ..engine import Allocation, Engine, Event, Resource
from ..topology import TransportOptions
from .handoff import (
    PDHandoff,
    PDLayerHandoff,
    PDTransfer,
    _non_negative_number,
    _normalize_releases,
)

_Work = Mapping[str, float] | Iterable[tuple[str, float]]
_Scope = tuple[int | None, int | None, str | None]
_EndpointWork = list[tuple[str, float, _Scope]]
_RankReady = Mapping[int, Event]
_ReadyGroups = Mapping[int, Event | Sequence[Event]]
_Releases = _ReadyGroups | Event | Sequence[Event]
_Callbacks = Mapping[int, Callable[[], None]]
_ChunkArrival = Callable[[float, float], None]
_ReceiveRanks = Mapping[int, tuple[str, int, int]]
_RankEndpoints = tuple[tuple[int, float | None, str | None], ...]
_ConnectorValue = (
    str | int | float | None | dict[str, PlainJsonValue] | list[int] | list[str]
    | dict[int, int] | dict[int, tuple[float | None, str | None]]
    | dict[str, float] | dict[str, str] | dict[str, str | int | float | list[str] | dict[str, float]]
)


@dataclass(frozen=True, slots=True)
class _ReceiveState:
    resident: dict[int, float]
    peak_resident: dict[int, float]
    reserved: dict[int, float]
    peak_reserved: dict[int, float]
    unknowns: set[str]


class _ConsumerShare(TypedDict):
    event: Event
    used: float

_MAX_PHYSICAL_CHUNKS = 4096
_MS_PER_S = 1000.0
_FLOAT_ABS_TOL = 1e-9
_FLOAT_REL_TOL = 1e-12
_SOURCE_PREFIXES = ("prefill:", "prefill_", "src:", "src_", "source:", "source_")
_DEST_PREFIXES = (
    "decode:", "decode_", "dst:", "dst_", "dest:", "dest_", "destination:", "destination_",
)
_REPLICA_TOKEN_RE = re.compile(r"(?:^|[@:_/-])r(\d+)(?=$|[@:_/-])")
_STAGE_TOKEN_RE = re.compile(r"(?:^|[@:_/-])s(\d+)(?=$|[@:_/-])")
_TIER_SPLIT_RE = re.compile(r"[:@._/-]+")
_HOST_TIER_TOKENS = frozenset({"host", "dram", "ddr", "cpu"})
_HBM_TIER_TOKENS = frozenset({"hbm", "memory"})


def _parse_tier_token(text: str) -> str | None:
    tokens = set(_TIER_SPLIT_RE.split(str(text).lower()))
    if tokens & _HOST_TIER_TOKENS:
        return "host"
    if tokens & _HBM_TIER_TOKENS:
        return "hbm"
    return None


def _parse_replica_token(text: str) -> int | None:
    matches = list(_REPLICA_TOKEN_RE.finditer(str(text).lower()))
    return int(matches[-1].group(1)) if matches else None


def _parse_stage_token(text: str) -> int | None:
    matches = list(_STAGE_TOKEN_RE.finditer(str(text).lower()))
    return int(matches[-1].group(1)) if matches else None


def _classify_memory_resource(name: str) -> tuple[str, tuple[int | None, int | None, str | None]]:
    """Classify a memory resource name into role and ``(replica, stage, tier)`` scope."""
    text = str(name)
    low = text.lower()
    scope = (_parse_replica_token(low), _parse_stage_token(low), _parse_tier_token(low))
    if low in {"src", "source", "prefill"} or low.startswith(_SOURCE_PREFIXES):
        return "source", scope
    if low in {"dst", "dest", "destination", "decode"} or low.startswith(_DEST_PREFIXES):
        return "destination", scope
    return "shared", scope


def _partition_memory_work(memory_work: _Work) -> tuple[_EndpointWork, _EndpointWork, list[tuple[str, float]]]:
    """Split memory work mapping/items into source, destination, and shared entries."""
    items: Iterable[tuple[str, float]] = memory_work.items() if isinstance(memory_work, Mapping) else memory_work
    src_items, dst_items, shared_items = [], [], []
    for key, raw_value in items:
        amount = float(raw_value)
        if amount <= 0.0:
            continue
        role, scope = _classify_memory_resource(str(key))
        if role == "source":
            src_items.append((str(key), amount, scope))
        elif role == "destination":
            dst_items.append((str(key), amount, scope))
        else:
            shared_items.append((str(key), amount))
    return src_items, dst_items, shared_items


def _transfer_scope(transfer: PDTransfer, side: str) -> tuple[int | None, int, str]:
    if side == "source":
        rep = _parse_replica_token(transfer.source_scope)
        if rep is None:
            rep = _parse_replica_token(transfer.source_storage)
        src_scope_tier = _parse_tier_token(transfer.source_scope)
        if src_scope_tier is not None:
            tier = src_scope_tier
        else:
            src_storage_low = str(transfer.source_storage).lower()
            tier = (
                "host" if src_storage_low.startswith(("pd:host:", "host:", "host_"))
                else "hbm"
            )
        return rep, int(transfer.source_stage), tier
    rep = _parse_replica_token(transfer.destination_scope)
    if rep is None:
        rep = _parse_replica_token(transfer.destination_storage)
    tier = str(transfer.destination_tier or "hbm").lower()
    return rep, int(transfer.destination_stage), tier


def _matching_transfer_indices(
    transfers: Sequence[PDTransfer] | None, side: str, scope: tuple[int | None, int | None, str | None],
) -> list[int]:
    if transfers is None:
        return []
    replica, stage, tier = scope
    scopes = [_transfer_scope(t, side) for t in transfers]

    def _filter(req_rep: int | None, req_stage: int | None, req_tier: str | None) -> list[int]:
        return [
            idx for idx, (t_rep, t_stage, t_tier) in enumerate(scopes)
            if (req_stage is None or t_stage == req_stage)
            and (req_tier is None or t_tier == req_tier)
            and (req_rep is None or t_rep == req_rep)
        ]

    for req_rep, req_stage, req_tier in (
        (replica, stage, tier),
        (None, stage, tier),
        (None, stage, None),
    ):
        matched = _filter(req_rep, req_stage, req_tier)
        if matched:
            return matched
    return []


def _plan_wire_and_transactions(plan: TransportPlan, *, track_transactions: bool) -> tuple[float, int | None, int]:
    wire = sum(
        hop.wire_bytes for path in plan.flows
        for chunk in path.chunks for hop in chunk.hops
    )
    transactions = (
        sum(
            hop.transactions or 0 for path in plan.flows
            for chunk in path.chunks for hop in chunk.hops
        )
        if track_transactions
        else None
    )
    chunks = sum(len(path.chunks) for path in plan.flows)
    return wire, transactions, chunks


def _validate_plan_chunks(plan: TransportPlan) -> tuple[int, ...]:
    """Force bounded-chunk validation before creating pools or submitting tasks."""
    return tuple(len(path.chunks) for path in plan.flows)


def _build_flow_memory_weights(plan: TransportPlan, memory_work: _Work, transfers: Sequence[PDTransfer] | None = None) -> list[dict[str, float]]:
    """Allocate declared memory work proportionally across matching flows (0-byte drift)."""
    n_flows = len(plan.flows)
    per_flow: list[dict[str, float]] = [{} for _ in range(n_flows)]
    if not n_flows:
        return per_flow
    src_items, dst_items, shared_items = _partition_memory_work(memory_work)
    payloads = [float(path.flow.payload_bytes) for path in plan.flows]
    all_indices = list(range(n_flows))

    def _assign(res_name: str, amount: float, matching: list[int]) -> None:
        targets = matching if matching else all_indices
        total = sum(payloads[i] for i in targets)
        if total <= 0.0:
            share = amount / len(targets)
            for idx in targets:
                per_flow[idx][res_name] = per_flow[idx].get(res_name, 0.0) + share
            return
        for idx in targets:
            per_flow[idx][res_name] = (
                per_flow[idx].get(res_name, 0.0) + amount * (payloads[idx] / total)
            )

    for res_name, amount, scope in src_items:
        matching = (
            _matching_transfer_indices(transfers, "source", scope)
            if transfers is not None and any(part is not None for part in scope)
            else all_indices
        )
        _assign(res_name, amount, matching)
    for res_name, amount, scope in dst_items:
        matching = (
            _matching_transfer_indices(transfers, "destination", scope)
            if transfers is not None and any(part is not None for part in scope)
            else all_indices
        )
        _assign(res_name, amount, matching)
    for res_name, amount in shared_items:
        _assign(res_name, amount, all_indices)
    return per_flow


class ClusterFabricTopology(_TopologyPlansMixin):
    """Bind connector flows to directed physical cuts on a shared Engine."""

    namespace = "fabric:"

    if TYPE_CHECKING:
        def transport_plan(
            self, flows: Iterable[MessageFlow], *, chunk_bytes: float | None = None,
            receive_capacity_bytes: Mapping[int, float] | float | None = None,
            hop_startup_us: float = 0.0, max_physical_chunks: int | None = _MAX_PHYSICAL_CHUNKS,
            transport: TransportOptions | JsonObject | None = None,
            receive_buffer_id: Mapping[int, str] | str | None = None,
            rail_id: int | str | None = None,
        ) -> TransportPlan: ...

    def __init__(self, link: Link, nodes: Mapping[int, int], *, legacy_link_name: str | None = None,
                 rank_endpoints: _RankEndpoints = ()) -> None:
        self.link = link
        self.nodes = nodes
        self.legacy_link_name = legacy_link_name
        self._rates = dict(link.endpoint_rates)
        self._endpoints = dict(link.endpoint_ids)
        if len(self._endpoints) != len(link.endpoint_ids):
            raise ModelingError("pd_duplicate_rank_endpoint")
        if any(not endpoint for endpoint in self._endpoints.values()):
            raise ModelingError("pd_missing_endpoint_port")
        self.rank_endpoints = {rank: (rate, endpoint) for rank, rate, endpoint in rank_endpoints}
        if len(self.rank_endpoints) != len(rank_endpoints):
            raise ModelingError("pd_duplicate_rank_endpoint")
        if any(endpoint is not None and not endpoint for _, endpoint in self.rank_endpoints.values()):
            raise ModelingError("pd_missing_endpoint_port")

    def cuts(self, source: int, destination: int, rail: int | str | None = None) -> dict[str, float]:
        link = self.link
        tier = "d2d_inter_node" if link.channel == "fabric" else link.channel
        rail = link.rail_id if rail is None else rail
        resources: dict[str, float] = {}
        endpoints: tuple[tuple[int, int, Literal["tx", "rx"]], ...] = (
            (source, 0, "tx"), (destination, 1, "rx"),
        )
        for rank, role, direction in endpoints:
            node = self.nodes.get(rank)
            if node is None:
                if self.nodes:
                    raise ModelingError(f"pd_missing_physical_port:r{rank}")
                node = rank
            default_endpoint = str(node) if link.semantics == "shared" else f"rank{rank}"
            rank_rate, rank_endpoint = self.rank_endpoints.get(rank, (None, None))
            endpoint = rank_endpoint or self._endpoints.get(role, default_endpoint)
            port = f"{tier}:{endpoint}:{rail}" if rail else f"{tier}:{endpoint}"
            key = FabricPortKey("nic_port", node, port, direction).engine_resource_name
            endpoint_rate = rank_rate if rank_rate is not None else self._rates.get(role, link.capacity_bytes_per_ms)
            resources[key] = min(endpoint_rate, link.capacity_bytes_per_ms)
            if link.root_complex_id:
                pcie_direction: Literal["d2h", "h2d"] = "d2h" if direction == "tx" else "h2d"
                root = FabricPortKey("pcie_rc", node, link.root_complex_id, pcie_direction)
                resources[root.engine_resource_name] = link.capacity_bytes_per_ms
        if link.semantics in {"direct", "per_pair", "fully_connected", "mesh"}:
            pair = FabricPortKey("switch_rail", 0, f"{link.name}:{source}>{destination}:{rail}", "bidir")
            resources[pair.engine_resource_name] = link.capacity_bytes_per_ms
        if link.semantics == "shared" or link.switch_capacity_bytes_per_ms.present:
            switch = FabricPortKey("switch_rail", 0, f"{link.switch_id or link.name}:{rail}", "bidir")
            name = self.legacy_link_name if rail == link.rail_id and self.legacy_link_name else switch.engine_resource_name
            resources[name] = link.switch_capacity_bytes_per_ms.value_or(link.capacity_bytes_per_ms)
        return resources

    def route_message(self, flow: MessageFlow) -> RoutedMessage:
        link = self.link
        wire, transaction_count = flow.on_link(link)
        transactions = transaction_count.value if transaction_count.present else None
        frame = ((link.transaction_bytes.value, link.transaction_bytes.value + link.protocol_overhead_bytes)
                 if link.transaction_bytes.present else None)
        first, *remaining = self.cuts(flow.source, flow.destination, flow.rail_id.value if flow.rail_id.present else None)
        return RoutedMessage(flow, (RoutedHop(
            first, flow.useful_bytes, wire, transactions, frame,
            link.propagation_us / _MS_PER_S, tuple(remaining),
        ),))


class PDConnector:
    def __init__(
        self, raw: Mapping[str, JsonValue], *, nodes: Mapping[int, int] | None = None,
        rank_endpoints: _RankEndpoints = (),
        transfer_spec: PdKvTransferSpec | None = None,
    ) -> None:
        self.transfer_spec = transfer_spec
        explicit = "link" in raw
        declaration = dict(wire_mapping(raw["link"], "pd_connector_link_mapping_required") if explicit else raw)
        if not explicit:
            speed = _non_negative_number(declaration.pop("bytes_per_s"), "pd_connector_bytes_per_s")
            declaration["capacity_bytes_per_ms"] = speed / _MS_PER_S
        declaration.setdefault("name", "connector")
        receive_storage = raw.get("receive_storage", "alias_final")
        if receive_storage == "alias_final":
            self.receive_storage: Literal["alias_final", "staging"] = "alias_final"
        elif receive_storage == "staging":
            self.receive_storage = "staging"
        else:
            raise ModelingError(f"pd_receive_storage_invalid:{receive_storage}")
        self.chunk_bytes = self._optional_positive(raw.get("chunk_bytes"), "pd_connector_chunk_bytes")
        self.receive_capacity_bytes = self._optional_positive(
            raw.get("receive_capacity_bytes"), "pd_connector_receive_capacity_bytes")
        self.hop_startup_us = _non_negative_number(
            raw.get("hop_startup_us", 0.0), "pd_connector_hop_startup_us")
        self.receive_buffer_id = str(raw.get("receive_buffer_id", "connector"))
        self.shared_receive_buffer = bool(raw.get("shared_receive_buffer", False))
        for key in ("chunk_bytes", "receive_capacity_bytes", "hop_startup_us",
                    "receive_buffer_id", "shared_receive_buffer", "kind", "receive_storage"):
            declaration.pop(key, None)
        self.link = Link.from_mapping(declaration, default_members=(0, 1))
        if set(self.link.members) != {0, 1}:
            raise ModelingError("pd_connector_members_require_pool_endpoints_0_1")
        if self.link.semantics not in {
                "shared", "direct", "per_pair", "per_port", "fully_connected", "mesh"}:
            raise ModelingError(f"link_semantics_unknown:{self.link.semantics}")
        legacy_link_name = "pd_link" if not explicit else None
        self.topology = ClusterFabricTopology(
            self.link, nodes or {}, legacy_link_name=legacy_link_name, rank_endpoints=rank_endpoints,
        )
        self._endpoint_topology = ClusterFabricTopology(
            self.link, {}, legacy_link_name=legacy_link_name,
        )
        self.wire_bytes = 0.0
        self.transactions = 0 if self.link.transaction_bytes.present else None
        self._chunks = self._credit_waits = self._reservation_waits = 0
        self._reservation_wait_ms = 0.0
        self._transport = _ReceiveState({}, {}, {}, {}, set())
        self._tracked_residency = False
        self._engine: Engine | None = None
        self._handoff_count = 0
        self._handoff_flows = 0
        self._buffer_ranks: dict[str, set[int]] = defaultdict(set)
        self._handoff_ranks: set[int] = set()
        self._last_receive_capacity: dict[int, float] = {}
        self._last_receive_buffers: dict[int, str] = {}
        self._handoff_start_ms: dict[str, float] = {}
        self._handoff_service_bound_ms: dict[str, float] = {}

    @staticmethod
    def _optional_positive(value: JsonValue | None, label: str) -> float | None:
        if value is None or is_wire_null(value):
            return None
        amount = _non_negative_number(value, label)
        if not amount:
            raise ModelingError(f"{label}_invalid:0")
        return amount

    @staticmethod
    def _receive_pool_name(buffer_id: str) -> str:
        return f"transport:rx:{buffer_id}"

    def resources(self) -> tuple[Resource, ...]:
        return tuple(Resource(name, rate, "bytes")
                     for name, rate in self._endpoint_topology.cuts(0, 1).items())

    @staticmethod
    def _ensure_engine_resources(engine: Engine, plan: TransportPlan) -> None:
        topology = plan.topology
        if not isinstance(topology, FabricTopologySpec):
            raise ModelingError("pd_fabric_topology_required")
        rates: dict[str, float] = {}
        for path in plan.flows:
            flow = path.flow
            rail = flow.rail_id.value if flow.rail_id.present else None
            cuts = topology.cuts(flow.source, flow.destination, rail)
            for name, rate in cuts.items():
                if not name:
                    raise ModelingError("pd_missing_physical_port")
                if rates.setdefault(name, rate) != rate:
                    raise ModelingError(f"pd_physical_port_rate_conflict:{name}")
        missing = tuple(Resource(name, rate, "bytes") for name, rate in rates.items()
                        if name not in engine.resources)
        if missing:
            engine.extend(missing)

    def _check_pool_capacity(self, engine: Engine, pool: str, capacity: float, label: int | str) -> None:
        if pool in engine.pools and not math.isclose(
                engine.pools[pool], capacity,
                rel_tol=0.0, abs_tol=_FLOAT_ABS_TOL):
            raise ModelingError(
                f"pd_receive_pool_capacity_conflict:{label}:{engine.pools[pool]}!={capacity}")

    def _preflight_handoff_pools(self, engine: Engine, handoff: PDHandoff) -> _ReceiveRanks:
        """Atomically validate per-rank and shared-pool footprints before submission."""
        per_rank, by_buffer = handoff.resolved_receive_pools()
        for destination, (_buf_id, footprint, pool_cap) in sorted(per_rank.items()):
            if pool_cap < footprint:
                raise ModelingError(
                    "pd_whole_message_footprint_exceeds_pool:"
                    f"{destination}:{footprint}>{pool_cap}")
        for buffer_id, (total_footprint, pool_cap, ranks) in sorted(by_buffer.items()):
            for rank in ranks:
                rank_cap = per_rank[rank][2]
                if rank_cap != pool_cap:
                    raise ModelingError(
                        "pd_receive_pool_capacity_conflict:"
                        f"{rank}:{pool_cap}!={rank_cap}")
            pool = self._receive_pool_name(buffer_id)
            if (self.receive_capacity_bytes is not None
                    and buffer_id == self.receive_buffer_id):
                conn_cap = float(self.receive_capacity_bytes)
                if float(total_footprint) > conn_cap + _FLOAT_ABS_TOL:
                    raise ModelingError(
                        "pd_whole_message_footprint_exceeds_pool:"
                        f"{pool}:{total_footprint}>{conn_cap}")
                if not math.isclose(
                        float(pool_cap), conn_cap,
                        rel_tol=0.0, abs_tol=_FLOAT_ABS_TOL):
                    raise ModelingError(
                        "pd_receive_pool_capacity_conflict:"
                        f"{buffer_id}:{conn_cap}!={pool_cap}")
            self._check_pool_capacity(engine, pool, float(pool_cap), ranks[0])
            if pool_cap < total_footprint:
                raise ModelingError(
                    "pd_whole_message_footprint_exceeds_pool:"
                    f"{pool}:{total_footprint}>{pool_cap}")
        return per_rank

    def _chunk_coupled_demand(self, plan: TransportPlan, flow_index: int, chunk: RoutedMessage,
                              flow_mem: Mapping[str, float]) -> tuple[dict[str, float], float]:
        """Build coupled wire + declared physical endpoint port + memory demand for one chunk."""
        path = plan.flows[flow_index]
        demand: dict[str, float] = {}
        prop_ms = 0.0
        for hop in chunk.hops:
            prop_ms += float(hop.latency_ms)
            ports = (hop.resource, *hop.additional_resources)
            if not hop.resource or any(not name for name in ports):
                raise ModelingError("pd_missing_physical_port")
            if len(set(ports)) != len(ports):
                raise ModelingError("pd_duplicate_physical_port")
            for res_name in ports:
                demand[res_name] = demand.get(res_name, 0.0) + hop.wire_bytes
        if flow_mem:
            total_payload = float(path.flow.payload_bytes)
            frac = (float(chunk.flow.useful_bytes) / total_payload) if total_payload > 0.0 else 1.0
            for res_name, total_amt in flow_mem.items():
                share = float(total_amt) * frac
                if share > 0.0:
                    demand[res_name] = demand.get(res_name, 0.0) + share
        return demand, prop_ms

    def _execute_plan(
        self, engine: Engine, name: str, plan: TransportPlan, ready_by_rank: _RankReady, *,
        memory_work: _Work = (), transfers: Sequence[PDTransfer] | None = None,
        flow_memory_work: Sequence[Mapping[str, float]] | None = None, owner: str = "",
        per_chunk_pool: tuple[str, float] | None = None,
        per_chunk_releases: Mapping[int, tuple[Event, ...]] | None = None,
        on_chunk_arrived: Callable[[int, int, float, Event], None] | None = None,
        on_first_service: Callable[[float | None], None] | None = None,
    ) -> tuple[Event, ...]:
        """Execute framed flows with coupled src/wire/dst streaming and causal credits."""

        expected = _validate_plan_chunks(plan)
        topology = plan.topology
        if not isinstance(topology, FabricTopologySpec):
            raise ModelingError("pd_fabric_topology_required")
        n_flows = len(plan.flows)
        if flow_memory_work is not None and len(flow_memory_work) != n_flows:
            raise ModelingError("pd_flow_memory_work_shape")
        flow_mems = (flow_memory_work if flow_memory_work is not None else
                     _build_flow_memory_weights(plan, memory_work, transfers=transfers))
        completions = [engine.future(f"{name}:flow{i}:complete") for i in range(n_flows)]
        arrived_count = [0] * n_flows
        issued = [0] * n_flows
        prev_grant: list[Event | None] = [None] * n_flows
        prev_service: list[Event | None] = [None] * n_flows
        completed = [False] * n_flows
        pool_name = per_chunk_pool[0] if per_chunk_pool is not None else None
        pool_cap = float(per_chunk_pool[1]) if per_chunk_pool is not None else None
        if pool_name is not None and pool_cap is not None and pool_name not in engine.pools:
            engine.extend(pools={pool_name: pool_cap})
        releases_map = per_chunk_releases or {}
        release_cursor: defaultdict[int, int] = defaultdict(int)
        windows: list[int | None] = []
        for idx, path in enumerate(plan.flows):
            if not expected[idx]:
                windows.append(0)
            elif pool_cap is None:
                windows.append(None)
            else:
                largest = chunk_size_at(path.flow.payload_bytes, plan.chunk_bytes, 0)
                windows.append(max(1, int(pool_cap // largest + _FLOAT_ABS_TOL)))

        def complete_flow(fi: int) -> None:
            if not completed[fi]:
                completed[fi] = True
                if not completions[fi].done:
                    engine.resolve(completions[fi])

        def schedule_per_chunk_release(prefix: str, dest: int, useful: float, done_ev: Event, alloc: Allocation | None) -> None:
            events = tuple(releases_map.get(dest, ()))
            explicit = dest in releases_map
            cursor = release_cursor[dest]
            while cursor < len(events) and events[cursor].done:
                cursor += 1
            release_cursor[dest] = cursor
            if explicit and cursor >= len(events):
                return
            after = (done_ev, events[cursor]) if cursor < len(events) else (done_ev,)
            def on_rel(_ev: Event) -> None:
                self._track_consumption(dest, useful)
                if alloc is not None:
                    self._track_reserved_release(dest, alloc.size)
            engine.submit(
                prefix + ":release", after=after, free=(alloc,) if alloc is not None else (),
                owner=owner, on_complete=on_rel)

        def on_chunk_done(fi: int, ci: int, dest: int, useful: float, prefix: str, alloc: Allocation | None, done_ev: Event) -> None:
            if ci == 0 and on_first_service is not None:
                on_first_service(done_ev.started)
            arrived_count[fi] += 1
            if on_chunk_arrived is not None:
                on_chunk_arrived(fi, dest, useful, done_ev)
            elif pool_name is not None:
                self._track_arrival(dest, useful)
                schedule_per_chunk_release(prefix, dest, useful, done_ev, alloc)
            pump(fi)
            if arrived_count[fi] == expected[fi]:
                complete_flow(fi)

        def issue_chunk(fi: int, ci: int) -> None:
            path = plan.flows[fi]
            chunk = path.chunks[ci]
            dest = int(path.flow.destination)
            src = int(path.flow.source)
            useful = float(chunk.flow.useful_bytes)
            prefix = f"{name}:flow{fi}:chunk{ci}"
            alloc = None
            previous_service = prev_service[fi]
            if pool_name is not None:
                grant_deps = [ready_by_rank[src], ready_by_rank[dest]]
                previous_grant = prev_grant[fi]
                if previous_grant is not None:
                    grant_deps.append(previous_grant)
                alloc = Allocation(prefix + ":credit", pool_name, useful, (0,))
                s_ev, d_ev = ready_by_rank[src], ready_by_rank[dest]
                def on_grant(_ev: Event) -> None:
                    self._track_reserved_acquire(dest, useful)
                    ready_at = max(s_ev.time or 0.0, d_ev.time or 0.0)
                    if float(engine.now) - ready_at > _FLOAT_REL_TOL:
                        self._credit_waits += 1
                grant_ev = engine.submit(
                    prefix + ":grant", after=tuple(grant_deps), acquire=(alloc,),
                    owner=owner, on_complete=on_grant)
                prev_grant[fi] = grant_ev
            else:
                gate_deps = [ready_by_rank[src], ready_by_rank[dest]]
                if previous_service is not None:
                    gate_deps.append(previous_service)
                grant_ev = engine.submit(prefix + ":gate", after=tuple(gate_deps), owner=owner)
            demand, prop_ms = self._chunk_coupled_demand(plan, fi, chunk, flow_mems[fi])
            startup_ms = (
                len(chunk.hops) * float(plan.hop_startup_us) / _MS_PER_S
                if ci == 0 and plan.hop_startup_us else 0.0
            )
            delay_ms = (prop_ms if (pool_name is not None or ci == 0) else 0.0) + startup_ms
            if delay_ms > 0.0:
                gate_ev = engine.submit(
                    prefix + ":prop", after=(grant_ev,), latency=delay_ms, owner=owner,
                    metadata=TaskSubmissionFields({"boundary": "pd_link_propagation"}))
            else:
                gate_ev = grant_ev
            svc_deps = (gate_ev, previous_service) if previous_service is not None else (gate_ev,)

            def on_service_complete(event: Event) -> None:
                on_chunk_done(fi, ci, dest, useful, prefix, alloc, event)

            cuts = topology.cuts(src, dest, path.flow.rail_id.value if path.flow.rail_id.present else None)
            svc = engine.submit(
                prefix + ":service", demand, after=svc_deps, owner=owner, coupled=True,
                caps=cuts,
                on_complete=on_service_complete)
            prev_service[fi] = svc

        def pump(fi: int) -> None:
            if expected[fi] == 0:
                return
            win = windows[fi]
            limit = (
                min(expected[fi], arrived_count[fi] + 1)
                if win is None
                else min(expected[fi], arrived_count[fi] + win + 1)
            )
            while issued[fi] < limit:
                ci = issued[fi]
                issued[fi] += 1
                issue_chunk(fi, ci)

        for fi, path in enumerate(plan.flows):
            if not expected[fi]:
                def on_empty(_event: Event, index: int = fi) -> None:
                    complete_flow(index)

                engine.submit(
                    f"{name}:flow{fi}:empty",
                    flow_mems[fi],
                    after=(ready_by_rank[path.flow.source], ready_by_rank[path.flow.destination]),
                    owner=owner, coupled=True, on_complete=on_empty)
            else:
                pump(fi)
        return tuple(completions)

    def submit_handoff(
        self, engine: Engine, handoff: PDHandoff, *,
        source_ready_by_rank: _RankReady, destination_ready_by_rank: _RankReady,
        release_events: _Releases | None = None,
        source_last_use_by_rank: _ReadyGroups | None = None,
        source_ack_by_rank: _RankReady | None = None,
        source_quiesced_by_rank: _RankReady | None = None,
        source_policy_eligible_by_rank: _RankReady | None = None,
        source_releases_out: dict[int, Event] | None = None,
        source_release_callbacks: _Callbacks | None = None,
        release_callbacks_by_rank: _Callbacks | None = None,
        flow_memory_work: Sequence[Mapping[str, float]] | None = None,
        name: str | None = None,
    ) -> Event:
        """Submit an actual request/rank/stage handoff binding."""
        if not isinstance(handoff, PDHandoff):
            raise ModelingError("pd_submit_handoff_requires_PDHandoff")
        name = name or f"pd:{handoff.request_id}"
        if not handoff.transfers:
            return engine.submit(
                name + ":empty", owner=f"request:{handoff.request_id}",
                metadata=TaskSubmissionFields({"boundary": "pd_empty_handoff",
                          "request_id": handoff.request_id}))
        if any(item.source_rank == item.destination_rank
               for item in handoff.transfers):
            raise ModelingError(
                "pd_handoff_self_flow_requires_distinct_pool_ranks")
        sources = {int(rank): event for rank, event in
                   dict(source_ready_by_rank).items()}
        destinations = {int(rank): event for rank, event in
                        dict(destination_ready_by_rank).items()}
        missing_sources = sorted({item.source_rank for item in handoff.transfers}
                                 - set(sources))
        missing_destinations = sorted({item.destination_rank for item in handoff.transfers}
                                      - set(destinations))
        if missing_sources or missing_destinations:
            raise ModelingError(
                "pd_handoff_missing_rank_ready:"
                f"source={missing_sources}:destination={missing_destinations}")
        uses_credits = (handoff.demand is None or handoff.demand.receive_storage == "staging"
                        or self.receive_capacity_bytes is not None)
        per_rank_pools = self._preflight_handoff_pools(engine, handoff) if uses_credits else {}
        transport = TransportOptions(
            chunk_bytes=Slot.of(self.chunk_bytes) if self.chunk_bytes is not None else Slot(),
            hop_startup_us=self.hop_startup_us or 0.0,
            receive_buffer_ids=handoff.receive_buffer_ids,
            max_physical_chunks=Slot.of(_MAX_PHYSICAL_CHUNKS))
        plan = self.topology.transport_plan(handoff.flows(), transport=transport)
        _validate_plan_chunks(plan)
        source_last_use = {
            int(rank): ((val,) if isinstance(val, Event) else tuple(val))
            for rank, val in dict(source_last_use_by_rank or {}).items()
        }
        source_callbacks = {int(rank): cb for rank, cb
                            in dict(source_release_callbacks or {}).items()}
        release_callbacks = {int(rank): cb for rank, cb
                             in dict(release_callbacks_by_rank or {}).items()}
        source_ranks = {item.source_rank for item in handoff.transfers}
        spec = self.transfer_spec
        acks, quiesced, eligibility = (
            source_ack_by_rank or {}, source_quiesced_by_rank or {}, source_policy_eligible_by_rank or {},
        )
        policy = spec.release_policy if spec is not None else "transfer_complete"
        if (acks.keys() & quiesced.keys() or (acks.keys() | quiesced.keys() | eligibility.keys()) - source_ranks
                or (policy != "delayed_free" and quiesced)
                or (policy == "transfer_complete" and acks)
                or any(event is eligibility.get(rank) for rank, event in (*acks.items(), *quiesced.items()))):
            raise ModelingError("pd_source_release_fences_invalid")
        if policy == "delayed_free" and (
            source_ranks - eligibility.keys() or source_ranks - (acks.keys() | quiesced.keys())
        ):
            raise ModelingError("pd_v1_delayed_free_requires_policy_and_protocol_fences")
        if policy == "ack" and source_ack_by_rank is not None and source_ranks - acks.keys():
            raise ModelingError("pd_source_ack_missing")
        if any(event.runtime_uid != engine.uid for event in (
            *sources.values(), *destinations.values(), *acks.values(), *quiesced.values(), *eligibility.values(),
            *(event for events in source_last_use.values() for event in events),
        )):
            raise ModelingError("pd_source_release_foreign_event")
        if flow_memory_work is not None and len(flow_memory_work) != len(plan.flows):
            raise ModelingError("pd_flow_memory_work_shape")
        self._ensure_engine_resources(engine, plan)
        source_pool = spec.source_pool_id if spec is not None else "prefill"
        domain = f"pd:{source_pool}"
        bindings = handoff.source_ledger_bindings(domain, sources)
        Ledger.ensure_domain(engine, domain)
        result = Ledger.try_acquire(
            engine, tuple(binding for rows in bindings.values() for binding in rows),
            holder=handoff.request_id, at=sources[min(source_ranks)], exclusive_generations=True,
        )
        if not result.granted:
            raise ModelingError(f"pd_source_reuse_before_free:{handoff.request_id}")

        rank_ready, reservations = self._reserve_handoff_receivers(
            engine, handoff, name, sources, destinations, per_rank_pools)
        release_map = _normalize_releases(release_events) or {}
        flow_index_by_destination: defaultdict[int, list[int]] = defaultdict(list)
        hbm_flow_indices = set()
        for index, transfer in enumerate(handoff.transfers):
            if transfer.destination_tier == "hbm":
                flow_index_by_destination[transfer.destination_rank].append(index)
                hbm_flow_indices.add(index)
        chunk_handlers: dict[int, _ChunkArrival] = {}
        first_service_ms: float | None = None

        def dispatch_chunk(fi: int, dest: int, useful: float, ev: Event) -> None:
            if fi in hbm_flow_indices:
                handler = chunk_handlers.get(dest)
                if handler is not None:
                    handler(useful, float(ev.time if ev.time is not None else engine.now))

        def record_first_service(started: float | None) -> None:
            nonlocal first_service_ms
            if started is not None:
                first_service_ms = started if first_service_ms is None else min(first_service_ms, started)
                previous = self._handoff_start_ms.get(handoff.request_id, started)
                self._handoff_start_ms[handoff.request_id] = min(previous, started)

        completions = self._execute_plan(
            engine, name + ":transport", plan, rank_ready,
            memory_work=handoff.memory_work, transfers=handoff.transfers,
            flow_memory_work=flow_memory_work,
            owner=f"request:{handoff.request_id}",
            on_chunk_arrived=dispatch_chunk, on_first_service=record_first_service)
        source_flow_events: defaultdict[int, list[Event]] = defaultdict(list)
        for index, event in enumerate(completions):
            source_flow_events[handoff.transfers[index].source_rank].append(event)
        for destination in flow_index_by_destination:
            allocation = reservations.get(destination)
            indices = tuple(flow_index_by_destination[destination])
            flow_events = tuple(completions[index] for index in indices)
            consumer_events = tuple(release_map.get(destination, ()))
            amount = sum(float(handoff.transfers[index].transport_bytes)
                         for index in indices)
            _, on_chunk = self._schedule_residency(
                engine, f"{name}:r{destination}", destination, amount,
                flow_events, consumer_events, allocation=allocation,
                release_name=f"{name}:receive_release:r{destination}",
                explicit_consumer=True,
                release_callback=release_callbacks.get(destination))
            chunk_handlers[destination] = on_chunk
        source_release_events = {}
        for rank in sorted(source_flow_events):
            explicit = source_last_use.get(rank, ())
            callback = source_callbacks.get(rank)
            flows = tuple(source_flow_events[rank])
            safe = acks.get(rank) or quiesced.get(rank)
            if safe is None and policy == "ack":
                safe = engine.submit(
                    f"{name}:source_ack:r{rank}", after=flows,
                    metadata=TaskSubmissionFields({"boundary": "pd_source_ack", "source_rank": rank}),
                )
            fences = (sources[rank], *flows, *explicit)
            fences += tuple(event for event in (safe, eligibility.get(rank)) if event is not None)
            keys = tuple(binding.key for binding in bindings[rank])
            for key in keys:
                Ledger.release(engine, key, expected_generation=key.generation, after_all=fences)

            def on_source_release(
                _event: Event, callback: Callable[[], None] | None = callback,
                keys: tuple[AllocationKey, ...] = keys, fences: tuple[Event, ...] = fences,
            ) -> None:
                for key in keys:
                    Ledger.release(engine, key, expected_generation=key.generation, after_all=fences)
                if callback is not None:
                    callback()

            release = engine.submit(
                f"{name}:source_last_use:r{rank}",
                after=fences,
                owner=f"request:{handoff.request_id}",
                metadata=TaskSubmissionFields({"boundary": "pd_source_last_use_release",
                          "request_id": handoff.request_id,
                          "source_rank": rank,
                          "explicit_local_readers": len(explicit)}),
                on_complete=on_source_release)
            source_release_events[rank] = release
        if source_releases_out is not None:
            source_releases_out.update(source_release_events)
        return self._finish_handoff(
            engine, name, handoff, plan, completions, source_release_events, lambda: first_service_ms)

    def submit_layerwise(
        self, engine: Engine, name: str, layers: Sequence[PDLayerHandoff],
    ) -> tuple[tuple[Event, Event], ...]:
        """Submit ordered layer publications and receiving work on the shared clock."""
        receiver_work: list[dict[str, float]] = []
        for layer in layers:
            work = {term.resource: term.amount for term in layer.receive_work}
            if len(work) != len(layer.receive_work):
                raise ModelingError("pd_duplicate_physical_port")
            if not work or set(work).difference(engine.resources):
                raise ModelingError("pd_missing_physical_port")
            receiver_work.append(work)

        stages: list[tuple[Event, Event]] = []
        for index, (layer, work) in enumerate(zip(layers, receiver_work, strict=True)):
            prefix = f"{name}:l{index}"
            handoff = layer.handoff
            prior_transfer = (stages[-1][0],) if stages else ()
            prior_receive = (stages[-1][1],) if stages else ()
            ready = engine.submit(prefix + ":published", after=(layer.published, *prior_transfer))
            sources = {transfer.source_rank: ready for transfer in handoff.transfers}
            destinations = {transfer.destination_rank: layer.granted for transfer in handoff.transfers}
            release = engine.future(prefix + ":consumer")
            transferred = self.submit_handoff(
                engine, handoff, name=prefix + ":transfer",
                source_ready_by_rank=sources, destination_ready_by_rank=destinations,
                release_events={rank: release for rank in destinations},
            )
            def on_receive(_event: Event, target: Event = release) -> None:
                engine.resolve(target)

            received = engine.submit(
                prefix + ":received", work=work, coupled=True,
                after=(transferred, layer.receiver_ready, *prior_receive), on_complete=on_receive,
            )
            stages.append((transferred, received))
        return tuple(stages)

    def _reserve_handoff_receivers(
        self, engine: Engine, handoff: PDHandoff, name: str, sources: _RankReady,
        destinations: _RankReady, per_rank_pools: _ReceiveRanks,
    ) -> tuple[dict[int, Event], dict[int, Allocation]]:
        pair_ready: defaultdict[int, list[Event]] = defaultdict(list)
        pairs: dict[tuple[int, int], None] = dict.fromkeys(
            (item.source_rank, item.destination_rank) for item in handoff.transfers)
        for source, destination in pairs:
            pair = engine.submit(
                f"{name}:pair{source}>{destination}:ready",
                after=(sources[source], destinations[destination]),
                owner=f"request:{handoff.request_id}")
            pair_ready[source].append(pair)
            pair_ready[destination].append(pair)
        reservations = {}
        allocations = []
        for destination, (buffer_id, footprint, pool_cap) in sorted(per_rank_pools.items()):
            pool = self._receive_pool_name(buffer_id)
            if pool not in engine.pools:
                engine.extend(pools={pool: float(pool_cap)})
            self._buffer_ranks[buffer_id].add(int(destination))
            allocation = Allocation(
                f"{name}:rx:r{destination}", pool, float(footprint), (0,))
            reservations[destination] = allocation
            allocations.append(allocation)
        if allocations:
            reserve_ready = engine.submit(
                f"{name}:receive_ready",
                after=tuple(event for destination in sorted(per_rank_pools)
                            for event in pair_ready[destination]),
                owner=f"request:{handoff.request_id}")
            reserved_pairs = tuple(
                (destination, allocation.size)
                for destination, allocation in sorted(reservations.items())
            )
            def on_grant(_event: Event) -> None:
                self._track_reservation(reserve_ready)
                for dest, amt in reserved_pairs:
                    self._track_reserved_acquire(dest, amt)
            grant = engine.submit(
                f"{name}:receive_grant", after=(reserve_ready,),
                acquire=tuple(allocations),
                owner=f"request:{handoff.request_id}",
                on_complete=on_grant,
                metadata=TaskSubmissionFields({"boundary": "pd_whole_message_receive_grant",
                          "request_id": handoff.request_id,
                          "destination_ranks": [rank for rank in sorted(per_rank_pools)],
                          "receive_buffer_ids": {
                              str(rank): per_rank_pools[rank][0]
                              for rank in sorted(per_rank_pools)},
                          "footprint_bytes": {
                              str(rank): per_rank_pools[rank][1]
                              for rank in sorted(per_rank_pools)},
                          "pool_capacity_bytes": {
                              str(rank): per_rank_pools[rank][2]
                              for rank in sorted(per_rank_pools)}}))
            for rank in pair_ready:
                pair_ready[rank].append(grant)
        rank_ready = {
            rank: engine.submit(f"{name}:ready:r{rank}",
                                after=tuple(pair_ready[rank]),
                                owner=f"request:{handoff.request_id}")
            for rank in sorted(pair_ready)}
        return rank_ready, reservations

    def _finish_handoff(
        self, engine: Engine, name: str, handoff: PDHandoff, plan: TransportPlan,
        completions: Sequence[Event], source_release_events: Mapping[int, Event],
        service_start: Callable[[], float | None],
    ) -> Event:
        self._engine = engine
        wire, transactions, chunks = _plan_wire_and_transactions(
            plan, track_transactions=self.transactions is not None)
        self.wire_bytes += wire
        if self.transactions is not None and transactions is not None:
            self.transactions += transactions
        self._chunks += chunks
        self._transport.unknowns.update(key for key, _ in plan.unknowns)
        self._handoff_count += 1
        self._handoff_flows += len(handoff.transfers)
        self._handoff_ranks.update(handoff.ranks)
        self._last_receive_capacity = dict(handoff.receive_capacity_bytes)
        self._last_receive_buffers = dict(handoff.receive_buffer_ids)
        for rank, buffer_id in plan.receive_buffer_ids:
            self._buffer_ranks[buffer_id].add(int(rank))
        service_bound_ms = plan.lower_bound()["service_ms"]
        self._handoff_service_bound_ms[handoff.request_id] = service_bound_ms

        def check_directed_cut(event: Event) -> None:
            start = service_start()
            if (start is None or event.time is None
                    or start + service_bound_ms > event.time + max(
                        _FLOAT_ABS_TOL, math.ulp(event.time) * chunks)):
                raise ModelingError(f"pd_handoff_below_directed_cut:{handoff.request_id}")

        return engine.submit(
            name, after=completions,
            owner=f"request:{handoff.request_id}",
            on_complete=check_directed_cut,
            metadata=TaskSubmissionFields({
                "boundary": "pd_pool_connector_handoff",
                "request_id": handoff.request_id,
                "useful_bytes": sum(float(item.payload_bytes)
                                    for item in handoff.transfers),
                "host_bytes": sum(float(item.payload_bytes)
                                  for item in handoff.host_transfers()),
                "hbm_bytes": sum(float(item.payload_bytes)
                                 for item in handoff.hbm_transfers()),
                "wire_bytes": wire,
                "transactions": transactions if transactions is not None else JsonNull.NULL,
                "chunks": chunks,
                "flows": len(handoff.transfers),
                "receive_buffer_ids": {str(rank): buffer for rank, buffer in handoff.receive_buffer_ids},
                "source_release_ranks": [rank for rank in sorted(source_release_events)],
                "transport": "common_topology_transport_plan",
            }))

    def submit(
        self, engine: Engine, name: str, volume: float, memory_work: _Work, *,
        ready: Event | None = None, destination_ready: Event | None = None,
        release_events: _Releases | None = None,
    ) -> Event:
        """Submit one handoff under one common source/destination boundary."""
        releases = _normalize_releases(release_events)
        declared_consumer = release_events is not None
        pool = self._receive_pool_name(self.receive_buffer_id)
        effective_rx_cap = self.receive_capacity_bytes
        if effective_rx_cap is not None:
            self._check_pool_capacity(engine, pool, float(effective_rx_cap), self.receive_buffer_id)
        elif pool in engine.pools:
            effective_rx_cap = float(engine.pools[pool])
        if (declared_consumer and effective_rx_cap is not None
                and float(effective_rx_cap) + _FLOAT_ABS_TOL < float(volume)):
            raise ModelingError(
                "pd_finite_receive_credit_requires_per_chunk_consumer:"
                f"capacity={effective_rx_cap}:volume={volume}")
        single_chunk = self.chunk_bytes is None or float(self.chunk_bytes) >= float(volume)
        if (not declared_consumer and effective_rx_cap is not None):
            largest = min(volume, self.chunk_bytes) if self.chunk_bytes is not None else volume
            if float(effective_rx_cap) + _FLOAT_ABS_TOL < largest:
                raise ModelingError(
                    "pd_whole_message_footprint_exceeds_pool:"
                    f"{pool}:{largest}>{effective_rx_cap}")
        use_reserved = (
            effective_rx_cap is not None
            and float(effective_rx_cap) + _FLOAT_ABS_TOL >= float(volume)
            and (declared_consumer or single_chunk)
        )
        transport = TransportOptions(
            chunk_bytes=Slot.of(self.chunk_bytes) if self.chunk_bytes is not None else Slot(),
            hop_startup_us=self.hop_startup_us or 0.0,
            receive_capacity_bytes=(
                ((1, float(effective_rx_cap)),)
                if (not use_reserved and effective_rx_cap is not None) else ()
            ),
            receive_buffer_ids=((1, self.receive_buffer_id),),
            max_physical_chunks=Slot.of(_MAX_PHYSICAL_CHUNKS))
        plan = self._endpoint_topology.transport_plan(
            [MessageFlow(0, 1, volume)], transport=transport)
        self._ensure_engine_resources(engine, plan)
        _validate_plan_chunks(plan)

        self._engine = engine
        boundary = self._submit_common_boundary(engine, name, ready, destination_ready)
        if use_reserved and effective_rx_cap is not None:
            return self._submit_reserved_single(
                engine, name, volume, memory_work, plan=plan,
                pool_capacity=float(effective_rx_cap), boundary=boundary,
                releases=releases, declared_consumer=declared_consumer)

        per_chunk_pool = (
            (pool, float(effective_rx_cap)) if effective_rx_cap is not None else None
        )
        if per_chunk_pool is not None:
            self._buffer_ranks[self.receive_buffer_id].add(1)
        completions = self._execute_plan(
            engine, name + ":transport", plan, {0: boundary, 1: boundary},
            memory_work=memory_work, per_chunk_pool=per_chunk_pool,
            per_chunk_releases=releases)
        wire, transactions, chunks = _plan_wire_and_transactions(
            plan, track_transactions=self.transactions is not None)
        self.wire_bytes += wire
        if self.transactions is not None and transactions is not None:
            self.transactions += transactions
        self._chunks += chunks
        self._transport.unknowns.update(key for key, _ in plan.unknowns)
        for rank, buffer_id in plan.receive_buffer_ids:
            self._buffer_ranks[buffer_id].add(int(rank))
        destination_releases = (releases or {}).get(1, ())
        if per_chunk_pool is None and destination_releases:
            engine.submit(name + ":consume", after=(*completions, *destination_releases),
                          metadata=TaskSubmissionFields({"boundary": "pd_consumer_release",
                                    "consumer_events": len(destination_releases)}))
        return engine.submit(
            name, after=completions, metadata=TaskSubmissionFields({
                "boundary": "pd_pool_connector",
                "useful_bytes": volume,
                "wire_bytes": wire,
                "chunks": chunks,
                "transactions": transactions if transactions is not None else JsonNull.NULL,
                "transport": "common_topology_transport_plan",
            }))

    @staticmethod
    def _submit_common_boundary(engine: Engine, name: str, ready: Event | None, destination_ready: Event | None) -> Event:
        source_ready = ready if ready is not None else engine.submit(name + ":source_ready")
        receiver_ready = destination_ready if destination_ready is not None else source_ready
        return engine.submit(
            name + ":ready", after=(source_ready, receiver_ready),
            metadata=TaskSubmissionFields({"boundary": "pd_common_source_destination_ready",
                      "source_ready": source_ready.name,
                      "destination_ready": receiver_ready.name}))

    def _submit_reserved_single(
        self, engine: Engine, name: str, volume: float, memory_work: _Work, *,
        plan: TransportPlan, pool_capacity: float, boundary: Event,
        releases: Mapping[int, tuple[Event, ...]] | None, declared_consumer: bool = False,
    ) -> Event:
        """Hold one complete receive footprint on the shared physical receive pool."""
        pool = self._receive_pool_name(self.receive_buffer_id)
        if pool not in engine.pools:
            engine.extend(pools={pool: pool_capacity})
        self._buffer_ranks[self.receive_buffer_id].add(1)
        allocation = Allocation(f"{name}:rx", pool, float(volume), (0,))
        def on_grant(_event: Event) -> None:
            self._track_reservation(boundary)
            self._track_reserved_acquire(1, allocation.size)
        grant = engine.submit(
            name + ":receive_grant", after=(boundary,), acquire=(allocation,),
            metadata=TaskSubmissionFields({"boundary": "pd_whole_message_receive_grant",
                      "receive_buffer_id": self.receive_buffer_id,
                      "pool_capacity_bytes": pool_capacity,
                      "footprint_bytes": volume}),
            on_complete=on_grant)
        chunk_cb: list[_ChunkArrival | None] = [None]
        def dispatch_chunk(_fi: int, _dest: int, useful: float, ev: Event) -> None:
            callback = chunk_cb[0]
            if callback is not None:
                callback(useful, float(ev.time if ev.time is not None else engine.now))
        completions = self._execute_plan(
            engine, name + ":transport", plan, {0: grant, 1: grant},
            memory_work=memory_work, on_chunk_arrived=dispatch_chunk)
        consumer_events = tuple((releases or {}).get(1, ()))
        _, on_chunk = self._schedule_residency(
            engine, name, 1, float(volume), completions, consumer_events,
            allocation=allocation,
            release_name=f"{name}:receive_release:r1",
            explicit_consumer=declared_consumer)
        chunk_cb[0] = on_chunk
        wire, transactions, chunks = _plan_wire_and_transactions(
            plan, track_transactions=self.transactions is not None)
        self.wire_bytes += wire
        if self.transactions is not None and transactions is not None:
            self.transactions += transactions
        self._chunks += chunks
        self._transport.unknowns.update(key for key, _ in plan.unknowns)
        self._handoff_count += 1
        self._handoff_flows += 1
        self._handoff_ranks.update((0, 1))
        self._last_receive_capacity = {1: pool_capacity}
        self._last_receive_buffers = {1: self.receive_buffer_id}
        for rank, buffer_id in plan.receive_buffer_ids:
            self._buffer_ranks[buffer_id].add(int(rank))
        return engine.submit(
            name, after=completions, metadata=TaskSubmissionFields({
                "boundary": "pd_pool_connector_reserved",
                "useful_bytes": volume, "wire_bytes": wire,
                "transactions": transactions if transactions is not None else JsonNull.NULL, "chunks": chunks,
                "receive_buffer_id": self.receive_buffer_id,
                "transport": "whole_message_receive_reservation",
            }))

    def handoff_start_ms(self, request_id: str) -> float | None:
        return self._handoff_start_ms.get(request_id)

    def handoff_service_bound_ms(self, request_id: str) -> float | None:
        return self._handoff_service_bound_ms.get(request_id)

    def summary(self) -> dict[str, _ConnectorValue]:
        result: dict[str, _ConnectorValue] = {
            "boundary": "pd_pool_connector", "endpoints": {"0": "prefill", "1": "decode"},
            "message_boundary": "one_complete_destination_sharded_handoff",
            "memory_boundary": "declared_memory_port_per_flow",
            "link": plain_json_object(self.link.to_dict()), "wire_bytes": self.wire_bytes,
            "rank_nodes": dict(self.topology.nodes),
            "rank_endpoints": dict(self.topology.rank_endpoints),
            "transactions": self.transactions,
            "chunk_bytes": self.chunk_bytes,
            "receive_capacity_bytes": self.receive_capacity_bytes,
            "hop_startup_us": self.hop_startup_us,
            "handoffs": self._handoff_count,
            "handoff_flows": self._handoff_flows,
            "handoff_ranks": sorted(self._handoff_ranks),
            "handoff_receive_capacity_bytes": {
                str(rank): value for rank, value in
                sorted(self._last_receive_capacity.items())},
            "handoff_receive_buffer_ids": {
                str(rank): value for rank, value in
                sorted(self._last_receive_buffers.items())},
        }
        if self.transfer_spec is not None:
            result["protocol"] = self.transfer_spec.protocol
            result["transport_path"] = self.transfer_spec.transport_path
            result["source_release_policy"] = self.transfer_spec.release_policy
        if self._chunks or self._credit_waits:
            reserved = {
                str(rank): value for rank, value in
                self._transport.peak_reserved.items()
            }
            shared_pool_seen = False
            if self._engine is not None:
                for pool, value in self._engine.peak_allocated.items():
                    if str(pool).startswith("transport:rx:"):
                        shared_pool_seen = True
                        buffer_id = str(pool)[len("transport:rx:"):]
                        ranks = self._buffer_ranks.get(buffer_id)
                        if ranks and len(ranks) == 1:
                            rank_key = str(next(iter(ranks)))
                            if value > reserved.get(rank_key, 0.0):
                                reserved[rank_key] = value
            result["transport"] = {
                "boundary": "common_topology_transport_plan",
                "capacity_scope": ("engine_pool_transport:rx:<destination>; "
                                   "shared by plans on the same Engine"),
                "reserved_peak_basis": ("engine_pool_peak_granted" if shared_pool_seen
                                        else "max_single_handoff_granted"),
                "residency_peak_basis": (
                    "pd_receive_arrival_minus_consumer"
                    if self._tracked_residency else
                    "max_single_handoff_not_concurrent_sum"),
                "chunks": self._chunks,
                "credit_waits": self._credit_waits,
                "reservation_waits": self._reservation_waits,
                "reservation_wait_ms": self._reservation_wait_ms,
                "resident_bytes": dict(sorted(
                    (str(rank), value) for rank, value in
                    self._transport.resident.items())),
                "peak_resident_bytes": dict(sorted(
                    (str(rank), value) for rank, value in
                    self._transport.peak_resident.items())),
                "peak_reserved_bytes": dict(sorted(reserved.items())),
                "unknowns": sorted(self._transport.unknowns),
            }
        return result

    def _track_arrival(self, destination: int, amount: float) -> None:
        key = int(destination)
        value = self._transport.resident.get(key, 0.0) + float(amount)
        self._transport.resident[key] = value
        if value > self._transport.peak_resident.get(key, 0.0):
            self._transport.peak_resident[key] = value

    def _track_consumption(self, destination: int, amount: float) -> None:
        key = int(destination)
        self._transport.resident[key] = max(
            0.0, self._transport.resident.get(key, 0.0) - float(amount))

    def _track_reserved_acquire(self, destination: int, amount: float) -> None:
        key = int(destination)
        value = self._transport.reserved.get(key, 0.0) + float(amount)
        self._transport.reserved[key] = value
        if value > self._transport.peak_reserved.get(key, 0.0):
            self._transport.peak_reserved[key] = value

    def _track_reserved_release(self, destination: int, amount: float) -> None:
        key = int(destination)
        self._transport.reserved[key] = max(
            0.0, self._transport.reserved.get(key, 0.0) - float(amount))

    def _schedule_residency(
        self, engine: Engine, name: str, destination: int, amount: float,
        arrivals: Sequence[Event], consumer_events: Sequence[Event],
        allocation: Allocation | None = None, release_name: str | None = None,
        explicit_consumer: bool = False, release_callback: Callable[[], None] | None = None,
    ) -> tuple[Event | None, _ChunkArrival]:
        """Drive chunk arrival, bounded early/full consumption, and pool release."""
        self._tracked_residency = True
        events = tuple(consumer_events)
        total = float(amount)
        early_cap = float(self.chunk_bytes) if self.chunk_bytes is not None else total
        arrived = consumed = 0.0
        released = False
        completed_consumers: list[_ConsumerShare] = []

        def sync_arrived(new_arrived: float) -> None:
            nonlocal arrived
            clamped = min(total, max(arrived, float(new_arrived)))
            delta = clamped - arrived
            if delta > 0.0:
                arrived = clamped
                self._track_arrival(destination, delta)

        def apply_consume(delta: float) -> float:
            nonlocal consumed
            available = max(0.0, arrived - consumed)
            step = min(max(0.0, float(delta)), available)
            if step > 0.0:
                consumed += step
                self._track_consumption(destination, step)
            return step

        def maybe_release() -> None:
            nonlocal released
            if released:
                return
            if consumed + _FLOAT_ABS_TOL < total:
                return
            released = True
            if allocation is None:
                if release_callback is not None:
                    release_callback()
                return
            def on_released(_event: Event) -> None:
                self._track_reserved_release(destination, allocation.size)
                if release_callback is not None:
                    release_callback()
            engine.submit(
                release_name or f"{name}:receive_release", free=(allocation,),
                metadata=TaskSubmissionFields({"boundary": "pd_whole_message_receive_release",
                          "destination_rank": destination,
                          "bytes": amount}),
                on_complete=on_released)

        def on_chunk_arrived(chunk_bytes: float, at_ms: float) -> None:
            sync_arrived(arrived + float(chunk_bytes))
            for record in completed_consumers:
                ev_time = record["event"].time
                if ev_time is None or ev_time < at_ms - _FLOAT_REL_TOL:
                    continue
                rem_quota = max(0.0, early_cap - record["used"])
                if rem_quota > 0.0:
                    record["used"] += apply_consume(rem_quota)
            maybe_release()

        def on_arrival(_event: Event) -> None:
            sync_arrived(total)
            arrival_t = float(arrival_event.time or 0.0)
            if not explicit_consumer and not events or any(rec["event"].time is not None and rec["event"].time >= arrival_t - _FLOAT_REL_TOL
                     for rec in completed_consumers):
                apply_consume(total - consumed)
            maybe_release()

        arrival_event = engine.submit(
            f"{name}:arrival", after=tuple(arrivals),
            metadata=TaskSubmissionFields({"boundary": "pd_receive_arrival",
                      "destination_rank": destination,
                      "bytes": amount}),
            on_complete=on_arrival)
        if explicit_consumer and not events:
            return None, on_chunk_arrived
        if not events:
            return arrival_event, on_chunk_arrived

        def on_consumer(index: int) -> None:
            original = events[index]
            record: _ConsumerShare = {"event": original, "used": 0.0}
            completed_consumers.append(record)
            if arrival_event.done:
                sync_arrived(total)
                record["used"] += apply_consume(total - consumed)
            else:
                record["used"] += apply_consume(early_cap)
            maybe_release()

        for index, event in enumerate(events):
            def consume(_event: Event, consumer_index: int = index) -> None:
                on_consumer(consumer_index)

            engine.submit(
                f"{name}:consume{index}", after=(event,),
                metadata=TaskSubmissionFields({"boundary": "pd_receive_consumer_share",
                          "destination_rank": destination,
                          "consumer_index": index}),
                on_complete=consume)
        if allocation is None:
            return None, on_chunk_arrived
        def on_decision(_event: Event) -> None:
            maybe_release()

        decision = engine.submit(
            f"{name}:release_decision", after=(arrival_event, *events),
            metadata=TaskSubmissionFields({"boundary": "pd_receive_consumer_coverage",
                      "destination_rank": destination,
                      "bytes": amount}),
            on_complete=on_decision)
        return decision, on_chunk_arrived

    def _track_reservation(self, ready_event: Event) -> None:
        assert self._engine is not None
        ready_ms = ready_event.time or 0.0
        wait = max(0.0, float(self._engine.now) - float(ready_ms))
        if wait > _FLOAT_REL_TOL:
            self._reservation_waits += 1
            self._reservation_wait_ms += wait
