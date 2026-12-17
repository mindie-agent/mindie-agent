# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Route communication through declared physical links and shared port cosets.

[Role]
  Map collective, peer and point-to-point flows to declared link, port, pair,
  and shared physical port-coset Engine resources with explicit scope
  precedence (``package`` -> ``node`` -> ``cross_node``).

[Invariants]
  * Package locality compares ``(node_id, package_id)`` tuples, never bare
    ``package_id`` (so repeated package IDs on distinct nodes never collide).
  * Explicit ``link.scope`` takes precedence over name-marker fallback; any
    unknown explicit scope raises ``ModelingError("link_scope_unknown:...")``
    instead of silently admitting traffic.
  * Distinct links/cosets sharing the same physical
    ``(node, physical_endpoint, rail, tx_or_rx)`` port contend on one shared
    Engine resource row; distinct rails overlap cleanly.
  * Logical message bytes and transaction-rounded wire bytes remain distinct.

[Timeouts & Locks]
  Finite rank graph, bounded route cache, and bounded chunk count; no I/O.

[Side-Effect Policy]
  Caches bounded route tables and submits tasks only to caller-owned Engines.
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.sim.ir import RuntimeEnvSemantics
from mindie_agent.sim.ir.comm_group_algebra import (
    dcp_axis_factors,
    map_groups_to_physical,
    validate_fine_grained_tp_groups,
)
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_SHARDING_CONTRACT, OpShardingContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.primitives.schema import PrimitiveCell, PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.hardware_links import (
    CollectiveBandSpec,
    Link,
    MessageFlow,
    parse_collective_bands,
)
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction, local_tp_groups

from ..communication import (
    CommunicationWork,
    RoutedHop,
    RoutedMessage,
    _CommunicationReport,
    _ResourceWork,
)
from ..engine import Resource
from .peer_traffic import _declared_peer_traffic, _peer_declared_volume, _peer_totals_match
from .plans import (
    _DEFAULT_PLANNING_OPTIONS,
    DIRECT_MESH_FAMILIES,
    DIRECT_MESH_MAX_PEERS,
    DIRECT_MESH_PHASES,
    CollectivePlanningOptions,
    _BandPlanCacheKey,
    _bind_uniform_peer_traffic,
    _InvocationKey,
    _TopologyPlansMixin,
    collective_family,
    collective_group_axis,
    peer_declared_volume,
)
from .ports import (
    LoweredHop,
    PairKey,
    PortKey,
    SwitchKey,
    _ChannelDeclaration,
    _resolved_rail_id,
    _ResourceCapacity,
    build_shared_port_resources,
    build_shared_switch_resources,
    find_shared_port_keys,
    find_shared_switch_keys,
    link_pair_key,
    link_port_key,
)
from .protocol import _unique
from .ring_pairwise import _canonical_collective_family, _CollectiveOp
from .transport import (
    DEFAULT_MAX_PHYSICAL_CHUNKS,
    MS_PER_S,
    ChunkSequence,
    FlowPath,
    TransportOptions,
    TransportPlan,
    TransportRun,
    _transport_ready,
    chunk_count,
    chunk_size_at,
    chunk_sizes,
)
from .waves import (
    _collective_op_id,
    _collective_sharding,
    _collective_stage,
)

if TYPE_CHECKING:
    from .band_plan import BandCollectivePlan
    from .direct_peer import DirectMeshPlan
    from .protocol import LoweredCollective
    from .ring_pairwise import OneShotPlan
    from .startup import CollectiveStartup

MAX_ROUTE_CACHE_ENTRIES = 8192
MAX_SSSP_CACHE_ENTRIES = 65536
# Bound both small-plan count and retained directed peer rows. A 256-rank
# reduce-scatter/all-gather can consume nearly the entire peer budget.
_MAX_RESHARD_PLANS = 64
_MAX_RESHARD_PEERS = 2 * MAX_SSSP_CACHE_ENTRIES
UNDECLARED_SCOPE_PRIORITY = 3
NS_PER_US_TOPO = 1000.0
P15_PRIMITIVE_ID = "P15_rts_stars"
P16_PRIMITIVE_ID = "P16_multistream_core_control"
P17_PRIMITIVE_ID = "P17_aicpu_metadata_launch"
P18_PRIMITIVE_ID = "P18_hccl_collective_band"
P19_PRIMITIVE_ID = "P19_direct_peer_window"
P20_PRIMITIVE_ID = "P20_host_dma_sync"
P19_UNCOALESCED_OP_RATIO = 1.5
STARS_SYNC_EVENTS_PER_STEP = 2
DUPLEX_SERIAL_OPS = 2.0
ALLREDUCE_DEVICE_PHASES = 2
_SCOPE_PRIORITY = MappingProxyType({
    "package": 0,
    "node": 1,
    "cross_node": 2,
    "any": UNDECLARED_SCOPE_PRIORITY,
})
_ROUTABLE_EXPLICIT_SCOPES = frozenset({"package", "node", "cross_node", "any"})
_NON_FABRIC_EXPLICIT_SCOPES = frozenset({"host", "device_local"})
_GBPS_TO_BYTES_PER_MS = 1_000_000.0
_DECLARED_CHANNEL_SCOPES: Mapping[str, str] = MappingProxyType({
    "d2d_intra_package": "package",
    "d2d_intra_node": "node",
    "d2d_intra_4p": "node",
    "d2d_intra_8p": "node",
    "d2d_inter_node": "cross_node",
    "d2d_inter_pod": "cross_node",
    "rd2h": "cross_node",
    "rh2d": "cross_node",
    "h2d": "host",
    "d2h": "host",
})

_PORT_SEMANTICS = frozenset({"per_port", "fully_connected", "mesh"})


@dataclass(frozen=True, slots=True)
class _LinkHyperedge:
    """Compact linear-memory incidence entry for one admitting link partition."""

    edge_id: int
    link_name: str
    members: tuple[int, ...]
    member_nodes: tuple[int, ...] | None = None


def _normalize_rail_id(rail_id: int | str | None) -> int | str | None:
    if rail_id is None:
        return None
    if isinstance(rail_id, bool):
        raise ModelingError(f"route_rail_id_invalid:{rail_id!r}")
    if isinstance(rail_id, int):
        if rail_id < 0:
            raise ModelingError(f"route_rail_id_invalid:{rail_id!r}")
        return int(rail_id)
    if isinstance(rail_id, str):
        stripped = rail_id.strip()
        if not stripped:
            raise ModelingError(f"route_rail_id_invalid:{rail_id!r}")
        return stripped
    raise ModelingError(f"route_rail_id_invalid:{rail_id!r}")


def _trace_sssp_closure(
    parents: Mapping[int, tuple[int, str]],
    src: int,
    active: frozenset[int],
    routed_links: set[str],
    routed_pairs: dict[str, set[tuple[int, int]]],
    routed_endpoints: dict[str, set[int]],
) -> None:
    traced = {src}
    for dst in active:
        cur = dst
        while cur not in traced and cur in parents:
            traced.add(cur)
            prev, link_name = parents[cur]
            routed_links.add(link_name)
            routed_pairs.setdefault(link_name, set()).add((prev, cur))
            endpoints = routed_endpoints.setdefault(link_name, set())
            endpoints.add(prev)
            endpoints.add(cur)
            cur = prev


def _is_cross_node_link(link: Link, channel_decl: Mapping[str, JsonValue] | None = None) -> bool:
    """True iff the link's explicit declared fabric scope is ``cross_node``."""
    return _link_scope(link, channel_decl) == "cross_node"


def _link_scope(
    link: Link,
    channel_decl: Mapping[str, JsonValue] | None = None,
    *,
    synthetic_single_node_scope: str | None = None,
) -> str:
    """Resolve link scope strictly from explicit ``link.scope``, channel metadata, or closed channel schema."""
    explicit = (scope_entry.value if (scope_entry := link.scope).present else None)
    if explicit is None and channel_decl is not None:
        raw_scope = channel_decl.get("scope")
        explicit = None if raw_scope is None else str(raw_scope)
    if explicit is not None:
        normalized = str(explicit).strip().lower()
        if normalized in _ROUTABLE_EXPLICIT_SCOPES or normalized in _NON_FABRIC_EXPLICIT_SCOPES:
            return normalized
        raise ModelingError(f"link_scope_unknown:{link.name}:{explicit}")
    channel_key = str(link.channel or "").strip().lower()
    if channel_key in _DECLARED_CHANNEL_SCOPES:
        return _DECLARED_CHANNEL_SCOPES[channel_key]
    if channel_key == "fabric" and synthetic_single_node_scope is not None:
        return synthetic_single_node_scope
    raise ModelingError(f"link_scope_undeclared:{link.name}:{channel_key}")


def _numeric(value: JsonValue | FrozenJsonValue) -> int | float | str:
    if isinstance(value, (int, float, str)):
        return value
    raise ModelingError(f"topology_numeric_value_invalid:{value}")


def _port_declaration(decl: Mapping[str, JsonValue]) -> _ChannelDeclaration:
    rail = decl.get("rail_id")
    if rail and not isinstance(rail, (int, str)):
        raise ModelingError("channel_rail_id_invalid")
    switch = decl.get("switch_id")
    endpoints = decl.get("endpoint_ids")
    pairs: list[tuple[int | str, int | str]] = []
    if isinstance(endpoints, dict):
        for key, endpoint in endpoints.items():
            if not isinstance(endpoint, (int, str)):
                raise ModelingError("channel_endpoint_ids_invalid")
            pairs.append((key, endpoint))
    elif isinstance(endpoints, list):
        for item in endpoints:
            if (not isinstance(item, list) or len(item) != 2
                    or not isinstance(item[0], (int, str)) or not isinstance(item[1], (int, str))):
                raise ModelingError("channel_endpoint_ids_invalid")
            pairs.append((item[0], item[1]))
    elif endpoints:
        raise ModelingError("channel_endpoint_ids_invalid")
    return {
        "rail_id": rail if isinstance(rail, (int, str)) else None,
        "switch_id": str(switch) if switch else None,
        "endpoint_ids": tuple(pairs),
    }


class _TopologyResourceWork(_ResourceWork):
    peak_bytes_per_ms: float


@dataclass(frozen=True)
class TopologyCommunicationWork(CommunicationWork):
    """Communication ledger that also publishes each resource's capacity."""

    capacity_by_resource: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> _CommunicationReport:
        result = super().to_dict()
        for name, row in result["resources"].items():
            capacity = self.capacity_by_resource.get(name)
            if capacity is not None:
                enriched: _TopologyResourceWork = {**row, "peak_bytes_per_ms": float(capacity)}
                result["resources"][name] = enriched
        return result


@dataclass(frozen=True, slots=True)
class _ReshardGeometry:
    """Protocol inputs only. Logical op names and shard provenance are not wire geometry."""

    kind: str
    axis: str
    ranks: tuple[int, ...]
    owner_ranks: tuple[int, ...]
    directional_bytes: int
    payload_elements: Slot[int]
    element_bits: Slot[int]
    packed_bytes: Slot[int]
    partition: tuple[int, ...]
    local_copies: tuple[int, ...]
    peer_bytes: tuple[tuple[int, int, int], ...]
    peer_matrix: tuple[tuple[int, ...], ...]
    rail: Slot[int | str]
    stack: str
    expansion: str | None
    dtype: str | None
    algorithm: str | None


@dataclass(frozen=True, slots=True)
class _PortEndpoint:
    key: PortKey
    peak: _ResourceCapacity
    service: _ResourceCapacity


class Topology(_TopologyPlansMixin):
    def expert_tp_groups(self, *, replica: int, stage: int) -> tuple[tuple[int, ...], ...]:
        from mindie_agent.sim.schema.parallel import expert_tp_groups

        return expert_tp_groups(self, replica=replica, stage=stage)

    def __init__(self, machine: Hardware, parallel: ParallelSpec, namespace: str = "", *,
                 collective_startup_mode: str = "legacy", primitive_table: PrimitiveTable | None = None,
                 runtime_env: RuntimeEnvSemantics | None = None) -> None:
        self.machine, self.parallel = machine, parallel
        self._rank_lattice = parallel.rank_lattice
        self._logical_to_physical = tuple(device.rank for device in machine.dies)
        self._lattice_group_cache: dict[tuple[str, int], tuple[tuple[tuple[int, ...], ...], dict[int, int]]] = {}
        self._validated_local_tp_widths: set[int] = set()
        self.namespace = namespace
        self.runtime_env = runtime_env
        self._lowered_hops: dict[tuple[str, int, int], LoweredHop] = {}
        # A simple duplex port is independent of its peer. Reuse only its
        # immutable endpoint rows within this topology, with no message state.
        self._port_endpoints: dict[tuple[str, int, str], _PortEndpoint] = {}
        self._reshard_plans: OrderedDict[_ReshardGeometry, tuple[LoweredCollective, int]] = OrderedDict()
        self._reshard_peers = 0
        self.collective_startup_mode = collective_startup_mode
        self.collective_protocols = dict(machine.collective_protocols)
        self.links: dict[str, Link] = {link.name: link for link in machine.links}
        self.p18_startup_us = 0.0
        self.p18_eager_startup_us = 0.0
        self._p18_link_bytes_per_ms = 0.0
        self._p18_single_peer_cap_bytes_per_ms = 0.0
        self._p18_single_peer_cap_scopes: frozenset[str] = frozenset()
        self._p18_measured_scope = ""
        self._p18_measured_collective = ""
        self._p18_measured_world_size = 0
        self._has_primitive_table = primitive_table is not None
        self._p15_aiv_first_issue_us = 0.0
        self._p15_issue_interval_us = 0.0
        self._p15_host_submit_us = 0.0
        self._p16_stream_event_us = 0.0
        self._p17_eager_sync_us = 0.0
        self._p20_pinned_d2h_startup_us = 0.0
        self._p19_duplex_blocked_us = 0.0
        self._p19_duplex_eager_us = 0.0
        self._p19_duplex_bytes_per_ms = 0.0
        self._p19_uncoalesced_duplex = False
        self._vector_invocation_us = self._extract_vector_invocation_us(machine)
        if primitive_table is not None:
            self._load_calibrated_comm_primitives(primitive_table)
        self.routes: dict[tuple[int, int], tuple[tuple[str, int, int], ...]] = {}
        width = max(1, int(machine.ranks_per_node or 1))
        self._ranks_per_node = width
        self._dies_per_package = max(
            1, int(machine.dies_per_package or 1))
        self._rank_node: dict[int, int] = {}
        self._rank_package: dict[int, int] = {}
        self._rank_device: dict[int, int] = {}
        for index, die in enumerate(machine.dies):
            rank = int(die.rank)
            self._rank_device[rank] = index
            self._rank_node[rank] = int(die.node)
            self._rank_package[rank] = int(die.package)
        self._channel_decls: dict[str, dict[str, JsonValue]] = {}
        self._channel_bands: dict[str, tuple[CollectiveBandSpec, ...]] = {}
        self._channel_rail: dict[str, int | str] = {}
        self._channel_startup_ms: dict[str, float] = {}
        for name, items in machine.transfer_channels:
            decl = dict(items)
            ch_name = str(name)
            self._channel_decls[ch_name] = decl
            raw_bands = decl.get("protocol_bands")
            if raw_bands:
                self._channel_bands[ch_name] = parse_collective_bands(raw_bands)
            rail = decl.get("rail_id")
            if isinstance(rail, (int, str)) and rail not in ("", 0):
                self._channel_rail[ch_name] = rail
            value = decl.get("alpha_us")
            if value is None:
                continue
            try:
                amount = float(_numeric(value))
            except (TypeError, ValueError):
                raise ModelingError(
                    f"transport_channel_alpha_invalid:{name}") from None
            if not math.isfinite(amount) or amount < 0:
                raise ModelingError(f"transport_channel_alpha_invalid:{name}")
            self._channel_startup_ms[ch_name] = amount / MS_PER_S
        self._link_scope: dict[str, str] = {}
        for name, link in self.links.items():
            ch_decl = self._channel_decls.get(link.channel)
            single_node_scope: str | None = None
            if (
                not link.scope.present
                and (ch_decl is None or ch_decl.get("scope") is None)
                and str(link.channel or "").strip().lower() == "fabric"
            ):
                if self.namespace == "pd:" and not self.machine.dies:
                    single_node_scope = "cross_node"
                elif len({self._node_of(r) for r in link.members}) <= 1:
                    single_node_scope = "node"
            self._link_scope[name] = _link_scope(
                link,
                ch_decl,
                synthetic_single_node_scope=single_node_scope,
            )
        self._ordered_links = tuple(sorted(self.links.values(), key=self._link_order))
        self._port_declarations = {name: _port_declaration(decl) for name, decl in self._channel_decls.items()}
        self._shared_port_rates, self._link_shared_ports = find_shared_port_keys(
            self.links.values(),
            self._node_of,
            port_semantics=_PORT_SEMANTICS,
            channel_decls=self._port_declarations,
        )
        self._shared_port_peak_rates: dict[PortKey, float] = {}
        for (lname, rk, _direction), shared_key in self._link_shared_ports.items():
            lnk = self.links.get(lname)
            if lnk is None:
                continue
            peak_rate = self._endpoint_peak_rate(lnk, rk)
            prev_peak = self._shared_port_peak_rates.get(shared_key)
            self._shared_port_peak_rates[shared_key] = (
                peak_rate if prev_peak is None else max(prev_peak, peak_rate)
            )
        self._shared_switch_rates, self._link_shared_switches = find_shared_switch_keys(
            self.links.values(),
            self._node_of,
            channel_decls=self._port_declarations,
        )
        self._link_rail: dict[str, int | str] = {
            name: _resolved_rail_id(link, self._port_declarations.get(link.channel))
            for name, link in self.links.items()
        }
        self._resource_cache: tuple[Resource, ...] | None = None
        self._resource_rates: dict[str, float] | None = None
        self._rank_resource_cache: dict[frozenset[int], tuple[Resource, ...]] = {}
        self._rank_hyperedges: dict[int, tuple[tuple[_LinkHyperedge, int | None], ...]] | None = None
        self._sssp_parents: dict[int, dict[int, tuple[int, str]]] = {}
        self._sssp_entry_count = 0
        self._rail_hyperedges: dict[
            int | str, dict[int, tuple[tuple[_LinkHyperedge, int | None], ...]]
        ] = {}
        self._rail_sssp_parents: dict[tuple[int | str, int], dict[int, tuple[int, str]]] = {}
        self._rail_sssp_entry_count = 0
        self._rail_routes: dict[tuple[int | str, int, int], tuple[tuple[str, int, int], ...]] = {}
        self._transport_bindings: dict[_InvocationKey, TransportOptions] = {}
        self._explicit_joint_ops: dict[_InvocationKey, str] = {}
        self._band_collective_plans: OrderedDict[_BandPlanCacheKey, BandCollectivePlan | None] = OrderedDict()
        self._mesh_plans: dict[tuple[str, int], DirectMeshPlan] = {}
        self._oneshot_plans: dict[tuple[str | int, int], tuple[OneShotPlan, float | None]] = {}

    def _link_order(self, link: Link) -> tuple[int, int, float, str]:
        return (
            _SCOPE_PRIORITY.get(self._link_scope[link.name], UNDECLARED_SCOPE_PRIORITY),
            len(link.members), -link.capacity_bytes_per_ms, link.name,
        )

    def _node_of(self, rank: int) -> int:
        key = int(rank)
        if key in self._rank_node:
            return self._rank_node[key]
        return key // self._ranks_per_node

    def _package_key(self, rank: int) -> tuple[int, int]:
        """Return ``(node_id, package_id)`` so package IDs never collide across nodes."""
        key = int(rank)
        node = self._node_of(key)
        if key in self._rank_package:
            return (node, self._rank_package[key])
        return (node, key // self._dies_per_package)

    @staticmethod
    def _extract_vector_invocation_us(machine: Hardware) -> float:
        dies = machine.dies
        if not dies:
            return 0.0
        ki = dict(dies[0].kernel_invocations)
        vec = ki.get("vector")
        if vec is None:
            return 0.0
        val = float(vec.minimum_ms or 0.0) * MS_PER_S
        return val if val > 0.0 else 0.0

    @staticmethod
    def _sealed_metric_p50(cell: PrimitiveCell | None, metric_name: str) -> float:
        if cell is None:
            return 0.0
        band = cell.metrics.get(metric_name)
        if band is None or not band.p50.present:
            return 0.0
        val = float(band.p50.value)
        return val if val > 0.0 else 0.0

    @staticmethod
    def _sealed_p19_diag_p50(p19_params: FrozenJsonMapping, metric_name: str) -> float:
        entries = p19_params.get("hccl_duplex_diagnostics")
        entry = entries.get(metric_name) if isinstance(entries, FrozenJsonMapping) else None
        if not isinstance(entry, FrozenJsonMapping):
            return 0.0
        diag = entry.get("diagnostic")
        band = entry.get("band")
        if (not isinstance(diag, FrozenJsonMapping) or diag.get("status") != "calibrated"
                or not isinstance(band, FrozenJsonMapping) or "p50" not in band):
            return 0.0
        val = float(_numeric(band["p50"]))
        return val if val > 0.0 else 0.0

    def _load_calibrated_comm_primitives(self, primitive_table: PrimitiveTable) -> None:
        p18 = primitive_table.cell(P18_PRIMITIVE_ID)
        if p18 is not None:
            p18_params = p18.parameters
            raw_scope = str(p18_params.get("measured_scope") or "").strip().lower()
            if raw_scope and raw_scope not in _ROUTABLE_EXPLICIT_SCOPES:
                raise ModelingError(f"p18_measured_scope_unknown:{raw_scope}")
            self._p18_measured_scope = raw_scope
            raw_sp_cap = p18_params.get("single_peer_flow_cap_bytes_per_s")
            if raw_sp_cap is not None:
                sp_cap_val = float(_numeric(raw_sp_cap))
                if math.isfinite(sp_cap_val) and sp_cap_val > 0.0:
                    self._p18_single_peer_cap_bytes_per_ms = sp_cap_val / MS_PER_S
            raw_sp_scopes = p18_params.get("single_peer_flow_cap_scopes")
            if isinstance(raw_sp_scopes, tuple):
                self._p18_single_peer_cap_scopes = frozenset(
                    str(s).strip().lower() for s in raw_sp_scopes if str(s).strip()
                )
            raw_coll = str(p18_params.get("measured_collective") or "all_reduce").strip().lower()
            self._p18_measured_collective = _canonical_collective_family(raw_coll)
            self._p18_measured_world_size = int(_numeric(p18_params.get("measured_world_size") or 0))
            lb = self._sealed_metric_p50(p18, "link_bytes_per_s")
            if lb > 0.0:
                if not self._p18_measured_scope:
                    raise ModelingError("p18_measured_scope_undeclared")
                self._p18_link_bytes_per_ms = lb / MS_PER_S
            sb = self._sealed_metric_p50(p18, "startup_blocked_ns")
            if sb > 0.0:
                self.p18_startup_us = sb / NS_PER_US_TOPO
            se = self._sealed_metric_p50(p18, "startup_ns")
            if se > 0.0:
                self.p18_eager_startup_us = se / NS_PER_US_TOPO
        p15 = primitive_table.cell(P15_PRIMITIVE_ID)
        self._p15_aiv_first_issue_us = self._sealed_metric_p50(p15, "aiv_first_issue_ns") / NS_PER_US_TOPO
        self._p15_issue_interval_us = self._sealed_metric_p50(p15, "issue_interval_ns") / NS_PER_US_TOPO
        self._p15_host_submit_us = self._sealed_metric_p50(p15, "host_submit_ns") / NS_PER_US_TOPO
        p16 = primitive_table.cell(P16_PRIMITIVE_ID)
        self._p16_stream_event_us = self._sealed_metric_p50(p16, "stream_event_ns") / NS_PER_US_TOPO
        p17 = primitive_table.cell(P17_PRIMITIVE_ID)
        p20 = primitive_table.cell(P20_PRIMITIVE_ID)
        eager_sync = self._sealed_metric_p50(p17, "eager_d2h_sync_ns") or self._sealed_metric_p50(p20, "eager_d2h_sync_ns")
        self._p17_eager_sync_us = eager_sync / NS_PER_US_TOPO
        self._p20_pinned_d2h_startup_us = self._sealed_metric_p50(p20, "pinned_d2h_startup_ns") / NS_PER_US_TOPO
        p19 = primitive_table.cell(P19_PRIMITIVE_ID)
        if p19 is not None:
            p19_params = p19.parameters
            self._p19_duplex_blocked_us = self._sealed_p19_diag_p50(p19_params, "hccl_duplex_4k_blocked_ns") / NS_PER_US_TOPO
            self._p19_duplex_eager_us = self._sealed_p19_diag_p50(p19_params, "hccl_duplex_4k_ns") / NS_PER_US_TOPO
            p19_bw = self._sealed_p19_diag_p50(p19_params, "hccl_duplex_bytes_per_s")
            if p19_bw > 0.0:
                self._p19_duplex_bytes_per_ms = p19_bw / MS_PER_S
            self._p19_uncoalesced_duplex = bool(
                self.p18_eager_startup_us > 0.0
                and self._p19_duplex_eager_us > self.p18_eager_startup_us * P19_UNCOALESCED_OP_RATIO
            )

    def _matches_p18_scope(self, group: tuple[int, ...]) -> bool:
        if not self._p18_measured_scope:
            return False
        return self.scope_for_group(group) == self._p18_measured_scope

    def p18_matched_startup_us(self, collective: str, group: tuple[int, ...], *, stack: str) -> float:
        """Return P18 startup only when collective, world size, route scope, and stack all match."""
        if not group or len(group) < 2:
            return 0.0
        if self._p18_measured_collective and collective != self._p18_measured_collective:
            return 0.0
        if self._p18_measured_world_size > 0 and len(group) != self._p18_measured_world_size:
            return 0.0
        if not self._matches_p18_scope(group):
            return 0.0
        if stack == "eager":
            return float(self.p18_eager_startup_us)
        return float(self.p18_startup_us)

    def p19_matched_duplex_startup_us(self, collective: str, group: tuple[int, ...], *, stack: str) -> float:
        """Return sealed P19 HCCL duplex startup when the physical scope matches."""
        if not self._has_primitive_table or not group or len(group) < 2:
            return 0.0
        if not self._matches_p18_scope(group):
            return 0.0
        raw_us = self._p19_duplex_eager_us if stack == "eager" else self._p19_duplex_blocked_us
        if raw_us <= 0.0:
            return 0.0
        extra_peers = max(0, len(group) - 2)
        if stack == "eager":
            extra_peer_us = float(extra_peers) * self._p15_host_submit_us
        else:
            extra_peer_us = float(extra_peers) * (
                self._p15_issue_interval_us + STARS_SYNC_EVENTS_PER_STEP * self._p16_stream_event_us
            )
        if not self._p19_uncoalesced_duplex:
            # Coalesced batch_isend_irecv enqueues 2 P2P descriptors vs 1 collective op.
            single_op_us = max(0.0, raw_us - self._p15_host_submit_us) if stack == "eager" else raw_us
            return float(single_op_us + extra_peer_us)
        per_op_us = raw_us / DUPLEX_SERIAL_OPS
        barrier_us = (
            STARS_SYNC_EVENTS_PER_STEP * self._p16_stream_event_us
            + self._p15_issue_interval_us
            + self._vector_invocation_us
        )
        reduce_us = self._vector_invocation_us if (collective == "allreduce" and stack != "eager") else 0.0
        return float(per_op_us + barrier_us + reduce_us + extra_peer_us)

    def collective_device_step_us(
        self, collective: str, group: tuple[int, ...], *,
        alpha_us: float, stack: str, phase_count: int = 1, total_rounds: int = 1,
        startup_scope: str = "step",
    ) -> float:
        """Derive collective startup from sealed P15/P16/P17/P20 STARS/AIV steps."""
        if not self._has_primitive_table or not group or len(group) < 2:
            return 0.0
        ev = self._p16_stream_event_us
        first = self._p15_aiv_first_issue_us or self._p15_issue_interval_us
        issue = self._p15_issue_interval_us
        vec = self._vector_invocation_us
        if ev <= 0.0 and first <= 0.0 and vec <= 0.0:
            return 0.0
        min_ar_rounds = ALLREDUCE_DEVICE_PHASES if (collective == "allreduce" and len(group) == 2) else 1
        eff_rounds = max(int(total_rounds), int(phase_count), min_ar_rounds)
        scope = str(startup_scope or "step").strip().lower()
        if scope == "phase":
            entry_us = STARS_SYNC_EVENTS_PER_STEP * ev + first + issue
            round_comm_us = STARS_SYNC_EVENTS_PER_STEP * ev
            alpha_total_us = float(max(1, int(phase_count))) * float(alpha_us)
        elif scope == "collective":
            entry_us = STARS_SYNC_EVENTS_PER_STEP * ev + first + issue
            round_comm_us = STARS_SYNC_EVENTS_PER_STEP * ev
            alpha_total_us = float(alpha_us)
        else:
            # Local STARS/AIV entry setup only; per-round hop alpha_us is charged once per round below.
            entry_us = (
                STARS_SYNC_EVENTS_PER_STEP * ev
                + first
                + issue
            )
            round_comm_us = STARS_SYNC_EVENTS_PER_STEP * ev + float(alpha_us)
            alpha_total_us = 0.0
        kernel_us = vec * float(ALLREDUCE_DEVICE_PHASES if collective == "allreduce" else 1)
        total_us = entry_us + float(eff_rounds) * round_comm_us + alpha_total_us + kernel_us
        del stack
        return float(total_us)

    def collective_eager_host_sync_us(
        self, group: tuple[int, ...], *, phase_count: int = 1,
    ) -> float:
        """Eager host submission + synchronization overhead (caller-owned, separate from device steps)."""
        if not self._has_primitive_table or not group or len(group) < 2:
            return 0.0
        host_sync_us = self._p17_eager_sync_us or self._p20_pinned_d2h_startup_us
        eff_phases = max(1, int(phase_count))
        rendezvous_depth = max(1, math.ceil(math.log2(len(group))))
        return float(
            float(len(group) - 1) * self._p15_host_submit_us
            + float(eff_phases + rendezvous_depth) * host_sync_us
        )

    def _channel_decl_for_group(
        self, group: tuple[int, ...], *, channel: str = "",
    ) -> Mapping[str, JsonValue] | None:
        if channel:
            return self._channel_decls.get(str(channel))
        if not group or len(group) < 2:
            return None
        scope = self.scope_for_group(group)
        best_decl: Mapping[str, JsonValue] | None = None
        best_prio = -1
        for src, dst in ((group[0], group[1]), (group[0], group[-1])):
            if src == dst:
                continue
            path = self._try_route(int(src), int(dst))
            if not path:
                continue
            for link_name, _, _ in path:
                lnk = self.links.get(link_name)
                if lnk is None:
                    continue
                decl = self._channel_decls.get(lnk.channel)
                if decl is None or decl.get("device_startup_base_us") is None:
                    continue
                lscope = self._link_scope.get(link_name, "any")
                prio = _SCOPE_PRIORITY.get(lscope, UNDECLARED_SCOPE_PRIORITY)
                if lscope == scope:
                    return decl
                if prio > best_prio:
                    best_prio = prio
                    best_decl = decl
        if best_decl is not None:
            return best_decl
        for name, decl in self._channel_decls.items():
            if decl.get("device_startup_base_us") is None:
                continue
            if _DECLARED_CHANNEL_SCOPES.get(name) == scope or str(decl.get("scope") or "").strip().lower() == scope:
                return decl
        return None

    def declared_device_startup_us(
        self, collective: str, group: tuple[int, ...], *, channel: str = "",
    ) -> float:
        """Declared STARS/notify device startup defaults from hardware profile when PrimitiveTable is absent."""
        if not group or len(group) < 2:
            return 0.0
        decl = self._channel_decl_for_group(group, channel=channel)
        if not isinstance(decl, Mapping):
            return 0.0
        norm_coll = _canonical_collective_family(collective)
        if norm_coll == "p2p":
            raw_p2p = decl.get("device_startup_p2p_us")
            if raw_p2p is not None:
                val = float(_numeric(raw_p2p))
                return val if math.isfinite(val) and val > 0.0 else 0.0
        raw_base = decl.get("device_startup_base_us")
        if raw_base is None:
            return 0.0
        base_us = float(_numeric(raw_base))
        if not math.isfinite(base_us) or base_us <= 0.0:
            return 0.0
        if norm_coll == "p2p":
            return base_us
        min_ranks = int(_numeric(decl.get("device_startup_log2w_min_ranks") or 2))
        if len(group) < min_ranks:
            return base_us
        coll_slopes = decl.get("device_startup_collective_per_log2w_us")
        raw_slope = (
            coll_slopes.get(norm_coll)
            if isinstance(coll_slopes, dict) and norm_coll in coll_slopes
            else decl.get("device_startup_per_log2w_us")
        )
        slope = float(_numeric(raw_slope)) if raw_slope is not None else 0.0
        if not math.isfinite(slope) or slope <= 0.0:
            return base_us
        return float(base_us + slope * math.log2(float(len(group))))

    def matched_hop_service_rate_bytes_per_ms(
        self,
        link_name: str,
        *,
        collective: str,
        group: tuple[int, ...],
        algorithm: str = "",
        scope: str = "",
    ) -> tuple[float, float | None]:
        """Resolve matched service rate (B/ms) and Engine flow cap separate from physical ceiling."""
        link = self.links.get(link_name)
        if link is None:
            return 0.0, None
        base_service = float(link.capacity_bytes_per_ms)
        flow_cap = self.single_peer_flow_cap_bytes_per_ms(link_name)
        if flow_cap is not None and flow_cap < base_service:
            base_service = float(flow_cap)
        ch_decl = self._channel_decls.get(link.channel) or {}
        link_scope = self._link_scope.get(link_name, "")
        norm_coll = _canonical_collective_family(collective)
        norm_alg = str(algorithm or "").strip().lower()
        count = len(group)

        if (
            self._p18_link_bytes_per_ms > 0.0
            and link_scope == self._p18_measured_scope
            and self.p18_allreduce_rate_applies(norm_coll, group, algorithm=norm_alg, scope=scope)
            and self._p18_link_bytes_per_ms < base_service
        ):
            base_service = float(self._p18_link_bytes_per_ms)
            flow_cap = min(flow_cap, base_service) if flow_cap is not None else base_service

        raw_mesh_eta = ch_decl.get("mesh_contention_factor")
        if (
            raw_mesh_eta is not None
            and link.semantics == "per_pair"
            and count >= int(_numeric(ch_decl.get("mesh_contention_min_ranks") or 0))
            and norm_alg in {
                "direct", "direct_mesh", "mesh", "small_count_mesh",
                "one_shot_mesh", "two_shot_mesh", "chunked_two_shot_mesh", "chunked_mesh",
            }
        ):
            eta = float(_numeric(raw_mesh_eta))
            if math.isfinite(eta) and 0.0 < eta < 1.0:
                base_service = base_service * eta
                agg_cap = float(max(1, count - 1)) * base_service
                flow_cap = min(flow_cap, agg_cap) if flow_cap is not None else agg_cap

        if norm_coll in {"alltoall", "alltoallv"} and count >= 2:
            n_pkgs = len({self._package_key(r) for r in group})
            if n_pkgs >= 2:
                raw_a2a_base = ch_decl.get("hccs_alltoall_base_bw_gbps")
                raw_incast_slope = ch_decl.get("hccs_incast_per_pkg_slope")
                if raw_a2a_base is not None and raw_incast_slope is not None:
                    a2a_base = float(_numeric(raw_a2a_base))
                    incast_slope = float(_numeric(raw_incast_slope))
                    if math.isfinite(a2a_base) and a2a_base > 0.0 and math.isfinite(incast_slope) and incast_slope >= 0.0:
                        incast_bpms = (a2a_base / (1.0 + incast_slope * float(n_pkgs - 1))) * _GBPS_TO_BYTES_PER_MS
                        if incast_bpms < base_service:
                            base_service = incast_bpms
                        flow_cap = min(flow_cap, base_service) if flow_cap is not None else base_service
                elif link_scope == "package" and any(
                    (self._channel_decls.get(lnk.channel) or {}).get("hccs_alltoall_base_bw_gbps") is not None
                    for lnk in self.links.values()
                    if self._link_scope.get(lnk.name) == "node"
                ):
                    flow_cap = min(flow_cap, base_service) if flow_cap is not None else base_service

        raw_sdma_cap = ch_decl.get("single_peer_sdma_bw_gbps")
        if raw_sdma_cap is not None and (norm_coll == "p2p" or count == 2):
            sdma_bpms = float(_numeric(raw_sdma_cap)) * _GBPS_TO_BYTES_PER_MS
            if math.isfinite(sdma_bpms) and sdma_bpms > 0.0:
                if sdma_bpms < base_service:
                    base_service = sdma_bpms
                flow_cap = min(flow_cap, sdma_bpms) if flow_cap is not None else sdma_bpms

        return base_service, flow_cap

    def has_calibrated_p18_allreduce_rate(self) -> bool:
        """True when sealed P18 link capacity was calibrated on 2-phase AllReduce."""
        return bool(self._p18_link_bytes_per_ms > 0.0 and self._p18_measured_collective == "allreduce")

    def p18_allreduce_rate_applies(
        self,
        collective: str,
        group: tuple[int, ...],
        *,
        algorithm: str = "",
        scope: str = "",
    ) -> bool:
        """True only when P18 AllReduce rate calibration priced this group's scope."""
        if not self.has_calibrated_p18_allreduce_rate():
            return False
        # A two-rank package AllReduce is neither a node-wide double ring
        # nor a ReduceScatter. Mixed-tier routes retain their physical caps.
        if (_canonical_collective_family(collective) != self._p18_measured_collective
                or not self._p18_measured_world_size or len(group) != self._p18_measured_world_size):
            return False
        return (not scope or scope == self._p18_measured_scope) and self._matches_p18_scope(group)

    def single_peer_flow_cap_bytes_per_ms(self, link_name: str) -> float | None:
        """Per-die SDMA rate cap bound explicitly from Hardware/PrimitiveTable declarations."""
        link = self.links.get(link_name)
        if link is None:
            return None
        ch_decl = self._channel_decls.get(link.channel)
        if ch_decl is not None:
            raw_bpms = ch_decl.get("single_peer_flow_cap_bytes_per_ms")
            if raw_bpms is not None:
                val = float(_numeric(raw_bpms))
                return val if math.isfinite(val) and val > 0.0 else None
            raw_gbps = ch_decl.get("single_peer_flow_cap_gbps")
            if raw_gbps is not None:
                val = float(_numeric(raw_gbps)) * _GBPS_TO_BYTES_PER_MS
                return val if math.isfinite(val) and val > 0.0 else None
        link_scope = self._link_scope.get(link_name)
        if self._p18_single_peer_cap_bytes_per_ms > 0.0:
            if (
                (not self._p18_single_peer_cap_scopes or link_scope in self._p18_single_peer_cap_scopes)
                and link.capacity_bytes_per_ms > self._p18_single_peer_cap_bytes_per_ms
            ):
                return float(self._p18_single_peer_cap_bytes_per_ms)
            return None
        return None

    def link_protocol_bands(self, link_name: str) -> tuple[CollectiveBandSpec, ...]:
        """Return piecewise ``CollectiveBandSpec``s declared on link or channel."""
        link = self.links[link_name]
        if link.protocol_bands:
            return link.protocol_bands
        ch_bands = self._channel_bands.get(link.channel, ())
        if not ch_bands:
            return ()
        ch_decl = self._channel_decls.get(link.channel)
        if ch_decl is not None:
            raw_alpha = ch_decl.get("latency_us", ch_decl.get("alpha_us"))
            if raw_alpha is not None and not math.isclose(
                float(link.latency_us), float(_numeric(raw_alpha)), rel_tol=1e-6, abs_tol=1e-9
            ):
                return ()
        return ch_bands

    def port_key(self, link: Link, rank: int, direction: str) -> PortKey:
        """Canonical physical ``PortKey`` for ``(link, rank, direction)``."""
        return link_port_key(
            link, int(rank), self._node_of(rank), direction,
            channel_decl=self._port_declarations.get(link.channel),
        )

    def pair_key(self, link: Link, source: int, destination: int) -> PairKey:
        """Canonical physical ``PairKey`` for ``(link, source, destination)``."""
        return link_pair_key(
            link, int(source), int(destination),
            channel_decl=self._port_declarations.get(link.channel),
        )

    def switch_key(self, link: Link) -> SwitchKey | None:
        """Canonical physical ``SwitchKey`` when ``link`` traverses a switch plane."""
        cap = (switch_capacity_bytes_per_ms_entry.value if (switch_capacity_bytes_per_ms_entry := link.switch_capacity_bytes_per_ms).present else None)
        if cap is None:
            return None
        shared = self._link_shared_switches.get(link.name)
        if shared is not None:
            return shared
        ch_decl = self._channel_decls.get(link.channel)
        sw_id = str(
            link.switch_id
            or (ch_decl.get("switch_id") if ch_decl else "")
            or link.name
        )
        nodes = {self._node_of(r) for r in link.members} if link.members else set()
        scope_node = next(iter(nodes)) if len(nodes) == 1 else None
        return SwitchKey(scope_node, sw_id)

    def port_capacity_bytes_per_ms(self, link: Link, rank: int, direction: str) -> float:
        """Effective service TX/RX port rate (B/ms), honoring shared port cosets."""
        shared = self._link_shared_ports.get((link.name, int(rank), direction))
        if shared is not None and shared in self._shared_port_rates:
            return float(self._shared_port_rates[shared])
        return float(self._endpoint_rate(link, rank))

    def physical_port_capacity_bytes_per_ms(self, link: Link, rank: int, direction: str) -> float:
        """Physical directional TX/RX port ceiling (B/ms), honoring shared port cosets."""
        shared = self._link_shared_ports.get((link.name, int(rank), direction))
        if shared is not None and shared in self._shared_port_peak_rates:
            return float(self._shared_port_peak_rates[shared])
        return float(self._endpoint_peak_rate(link, rank))

    def switch_capacity_bytes_per_ms(self, link: Link) -> float | None:
        """Effective physical switch-plane rate (B/ms), honoring shared switch planes."""
        cap = (switch_capacity_bytes_per_ms_entry.value if (switch_capacity_bytes_per_ms_entry := link.switch_capacity_bytes_per_ms).present else None)
        if cap is None:
            return None
        shared = self._link_shared_switches.get(link.name)
        if shared is not None and shared in self._shared_switch_rates:
            return float(self._shared_switch_rates[shared])
        return float(cap)

    def resource_capacity_bytes_per_ms(self, resource_name: str) -> float | None:
        """Declared Engine resource capacity (B/ms) for a topology link/port/switch/die row."""
        rates = self._resource_rates
        if rates is None:
            self.resources()
            rates = self._resource_rates
        val = rates.get(resource_name) if rates is not None else None
        return None if val is None else float(val)

    def hop_resource_capacities(
        self, link: Link, source: int, destination: int,
    ) -> tuple[tuple[str, float], ...]:
        """Exact ``(resource_name, capacity_bytes_per_ms)`` pairs for one physical hop."""
        rates = self._resource_rates
        if rates is None:
            self.resources()
            rates = self._resource_rates or {}
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for res_name in self.capacity_resources(link, source, destination):
            if res_name in seen:
                continue
            seen.add(res_name)
            cap = rates.get(res_name)
            if cap is None:
                if res_name.startswith(f"{self.namespace}switch:") or res_name.endswith(":switch_plane"):
                    cap = self.switch_capacity_bytes_per_ms(link) or float(link.capacity_bytes_per_ms)
                elif ":tx:port" in res_name:
                    cap = self.port_capacity_bytes_per_ms(link, int(source), "tx")
                elif ":rx:port" in res_name:
                    cap = self.port_capacity_bytes_per_ms(link, int(destination), "rx")
                else:
                    cap = float(link.capacity_bytes_per_ms)
            out.append((res_name, float(cap)))
        return tuple(out)

    def hop_physical_resource_capacities(
        self, link: Link, source: int, destination: int,
    ) -> tuple[tuple[str, float], ...]:
        """Exact ``(resource_name, physical_ceiling_bytes_per_ms)`` pairs for one physical hop."""
        peak_link = float(link.effective_peak_capacity_bytes_per_ms)
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for res_name in self.capacity_resources(link, source, destination):
            if res_name in seen:
                continue
            seen.add(res_name)
            if res_name.startswith(f"{self.namespace}switch:") or res_name.endswith(":switch_plane"):
                cap = self.switch_capacity_bytes_per_ms(link) or peak_link
            elif ":tx:port" in res_name or (res_name.startswith(f"{self.namespace}port:") and res_name.endswith(":tx")):
                cap = self.physical_port_capacity_bytes_per_ms(link, int(source), "tx")
            elif ":rx:port" in res_name or (res_name.startswith(f"{self.namespace}port:") and res_name.endswith(":rx")):
                cap = self.physical_port_capacity_bytes_per_ms(link, int(destination), "rx")
            else:
                cap = peak_link
            out.append((res_name, float(cap)))
        return tuple(out)

    def _port_endpoint(self, link: Link, rank: int, direction: str) -> _PortEndpoint:
        key = link.name, rank, direction
        endpoint = self._port_endpoints.get(key)
        if endpoint is None:
            name = f"{self.namespace}link:{link.name}:{direction}:port{rank}"
            peak = self.physical_port_capacity_bytes_per_ms(link, rank, direction)
            service = self.resource_capacity_bytes_per_ms(name)
            if service is None:
                service = self.port_capacity_bytes_per_ms(link, rank, direction)
            physical = _ResourceCapacity(name, peak)
            endpoint = _PortEndpoint(
                self.port_key(link, rank, direction), physical,
                physical if service == peak else _ResourceCapacity(name, service),
            )
            self._port_endpoints[key] = endpoint
        return endpoint

    def lowered_hop(self, link_name: str, source: int, destination: int) -> LoweredHop:
        """Reuse immutable, topology-owned physical hop descriptors across rounds and calls."""
        key = link_name, source, destination
        hop = self._lowered_hops.get(key)
        if hop is not None:
            return hop
        link = self.links[link_name]
        if (link.semantics in _PORT_SEMANTICS and not link.switch_capacity_bytes_per_ms.present
                and (link_name, source, "tx") not in self._link_shared_ports
                and (link_name, destination, "rx") not in self._link_shared_ports):
            tx = self._port_endpoint(link, source, "tx")
            rx = self._port_endpoint(link, destination, "rx")
            hop = LoweredHop(
                link_name, source, destination, self.pair_key(link, source, destination), tx.key, rx.key,
                (tx.peak.resource, rx.peak.resource), link.propagation_us / MS_PER_S,
                link.additional_switch_propagation_us / MS_PER_S, self.single_peer_flow_cap_bytes_per_ms(link_name),
                None, self.link_scope(link_name), self.link_rail(link_name), link.channel,
                link.effective_peak_capacity_bytes_per_ms, tx.peak.bytes_per_ms, rx.peak.bytes_per_ms,
                physical_capacities=(tx.peak, rx.peak), service_capacities=(tx.service, rx.service),
            )
        else:
            hop = self._lower_shared_hop(link, source, destination)
        if len(self._lowered_hops) < MAX_ROUTE_CACHE_ENTRIES:
            self._lowered_hops[key] = hop
        return hop

    def _lower_shared_hop(self, link: Link, source: int, destination: int) -> LoweredHop:
        link_name = link.name
        return LoweredHop(
            link_name=link_name,
            source=source,
            destination=destination,
            pair_key=self.pair_key(link, source, destination),
            tx_port=self.port_key(link, source, "tx"),
            rx_port=self.port_key(link, destination, "rx"),
            resources=_unique(self.capacity_resources(link, source, destination)),
            propagation_ms=link.propagation_us / 1000.0,
            switch_propagation_ms=link.additional_switch_propagation_us / 1000.0,
            flow_cap_bytes_per_ms=self.single_peer_flow_cap_bytes_per_ms(link_name),
            switch_key=self.switch_key(link),
            scope=self.link_scope(link_name),
            rail=self.link_rail(link_name),
            channel=link.channel,
            pair_capacity_bytes_per_ms=link.effective_peak_capacity_bytes_per_ms,
            tx_port_capacity_bytes_per_ms=self.physical_port_capacity_bytes_per_ms(link, source, "tx"),
            rx_port_capacity_bytes_per_ms=self.physical_port_capacity_bytes_per_ms(link, destination, "rx"),
            switch_capacity_bytes_per_ms=self.switch_capacity_bytes_per_ms(link),
            resource_capacities=self.hop_physical_resource_capacities(link, source, destination),
            service_resource_capacities=self.hop_resource_capacities(link, source, destination),
        )

    def scope_for_group(self, ranks: Iterable[int]) -> str:
        """Return tightest physical scope spanning all ranks in ``ranks``."""
        unique = tuple(int(r) for r in ranks)
        if len(unique) <= 1:
            return "package"
        nodes = {self._node_of(r) for r in unique}
        if len(nodes) > 1:
            return "cross_node"
        packages = {self._package_key(r) for r in unique}
        return "package" if len(packages) == 1 else "node"

    def startup_descriptor(self, op: _CollectiveOp, group_size: int, *, startup_mode: Slot[str] = EMPTY_SLOT) -> CollectiveStartup:
        """Resolve this collective's declared startup model once."""
        from .startup import resolve_collective_startup

        steps = _collective_sharding(op).steps
        return resolve_collective_startup(
            family=collective_family(op).strip().lower(), group_size=group_size,
            metadata={"steps": steps.value if steps.present else None, "collective_startup_mode": startup_mode.value if startup_mode.present else None},
            runtime_mode=self.collective_startup_mode,
            topology_protocols=self.collective_protocols,
        )

    def direct_mesh_groups(self, op: _CollectiveOp, replica: int) -> tuple[str, tuple[tuple[int, ...], ...]]:
        """Declared single-node full all-to-all pair mesh for this invocation."""
        sharding = _collective_sharding(op)
        family = _canonical_collective_family(collective_family(op))
        if family not in DIRECT_MESH_FAMILIES or sharding.peer_traffic.present:
            return family, ()
        axis = collective_group_axis(sharding)
        stage = _collective_stage(op)
        if not 0 <= stage < self.parallel.pp:
            raise ModelingError(f"direct_mesh_source_stage_out_of_range:{stage}:pp={self.parallel.pp}")
        phases = DIRECT_MESH_PHASES[family]
        local = set(self.ranks(replica, stage))
        groups = tuple(self.groups(axis, replica, stage, sharding=sharding))
        if not groups:
            return family, ()
        for ranks in groups:
            if not set(ranks) <= local:
                return family, ()
            if not 2 <= len(ranks) <= DIRECT_MESH_MAX_PEERS:
                return family, ()
            nodes = {self._node_of(rank) for rank in ranks}
            if len(nodes) != 1:
                return family, ()
            rounds = len(phases) * (len(ranks) - 1)
            if sharding.steps.value_or(rounds) != rounds:
                return family, ()
            for source in ranks:
                for destination in ranks:
                    if source == destination:
                        continue
                    path = self.route(source, destination)
                    if len(path) != 1:
                        return family, ()
                    if self.links[path[0][0]].semantics != "per_pair":
                        return family, ()
        return family, groups

    def declares_direct_mesh(self, op: _CollectiveOp, replica: int, *, rail_id: int | str | None = None) -> bool:
        """True when this invocation declares the direct K_8 pair mesh without calibrated bands."""
        _, groups = self.direct_mesh_groups(op, replica)
        if not groups:
            return False
        if self._has_primitive_table:
            from .protocol import _candidate_bands, _infer_group_scope
            rail_id = _normalize_rail_id(rail_id)
            if all(
                _candidate_bands(ranks, self, _infer_group_scope(ranks, self), rail_id=rail_id)
                for ranks in groups
            ):
                return False
        return True

    def bind_direct_mesh(self, op: _CollectiveOp, replica: int, plan: DirectMeshPlan) -> None:
        """Publish the one mesh plan selected for an invocation."""
        if len(self._mesh_plans) >= MAX_ROUTE_CACHE_ENTRIES:
            self._mesh_plans.clear()
        self._mesh_plans[(_collective_op_id(op), int(replica))] = plan

    def bound_mesh_plan(self, op: _CollectiveOp, replica: int) -> DirectMeshPlan | None:
        if not self._mesh_plans:
            return None
        return self._mesh_plans.get((_collective_op_id(op), int(replica)))

    @staticmethod
    def _oneshot_key(op: _CollectiveOp, replica: int) -> tuple[str | int, int]:
        op_id = _collective_op_id(op)
        return (op_id if op_id else id(op), int(replica))

    def bind_oneshot_plan(self, op: _CollectiveOp, replica: int, plan: OneShotPlan, *, volume: float | None = None) -> None:
        """Publish the executed one-shot plan for an invocation."""
        if len(self._oneshot_plans) >= MAX_ROUTE_CACHE_ENTRIES:
            self._oneshot_plans.clear()
        bound_vol = None if volume is None else float(volume)
        self._oneshot_plans[self._oneshot_key(op, replica)] = (plan, bound_vol)

    def clear_oneshot_plan(self, op: _CollectiveOp, replica: int) -> None:
        if self._oneshot_plans:
            self._oneshot_plans.pop(self._oneshot_key(op, replica), None)

    def bound_oneshot_plan(self, op: _CollectiveOp, replica: int, *, volume: float | None = None) -> OneShotPlan | None:
        if not self._oneshot_plans:
            return None
        entry = self._oneshot_plans.get(self._oneshot_key(op, replica))
        if entry is None:
            return None
        plan, bound_vol = entry
        if (volume is not None and bound_vol is not None
                and not math.isclose(bound_vol, float(volume), rel_tol=1e-12, abs_tol=1e-9)):
            return None
        return plan

    def mesh_phase_startup_ms(self, links: Iterable[Link]) -> float:
        """Declared per-phase protocol startup; unknown stays zero."""
        return max((self._channel_startup_ms.get(str(link.channel), 0.0)
                    for link in links), default=0.0)

    def _oneshot_startup_ms(self) -> float:
        """Hardware-derived vector launch floor for a single-round one-shot collective.

        Derived strictly from the SKU's declared ``kernel_invocations["vector"]``
        minimum launch floor (and calibrated L0 ``P15``/``P16`` sync primitives
        when loaded) without chip-name branching or double-counting link
        propagation latency ``hop.latency_ms``.
        """
        if self._has_primitive_table and (
                self._p15_aiv_first_issue_us > 0.0 or self._p16_stream_event_us > 0.0):
            launch_us = (
                max(self._vector_invocation_us, self._p15_aiv_first_issue_us)
                + STARS_SYNC_EVENTS_PER_STEP * self._p16_stream_event_us
            )
            return launch_us / MS_PER_S
        return self._vector_invocation_us / MS_PER_S

    def _work_with_capacity(
        self, work: CommunicationWork, *, extra_rates: Mapping[str, float] | None = None,
    ) -> TopologyCommunicationWork:
        rates = self._resource_rates
        if rates is None:
            self.resources()
            rates = self._resource_rates
        if rates is None:
            raise ModelingError("topology_resource_rates_uninitialized")
        cap_map = {
            name: rates[name] for name in work.wire_by_resource
            if name in rates
        }
        if extra_rates is not None:
            for name, rate in extra_rates.items():
                if name in work.wire_by_resource and name not in cap_map:
                    cap_map[name] = float(rate)
        return TopologyCommunicationWork(
            work.useful_by_rank, work.useful_by_resource, work.wire_by_resource,
            work.transactions_by_resource, work.transaction_frames, work.messages,
            work.setup_ms, work.routed_useful_bytes, work.physical_wire_bytes,
            work.path_latency_ms,
            capacity_by_resource=cap_map)

    def location(self, rank: int) -> dict[str, int]:
        """Return the declared die/package/node placement of one rank."""
        key = int(rank)
        if key not in self._rank_node:
            raise ModelingError(f"physical_rank_unknown:{rank}")
        return {"rank": key, "device": self._rank_device.get(key, key),
                "package": self._rank_package[key],
                "node": self._rank_node[key]}

    def link_scope(self, name: str) -> str:
        if name not in self._link_scope:
            raise ModelingError(f"link_unknown:{name}")
        return self._link_scope[name]

    def _endpoint_rate(self, link: Link, rank: int) -> float:
        return float(link.capacity_at(int(rank)))

    def _endpoint_peak_rate(self, link: Link, rank: int) -> float:
        peak = float(link.effective_peak_capacity_bytes_per_ms)
        endpoint = link.endpoint_capacity_bytes_per_ms(int(rank))
        if not endpoint.present:
            return peak
        eff = float(link.capacity_bytes_per_ms)
        if eff > 0.0 and endpoint.value < eff:
            return min(peak, endpoint.value * (peak / eff))
        return peak

    def _endpoint_resource(self, link: Link, direction: str, rank: int) -> Resource:
        return Resource(
            f"{self.namespace}link:{link.name}:{direction}:port{rank}",
            self._endpoint_rate(link, rank), "bytes")

    def _has_endpoint_rate(self, link: Link, rank: int) -> bool:
        return link.endpoint_capacity_bytes_per_ms(int(rank)).present

    @property
    def distinct_rails(self) -> tuple[int | str, ...]:
        """Declared distinct physical rail identifiers across topology links."""
        return _unique(self._link_rail.values())

    @property
    def has_shared_contention(self) -> bool:
        """Whether a transfer can contend on shared switch or port resources."""
        return bool(self._link_shared_switches or self._link_shared_ports)

    def link_rail(self, link_name: str) -> int | str:
        """Return the normalized physical rail identifier for ``link_name``."""
        return self._link_rail[link_name]

    def _active_route_closure(
        self, active: frozenset[int],
    ) -> tuple[set[str], dict[str, set[tuple[int, int]]], dict[str, set[int]]]:
        routed_links: set[str] = set()
        routed_pairs: dict[str, set[tuple[int, int]]] = {}
        routed_endpoints: dict[str, set[int]] = {}
        if len(active) <= 1:
            return routed_links, routed_pairs, routed_endpoints
        distinct_rails = self.distinct_rails
        multi_rail = len(distinct_rails) > 1
        for src in active:
            _trace_sssp_closure(
                self._sssp_for(src), src, active,
                routed_links, routed_pairs, routed_endpoints,
            )
            if multi_rail:
                for rail in distinct_rails:
                    _trace_sssp_closure(
                        self._sssp_for(src, rail_id=rail), src, active,
                        routed_links, routed_pairs, routed_endpoints,
                    )
        return routed_links, routed_pairs, routed_endpoints

    def _build_resources(self, active: frozenset[int] | None = None) -> tuple[Resource, ...]:
        result: list[Resource] = []
        included_shared_ports: dict[PortKey, float] = {}
        included_shared_switches: dict[SwitchKey, float] = {}
        if active is not None:
            routed_links, routed_pairs, routed_endpoints = self._active_route_closure(active)
        else:
            routed_links, routed_pairs, routed_endpoints = set(), {}, {}
        for link in self.links.values():
            endpoint_ranks = sorted({int(rank) for rank, _ in link.endpoint_rates})
            if (active is not None
                    and link.name not in routed_links
                    and not (set(link.members) & active)):
                continue
            if link.semantics == "per_pair":
                link_routed_pairs = routed_pairs.get(link.name, set())
                link_routed_endpoints = routed_endpoints.get(link.name, set())
                emitted_pairs = [
                    (source, destination)
                    for source in link.members for destination in link.members
                    if source != destination
                    and (active is None or source in active or destination in active
                         or (source, destination) in link_routed_pairs)
                ]
                result.extend(Resource(
                    f"{self.namespace}link:{link.name}:pair{source}>{destination}",
                    link.capacity_bytes_per_ms, "bytes",
                ) for source, destination in emitted_pairs)
                result.extend(self._endpoint_resource(link, direction, rank)
                              for rank in endpoint_ranks
                              if active is None or rank in active or rank in link_routed_endpoints
                              for direction in ("tx", "rx"))
            elif link.semantics in _PORT_SEMANTICS:
                result.extend(self._endpoint_resource(link, direction, rank)
                              for rank in link.members
                              for direction in ("tx", "rx"))
            else:
                result.append(Resource(
                    f"{self.namespace}link:{link.name}",
                    link.capacity_bytes_per_ms, "bytes"))
                result.extend(self._endpoint_resource(link, direction, rank)
                              for rank in endpoint_ranks
                              for direction in ("tx", "rx"))
            for rank in link.members:
                for direction in ("tx", "rx"):
                    shared_key = self._link_shared_ports.get((link.name, int(rank), direction))
                    if shared_key is not None:
                        included_shared_ports[shared_key] = self._shared_port_rates[shared_key]
            if link.switch_capacity_bytes_per_ms.present:
                sw_key = self._link_shared_switches.get(link.name)
                if sw_key is not None:
                    included_shared_switches[sw_key] = self._shared_switch_rates[sw_key]
                else:
                    result.append(Resource(f"{self.namespace}link:{link.name}:switch_plane",
                                           link.switch_capacity_bytes_per_ms.value, "bytes"))
        if included_shared_ports:
            result.extend(build_shared_port_resources(included_shared_ports, namespace=self.namespace))
        if included_shared_switches:
            result.extend(build_shared_switch_resources(included_shared_switches, namespace=self.namespace))
        return tuple(result)

    def resources(self) -> tuple[Resource, ...]:
        if self._resource_cache is not None:
            return self._resource_cache
        self._resource_cache = self._build_resources()
        self._resource_rates = {resource.name: resource.rate
                                for resource in self._resource_cache}
        return self._resource_cache

    def resources_for_ranks(self, ranks: Iterable[int]) -> tuple[Resource, ...]:
        """Link resources touching one replica, not the whole declared cluster."""
        active = frozenset(int(rank) for rank in ranks)
        cache = self._rank_resource_cache
        if active not in cache:
            cache[active] = self._build_resources(active)
        return cache[active]

    def _build_hyperedges(
        self, *, rail_id: int | str | None = None,
    ) -> dict[int, tuple[tuple[_LinkHyperedge, int | None], ...]]:
        rank_edges: dict[int, list[tuple[_LinkHyperedge, int | None]]] = {}
        node_cache: dict[int, int] = {}
        pkg_cache: dict[int, tuple[int, int]] = {}
        next_edge_id = 0

        def _cached_node(rank: int) -> int:
            val = node_cache.get(rank)
            if val is None:
                val = self._node_of(rank)
                node_cache[rank] = val
            return val

        def _cached_pkg(rank: int) -> tuple[int, int]:
            val = pkg_cache.get(rank)
            if val is None:
                val = self._package_key(rank)
                pkg_cache[rank] = val
            return val

        def _register_clique(link_name: str, members: tuple[int, ...]) -> None:
            nonlocal next_edge_id
            if len(members) < 2:
                return
            he = _LinkHyperedge(next_edge_id, link_name, members)
            next_edge_id += 1
            entry = (he, None)
            seen_in_group: set[int] = set()
            for member in members:
                if member not in seen_in_group:
                    seen_in_group.add(member)
                    rank_edges.setdefault(member, []).append(entry)

        for link in self._ordered_links:
            if rail_id is not None and self._link_rail.get(link.name) != rail_id:
                continue
            scope = self._link_scope[link.name]
            if scope in _NON_FABRIC_EXPLICIT_SCOPES:
                continue
            if scope not in _ROUTABLE_EXPLICIT_SCOPES:
                raise ModelingError(f"link_scope_unknown:{scope}")
            members = link.members
            if len(members) < 2:
                continue
            link_name = link.name
            if scope == "package":
                by_pkg: dict[tuple[int, int], list[int]] = {}
                for member in members:
                    by_pkg.setdefault(_cached_pkg(member), []).append(member)
                for group in by_pkg.values():
                    _register_clique(link_name, tuple(group))
            elif scope == "node":
                by_node: dict[int, list[int]] = {}
                for member in members:
                    by_node.setdefault(_cached_node(member), []).append(member)
                for group in by_node.values():
                    _register_clique(link_name, tuple(group))
            elif scope == "cross_node":
                member_nodes = tuple(_cached_node(member) for member in members)
                if len(set(member_nodes)) < 2:
                    continue
                he = _LinkHyperedge(next_edge_id, link_name, members, member_nodes)
                next_edge_id += 1
                seen_in_link: set[int] = set()
                for member, rank_node in zip(members, member_nodes, strict=True):
                    if member not in seen_in_link:
                        seen_in_link.add(member)
                        rank_edges.setdefault(member, []).append((he, rank_node))
            else:
                _register_clique(link_name, members)
        return {rank: tuple(entries) for rank, entries in rank_edges.items()}

    def _sssp_for(
        self, source: int, *, rail_id: int | str | None = None,
    ) -> dict[int, tuple[int, str]]:
        rank_edges: dict[int, tuple[tuple[_LinkHyperedge, int | None], ...]] | None
        if rail_id is None:
            parents = self._sssp_parents.get(source)
            if parents is not None:
                return parents
            if self._rank_hyperedges is None:
                self._rank_hyperedges = self._build_hyperedges()
            rank_edges = self._rank_hyperedges
        else:
            rkey = (rail_id, source)
            parents = self._rail_sssp_parents.get(rkey)
            if parents is not None:
                return parents
            rank_edges = self._rail_hyperedges.get(rail_id)
            if rank_edges is None:
                rank_edges = self._build_hyperedges(rail_id=rail_id)
                self._rail_hyperedges[rail_id] = rank_edges
        parents = {}
        seen = {source}
        expanded_cliques: set[int] = set()
        expanded_cross: dict[int, set[int]] = {}
        queue = deque([source])
        while queue:
            rank = queue.popleft()
            for he, rank_node in rank_edges.get(rank, ()):
                if rank_node is None:
                    if he.edge_id in expanded_cliques:
                        continue
                    expanded_cliques.add(he.edge_id)
                    for neighbor in he.members:
                        if neighbor not in seen:
                            seen.add(neighbor)
                            parents[neighbor] = (rank, he.link_name)
                            queue.append(neighbor)
                else:
                    done_nodes = expanded_cross.setdefault(he.edge_id, set())
                    member_nodes = he.member_nodes
                    if (member_nodes is None or len(done_nodes) >= 2
                            or rank_node in done_nodes):
                        continue
                    done_nodes.add(rank_node)
                    for neighbor, nb_node in zip(he.members, member_nodes, strict=True):
                        if nb_node != rank_node and neighbor not in seen:
                            seen.add(neighbor)
                            parents[neighbor] = (rank, he.link_name)
                            queue.append(neighbor)
        entry_len = len(parents) + 1
        if entry_len <= MAX_SSSP_CACHE_ENTRIES and MAX_ROUTE_CACHE_ENTRIES > 0:
            if rail_id is None:
                if (len(self._sssp_parents) >= MAX_ROUTE_CACHE_ENTRIES
                        or self._sssp_entry_count + entry_len > MAX_SSSP_CACHE_ENTRIES):
                    self._sssp_parents.clear()
                    self._sssp_entry_count = 0
                self._sssp_parents[source] = parents
                self._sssp_entry_count += entry_len
            else:
                if (len(self._rail_sssp_parents) >= MAX_ROUTE_CACHE_ENTRIES
                        or self._rail_sssp_entry_count + entry_len > MAX_SSSP_CACHE_ENTRIES):
                    self._rail_sssp_parents.clear()
                    self._rail_sssp_entry_count = 0
                self._rail_sssp_parents[(rail_id, source)] = parents
                self._rail_sssp_entry_count += entry_len
        return parents

    def _try_route(
        self, source: int, destination: int, *, rail_id: int | str | None = None,
    ) -> tuple[tuple[str, int, int], ...] | None:
        rail_id = _normalize_rail_id(rail_id)
        if source == destination:
            return ()
        if rail_id is None:
            key = (source, destination)
            cached = self.routes.get(key)
        else:
            rkey = (rail_id, source, destination)
            cached = self._rail_routes.get(rkey)
        if cached is not None:
            return cached
        parents = self._sssp_for(source, rail_id=rail_id)
        if destination not in parents:
            return None
        hops: list[tuple[str, int, int]] = []
        cur = destination
        while cur != source:
            prev, link_name = parents[cur]
            hops.append((link_name, prev, cur))
            cur = prev
        hops.reverse()
        path = tuple(hops)
        if rail_id is None:
            if len(self.routes) < MAX_ROUTE_CACHE_ENTRIES:
                self.routes[key] = path
        elif len(self._rail_routes) < MAX_ROUTE_CACHE_ENTRIES:
            self._rail_routes[rkey] = path
        return path

    def route(self, source: int, destination: int, *, rail_id: int | str | None = None) -> tuple[tuple[str, int, int], ...]:
        rail_id = _normalize_rail_id(rail_id)
        if rail_id is None:
            key = (source, destination)
            cached = self.routes.get(key)
        else:
            cached = self._rail_routes.get((rail_id, source, destination))
        if cached is not None:
            return cached
        path = self._try_route(source, destination, rail_id=rail_id)
        if path is None:
            if rail_id is not None:
                raise ValueError(
                    f"physical_route_missing:{source}->{destination}:rail={rail_id}"
                )
            raise ValueError(f"physical_route_missing:{source}->{destination}")
        if rail_id is None and source == destination and len(self.routes) < MAX_ROUTE_CACHE_ENTRIES:
            self.routes[key] = path
        return path

    def _scope_admits(self, scope: str, left: int, right: int) -> bool:
        if scope == "package":
            return self._same_package(left, right)
        if scope == "node":
            return self._same_node(left, right)
        if scope == "cross_node":
            return not self._same_node(left, right)
        if scope == "any":
            return True
        if scope in _NON_FABRIC_EXPLICIT_SCOPES:
            return False
        raise ModelingError(f"link_scope_unknown:{scope}")

    def _same_node(self, left: int, right: int) -> bool:
        return self._node_of(left) == self._node_of(right)

    def _same_package(self, left: int, right: int) -> bool:
        return self._package_key(left) == self._package_key(right)

    def ranks(self, replica: int, stage: int) -> tuple[int, ...]:
        return self._rank_lattice.stage_ranks(replica, stage, self._logical_to_physical)

    def _groups_for_sources(
        self, axis: str, sources: tuple[int, ...], *, dcp: int = 1,
    ) -> tuple[tuple[int, ...], ...]:
        key = axis, dcp
        cached = self._lattice_group_cache.get(key)
        if cached is None:
            lattice = self._rank_lattice
            if axis == "ep":
                self.parallel.validate_expert_placement()
                table = self.parallel.rank_table
                groups = lattice.ep_groups(self._logical_to_physical, rank_table=table.value if table.present else None)
            elif axis == "dcp":
                groups = replace(lattice, dcp=dcp).dcp_groups(self._logical_to_physical)
            else:
                groups = map_groups_to_physical(lattice.partition_fibers((axis,)), self._logical_to_physical)
            indices = {rank: index for index, group in enumerate(groups) for rank in group}
            cached = groups, indices
            self._lattice_group_cache[key] = cached
        groups, indices = cached
        return tuple(groups[index] for index in sorted({indices[rank] for rank in sources}))

    def _validate_local_tp_group(self, group: tuple[int, ...], width: int, replica: int, stage: int) -> None:
        if width != len(group):
            raise ModelingError(f"local_tp_group_width_mismatch:{width}!={len(group)}")
        lattice = self._rank_lattice
        if width not in self._validated_local_tp_widths:
            validate_fine_grained_tp_groups(lattice, width)
            self._validated_local_tp_widths.add(width)
        for rank in group:
            logical = self._rank_device.get(rank)
            if logical is None or logical >= lattice.world_size:
                raise ModelingError(f"local_tp_rank_undeclared:{rank}")
            coords = lattice.logical_rank_to_coord(logical)
            if coords["pp"] != stage or coords["external_dp"] != replica // lattice.dp:
                raise ModelingError(f"fine_grained_tp_crosses_pp_stage:stage={stage}:group={group}")

    def pipeline_peer_groups(
        self, replica: int, source_stage: int, destination_stage: int,
    ) -> tuple[tuple[int, int], ...]:
        """Pair the same local lane at the sending and receiving stages."""
        width = self.parallel.pp
        if not (0 <= source_stage < width and 0 <= destination_stage < width
                and source_stage != destination_stage):
            raise ModelingError(
                f"pp_p2p_invalid_terminal_stage:source={source_stage}:dest={destination_stage}:pp={width}"
            )
        return tuple(zip(self.ranks(replica, source_stage),
                         self.ranks(replica, destination_stage), strict=True))

    def groups(
        self, axis: str, replica: int, stage: int, *,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, metadata: Mapping[str, JsonValue] | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        """Rank axes are independent; EP absorbs PCP copies only when it spans them."""
        p = self.parallel
        sources = self.ranks(replica, stage)
        declared = dict(metadata or {})
        if sharding.group_ranks:
            group = sharding.group_ranks
            if len(set(group)) != len(group):
                raise ModelingError("communication_group_rank_duplicate")
            if axis == "local_tp":
                self._validate_local_tp_group(group, sharding.local_tp_width.value_or(len(group)), replica, stage)
            return (group,) if any(rank in sources for rank in group) else ()
        if axis in {"ulysses", "ring", "cfg"}:
            width = sharding.comm_group_size.value_or(int(_numeric(declared.get("comm_group_size", 0))))
            stride = sharding.local_tp_stride.value_or(int(_numeric(declared.get("group_rank_stride", 1))))
            if width <= 0 or stride <= 0:
                raise ModelingError(f"dit_collective_groups_require_geometry:{axis}")
            if len(sources) % (width * stride):
                raise ModelingError(f"dit_collective_groups_do_not_partition_replica:{axis}")
            return tuple(
                sources[offset + lane:offset + lane + width * stride:stride]
                for offset in range(0, len(sources), width * stride)
                for lane in range(stride)
            )
        if axis == "local_tp":
            width = sharding.local_tp_width.value_or(int(_numeric(declared.get("local_tp_width", 0) or 0)))
            stride = sharding.local_tp_stride.value_or(int(_numeric(declared.get("local_tp_stride", 1) or 1)))
            if width <= 0:
                raise ModelingError("local_tp_group_requires_declared_width")
            all_groups = local_tp_groups(
                self.machine, p, stage=stage, width=width, stride=stride)
            selected = tuple(group for group in all_groups
                             if any(rank in sources for rank in group))
            if not selected:
                raise ModelingError(f"local_tp_group_unmatched:replica={replica}:stage={stage}")
            return selected
        if axis in {"cp", "dcp"}:
            sub_axis = (
                sharding.group_axis.value.value.strip().lower()
                if sharding.group_axis.present
                else (sharding.comm_axis.value.value.strip().lower() if sharding.comm_axis.present else "")
            )
            if sub_axis in {"dcp_tp", "dcp_a2a", "dcp_pcp", "dcp_dp"}:
                axis = sub_axis
            else:
                pcp_w = sharding.pcp.value_or(int(_numeric(declared.get("dcp_pcp_factor") or p.dcp_pcp_factor)))
                tp_w = sharding.tp.value_or(int(_numeric(declared.get("dcp_tp_gather") or p.dcp_tp_gather)))
                dp_w = sharding.dp.value_or(int(_numeric(declared.get("dcp_dp_width") or p.dcp_dp_width)))
                dcp = pcp_w * tp_w * dp_w
                if min(pcp_w, tp_w, dp_w) >= 1 and dcp_axis_factors(dcp, pcp=p.pcp, tp=p.tp) != (pcp_w, tp_w, dp_w):
                    if pcp_w == 1 and p.tp % tp_w == 0 and p.dp % dp_w == 0:
                        axis = "dcp_a2a" if dp_w > 1 else "dcp_tp"
                    elif tp_w == 1 and dp_w == 1 and p.pcp % pcp_w == 0:
                        axis = "dcp_pcp"
                    elif pcp_w == 1 and tp_w == 1 and p.dp % dp_w == 0:
                        axis = "dcp_dp"
                    else:
                        raise ModelingError(f"dcp_group_factors_invalid:pcp={pcp_w}:tp={tp_w}:dp={dp_w}")
                else:
                    if min(pcp_w, tp_w, dp_w) < 1:
                        raise ModelingError(f"dcp_group_factors_invalid:pcp={pcp_w}:tp={tp_w}:dp={dp_w}")
                    return self._groups_for_sources("dcp", sources, dcp=dcp)
        if axis in {"dcp_tp", "dcp_a2a"}:
            tp_w = sharding.tp.value_or(int(_numeric(declared.get("dcp_tp_gather") or p.dcp_tp_gather)))
            dp_w = sharding.dp.value_or(int(_numeric(declared.get("dcp_dp_width") or p.dcp_dp_width))) if axis == "dcp_a2a" else 1
            if dp_w <= 1:
                return tuple(
                    sources[copy * p.tp + i:copy * p.tp + i + tp_w]
                    for copy in range(p.pcp)
                    for i in range(0, p.tp, tp_w)
                )
            first = (replica // dp_w) * dp_w
            return tuple(
                tuple(
                    rank
                    for r in range(first, first + dp_w)
                    for rank in self.ranks(r, stage)[copy * p.tp + i:copy * p.tp + i + tp_w]
                )
                for copy in range(p.pcp)
                for i in range(0, p.tp, tp_w)
            )
        if axis == "dcp_pcp":
            width = int(_numeric(declared.get("dcp_pcp_factor") or p.dcp_pcp_factor))
            return tuple(
                sources[lane::p.tp][i:i + width]
                for lane in range(p.tp)
                for i in range(0, p.pcp, width)
            )
        if axis == "dcp_dp":
            count = int(_numeric(declared.get("dcp_dp_width") or p.dcp_dp_width))
            first = (replica // count) * count
            return tuple(
                tuple(self.ranks(r, stage)[idx] for r in range(first, first + count))
                for idx in range(len(sources))
            )
        if axis == "etp":
            return self.expert_tp_groups(replica=replica, stage=stage)
        if axis in {"dp", "pcp", "ep", "tp"}:
            return self._groups_for_sources(axis, sources)
        if axis == "pp":
            if sharding.destination_stage.present:
                return self.pipeline_peer_groups(replica, sharding.source_stage.value_or(stage), sharding.destination_stage.value)
            if "destination_stage" in declared:
                source = int(_numeric(declared.get("source_stage", stage)))
                return self.pipeline_peer_groups(replica, source, int(_numeric(declared["destination_stage"])))
            return self._groups_for_sources(axis, sources)
        raise ModelingError(f"communication_group_axis_unknown:{axis}")

    def messages(
        self, op: _CollectiveOp, replica: int, volume: float, *,
        rail_id: int | str | None = None, planning: CollectivePlanningOptions = _DEFAULT_PLANNING_OPTIONS,
    ) -> Iterator[tuple[MessageFlow, int]]:
        """Yield compact repeated messages and the declared latency round count."""
        sharding = _collective_sharding(op)
        family = collective_family(op)
        axis = collective_group_axis(sharding)
        source_stage = _collective_stage(op)
        rail = _normalize_rail_id(rail_id)
        rail_slot = Slot.of(rail) if rail is not None else EMPTY_SLOT
        sources = self.ranks(replica, source_stage)
        alltoall = str(family).strip().lower() in {"alltoall", "alltoallv"}
        if alltoall:
            for group in self.groups(axis, replica, source_stage, sharding=sharding):
                self.startup_descriptor(op, len(group), startup_mode=planning.startup_mode)
        if sharding.peer_traffic.present:
            groups = tuple(self.groups(axis, replica, source_stage, sharding=sharding))
            peer = _bind_uniform_peer_traffic(sharding, family, groups)
            if peer is None:
                return
            for group in groups:
                if peer.size != len(group):
                    raise ModelingError(f"peer_traffic_group_size_mismatch:{peer.size}!={len(group)}")
                rounds = self.startup_descriptor(op, len(group), startup_mode=planning.startup_mode).startup_rounds
                for index, source in enumerate(group):
                    if source not in sources:
                        continue
                    actual = peer_declared_volume(peer, planning.peer_volume_basis, index)
                    if not _peer_totals_match(actual, volume):
                        raise ModelingError(f"peer_traffic_source_volume_mismatch:{source}:{actual}!={volume}")
                    for destination_index, destination in enumerate(group):
                        payload = peer.payload(index, destination_index)
                        if payload:
                            yield MessageFlow(source, destination, payload, rail_id=rail_slot), rounds
            return
        if family == "alltoallv":
            raise ModelingError(
                "pairwise_collective_alltoallv_requires_explicit_peer_matrix")
        if not volume:
            return
        if family == "pp_p2p" or axis == "pp":
            stage = sharding.destination_stage.value_or(source_stage + 1)
            for source, destination in self.pipeline_peer_groups(replica, source_stage, stage):
                yield MessageFlow(source, destination, volume, rail_id=rail_slot), 1
            return
        for group in self.groups(axis, replica, source_stage, sharding=sharding):
            if len(group) <= 1:
                continue
            if alltoall:
                rounds = self.startup_descriptor(op, len(group), startup_mode=planning.startup_mode).startup_rounds
            else:
                rounds = sharding.steps.value_or((2 if family == "allreduce" else 1) * (len(group) - 1))
                if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
                    raise ModelingError(f"communication_round_count_invalid:{rounds}")
            for index, source in enumerate(group):
                if source not in sources:
                    continue
                if family in {"alltoall", "alltoallv"}:
                    for destination in group:
                        if source != destination:
                            yield MessageFlow(source, destination, volume / (len(group) - 1), rail_id=rail_slot), rounds
                else:
                    yield MessageFlow(
                        source, group[(index + 1) % len(group)], volume / rounds, rounds, rail_id=rail_slot,
                    ), rounds

    def resource(self, link: Link, source: int, destination: int) -> str:
        name = f"{self.namespace}link:{link.name}"
        if link.semantics == "per_pair":
            return f"{name}:pair{source}>{destination}"
        if link.semantics in _PORT_SEMANTICS:
            return f"{name}:tx:port{source}"
        return name

    def capacity_resources(self, link: Link, source: int, destination: int) -> tuple[str, ...]:
        names = [self.resource(link, source, destination)]
        if link.semantics in _PORT_SEMANTICS:
            names.append(f"{self.namespace}link:{link.name}:rx:port{destination}")
        else:
            if self._has_endpoint_rate(link, source):
                names.append(f"{self.namespace}link:{link.name}:tx:port{source}")
            if self._has_endpoint_rate(link, destination):
                names.append(f"{self.namespace}link:{link.name}:rx:port{destination}")
        tx_shared = self._link_shared_ports.get((link.name, int(source), "tx"))
        if tx_shared is not None:
            names.append(tx_shared.resource_name(self.namespace))
        rx_shared = self._link_shared_ports.get((link.name, int(destination), "rx"))
        if rx_shared is not None:
            names.append(rx_shared.resource_name(self.namespace))
        if link.switch_capacity_bytes_per_ms.present:
            sw_key = self._link_shared_switches.get(link.name)
            if sw_key is not None:
                names.append(sw_key.resource_name(self.namespace))
            else:
                names.append(f"{self.namespace}link:{link.name}:switch_plane")
        return tuple(names)

    def route_message(self, flow: MessageFlow) -> RoutedMessage:
        """Frame each physical hop once, shared by accounting and execution."""
        hops = []
        for name, source, destination in self.route(
            flow.source, flow.destination, rail_id=(rail_id_entry.value if (rail_id_entry := flow.rail_id).present else None),
        ):
            link = self.links[name]
            wire, transaction_count = flow.on_link(link)
            transactions = (transaction_count.value if transaction_count.present else None)
            frame = ((link.transaction_bytes.value, link.transaction_bytes.value + link.protocol_overhead_bytes)
                     if link.transaction_bytes.present else None)
            hops.append(RoutedHop(
                self.resource(link, source, destination), flow.useful_bytes, wire,
                transactions, frame, link.propagation_us / MS_PER_S,
                self.capacity_resources(link, source, destination)[1:],
            ))
        return RoutedMessage(flow, tuple(hops))

    def directed_obligations_for_reshard(
        self,
        action: ReshardAction,
        *,
        replica: int = 0,
        stage: int = 0,
        stack: str = "default",
        expansion_mode: str | None = None,
        dtype: str | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        collective_algorithm: str | None = None,
    ) -> tuple[LoweredCollective, ...]:
        """Lower one L0 ``ReshardAction`` onto physical ``LoweredCollective`` obligations."""
        from .protocol import lower_reshard_action

        axis = action.axis
        kind = action.kind
        raw_algo = (
            collective_algorithm
            if collective_algorithm is not None
            else ((metadata or {}).get("collective_algorithm") if metadata else None)
        )
        resolved_algo = str(raw_algo).strip() if raw_algo else None
        src_stage = action.source_stage.value_or(stage)
        if action.group_ranks:
            group = tuple(int(rank) for rank in action.group_ranks)
            if axis == "local_tp":
                if len(set(group)) != len(group):
                    raise ModelingError("communication_group_rank_duplicate")
                self._validate_local_tp_group(group, action.group_width, replica, src_stage)
            target_groups: tuple[tuple[int, ...], ...] = (group,)
        elif kind == "p2p" or axis == "pp":
            dst_stage = action.destination_stage.value_or(src_stage + 1)
            if not (0 <= src_stage < self.parallel.pp and 0 <= dst_stage < self.parallel.pp and dst_stage != src_stage):
                return ()
            target_groups = self.pipeline_peer_groups(replica, src_stage, dst_stage)
        elif axis == "replicated" or kind in {"none", "local_slice"}:
            return ()
        else:
            sharding = EMPTY_OP_SHARDING_CONTRACT
            if axis == "local_tp" and (metadata is None or "local_tp_width" not in metadata):
                sharding = replace(sharding, local_tp_width=Slot.of(int(action.group_width)))
            target_groups = tuple(
                tuple(int(r) for r in grp)
                for grp in self.groups(axis, replica, src_stage, sharding=sharding, metadata=metadata)
                if len(grp) > 1
            )
        if not target_groups:
            return ()
        obligations = []
        for idx, group in enumerate(target_groups):
            key = _ReshardGeometry(
                action.kind, action.axis, group, action.group_ranks, action.directional_bytes_per_rank,
                action.payload_elements, action.element_bits, action.packed_bytes, action.partition_shards,
                action.local_copy_bytes, action.directed_peer_bytes, action.peer_matrix_bytes, action.transport_rail_id,
                stack, expansion_mode, dtype, resolved_algo,
            )
            cached = self._reshard_plans.get(key)
            if cached is not None:
                self._reshard_plans.move_to_end(key)
                # Immutable phases may be shared. Rendezvous identity must
                # always follow this invocation, including reordered cosets.
                obligations.append(replace(cached[0], communicator_id=action.op_id, coset_id=f"g{idx}"))
                continue
            lowered = lower_reshard_action(
                action, group, self,
                stack=stack, expansion_mode=expansion_mode, dtype=dtype,
                communicator_id=action.op_id,
                coset_id=f"g{idx}",
                collective_algorithm=resolved_algo,
            )
            obligations.append(lowered)
            peers = max(
                len(group), len(action.directed_peer_bytes), len(action.peer_matrix_bytes) ** 2,
                sum(len(phase.transfers) for phase in lowered.phases),
            )
            if peers > _MAX_RESHARD_PEERS:
                continue
            while (len(self._reshard_plans) >= _MAX_RESHARD_PLANS
                   or self._reshard_peers + peers > _MAX_RESHARD_PEERS):
                _, (_, evicted) = self._reshard_plans.popitem(last=False)
                self._reshard_peers -= evicted
            self._reshard_plans[key] = lowered, peers
            self._reshard_peers += peers
        return tuple(obligations)


__all__ = (
    "ChunkSequence",
    "DEFAULT_MAX_PHYSICAL_CHUNKS",
    "DIRECT_MESH_FAMILIES",
    "DIRECT_MESH_MAX_PEERS",
    "DIRECT_MESH_PHASES",
    "FlowPath",
    "Topology",
    "TopologyCommunicationWork",
    "TransportOptions",
    "TransportPlan",
    "TransportRun",
    "_PORT_SEMANTICS",
    "_SCOPE_PRIORITY",
    "_declared_peer_traffic",
    "_is_cross_node_link",
    "_link_scope",
    "_peer_declared_volume",
    "_peer_totals_match",
    "_transport_ready",
    "chunk_count",
    "chunk_size_at",
    "chunk_sizes",
)
