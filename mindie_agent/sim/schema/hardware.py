# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device-independent resource descriptions.

[Role] Describe compute rates, memory, buffers, submission, datapath capability
  declarations and physical links for one or more placement dies.
[Invariants] Vendor names are labels. The declared resource graph, rates and
  storage capacities determine execution. Precision peaks require a declared
  native compute mode. Shared L2 enforces ``buffer_units.l2 == 1``. Host
  transfer channels expose solo endpoint ceilings and physical root-complex
  ceilings separately, never pre-dividing a solo transfer by configured die
  count when sibling dies are idle.
[Timeouts & Locks] Pure metadata parsing, no driver calls or device contexts.
[Side-Effect Policy] Immutable input records.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TypeAlias

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .common import ModelingError, _positive_float
from .compute_arch import ComputeArchSpec
from .compute_peak_aliases import matrix_peak
from .device_input import (
    DispatchSyncSpec,
    MemoryAccessSpec,
    SubtileWaveSpec,
    TransferChannels,
)
from .hardware_links import (
    _LINK_BANDWIDTH_KEYS,
    GBPS_TO_BYTES_PER_MS,
    _link_bandwidth,
)
from .hardware_links import (
    Link as Link,
)
from .invocation import InvocationTiming
from .json_codec import FrozenJsonMapping, FrozenJsonValue, freeze_json
from .json_wire import JsonNull, JsonObject, JsonValue, encode_json, is_wire_null, project_json
from .parallel import DieIndex, GlobalRank, ParallelSpec, RankCoord, ReplicaLocalRank
from .physical_mechanisms import (
    PhysicalMechanismSpec,
    default_physical_mechanisms,
)

BITS_PER_BYTE = 8
DEFAULT_ROOT_COMPLEX_ID = "rc0"
_HOST_DMA_SCOPES = frozenset({"host", "device_local"})
_HOST_DMA_CHANNEL_TAGS = ("host", "h2d", "d2h", "pcie", "dma")

NATIVE_WORK_UNITS = {
    **dict.fromkeys(("hbm", "l2", "mte1", "mte2", "mte2_aic", "mte2_aiv", "mte3",
                     "fixpipe", "host_memory", "link"), "bytes"),
    "cube": "flops", "vector": "ops", "host_vector": "ops", "host": "ms",
    "scalar_store_issue": "stores",
}

_HOST_CHANNEL_ALIASES = {"host_to_device": "h2d", "device_to_host": "d2h"}
_QUANTITY_SCOPES = {
    "memory": "per_device",
    "buffers": "per_owner",
    "compute_peaks": "device_total",
    "rates": "device_total",
    "resource_units": "owners_per_device",
    "buffer_units": "owners_per_device",
}


ChannelRecords: TypeAlias = Mapping[str, JsonObject] | TransferChannels


def transfer_channel_records(channels: ChannelRecords) -> dict[str, JsonObject]:
    if isinstance(channels, Mapping):
        return dict(channels)
    return {name: dict(entries) for name, entries in channels}


def _is_host_or_dma_link(link: Link, channel_scopes: Mapping[str, str]) -> bool:
    scope = link.scope.value if link.scope.present else channel_scopes.get(link.channel, "")
    if scope in _HOST_DMA_SCOPES:
        return True
    return any(tag in link.channel.lower() for tag in _HOST_DMA_CHANNEL_TAGS)


def _induced_links_for(
    links: Sequence[Link],
    selected_ranks: AbstractSet[GlobalRank],
    *,
    transfer_channels: TransferChannels = (),
) -> tuple[Link, ...]:
    selected = {int(rank) for rank in selected_ranks}
    channel_scopes = {
        name: scope.strip().lower()
        for name, record in transfer_channel_records(transfer_channels).items()
        if isinstance(scope := record.get("scope"), str)
    }
    induced: list[Link] = []
    for link in links:
        kept = tuple(int(member) for member in link.members if int(member) in selected)
        if not kept:
            continue
        if len(kept) < 2 and not (
            len(link.members) == 1 or _is_host_or_dma_link(link, channel_scopes)
        ):
            continue
        if kept == link.members:
            induced.append(link)
            continue
        kept_set = set(kept)
        induced.append(replace(
            link,
            members=kept,
            endpoint_rates=tuple(
                (int(rank), rate)
                for rank, rate in link.endpoint_rates
                if int(rank) in kept_set
            ),
            endpoint_ids=tuple(
                (int(rank), endpoint_id)
                for rank, endpoint_id in link.endpoint_ids
                if int(rank) in kept_set
            ),
        ))
    return tuple(induced)


@dataclass(frozen=True, slots=True)
class Device:
    rank: int
    memory_bytes: int
    compute_peaks: tuple[tuple[str, float], ...]
    rates: tuple[tuple[str, float], ...]
    buffers: tuple[tuple[str, int], ...] = ()
    compute_units: int = 1
    launch_us: float = 0
    node: int = 0
    package: int = 0
    resource_units: tuple[tuple[str, int], ...] = ()
    buffer_units: tuple[tuple[str, int], ...] = ()
    service_modes: tuple[tuple[str, tuple[str, float]], ...] = ()
    work_units: tuple[tuple[str, str], ...] = ()
    kernel_invocations: tuple[tuple[str, InvocationTiming], ...] = ()
    store_queues: tuple[tuple[str, tuple[tuple[str, float | str], ...]], ...] = ()
    compute_arch: ComputeArchSpec = field(default_factory=ComputeArchSpec)
    linked_rate_overrides: tuple[str, ...] = ()
    instruction_mode_overrides: tuple[str, ...] = ()
    instruction_unit_overrides: tuple[str, ...] = ()
    sku: str = ""
    arch_family: str = ""
    compute_peak_aliases: tuple[tuple[str, str], ...] = ()
    physical_mechanisms: PhysicalMechanismSpec = field(
        default_factory=default_physical_mechanisms)
    root_complex_id: str = DEFAULT_ROOT_COMPLEX_ID
    simt_ub_carveout_bytes: int = 0
    subtile_wave: tuple[SubtileWaveSpec, ...] = ()
    dispatch_sync: Slot[DispatchSyncSpec] = EMPTY_SLOT
    hbm_rw_alpha: float = 0.0
    hbm_read_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_write_bytes_per_s: Slot[float] = EMPTY_SLOT
    memory_access: Slot[MemoryAccessSpec] = EMPTY_SLOT
    observed_aicore_freq_mhz: Slot[float] = EMPTY_SLOT

    @property
    def capability(self) -> ComputeArchSpec:
        return self.compute_arch

    @property
    def resource_signature(self) -> tuple[Hashable, ...]:
        """Hashable physical identity without rank/node/package labels."""
        arch = self.compute_arch
        return (self.sku, self.arch_family, self.memory_bytes, self.compute_peaks,
                self.compute_peak_aliases,
                self.rates, self.buffers, self.compute_units, self.resource_units,
                self.buffer_units, self.service_modes, self.work_units,
                self.launch_us,
                tuple((name, timing._cache_sig)
                      for name, timing in self.kernel_invocations),
                self.store_queues,
                arch.preset,
                arch.clock_hz.entries,
                tuple((item.name, item.unit, item.owner_axis, item.per_owner_rate,
                       item.scale_with.entries, item.resource.entries, item.clock_hz.entries,
                       item.cycles_per_unit.entries)
                      for item in arch.instruction_services),
                tuple((item.name, item.bits, item.roles, item.alignment_bytes)
                      for item in arch.representations),
                tuple((item.name, item.kind, item.operands, item.unit,
                       item.accumulators, item.implementations)
                      for item in arch.native_modes),
                tuple((item.source, item.target, item.implementation, item.lossless)
                      for item in arch.casts),
                tuple((item.name, item.source, item.target, item.roles, item.unit,
                       item.executor, item.reach, item.buffer, item.sync,
                       item.alignment_bytes, item.representations)
                      for item in arch.paths),
                tuple((item.name, item.version, item.provides, item.conditions)
                      for item in arch.runtimes),
                self.physical_mechanisms.signature,
                self.simt_ub_carveout_bytes, self.subtile_wave, self.dispatch_sync,
                self.hbm_rw_alpha, self.hbm_read_bytes_per_s,
                self.hbm_write_bytes_per_s, self.memory_access,
                self.observed_aicore_freq_mhz)

    @property
    def hbm_bytes(self) -> int:
        return self.memory_bytes

    @property
    def cube_flops_per_s(self) -> float:
        return self.peak("bf16")

    @property
    def aic_count(self) -> int:
        return self.compute_units

    def peak(self, dtype: str) -> float:
        return matrix_peak(dtype, self.compute_peaks, self.compute_peak_aliases, Slot.of(self.compute_arch))

    def units(self, resource: str) -> int:
        declared = dict(self.resource_units)
        if resource in declared:
            return declared[resource]
        if resource == "l2":
            buffer_units = dict(self.buffer_units)
            if "l2" in buffer_units or "l2" in dict(self.buffers):
                return buffer_units.get("l2", 1)
        return self.compute_units

    def pool_units(self, pool: str) -> int:
        units = dict(self.buffer_units)
        return units.get(pool, self.compute_units)

    def owner_count(self, resource: str) -> int:
        """Owners of ``resource`` on this device (never a package total)."""
        return self.units(resource)

    def total_rate(self, resource: str) -> float:
        """Declared device-total service of one resource, in its own unit."""
        return dict(self.rates)[resource]

    def owner_rate(self, resource: str) -> float:
        """Per-owner service; idle siblings do not lend their capacity."""
        count = self.owner_count(resource)
        if count < 1:
            raise ModelingError(f"resource_owner_count_nonpositive:{resource}")
        return self.total_rate(resource) / count

    def total_buffer_bytes(self, pool: str) -> int:
        """Per-owner pool capacity times its declared owner count."""
        return self.pool_capacity(pool) * self.pool_units(pool)

    def pool_capacity(self, pool: str) -> int:
        """Declared capacity of one pool instance (per owner)."""
        try:
            return dict(self.buffers)[pool]
        except KeyError as exc:
            raise ModelingError(f"buffer_pool_undeclared:{pool}") from exc

    @staticmethod
    def quantity_scope(quantity: str) -> str:
        """Return the declared accounting scope of a device quantity."""
        try:
            return _QUANTITY_SCOPES[quantity]
        except KeyError as exc:
            raise ModelingError(f"device_quantity_scope_unknown:{quantity}") from exc

    def to_dict(self) -> JsonObject:
        derived_rates = {s.name for s in self.compute_arch.instruction_services
                         if s.has_linked_supply
                         and s.name not in self.linked_rate_overrides}
        derived_modes = {s.name for s in self.compute_arch.instruction_services
                         if s.resource.present and s.resource.value and s.name not in self.instruction_mode_overrides}
        declared_pipes = {s.name: s.resource.value for s in self.compute_arch.instruction_services
                          if s.resource.present}
        derived_units = {s.name for s in self.compute_arch.instruction_services
                         if s.has_linked_supply
                         and s.name not in self.instruction_unit_overrides}
        result: JsonObject = {"rank": self.rank, "memory_bytes": self.memory_bytes,
                  "compute_peaks": dict(self.compute_peaks),
                  "rates": {k: v for k, v in self.rates if k not in derived_rates},
                  "buffers": dict(self.buffers), "compute_units": self.compute_units,
                  "launch_us": self.launch_us, "node": self.node, "package": self.package,
                  "resource_units": {k: v for k, v in self.resource_units if k not in derived_units},
                  "buffer_units": dict(self.buffer_units),
                  **({"sku": self.sku} if self.sku else {}),
                  **({"arch_family": self.arch_family} if self.arch_family else {}),
                  "service_modes": {name: {"resource": role,
                                           **({"rate": rate} if name not in derived_modes else {})}
                                    for name, (role, rate) in self.service_modes
                                    if name not in derived_modes or role != declared_pipes[name]},
                  **({"compute_arch": self.compute_arch.to_dict()}
                     if self.compute_arch.declared else {}),
                  **({"compute_peak_aliases": dict(self.compute_peak_aliases)}
                     if self.compute_peak_aliases else {}),
                  "physical_mechanisms": self.physical_mechanisms.to_dict(),
                  **({"work_units": dict(self.work_units)} if self.work_units else {}),
                  **({"store_queues": {name: dict(queue) for name, queue in self.store_queues}}
                     if self.store_queues else {}),
                  **({"kernel_invocations": {key: timing.to_dict()
                                            for key, timing in self.kernel_invocations}}
                     if self.kernel_invocations else {})}
        if self.root_complex_id != DEFAULT_ROOT_COMPLEX_ID:
            result["root_complex_id"] = self.root_complex_id
        if self.simt_ub_carveout_bytes:
            result["simt_ub_carveout_bytes"] = self.simt_ub_carveout_bytes
        if self.subtile_wave:
            result["subtile_wave"] = [spec.to_dict() for spec in self.subtile_wave]
        if self.dispatch_sync.present:
            result["dispatch_sync"] = self.dispatch_sync.value.to_dict()
        if self.hbm_rw_alpha:
            result["hbm_rw_alpha"] = self.hbm_rw_alpha
        if self.hbm_read_bytes_per_s.present:
            result["hbm_read_bytes_per_s"] = self.hbm_read_bytes_per_s.value
        if self.hbm_write_bytes_per_s.present:
            result["hbm_write_bytes_per_s"] = self.hbm_write_bytes_per_s.value
        if self.memory_access.present:
            result["memory_access"] = self.memory_access.value.to_dict()
        if self.observed_aicore_freq_mhz.present:
            result["observed_aicore_freq_mhz"] = self.observed_aicore_freq_mhz.value
            # The serialized supplies already use this clock.
            result["aicore_freq_mhz"] = self.observed_aicore_freq_mhz.value
        return result

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "arch_family": encode(self.arch_family),
            "buffer_units": encode(self.buffer_units),
            "buffers": encode(self.buffers),
            "compute_arch": encode(self.compute_arch),
            "compute_peak_aliases": encode(self.compute_peak_aliases),
            "compute_peaks": encode(self.compute_peaks),
            "compute_units": encode(self.compute_units),
            "dispatch_sync": encode(self.dispatch_sync),
            "hbm_read_bytes_per_s": encode(self.hbm_read_bytes_per_s),
            "hbm_rw_alpha": encode(self.hbm_rw_alpha),
            "hbm_write_bytes_per_s": encode(self.hbm_write_bytes_per_s),
            "instruction_mode_overrides": encode(self.instruction_mode_overrides),
            "instruction_unit_overrides": encode(self.instruction_unit_overrides),
            "kernel_invocations": encode(self.kernel_invocations),
            "launch_us": encode(self.launch_us),
            "linked_rate_overrides": encode(self.linked_rate_overrides),
            "memory_access": encode(self.memory_access),
            "memory_bytes": encode(self.memory_bytes),
            "node": encode(self.node),
            "observed_aicore_freq_mhz": encode(self.observed_aicore_freq_mhz),
            "package": encode(self.package),
            "physical_mechanisms": encode(self.physical_mechanisms),
            "rank": encode(self.rank),
            "rates": encode(self.rates),
            "resource_units": encode(self.resource_units),
            "root_complex_id": encode(self.root_complex_id),
            "service_modes": encode(self.service_modes),
            "simt_ub_carveout_bytes": encode(self.simt_ub_carveout_bytes),
            "sku": encode(self.sku),
            "store_queues": encode(self.store_queues),
            "subtile_wave": encode(self.subtile_wave),
            "work_units": encode(self.work_units),
        }


def _device_placement_key(device: Device) -> tuple[int, int, int, str]:
    # Device provenance can contain mappings. Placement labels are immutable
    # and are sufficient for hashing while equality still compares the devices.
    return device.rank, device.node, device.package, device.sku


_EMPTY_SOURCE = FrozenJsonMapping()
_FrozenOptions: TypeAlias = tuple[tuple[str, FrozenJsonValue], ...]
_FrozenChannels: TypeAlias = tuple[tuple[str, _FrozenOptions], ...]


def _freeze_options(entries: Sequence[tuple[str, JsonValue]]) -> _FrozenOptions:
    return tuple((key, freeze_json(value)) for key, value in entries)


def _thaw_options(entries: _FrozenOptions) -> tuple[tuple[str, JsonValue], ...]:
    return tuple((key, project_json(value)) for key, value in entries)


def _json_hash_key(value: FrozenJsonValue) -> Hashable:
    if isinstance(value, FrozenJsonMapping):
        return frozenset((key, _json_hash_key(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(map(_json_hash_key, value))
    return value


def _freeze_channels(channels: TransferChannels) -> _FrozenChannels:
    return tuple((key, _freeze_options(entries)) for key, entries in channels)


def _channel_key(channels: _FrozenChannels) -> Hashable:
    return tuple(
        (name, tuple((key, _json_hash_key(value)) for key, value in entries))
        for name, entries in channels
    )


@dataclass(frozen=True, slots=True)
class _PhysicalRankMapFields:
    parallel: ParallelSpec
    logical_to_physical: tuple[int, ...]
    _inventory: Mapping[int, Device] = field(repr=False)
    _die_index_by_rank: Mapping[int, DieIndex] = field(repr=False)
    _physical_to_logical: Mapping[int, int] = field(repr=False)
    _links: tuple[Link, ...] = field(default=(), repr=False)
    _channels: _FrozenChannels = field(default=(), repr=False)


@dataclass(frozen=True, slots=True, init=False)
class PhysicalRankMap(_PhysicalRankMapFields):
    """Logical placement order and the node inventory indexed by physical rank."""

    def __init__(
        self, parallel: ParallelSpec, logical_to_physical: tuple[int, ...],
        _inventory: Mapping[int, Device], _die_index_by_rank: Mapping[int, DieIndex],
        _physical_to_logical: Mapping[int, int], _links: tuple[Link, ...] = (),
        _transfer_channels: TransferChannels = (), *, _channels: _FrozenChannels | None = None,
    ) -> None:
        _PhysicalRankMapFields.__init__(
            self, parallel, logical_to_physical,
            MappingProxyType(dict(_inventory)), MappingProxyType(dict(_die_index_by_rank)),
            MappingProxyType(dict(_physical_to_logical)), _links,
            _freeze_channels(_transfer_channels) if _channels is None else _channels,
        )

    def __hash__(self) -> int:
        return hash((
            self.parallel, self.logical_to_physical,
            frozenset((rank, _device_placement_key(device)) for rank, device in self._inventory.items()),
            frozenset(self._die_index_by_rank.items()), frozenset(self._physical_to_logical.items()),
            self._links, _channel_key(self._channels),
        ))

    @property
    def _transfer_channels(self) -> TransferChannels:
        return tuple((channel, _thaw_options(entries)) for channel, entries in self._channels)

    @property
    def active_ranks(self) -> frozenset[GlobalRank]:
        return frozenset(GlobalRank(int(rank)) for rank in self.logical_to_physical)

    @property
    def spare_ranks(self) -> frozenset[GlobalRank]:
        active = {int(rank) for rank in self.logical_to_physical}
        return frozenset(
            GlobalRank(int(rank))
            for rank in self._inventory
            if int(rank) not in active
        )

    def die_for_rank(self, rank: int) -> Device:
        try:
            return self._inventory[int(rank)]
        except KeyError as exc:
            raise ModelingError(f"hardware_placement_unknown:{rank}") from exc

    def stage_ranks(self, replica: int, stage: int = 0) -> tuple[GlobalRank, ...]:
        p = self.parallel
        if not (0 <= replica < p.external_dp * p.dp and 0 <= stage < p.pp):
            raise ModelingError(f"placement_coordinate_unknown:{replica}:{stage}")
        width = p.tp * p.pcp
        start = (replica * p.pp + stage) * width
        return tuple(
            GlobalRank(int(rank))
            for rank in self.logical_to_physical[start:start + width]
        )

    def ep_group_ranks(
        self, replica: int, stage: int = 0, *, lane: int = 0,
    ) -> tuple[GlobalRank, ...]:
        """Return the EP group containing one lane of the replica and stage."""
        p = self.parallel
        local = self.stage_ranks(replica, stage)
        if not 0 <= lane < len(local):
            raise ModelingError(f"placement_lane_unknown:{lane}")
        if p.rank_table.present:
            for group in p.rank_table.value:
                if local[lane] in group:
                    return tuple(GlobalRank(int(rank)) for rank in group)
            raise ModelingError(f"rank_table_rank_unassigned:{local[lane]}")
        coords = p.ep_group_coords(replica, stage, ReplicaLocalRank(lane))
        stage_cache: dict[tuple[int, int], tuple[GlobalRank, ...]] = {
            (replica, stage): local,
        }
        ranks: list[GlobalRank] = []
        for rep, stg, local_lane in coords:
            key = (rep, stg)
            stage_tuple = stage_cache.get(key)
            if stage_tuple is None:
                stage_tuple = self.stage_ranks(rep, stg)
                stage_cache[key] = stage_tuple
            ranks.append(stage_tuple[int(local_lane)])
        return tuple(ranks)

    def coord_for(
        self,
        replica: int,
        stage: int,
        local_rank: ReplicaLocalRank | int,
    ) -> RankCoord:
        """Project logical ``(replica, stage, local_rank)`` to a typed ``RankCoord``."""
        p = self.parallel
        local = self.stage_ranks(replica, stage)
        lane = int(local_rank)
        if not 0 <= lane < len(local):
            raise ModelingError(f"placement_lane_unknown:{lane}")
        global_rank = local[lane]
        die_index = self._die_index_by_rank.get(int(global_rank))
        if die_index is None:
            raise ModelingError(f"hardware_placement_unknown:{global_rank}")
        pcp_lane, tp_lane = divmod(lane, p.tp)
        if p.cp <= 1:
            dcp_lane = 0
        else:
            pcp_f = p.dcp_pcp_factor
            tp_g = p.dcp_tp_gather
            dp_w = p.dcp_dp_width
            dp_i = replica % p.dp
            if dp_w > 1:
                dcp_lane = (
                    (dp_i % dp_w) * (pcp_f * tp_g)
                    + (pcp_lane % pcp_f) * tp_g
                    + (tp_lane % tp_g)
                ) % p.cp
            else:
                dcp_lane = ((tp_lane % tp_g) * pcp_f + (pcp_lane % pcp_f)) % p.cp
        if p.ep <= 1:
            ep_rank = 0
        else:
            ep_group = self.ep_group_ranks(replica, stage, lane=lane)
            ep_rank = ep_group.index(global_rank)
        return RankCoord(
            global_rank=global_rank,
            die_index=die_index,
            replica=int(replica),
            stage=int(stage),
            local_rank=ReplicaLocalRank(lane),
            tp_lane=tp_lane,
            pcp_lane=pcp_lane,
            dcp_lane=dcp_lane,
            ep_rank=ep_rank,
        )

    def coord_for_physical_rank(self, rank: GlobalRank) -> RankCoord:
        """Project one active physical ``GlobalRank`` back to its ``RankCoord``."""
        rank_int = int(rank)
        logical_idx = self._physical_to_logical.get(rank_int)
        if logical_idx is None:
            raise ModelingError(f"hardware_placement_unknown:{rank_int}")
        p = self.parallel
        width = p.tp * p.pcp
        stage_slot, lane = divmod(logical_idx, width)
        replica, stage = divmod(stage_slot, p.pp)
        return self.coord_for(replica, stage, ReplicaLocalRank(lane))

    def physical_ranks_for_cohort(
        self, group: Sequence[int],
    ) -> tuple[GlobalRank, ...]:
        """Return actual physical ``GlobalRank`` IDs covering ``group`` replicas."""
        p = self.parallel
        seen: set[int] = set()
        ranks: list[GlobalRank] = []
        for replica in sorted({int(rep) for rep in group}):
            for stage in range(p.pp):
                for rank in self.stage_ranks(replica, stage):
                    rank_int = int(rank)
                    if rank_int not in seen:
                        seen.add(rank_int)
                        ranks.append(GlobalRank(rank_int))
        return tuple(ranks)

    def induced_links_for(
        self,
        selected_ranks: AbstractSet[GlobalRank],
        *,
        links: Slot[Sequence[Link]] = EMPTY_SLOT,
    ) -> tuple[Link, ...]:
        """Project links onto ``selected_ranks``, rewriting surviving members and endpoints."""
        source_links = links.value if links.present else self._links
        return _induced_links_for(
            source_links,
            selected_ranks,
            transfer_channels=self._transfer_channels,
        )


@dataclass(frozen=True)
class _HardwareFields:
    name: str
    dies: tuple[Device, ...]
    links: tuple[Link, ...]
    arch_family: str
    hardware_key: str
    ranks_per_node: int
    dies_per_package: int
    sku: str
    assumptions: tuple[tuple[str, str], ...]
    collective_protocols: tuple[tuple[str, str], ...]
    _channels: _FrozenChannels = field(repr=False)
    _options: _FrozenOptions = field(repr=False)
    _source: FrozenJsonMapping = field(repr=False)


@dataclass(frozen=True, init=False)
class Hardware(_HardwareFields):
    def __init__(
        self, name: str, dies: tuple[Device, ...], links: tuple[Link, ...] = (),
        arch_family: str = "generic", hardware_key: str = "", ranks_per_node: int = 1,
        dies_per_package: int = 1, sku: str = "", assumptions: tuple[tuple[str, str], ...] = (),
        transfer_channels: TransferChannels | None = None,
        topology_options: tuple[tuple[str, JsonValue], ...] | None = None,
        source: Mapping[str, JsonValue] | None = None,
        collective_protocols: tuple[tuple[str, str], ...] = (),
        *, _channels: _FrozenChannels = (), _options: _FrozenOptions = (),
        _source: FrozenJsonMapping = _EMPTY_SOURCE,
    ) -> None:
        _HardwareFields.__init__(
            self, name, dies, links, arch_family, hardware_key, ranks_per_node,
            dies_per_package, sku, assumptions, collective_protocols,
            _channels if transfer_channels is None else _freeze_channels(transfer_channels),
            _options if topology_options is None else _freeze_options(topology_options),
            _source if source is None else FrozenJsonMapping(tuple(
                (key, freeze_json(value)) for key, value in source.items()
            )),
        )

    @property
    def transfer_channels(self) -> TransferChannels:
        return tuple((channel, _thaw_options(entries)) for channel, entries in self._channels)

    @property
    def topology_options(self) -> tuple[tuple[str, JsonValue], ...]:
        return _thaw_options(self._options)

    @property
    def source(self) -> Mapping[str, JsonValue]:
        return MappingProxyType(dict(_thaw_options(tuple(self._source.items()))))

    def __hash__(self) -> int:
        return hash((
            self.name, tuple(map(_device_placement_key, self.dies)), self.links, self.arch_family, self.hardware_key,
            self.ranks_per_node, self.dies_per_package, self.sku, self.assumptions,
            self.collective_protocols, _channel_key(self._channels),
            tuple((key, _json_hash_key(value)) for key, value in self._options),
            _json_hash_key(self._source),
        ))

    @property
    def homogeneous(self) -> bool:
        return len({device.resource_signature for device in self.dies}) <= 1

    def _require_homogeneous(self, query: str) -> None:
        if not self.homogeneous:
            raise ModelingError(f"hardware_resources_are_per_placement:{query}")

    @property
    def compute_peaks(self) -> tuple[tuple[str, float], ...]:
        self._require_homogeneous("compute_peaks")
        return self.dies[0].compute_peaks

    def per_placement_peaks(self, dtype: str) -> dict[int, float]:
        return {device.rank: device.peak(dtype) for device in self.dies}

    def peak_flops_for(self, dtype: str) -> float:
        self._require_homogeneous("peak_flops_for")
        return min(device.peak(dtype) for device in self.dies)

    def declared_peak_key(self, dtype: str) -> Slot[str]:
        return Slot.of(dtype) if dtype in dict(self.compute_peaks) else EMPTY_SLOT

    def package_memory_bytes(self, package: int, *, node: int = 0) -> int:
        """Total HBM in the package with this node-local identity."""
        return sum(device.memory_bytes for device in self.dies
                   if (device.node, device.package) == (node, package))

    def node_memory_bytes(self, node: int) -> int:
        return sum(device.memory_bytes for device in self.dies
                   if device.node == node)

    def placement_sku(self, rank: int) -> str:
        for device in self.dies:
            if device.rank == rank:
                return device.sku
        raise ModelingError(f"hardware_placement_unknown:{rank}")

    @property
    def node_peak_bw_gbps(self) -> dict[str, float]:
        """Declared per-root-complex / host-fabric directional bandwidth ceilings."""
        result: dict[str, float] = {}
        for channel, entries in self.transfer_channels:
            record = dict(entries)
            value = record.get("node_peak_bw_gbps", JsonNull.NULL)
            if not is_wire_null(value):
                result[str(channel)] = _positive_float(
                    value, f"transfer_channel_node_peak_invalid:{channel}")
        return result

    def channel_node_peak_bw_gbps(self, channel: str) -> Slot[float]:
        """Return the declared root-complex directional ceiling (GB/s)."""
        key = _HOST_CHANNEL_ALIASES.get(str(channel), str(channel))
        rates = self.node_peak_bw_gbps
        return Slot.of(rates[key]) if key in rates else EMPTY_SLOT

    def host_root_complex_ceiling_gbps(self, channel: str) -> Slot[float]:
        """Root-complex directional ceiling (GB/s) for Engine contention rows."""
        return self.channel_node_peak_bw_gbps(channel)

    def host_solo_bw_gbps(self, channel: str) -> Slot[float]:
        """Per-die solo endpoint ceiling (GB/s) without idle-die division."""
        key = _HOST_CHANNEL_ALIASES.get(str(channel), str(channel))
        channels = dict(self.transfer_channels)
        if key not in channels:
            return EMPTY_SLOT
        record = dict(channels[key])
        if "effective_uni_bw_gbps" in record and is_wire_null(record["effective_uni_bw_gbps"]):
            return EMPTY_SLOT
        limits = [_positive_float(record[k], f"transfer_channel_bw_invalid:{channel}")
                  for k in ("solo_uni_bw_gbps", "solo_effective_uni_bw_gbps")
                  if not is_wire_null(record.get(k, JsonNull.NULL))]
        if any(not is_wire_null(record.get(k, JsonNull.NULL)) for k in _LINK_BANDWIDTH_KEYS):
            _, effective, _ = _link_bandwidth(record, channel)
            limits.append(effective / GBPS_TO_BYTES_PER_MS)
        return Slot.of(min(limits)) if limits else EMPTY_SLOT

    def effective_host_channel_bw_gbps(
        self, channel: str, *, active_ranks_on_node: Slot[int] = EMPTY_SLOT,
    ) -> Slot[float]:
        """Per-rank host channel ceiling; never pre-divides by idle configured dies.

        When ``active_ranks_on_node`` is omitted, returns the solo endpoint
        ceiling bounded by the root-complex ceiling so concurrent Engine flows
        perform actual contention without double-derating solo transfers.
        """
        per_die = self.host_solo_bw_gbps(channel)
        if not per_die.present:
            return EMPTY_SLOT
        node_peak = self.channel_node_peak_bw_gbps(channel)
        if not node_peak.present:
            return per_die
        active_ranks = max(1, active_ranks_on_node.value) if active_ranks_on_node.present else 1
        return Slot.of(min(per_die.value, node_peak.value / active_ranks))

    def induced_links_for(self, selected_ranks: AbstractSet[GlobalRank]) -> tuple[Link, ...]:
        """Project hardware links onto ``selected_ranks``."""
        return _induced_links_for(
            self.links,
            selected_ranks,
            transfer_channels=self.transfer_channels,
        )

    def validate_placement(self, parallel: ParallelSpec) -> PhysicalRankMap:
        if parallel.world_size > len(self.dies):
            raise ModelingError("placement_exceeds_physical_devices")
        inventory = {device.rank: device for device in self.dies}
        if len(inventory) != len(self.dies):
            raise ModelingError("device_rank_duplicate")
        parallel.validate_expert_placement()
        active = tuple(inventory)[:parallel.world_size]
        placement = PhysicalRankMap(
            parallel,
            active,
            MappingProxyType(inventory),
            MappingProxyType({rank: DieIndex(index) for index, rank in enumerate(inventory)}),
            MappingProxyType({rank: index for index, rank in enumerate(active)}),
            _links=self.links,
            _channels=self._channels,
        )
        if parallel.rank_table.present:
            rank_table = parallel.rank_table.value
            positions = {rank: pos for group in rank_table for pos, rank in enumerate(group)}
            unknown = positions.keys() - placement.active_ranks
            if unknown:
                raise ModelingError(f"rank_table_member_outside_placement:{sorted(unknown)}")
            width = parallel.tp * parallel.pcp
            coordinates = {rank: divmod(index // width, parallel.pp)
                           for index, rank in enumerate(active)}
            for group in rank_table:
                domains = {(replica // parallel.dp, stage)
                           for replica, stage in (coordinates[rank] for rank in group)}
                if len(domains) != 1:
                    raise ModelingError("rank_table_crosses_pipeline_or_replica")
            if parallel.etp > 1:
                for start in range(0, len(active), parallel.tp):
                    counts = Counter(positions[r] for r in active[start:start + parallel.tp] if r in positions)
                    if any(count != parallel.etp for count in counts.values()):
                        raise ModelingError("rank_table_expert_tp_width_mismatch")
        return placement

    @property
    def physical_ranks_per_node(self) -> int:
        options = dict(self.topology_options)
        raw_val = options.get("physical_ranks_per_node", JsonNull.NULL)
        if isinstance(raw_val, (int, float, str)) and not isinstance(raw_val, bool):
            return int(raw_val)
        return int(self.ranks_per_node)

    def to_dict(self) -> JsonObject:
        return {"name": self.name, "architecture": self.arch_family,
                "hardware_key": self.hardware_key,
                "sku": self.sku,
                "devices": [device.to_dict() for device in self.dies],
                "links": [link.to_dict() for link in self.links],
                "ranks_per_node": self.ranks_per_node,
                "dies_per_package": self.dies_per_package,
                "assumptions": dict(self.assumptions),
                **dict(self.topology_options),
                **({"transfer_channels": {
                    name: dict(items) for name, items in self.transfer_channels}}
                   if self.transfer_channels else {}),
                **({"source": dict(self.source)} if self.source else {}),
                **({"collective_protocols": dict(self.collective_protocols)}
                   if self.collective_protocols else {})}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "_channels": encode(self._channels),
            "_options": encode(self._options),
            "_source": encode(self._source),
            "arch_family": encode(self.arch_family),
            "assumptions": encode(self.assumptions),
            "collective_protocols": encode(self.collective_protocols),
            "dies": encode(self.dies),
            "dies_per_package": encode(self.dies_per_package),
            "hardware_key": encode(self.hardware_key),
            "links": encode(self.links),
            "name": encode(self.name),
            "ranks_per_node": encode(self.ranks_per_node),
            "sku": encode(self.sku),
        }


@dataclass(frozen=True, slots=True)
class FrozenHardwareView:
    """A pricing view over the declared devices, with precomputed cache signatures."""

    machine: Hardware
    die_signatures: tuple[str, ...]
    signature: tuple[str, str, str, tuple[str, ...], str]

    @classmethod
    def from_machine(cls, machine: Hardware) -> FrozenHardwareView:
        signatures = tuple(_canonical(die.to_dict()) for die in machine.dies)
        peaks = cls._peaks_payload(machine)
        peak_table = peaks["compute_peaks"] if "compute_peaks" in peaks else peaks["per_placement_compute_peaks"]
        signature = (
            machine.hardware_key or machine.sku, machine.arch_family, machine.sku,
            signatures, _canonical(peak_table),
        )
        return cls(machine, signatures, signature)

    @staticmethod
    def _peaks_payload(machine: Hardware) -> JsonObject:
        if machine.homogeneous and machine.dies:
            return {"compute_peaks": dict(machine.compute_peaks)}
        return {"per_placement_compute_peaks": {
            str(die.rank): dict(die.compute_peaks) for die in machine.dies
        }}

    def payload(self) -> JsonObject:
        """Project the declared devices for the legacy pricing and topology inputs."""
        return {
            "identity": self.machine.hardware_key or self.machine.sku,
            "dies": [die.to_dict() for die in self.machine.dies],
            **self._peaks_payload(self.machine),
        }

    def digest(self) -> str:
        identity, architecture, sku, signatures, peaks = self.signature
        return hashlib.sha256(_canonical(
            [identity, architecture, sku, list(signatures), peaks],
        ).encode("utf-8")).hexdigest()


def _canonical(value: JsonValue) -> str:
    return encode_json(value, ensure_ascii=True)
