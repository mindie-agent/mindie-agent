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
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from .common import ModelingError, _positive_float
from .compute_arch import ComputeArchSpec
from .compute_peak_aliases import matrix_peak
from .device_input import (
    DispatchSyncSpec,
    MemoryAccessSpec,
    SubtileWaveSpec,
)
from .hardware_links import (
    _LINK_BANDWIDTH_KEYS,
    GBPS_TO_BYTES_PER_MS,
    Link,
    _link_bandwidth,
)
from .invocation import InvocationTiming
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


def _channel_scope_map(
    transfer_channels: Mapping[str, Any] | Sequence[tuple[str, Any]],
) -> dict[str, str]:
    entries = (
        transfer_channels.items()
        if isinstance(transfer_channels, Mapping)
        else transfer_channels
    )
    scopes: dict[str, str] = {}
    for channel_name, raw_items in entries:
        record = dict(raw_items) if isinstance(raw_items, (Mapping, Sequence)) else {}
        raw_scope = record.get("scope")
        if raw_scope is not None:
            scopes[str(channel_name)] = str(raw_scope).strip().lower()
    return scopes


def _is_host_or_dma_link(
    link: Link,
    channel_scopes: Mapping[str, str] | None = None,
) -> bool:
    scope = str(link.scope or "").strip().lower()
    if not scope and channel_scopes is not None:
        scope = channel_scopes.get(str(link.channel), "")
    if scope in _HOST_DMA_SCOPES:
        return True
    channel = str(link.channel or "").strip().lower()
    return any(tag in channel for tag in _HOST_DMA_CHANNEL_TAGS)


def _induced_links_for(
    links: Sequence[Link],
    selected_ranks: AbstractSet[GlobalRank],
    *,
    transfer_channels: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
) -> tuple[Link, ...]:
    selected = {int(rank) for rank in selected_ranks}
    channel_scopes = _channel_scope_map(transfer_channels) if transfer_channels else {}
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


@dataclass(frozen=True)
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
    store_queues: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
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
    dispatch_sync: DispatchSyncSpec | None = None
    hbm_rw_alpha: float = 0.0
    hbm_read_bytes_per_s: float | None = None
    hbm_write_bytes_per_s: float | None = None
    memory_access: MemoryAccessSpec | None = None
    observed_aicore_freq_mhz: float | None = None

    @property
    def capability(self) -> ComputeArchSpec:
        return self.compute_arch

    @property
    def resource_signature(self) -> tuple[Any, ...]:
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
                arch.clock_hz,
                tuple((item.name, item.unit, item.owner_axis, item.per_owner_rate,
                       item.scale_with, item.resource, item.clock_hz,
                       item.cycles_per_unit)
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
        return matrix_peak(dtype, self.compute_peaks, self.compute_peak_aliases, self.compute_arch)

    def units(self, resource: str) -> int:
        declared = dict(self.resource_units)
        if resource in declared:
            return declared[resource]
        if resource == "l2" and (
            "l2" in dict(self.buffer_units) or "l2" in dict(self.buffers)
        ):
            return dict(self.buffer_units).get("l2", 1)
        return self.compute_units

    def pool_units(self, pool: str) -> int:
        return dict(self.buffer_units).get(pool, self.compute_units)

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

    def to_dict(self) -> dict[str, Any]:
        derived_rates = {s.name for s in self.compute_arch.instruction_services
                         if s.has_linked_supply
                         and s.name not in self.linked_rate_overrides}
        derived_modes = {s.name for s in self.compute_arch.instruction_services
                         if s.resource and s.name not in self.instruction_mode_overrides}
        declared_pipes = {s.name: s.resource for s in self.compute_arch.instruction_services}
        derived_units = {s.name for s in self.compute_arch.instruction_services
                         if s.has_linked_supply
                         and s.name not in self.instruction_unit_overrides}
        result = {"rank": self.rank, "memory_bytes": self.memory_bytes,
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
        if self.dispatch_sync is not None:
            result["dispatch_sync"] = self.dispatch_sync.to_dict()
        if self.hbm_rw_alpha:
            result["hbm_rw_alpha"] = self.hbm_rw_alpha
        if self.hbm_read_bytes_per_s is not None:
            result["hbm_read_bytes_per_s"] = self.hbm_read_bytes_per_s
        if self.hbm_write_bytes_per_s is not None:
            result["hbm_write_bytes_per_s"] = self.hbm_write_bytes_per_s
        if self.memory_access is not None:
            result["memory_access"] = self.memory_access.to_dict()
        if self.observed_aicore_freq_mhz is not None:
            result["observed_aicore_freq_mhz"] = self.observed_aicore_freq_mhz
            # The serialized supplies already use this clock.
            result["aicore_freq_mhz"] = self.observed_aicore_freq_mhz
        return result


@dataclass(frozen=True)
class PhysicalRankMap:
    """Logical placement order and the node inventory indexed by physical rank."""

    parallel: ParallelSpec
    logical_to_physical: tuple[int, ...]
    _inventory: Mapping[int, Device] = field(repr=False)
    _links: tuple[Link, ...] = field(default=(), repr=False, compare=False)
    _transfer_channels: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = field(
        default=(), repr=False, compare=False,
    )
    _die_index_by_rank: Mapping[int, DieIndex] = field(
        init=False, repr=False, compare=False,
    )
    _physical_to_logical: Mapping[int, int] = field(
        init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_die_index_by_rank",
            MappingProxyType({
                int(rank): DieIndex(idx)
                for idx, rank in enumerate(self._inventory)
            }),
        )
        object.__setattr__(
            self,
            "_physical_to_logical",
            MappingProxyType({
                int(rank): idx
                for idx, rank in enumerate(self.logical_to_physical)
            }),
        )

    @property
    def active_ranks(self) -> frozenset[GlobalRank]:
        return frozenset(GlobalRank(int(rank)) for rank in self.logical_to_physical)

    @property
    def spare_ranks(self) -> frozenset[GlobalRank]:
        active = {int(rank) for rank in self.logical_to_physical}
        return frozenset(
            GlobalRank(int(rank))
            for rank in self._inventory.keys()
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
        if p.rank_table is not None:
            for group in p.rank_table:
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
        links: Sequence[Link] | None = None,
    ) -> tuple[Link, ...]:
        """Project links onto ``selected_ranks``, rewriting surviving members and endpoints."""
        source_links = self._links if links is None else links
        return _induced_links_for(
            source_links,
            selected_ranks,
            transfer_channels=self._transfer_channels,
        )


@dataclass(frozen=True)
class Hardware:
    name: str
    dies: tuple[Device, ...]
    links: tuple[Link, ...] = ()
    arch_family: str = "generic"
    hardware_key: str = ""
    ranks_per_node: int = 1
    dies_per_package: int = 1
    sku: str = ""
    assumptions: tuple[tuple[str, str], ...] = ()
    transfer_channels: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = field(
        default=(), compare=False, repr=False
    )
    topology_options: tuple[tuple[str, object], ...] = field(
        default=(), compare=False, repr=False
    )
    source: Mapping[str, object] = field(
        default_factory=dict, compare=False, repr=False
    )
    collective_protocols: tuple[tuple[str, str], ...] = ()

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

    def declared_peak_key(self, dtype: str) -> str | None:
        return dtype if dtype in dict(self.compute_peaks) else None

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
            value = dict(entries).get("node_peak_bw_gbps")
            if value is not None:
                result[str(channel)] = _positive_float(
                    value, f"transfer_channel_node_peak_invalid:{channel}")
        return result

    def channel_node_peak_bw_gbps(self, channel: str) -> float | None:
        """Return the declared root-complex directional ceiling (GB/s)."""
        key = _HOST_CHANNEL_ALIASES.get(str(channel), str(channel))
        return self.node_peak_bw_gbps.get(key)

    def host_root_complex_ceiling_gbps(self, channel: str) -> float | None:
        """Root-complex directional ceiling (GB/s) for Engine contention rows."""
        return self.channel_node_peak_bw_gbps(channel)

    def host_solo_bw_gbps(self, channel: str) -> float | None:
        """Per-die solo endpoint ceiling (GB/s) without idle-die division."""
        key = _HOST_CHANNEL_ALIASES.get(str(channel), str(channel))
        entries = dict(self.transfer_channels).get(key)
        if entries is None:
            return None
        record = dict(entries)
        if "effective_uni_bw_gbps" in record and record["effective_uni_bw_gbps"] is None:
            return None
        limits = [_positive_float(record[k], f"transfer_channel_bw_invalid:{channel}")
                  for k in ("solo_uni_bw_gbps", "solo_effective_uni_bw_gbps")
                  if record.get(k) is not None]
        if any(record.get(k) is not None for k in _LINK_BANDWIDTH_KEYS):
            _, effective, _ = _link_bandwidth(record, channel)
            limits.append(effective / GBPS_TO_BYTES_PER_MS)
        return min(limits, default=None)

    def effective_host_channel_bw_gbps(
        self, channel: str, *, active_ranks_on_node: int | None = None,
    ) -> float | None:
        """Per-rank host channel ceiling; never pre-divides by idle configured dies.

        When ``active_ranks_on_node`` is omitted, returns the solo endpoint
        ceiling bounded by the root-complex ceiling so concurrent Engine flows
        perform actual contention without double-derating solo transfers.
        """
        per_die = self.host_solo_bw_gbps(channel)
        if per_die is None:
            return None
        node_peak = self.channel_node_peak_bw_gbps(channel)
        if node_peak is None:
            return float(per_die)
        if active_ranks_on_node is None:
            return min(float(per_die), float(node_peak))
        active_ranks = max(1, int(active_ranks_on_node))
        return min(float(per_die), float(node_peak) / float(active_ranks))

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
            _links=self.links,
            _transfer_channels=self.transfer_channels,
        )
        if parallel.rank_table is not None:
            positions = {rank: pos for group in parallel.rank_table for pos, rank in enumerate(group)}
            unknown = positions.keys() - placement.active_ranks
            if unknown:
                raise ModelingError(f"rank_table_member_outside_placement:{sorted(unknown)}")
            width = parallel.tp * parallel.pcp
            coordinates = {rank: divmod(index // width, parallel.pp)
                           for index, rank in enumerate(active)}
            for group in parallel.rank_table:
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
        raw_val = dict(self.topology_options).get("physical_ranks_per_node")
        if isinstance(raw_val, (int, float, str)) and not isinstance(raw_val, bool):
            return int(raw_val)
        return int(self.ranks_per_node)

    def to_dict(self) -> dict[str, Any]:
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
                **({"source": deepcopy(dict(self.source))} if self.source else {}),
                **({"collective_protocols": dict(self.collective_protocols)}
                   if self.collective_protocols else {})}


@dataclass(frozen=True)
class FrozenHardwareView:
    """Immutable hardware representation for one evaluation.

    ``_die_payloads`` holds one ``to_dict()`` result per declared device; the
    tuple is built during setup and is the only materialization of the mutable
    ``Device`` mapping in the evaluation.  ``dies`` exposes those same dict
    objects read-only to pricing/topology code that needs a mapping.
    """

    identity: str
    architecture: str
    hardware_key: str
    compute_peaks: Mapping[str, float] | None
    dies: tuple[Mapping[str, Any], ...]
    die_signatures: tuple[str, ...]
    signature: tuple
    homogeneous: bool = True
    per_placement_compute_peaks: Mapping[int, Mapping[str, float]] = field(default_factory=dict)

    @classmethod
    def from_machine(cls, machine: Hardware) -> FrozenHardwareView:
        payloads: list[Mapping[str, Any]] = []
        signatures: list[str] = []
        per_placement_peaks: dict[int, dict[str, float]] = {}
        for die in machine.dies:
            payload = die.to_dict()
            payloads.append(payload)
            signatures.append(_canonical(payload))
            per_placement_peaks[int(die.rank)] = dict(die.compute_peaks)
        identity = str(machine.hardware_key or machine.sku)
        is_homogeneous = machine.homogeneous
        if is_homogeneous and machine.dies:
            peaks: Mapping[str, float] | None = dict(machine.compute_peaks)
            peaks_sig = _canonical(peaks)
        else:
            peaks = None
            peaks_sig = _canonical({
                str(rank): rank_peaks
                for rank, rank_peaks in sorted(per_placement_peaks.items())
            })
        signature = (
            identity, str(machine.arch_family), str(machine.sku),
            tuple(signatures), peaks_sig,
        )
        return cls(identity=identity, architecture=str(machine.arch_family),
                   hardware_key=str(machine.hardware_key or machine.sku),
                   compute_peaks=peaks, dies=tuple(payloads),
                   die_signatures=tuple(signatures), signature=signature,
                   homogeneous=is_homogeneous,
                   per_placement_compute_peaks=per_placement_peaks)

    def payload(self) -> dict[str, Any]:
        """The mapping expected by ``primitive_key`` and topology construction."""
        if self.compute_peaks is not None:
            return {"identity": self.identity,
                    "dies": list(self.dies),
                    "compute_peaks": dict(self.compute_peaks)}
        return {"identity": self.identity,
                "dies": list(self.dies),
                "per_placement_compute_peaks": {
                    str(rank): dict(rank_peaks)
                    for rank, rank_peaks in sorted(self.per_placement_compute_peaks.items())
                }}

    def digest(self) -> str:
        return _digest(self.signature)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()
