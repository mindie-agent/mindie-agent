# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit hardware datapath and ISA capability view derived from ComputeArchSpec.

[Role] Derive immutable per-die datapath capabilities, AIC/AIV owner pairing,
  usable local data routes, SIMT UB carveout, sub-tile waves, STARS dispatch
  sync, directional HBM bus specs and upstream source citations strictly from
  declared ``ComputeArchSpec`` and ``Device`` records.
[Invariants] Zero SKU-name, ``arch_family``, ``compute_peaks`` or
  ``service_modes`` capability sniffing. Direct routes come from the
  declared architecture and its registered local copy paths;
  missing physical routes raise ``UnmodeledCapabilityError``. Representative
  multi-die stages require homogeneous ``compute_arch`` and datapath signatures.
[Timeouts & Locks] Pure metadata derivation over finite device tuples; no I/O
  or locks.
[Side-Effect Policy] Returns new frozen records; never mutates input devices.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import NewType, TypeAlias

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .common import ModelingError, UnmodeledCapabilityError
from .compute_arch import ComputeArchSpec, DataPath
from .compute_arch_presets import preset_datapath_parts
from .compute_peak_aliases import canonical_format, matrix_peak
from .device_input import (
    DispatchSyncSpec,
    MemoryAccessSpec,
    StarsSpec,
    SubtileWaveSpec,
    TransferChannels,
)
from .hardware import ChannelRecords, Device, transfer_channel_records
from .hardware_links import CollectiveBandSpec, Link, validate_protocol_bands
from .invocation import InvocationTiming
from .json_wire import JsonObject, JsonValue

ArchId = NewType("ArchId", str)
DieSpec = Device
OwnerSelection: TypeAlias = int | tuple[int, ...] | list[int] | Mapping[str, int]
TileSelection: TypeAlias = int | tuple[int, ...] | list[int]

GENERIC_ARCH_ID = ArchId("generic")
L0C_TO_UB_OUTPUT_PATH = "l0c_to_ub"
BITS_PER_BYTE = 8
DEFAULT_ELEMENT_BITS = 16
PAIR_ARITY = 2
TILE_3D_ARITY = 3
DAV_2201_FUSED_L1_RESERVE_BYTES = 256


@dataclass(frozen=True, slots=True)
class SourceRef:
    """An upstream source reference. Governed operator pins require a revision and digest."""

    repository: str
    revision: str
    relative_path: str
    source_sha256: str

    def to_declaration(self, name: str) -> DeclarationSource:
        return DeclarationSource(
            name=name, repository=self.repository, revision=self.revision,
            path=self.relative_path, sha256=self.source_sha256,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "repository": self.repository,
            "revision": self.revision,
            "relative_path": self.relative_path,
            "source_sha256": self.source_sha256,
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "relative_path": encode(self.relative_path),
            "repository": encode(self.repository),
            "revision": encode(self.revision),
            "source_sha256": encode(self.source_sha256),
        }


@dataclass(frozen=True, slots=True)
class ComputeArchIdentity:
    """Explicit compute architecture identity bound to its declared spec."""

    arch_id: ArchId
    declared: Slot[ComputeArchSpec]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"arch_id": encode(self.arch_id), "declared": encode(self.declared)}


@dataclass(frozen=True, slots=True)
class StarsQueueSpec:
    """Declared hardware STARS descriptor queue capability on one die."""

    resource: str
    slots_per_die: int
    descriptor_path: DataPath

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "descriptor_path": encode(self.descriptor_path),
            "resource": encode(self.resource),
            "slots_per_die": encode(self.slots_per_die),
        }


@dataclass(frozen=True, slots=True)
class RoutePlan:
    """Resolved physical data route between two on-chip or GM buffers."""

    source: str
    destination: str
    path: DataPath
    representation: str = ""
    owner_group: Slot[OwnerSelection] = EMPTY_SLOT
    tile: Slot[TileSelection] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class KernelBufferUse:
    simt: bool = False
    fused: bool = False


@dataclass(frozen=True, slots=True)
class DatapathCapabilitySpec:
    """Immutable per-die hardware datapath and owner-pairing capability view."""

    compute_arch: ComputeArchIdentity
    aic_count: int
    aiv_count: int
    aic_aiv_pairs: tuple[tuple[int, tuple[int, ...]], ...]
    usable_paths: tuple[DataPath, ...]
    matrix_output_paths: frozenset[str]
    ub_peer_edges: tuple[tuple[int, int], ...]
    stars: Slot[StarsQueueSpec] = EMPTY_SLOT
    simt_ub_carveout_bytes: int = 0
    subtile_wave: tuple[SubtileWaveSpec, ...] = ()
    dispatch_sync: Slot[DispatchSyncSpec] = EMPTY_SLOT
    hbm_rw_alpha: float = 0.0
    hbm_read_bytes_per_s: Slot[float] = EMPTY_SLOT
    hbm_write_bytes_per_s: Slot[float] = EMPTY_SLOT
    memory_access: Slot[MemoryAccessSpec] = EMPTY_SLOT
    buffers: tuple[tuple[str, int], ...] = ()
    compute_peaks: tuple[tuple[str, float], ...] = ()
    compute_peak_aliases: tuple[tuple[str, str], ...] = ()
    sku: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_aiv_pairs": encode(self.aic_aiv_pairs),
            "aic_count": encode(self.aic_count),
            "aiv_count": encode(self.aiv_count),
            "buffers": encode(self.buffers),
            "compute_arch": encode(self.compute_arch),
            "compute_peak_aliases": encode(self.compute_peak_aliases),
            "compute_peaks": encode(self.compute_peaks),
            "dispatch_sync": encode(self.dispatch_sync),
            "hbm_read_bytes_per_s": encode(self.hbm_read_bytes_per_s),
            "hbm_rw_alpha": encode(self.hbm_rw_alpha),
            "hbm_write_bytes_per_s": encode(self.hbm_write_bytes_per_s),
            "matrix_output_paths": encode(self.matrix_output_paths),
            "memory_access": encode(self.memory_access),
            "simt_ub_carveout_bytes": encode(self.simt_ub_carveout_bytes),
            "sku": encode(self.sku),
            "stars": encode(self.stars),
            "subtile_wave": encode(self.subtile_wave),
            "ub_peer_edges": encode(self.ub_peer_edges),
            "usable_paths": encode(self.usable_paths),
        }

    @property
    def arch_id(self) -> ArchId:
        return self.compute_arch.arch_id

    @property
    def clock_hz(self) -> Slot[float]:
        declared = self.compute_arch.declared
        return declared.value.clock_hz if declared.present else EMPTY_SLOT

    def require_clock_hz(self) -> float:
        clock = self.clock_hz
        if not clock.present:
            raise ModelingError(f"datapath_clock_undeclared:{self.arch_id}")
        return clock.value

    def require_hbm_read_bytes_per_s(self) -> float:
        if not self.hbm_read_bytes_per_s.present:
            raise ModelingError(f"datapath_hbm_read_undeclared:{self.arch_id}")
        return self.hbm_read_bytes_per_s.value

    def require_hbm_write_bytes_per_s(self) -> float:
        if not self.hbm_write_bytes_per_s.present:
            raise ModelingError(f"datapath_hbm_write_undeclared:{self.arch_id}")
        return self.hbm_write_bytes_per_s.value

    def cube_peak(self, dtype: str) -> float:
        """Return the declared matrix peak (FLOP/s) for ``dtype`` without profile guessing."""
        return matrix_peak(dtype, self.compute_peaks, self.compute_peak_aliases,
                           self.compute_arch.declared, require_native=True)

    @property
    def supported_output_paths(self) -> tuple[str, ...]:
        """Sorted projection of declared supported matrix output paths."""
        return tuple(sorted(self.matrix_output_paths))

    def has_path(self, source: str, destination: str, /) -> bool:
        """True iff a directional route ``source -> destination`` is declared."""
        return any(
            path.source == source and path.target == destination
            for path in self.usable_paths
        )

    @property
    def has_l0c_to_ub(self) -> bool:
        return self.has_path("l0c", "ub")

    @property
    def has_ub_to_l1(self) -> bool:
        return self.has_path("ub", "l1")

    def _route_err(self, code: str, message: str) -> UnmodeledCapabilityError:
        return UnmodeledCapabilityError(
            capability="datapath_route", entry="DatapathCapabilitySpec.route",
            code=code, message=message,
        )

    def _validate_route_owner(self, path: DataPath, src: str, dst: str, owner_group: OwnerSelection) -> None:
        cross_core = set(path.reach) == {"aic", "aiv"}
        limit = self.aic_count if path.executor == "aic" else self.aiv_count

        def valid(owner: int, count: int) -> bool:
            return type(owner) is int and 0 <= owner < count

        if isinstance(owner_group, int):
            if valid(owner_group, limit) and (
                not cross_core or any(
                    valid(aic, self.aic_count) and valid(aiv, self.aiv_count)
                    and owner_group == (aic if path.executor == "aic" else aiv)
                    for aic, aivs in self.aic_aiv_pairs for aiv in aivs
                )
            ):
                return
        else:
            if isinstance(owner_group, Mapping):
                named = "aic" in owner_group or "aiv" in owner_group
                keys = ("aic", "aiv") if named else ("src", "dst")
                pair = tuple(owner_group[key] for key in keys if key in owner_group)
                if len(pair) != PAIR_ARITY:
                    raise self._route_err(f"datapath_route_owner_invalid:{src}->{dst}",
                                          "named routes require two integer owners")
            else:
                named = False
                pair = tuple(owner_group)
            if cross_core:
                if len(pair) != PAIR_ARITY or any(type(owner) is not int for owner in pair):
                    raise self._route_err(f"datapath_route_owner_invalid:{src}->{dst}",
                                          "cross-core paths require two integer owners")
                aic, aiv = pair[::-1] if src == "ub" and not named else pair
                if (valid(aic, self.aic_count) and valid(aiv, self.aiv_count)
                        and any(aic == core and aiv in lanes for core, lanes in self.aic_aiv_pairs)):
                    return
            elif (pair and all(valid(owner, limit) for owner in pair)
                  and (src != dst or len(set(pair)) == 1)):
                return
        raise self._route_err(
            f"datapath_route_owner_unreachable:{src}->{dst}:{owner_group}",
            f"owner {owner_group!r} cannot reach {src}->{dst} on {self.arch_id}",
        )

    def validate_fixpipe_accumulator(
        self,
        tile: Sequence[int],
        representation: str,
        *,
        producer_mode: Slot[str] = EMPTY_SLOT,
    ) -> None:
        """Validate an M×N accumulator plane. An optional third extent describes the reduction."""
        if len(tile) not in (PAIR_ARITY, TILE_3D_ARITY):
            raise self._route_err("datapath_route_tile_invalid:l0c",
                                  "an accumulator tile requires M, N and optionally K")
        arch = self.compute_arch.declared
        if not arch.present or not arch.value.representation_supports(representation, "accumulator"):
            raise self._route_err(f"datapath_accumulator_unsupported:{representation}",
                                  "Fixpipe requires an accumulator representation")
        if producer_mode.present:
            operand = canonical_format(producer_mode.value)
            arch.value.native_mode("matrix", operand, Slot.of(representation))
            wave = next((w for w in self.subtile_wave if w.native_mode == operand), None)
            if wave is None:
                raise self._route_err(f"datapath_subtile_wave_undeclared:{operand}",
                                      f"no issue geometry for {operand}")
            if wave.issued_shape(tile[0], tile[1], wave.tile_k)[:PAIR_ARITY] != tuple(tile[:PAIR_ARITY]):
                raise self._route_err("datapath_route_tile_invalid:l0c",
                                      "accumulator shape violates the producing wave geometry")

    def _validate_route_tile(
        self, path: DataPath, src: str, dst: str, rep: str, elem_bits: int, tile: TileSelection, producer_mode: Slot[str]
    ) -> None:
        align = max(1, int(path.alignment_bytes or 1))
        if isinstance(tile, int) and not isinstance(tile, bool):
            if tile <= 0 or tile % align != 0:
                raise self._route_err(
                    f"datapath_route_tile_invalid:{src}->{dst}:{tile}",
                    f"tile bytes {tile} must be positive multiple of {align}",
                )
            tile_bytes = tile
        elif isinstance(tile, (tuple, list)) and tile:
            if any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in tile):
                raise self._route_err(
                    f"datapath_route_tile_invalid:{src}->{dst}",
                    f"tile dimensions {tile!r} must be positive integers",
                )
            if src == "l0c" or dst == "l0c":
                self.validate_fixpipe_accumulator(tile, rep, producer_mode=producer_mode)
                tile = tile[:PAIR_ARITY]
            elems = 1
            for dim in tile:
                elems *= dim
            total_bits = elems * elem_bits
            if total_bits % BITS_PER_BYTE != 0 or (total_bits // BITS_PER_BYTE) % align != 0:
                raise self._route_err(
                    f"datapath_route_tile_invalid:{src}->{dst}:{tuple(tile)}",
                    f"tile {tuple(tile)} ({total_bits} bits) violates {align}B alignment",
                )
            tile_bytes = total_bits // BITS_PER_BYTE
        else:
            raise self._route_err(f"datapath_route_tile_invalid:{src}->{dst}", f"unsupported tile {tile!r}")
        buffers = dict(self.buffers)
        for buf_name in (src, dst):
            if buf_name in buffers and tile_bytes > self.usable_bytes(buf_name):
                raise self._route_err(
                    f"datapath_route_tile_exceeds_buffer:{buf_name}:{tile_bytes}",
                    f"tile {tile_bytes}B exceeds usable {buf_name} capacity",
                )

    def route(
        self, src: str, dst: str, representation: str = "",
        owner_group: Slot[OwnerSelection] = EMPTY_SLOT,
        tile: Slot[TileSelection] = EMPTY_SLOT,
        *, producer_mode: Slot[str] = EMPTY_SLOT,
    ) -> RoutePlan:
        """Resolve a physical directed path or raise ``UnmodeledCapabilityError``."""
        rep = str(representation or "").strip().lower()
        declared_arch = self.compute_arch.declared
        registry = ({item.name: item for item in declared_arch.value.representations}
                    if declared_arch.present else {})
        elem_bits = DEFAULT_ELEMENT_BITS
        if rep:
            if declared_arch.present and registry and rep not in registry:
                try:
                    rep = declared_arch.value.representation(rep).name
                except ModelingError:
                    raise self._route_err(
                        f"datapath_route_representation_unknown:{rep}",
                        f"arch {self.arch_id} does not declare representation {rep!r}",
                    ) from None
            if rep in registry:
                elem_bits = int(registry[rep].bits)
        candidates = [p for p in self.usable_paths if p.source == src and p.target == dst]
        failure: Slot[ModelingError] = EMPTY_SLOT
        for path in candidates:
            if rep and ((registry and not path.supports(rep, registry))
                        or (not registry and path.representations and rep not in path.representations)):
                continue
            try:
                if owner_group.present:
                    self._validate_route_owner(path, src, dst, owner_group.value)
                if tile.present:
                    self._validate_route_tile(path, src, dst, rep, elem_bits, tile.value, producer_mode)
            except ModelingError as exc:
                failure = Slot.of(exc)
                continue
            return RoutePlan(
                source=src, destination=dst, path=path,
                representation=rep, owner_group=owner_group, tile=tile,
            )
        if failure.present:
            raise failure.value
        raise self._route_err(
            f"datapath_route_unsupported:{src}->{dst}",
            f"arch {self.arch_id} does not declare directed route {src}->{dst} (representation={rep or 'any'})",
        )

    def usable_bytes(self, pool: str, *, kernel: KernelBufferUse = KernelBufferUse()) -> int:
        """Return per-owner capacity after any kernel ABI reservation."""
        pool_key = pool.strip().lower()
        buffers = dict(self.buffers)
        if pool_key not in buffers:
            raise ModelingError(f"datapath_buffer_pool_undeclared:{pool_key}")
        reserve = 0
        if pool_key == "ub" and kernel.simt:
            reserve = self.simt_ub_carveout_bytes
        elif pool_key == "l1" and self.arch_id == "npu_arch_2201" and kernel.fused:
            reserve = DAV_2201_FUSED_L1_RESERVE_BYTES
        return max(0, buffers[pool_key] - reserve)

    @property
    def stars_spec(self) -> Slot[StarsSpec]:
        """Return declared STARS synchronization settings when present."""
        return Slot.of(self.dispatch_sync.value.stars) if self.dispatch_sync.present else EMPTY_SLOT

    @property
    def signature(self) -> tuple[Hashable, ...]:
        """Hashable structural capability identity for cache keys."""
        return self._signature(self.ub_peer_edges)

    def _signature(self, peer_connectivity: tuple[Hashable, ...]) -> tuple[Hashable, ...]:
        return (
            self.compute_arch.arch_id,
            self.clock_hz,
            self.aic_count,
            self.aiv_count,
            self.aic_aiv_pairs,
            tuple((p.name, p.source, p.target, p.unit, p.executor, p.sync, p.alignment_bytes,
                   p.roles, p.representations, p.reach, p.buffer) for p in self.usable_paths),
            tuple(sorted(self.matrix_output_paths)),
            peer_connectivity,
            tuple((stars.resource, stars.slots_per_die, stars.descriptor_path.name)
                  for stars in self.stars.entries),
            self.simt_ub_carveout_bytes,
            self.subtile_wave,
            self.dispatch_sync,
            self.hbm_rw_alpha,
            self.hbm_read_bytes_per_s,
            self.hbm_write_bytes_per_s,
            self.memory_access,
            self.buffers,
            self.compute_peaks,
            self.compute_peak_aliases,
        )


@dataclass(frozen=True, slots=True)
class DeviceInput:
    """Normalized typed device capability and supply summary."""

    compute_arch: ComputeArchSpec
    datapath: DatapathCapabilitySpec
    kernel_invocations: tuple[tuple[str, InvocationTiming], ...]
    transfer_channels: TransferChannels
    rates: tuple[tuple[str, float], ...] = ()
    units: tuple[tuple[str, int], ...] = ()
    buffers: tuple[tuple[str, int], ...] = ()
    peaks: tuple[tuple[str, float], ...] = ()
    provenance: tuple[tuple[str, JsonValue], ...] = ()


def _arch_identity(spec: ComputeArchSpec) -> ComputeArchIdentity:
    declared = Slot.of(spec) if spec.declared else EMPTY_SLOT
    arch_id = ArchId(spec.preset) if spec.preset else GENERIC_ARCH_ID
    return ComputeArchIdentity(arch_id=arch_id, declared=declared)


def _aiv_count(die: Device) -> int:
    resource_units = dict(die.resource_units)
    if "vector" in resource_units:
        return int(resource_units["vector"])
    if "vector" in dict(die.rates):
        return int(die.compute_units)
    return 0


def _aic_aiv_pairs(aic_count: int, aiv_count: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    if aic_count < 1 or aiv_count < 1 or aiv_count % aic_count != 0:
        return ()
    ratio = aiv_count // aic_count
    return tuple(
        (aic, tuple(range(aic * ratio, (aic + 1) * ratio)))
        for aic in range(aic_count)
    )


def _matrix_output_paths(die: Device, usable_paths: tuple[DataPath, ...]) -> frozenset[str]:
    declared = frozenset(die.physical_mechanisms.matrix.supported_output_paths)
    has_l0c_ub = any(p.source == "l0c" and p.target == "ub" for p in usable_paths)
    if L0C_TO_UB_OUTPUT_PATH in declared and not has_l0c_ub:
        return declared - {L0C_TO_UB_OUTPUT_PATH}
    return declared


def _stars_queue(die: Device, usable_paths: tuple[DataPath, ...]) -> Slot[StarsQueueSpec]:
    queues = dict(die.store_queues)
    raw = queues.get("stars_descriptor_queue")
    if not raw:
        return EMPTY_SLOT
    mapping = dict(raw)
    if "slots_per_die" not in mapping:
        return EMPTY_SLOT
    slots = int(mapping["slots_per_die"])
    if slots < 1:
        return EMPTY_SLOT
    descriptor = next((p for p in usable_paths if p.sync == "event"), None)
    if descriptor is None:
        return EMPTY_SLOT
    return Slot.of(StarsQueueSpec(
        resource=str(mapping.get("resource", "stars_descriptor_queue")),
        slots_per_die=slots,
        descriptor_path=descriptor,
    ))


def datapath_for_die(
    die: Device,
    /,
    *,
    ub_peer_edges: tuple[tuple[int, int], ...] = (),
) -> DatapathCapabilitySpec:
    """Derive immutable datapath capabilities strictly from ``die.compute_arch`` and ``die``."""
    spec = die.compute_arch
    identity = _arch_identity(spec)
    aic_count = int(die.compute_units)
    aiv_count = _aiv_count(die)
    local_paths, waves = preset_datapath_parts(spec.preset, die.subtile_wave)
    usable_paths = (*spec.paths, *local_paths)
    rates = dict(die.rates)
    hbm_rate = Slot.of(rates["hbm"]) if "hbm" in rates else EMPTY_SLOT
    hbm_read = die.hbm_read_bytes_per_s if die.hbm_read_bytes_per_s.present else hbm_rate
    hbm_write = die.hbm_write_bytes_per_s if die.hbm_write_bytes_per_s.present else hbm_rate
    return DatapathCapabilitySpec(
        compute_arch=identity,
        aic_count=aic_count,
        aiv_count=aiv_count,
        aic_aiv_pairs=_aic_aiv_pairs(aic_count, aiv_count),
        usable_paths=usable_paths,
        matrix_output_paths=_matrix_output_paths(die, usable_paths),
        ub_peer_edges=tuple(ub_peer_edges),
        stars=_stars_queue(die, usable_paths),
        simt_ub_carveout_bytes=int(die.simt_ub_carveout_bytes),
        subtile_wave=waves,
        dispatch_sync=die.dispatch_sync,
        hbm_rw_alpha=float(die.hbm_rw_alpha),
        hbm_read_bytes_per_s=hbm_read,
        hbm_write_bytes_per_s=hbm_write,
        memory_access=die.memory_access,
        buffers=tuple(die.buffers),
        compute_peaks=tuple((str(k), float(v)) for k, v in die.compute_peaks),
        compute_peak_aliases=tuple((str(k), str(v)) for k, v in die.compute_peak_aliases),
        sku=die.sku,
    )


def device_input_for_die(
    die: Device,
    /,
    *,
    links: Sequence[Link] = (),
    transfer_channels: ChannelRecords = (),
    provenance: Mapping[str, JsonValue] | tuple[()] = (),
) -> DeviceInput:
    """Build a typed ``DeviceInput`` normalized view for one physical die."""
    edges = ub_peer_edges_for_rank(die.rank, links, transfer_channels)
    datapath = datapath_for_die(die, ub_peer_edges=edges)
    entries = tuple(
        (name, tuple(sorted(record.items())))
        for name, record in transfer_channel_records(transfer_channels).items()
    )
    return DeviceInput(
        compute_arch=die.compute_arch,
        datapath=datapath,
        kernel_invocations=tuple(die.kernel_invocations),
        transfer_channels=entries,
        rates=tuple(die.rates),
        units=tuple(die.resource_units),
        buffers=tuple(die.buffers),
        peaks=tuple(die.compute_peaks),
        provenance=tuple(sorted((str(k), v) for k, v in dict(provenance).items())),
    )


def ub_peer_edges_for_rank(
    rank: int,
    links: Sequence[Link] = (),
    transfer_channels: ChannelRecords = (),
) -> tuple[tuple[int, int], ...]:
    """Derive sorted directed UB direct-mesh peer edges ``(rank, peer)`` from ``links``."""
    if not links:
        return ()
    target = int(rank)
    channels = transfer_channel_records(transfer_channels)
    edges: set[tuple[int, int]] = set()
    for link in links:
        if target not in link.members:
            continue
        chan_low = str(link.channel).lower()
        record = channels.get(link.channel, {})
        declared_protocol = record.get("protocol")
        protocol = (link.protocol or (declared_protocol if isinstance(declared_protocol, str) else "")).strip().upper()
        scope = record.get("scope")
        if ((link.scope.present and link.scope.value in {"cross_node", "host"})
                or (isinstance(scope, str) and scope in {"cross_node", "host"})):
            continue
        direct = (protocol == "UB" or protocol.startswith("UB_DIRECT")) if protocol else (
            chan_low in {"ub", "ub_mesh"} or chan_low.startswith("ub_direct"))
        if not direct:
            continue
        for member in link.members:
            peer = int(member)
            if peer != target:
                edges.add((target, peer))
    return tuple(sorted(edges))


def _arch_capability_key(spec: ComputeArchSpec) -> tuple[Hashable, ...]:
    return (
        spec.preset, spec.clock_hz.entries,
        tuple(
            (s.name, s.unit, s.owner_axis, s.per_owner_rate, s.scale_with.entries,
             s.resource.entries, s.clock_hz.entries, s.cycles_per_unit.entries)
            for s in spec.instruction_services
        ),
        tuple((r.name, r.bits, r.roles, r.alignment_bytes) for r in spec.representations),
        tuple((m.name, m.kind, m.operands, m.unit, m.accumulators, m.implementations)
              for m in spec.native_modes),
        tuple((c.source, c.target, c.implementation, c.lossless) for c in spec.casts),
        tuple((p.name, p.source, p.target, p.roles, p.unit, p.executor, p.reach,
               p.buffer, p.sync, p.alignment_bytes, p.representations)
              for p in spec.paths),
    )


def _ub_relative_connectivity(
    rank: int,
    edges: tuple[tuple[int, int], ...],
    stage_ranks: frozenset[int],
) -> tuple[int, int]:
    in_stage = sum(1 for src, dst in edges if src == rank and dst in stage_ranks)
    out_stage = sum(1 for src, dst in edges if src == rank and dst not in stage_ranks)
    return (in_stage, out_stage)


def _homogeneity_key(
    spec: DatapathCapabilitySpec,
    rank: int,
    stage_ranks: frozenset[int],
) -> tuple[Hashable, ...]:
    connectivity = _ub_relative_connectivity(rank, spec.ub_peer_edges, stage_ranks)
    return spec._signature(connectivity)


def datapath_for_devices(
    devices: Sequence[Device],
    /,
    *,
    links: Sequence[Link] = (),
    transfer_channels: ChannelRecords = (),
) -> tuple[ComputeArchSpec, DatapathCapabilitySpec]:
    """Validate homogeneous ``compute_arch``, owner counts, and datapath across stage dies."""
    dies = tuple(devices)
    if not dies:
        raise ModelingError("stage_devices_empty")
    stage_ranks = frozenset(int(d.rank) for d in dies)
    first_arch = dies[0].compute_arch
    first_key = _arch_capability_key(first_arch)
    first_edges = ub_peer_edges_for_rank(dies[0].rank, links, transfer_channels)
    first_datapath = datapath_for_die(dies[0], ub_peer_edges=first_edges)
    first_dp_key = _homogeneity_key(first_datapath, int(dies[0].rank), stage_ranks)
    for die in dies[1:]:
        if _arch_capability_key(die.compute_arch) != first_key:
            raise ModelingError(
                "stage_devices_heterogeneous_compute_arch:"
                f"{first_arch.preset}:{die.compute_arch.preset}"
            )
        other_edges = ub_peer_edges_for_rank(die.rank, links, transfer_channels)
        other_datapath = datapath_for_die(die, ub_peer_edges=other_edges)
        if _homogeneity_key(other_datapath, int(die.rank), stage_ranks) != first_dp_key:
            raise ModelingError(
                "stage_devices_heterogeneous_datapath:"
                f"{first_datapath.arch_id}:{other_datapath.arch_id}"
            )
    return first_arch, first_datapath


__all__ = [
    "ArchId",
    "CollectiveBandSpec",
    "ComputeArchIdentity",
    "DatapathCapabilitySpec",
    "DeviceInput",
    "DieSpec",
    "DispatchSyncSpec",
    "GENERIC_ARCH_ID",
    "KernelBufferUse",
    "MemoryAccessSpec",
    "RoutePlan",
    "SourceRef",
    "StarsQueueSpec",
    "StarsSpec",
    "SubtileWaveSpec",
    "datapath_for_devices",
    "datapath_for_die",
    "device_input_for_die",
    "ub_peer_edges_for_rank",
    "validate_protocol_bands",
]
