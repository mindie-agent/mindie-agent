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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NewType

from .common import ModelingError, UnmodeledCapabilityError
from .compute_arch import ComputeArchSpec, DataPath, canonical_format
from .compute_arch_presets import preset_datapath_parts
from .compute_peak_aliases import matrix_peak
from .device_input import (
    DeviceInput,
    DispatchSyncSpec,
    MemoryAccessSpec,
    StarsSpec,
    SubtileWaveSpec,
)
from .hardware import Device, Link
from .hardware_links import CollectiveBandSpec, validate_protocol_bands

ArchId = NewType("ArchId", str)
DieSpec = Device

GENERIC_ARCH_ID = ArchId("generic")
L0C_TO_UB_OUTPUT_PATH = "l0c_to_ub"
BITS_PER_BYTE = 8
DEFAULT_ELEMENT_BITS = 16
PAIR_ARITY = 2
TILE_3D_ARITY = 3
DAV_2201_FUSED_L1_RESERVE_BYTES = 256


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Verified upstream source file provenance for a modeled mechanism."""

    repository: str
    revision: str
    relative_path: str
    source_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "repository": self.repository,
            "revision": self.revision,
            "relative_path": self.relative_path,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class ComputeArchIdentity:
    """Explicit compute architecture identity bound to its declared spec."""

    arch_id: ArchId
    declared: ComputeArchSpec | None


@dataclass(frozen=True, slots=True)
class StarsQueueSpec:
    """Declared hardware STARS descriptor queue capability on one die."""

    resource: str
    slots_per_die: int
    descriptor_path: DataPath


@dataclass(frozen=True, slots=True)
class RoutePlan:
    """Resolved physical data route between two on-chip or GM buffers."""

    source: str
    destination: str
    path: DataPath
    representation: str = ""
    owner_group: Any = None
    tile: Any = None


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
    stars: StarsQueueSpec | None
    simt_ub_carveout_bytes: int = 0
    subtile_wave: tuple[SubtileWaveSpec, ...] = ()
    dispatch_sync: DispatchSyncSpec | None = None
    hbm_rw_alpha: float = 0.0
    hbm_read_bytes_per_s: float = 0.0
    hbm_write_bytes_per_s: float = 0.0
    memory_access: MemoryAccessSpec | None = None
    buffers: tuple[tuple[str, int], ...] = ()
    compute_peaks: tuple[tuple[str, float], ...] = ()
    compute_peak_aliases: tuple[tuple[str, str], ...] = ()

    @property
    def arch_id(self) -> ArchId:
        return self.compute_arch.arch_id

    @property
    def clock_hz(self) -> float | None:
        declared = self.compute_arch.declared
        return declared.clock_hz if declared is not None else None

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

    def _validate_route_owner(self, path: DataPath, src: str, dst: str, owner_group: Any) -> None:
        cross_core = set(path.reach) == {"aic", "aiv"}
        limit = self.aic_count if path.executor == "aic" else self.aiv_count

        def valid(owner: Any, count: int) -> bool:
            return type(owner) is int and 0 <= owner < count

        if type(owner_group) is int:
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
                pair = tuple(owner_group.get(key) for key in (("aic", "aiv") if named else ("src", "dst")))
            else:
                named = False
                pair = tuple(owner_group) if isinstance(owner_group, (tuple, list)) else ()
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
        producer_mode: str | None = None,
    ) -> None:
        """Validate an M×N accumulator plane. An optional third extent describes the reduction."""
        if len(tile) not in (PAIR_ARITY, TILE_3D_ARITY):
            raise self._route_err("datapath_route_tile_invalid:l0c",
                                  "an accumulator tile requires M, N and optionally K")
        arch = self.compute_arch.declared
        if arch is None or not arch.representation_supports(representation, "accumulator"):
            raise self._route_err(f"datapath_accumulator_unsupported:{representation}",
                                  "Fixpipe requires an accumulator representation")
        if producer_mode is not None:
            operand = canonical_format(producer_mode)
            arch.native_mode("matrix", operand, representation)
            wave = next((w for w in self.subtile_wave if w.native_mode == operand), None)
            if wave is None:
                raise self._route_err(f"datapath_subtile_wave_undeclared:{operand}",
                                      f"no issue geometry for {operand}")
            if wave.issued_shape(tile[0], tile[1], wave.tile_k)[:PAIR_ARITY] != tuple(tile[:PAIR_ARITY]):
                raise self._route_err("datapath_route_tile_invalid:l0c",
                                      "accumulator shape violates the producing wave geometry")

    def _validate_route_tile(
        self, path: DataPath, src: str, dst: str, rep: str, elem_bits: int, tile: Any, producer_mode: str | None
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
        owner_group: Any = None, tile: Any = None, *, producer_mode: str | None = None,
    ) -> RoutePlan:
        """Resolve a physical directed path or raise ``UnmodeledCapabilityError``."""
        rep = str(representation or "").strip().lower()
        declared_arch = self.compute_arch.declared
        registry = ({item.name: item for item in declared_arch.representations}
                    if declared_arch is not None else {})
        elem_bits = DEFAULT_ELEMENT_BITS
        if rep:
            if declared_arch is not None and registry and rep not in registry:
                try:
                    rep = declared_arch.representation(rep).name
                except ModelingError:
                    raise self._route_err(
                        f"datapath_route_representation_unknown:{rep}",
                        f"arch {self.arch_id} does not declare representation {rep!r}",
                    ) from None
            if rep in registry:
                elem_bits = int(registry[rep].bits)
        candidates = [p for p in self.usable_paths if p.source == src and p.target == dst]
        failure = None
        for path in candidates:
            if rep and ((registry and not path.supports(rep, registry))
                        or (not registry and path.representations and rep not in path.representations)):
                continue
            try:
                if owner_group is not None:
                    self._validate_route_owner(path, src, dst, owner_group)
                if tile is not None:
                    self._validate_route_tile(path, src, dst, rep, elem_bits, tile, producer_mode)
            except ModelingError as exc:
                failure = exc
                continue
            return RoutePlan(
                source=src, destination=dst, path=path,
                representation=rep, owner_group=owner_group, tile=tile,
            )
        if failure is not None:
            raise failure
        raise self._route_err(
            f"datapath_route_unsupported:{src}->{dst}",
            f"arch {self.arch_id} does not declare directed route {src}->{dst} (representation={rep or 'any'})",
        )

    def usable_bytes(
        self,
        pool: str,
        owner: Any = None,
        kernel: Any = None,
    ) -> int:
        """Return per-owner capacity after any kernel ABI reservation."""
        del owner
        pool_key = str(pool).strip().lower()
        capacity = dict(self.buffers).get(pool_key)
        if capacity is None:
            raise ModelingError(f"datapath_buffer_pool_undeclared:{pool_key}")
        if isinstance(kernel, Mapping):
            def _flag(key: str) -> Any:
                return kernel.get(key)
            abi = str(kernel.get("abi") or kernel.get("mode") or "").lower()
        else:
            def _flag(key: str) -> Any:
                return getattr(kernel, key, False)
            abi = (kernel if isinstance(kernel, str) else
                   str(getattr(kernel, "abi", "") or getattr(kernel, "name", ""))).lower()
        reserve = 0
        if pool_key == "ub" and (kernel is True or _flag("simt") or "simt" in abi):
            reserve = self.simt_ub_carveout_bytes
        elif (pool_key == "l1" and self.arch_id == "npu_arch_2201"
              and (_flag("fused") or "fused" in abi)):
            reserve = DAV_2201_FUSED_L1_RESERVE_BYTES
        return max(0, int(capacity) - reserve)

    @property
    def stars_spec(self) -> StarsSpec | None:
        """Return declared ``StarsSpec`` from ``dispatch_sync`` if present."""
        return None if self.dispatch_sync is None else self.dispatch_sync.stars

    @property
    def signature(self) -> tuple:
        """Hashable structural capability identity for cache keys."""
        return self._signature(self.ub_peer_edges)

    def _signature(self, peer_connectivity: tuple) -> tuple:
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
            (None if self.stars is None else (
                self.stars.resource, self.stars.slots_per_die,
                self.stars.descriptor_path.name)),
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


def _arch_identity(spec: ComputeArchSpec) -> ComputeArchIdentity:
    declared = spec if spec.declared else None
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


def _stars_queue(die: Device, usable_paths: tuple[DataPath, ...]) -> StarsQueueSpec | None:
    queues = dict(die.store_queues)
    raw = queues.get("stars_descriptor_queue")
    if not raw:
        return None
    mapping = dict(raw)
    slots = int(mapping.get("slots_per_die", 0))
    if slots < 1:
        return None
    descriptor = next((p for p in usable_paths if p.sync == "event"), None)
    if descriptor is None:
        return None
    return StarsQueueSpec(
        resource=str(mapping.get("resource", "stars_descriptor_queue")),
        slots_per_die=slots,
        descriptor_path=descriptor,
    )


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
    hbm_rate = float(dict(die.rates).get("hbm", 0.0) or 0.0)
    hbm_read = float(die.hbm_read_bytes_per_s) if die.hbm_read_bytes_per_s is not None else hbm_rate
    hbm_write = float(die.hbm_write_bytes_per_s) if die.hbm_write_bytes_per_s is not None else hbm_rate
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
    )


def device_input_for_die(
    die: Device,
    /,
    *,
    links: Sequence[Link] = (),
    transfer_channels: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
    provenance: Mapping[str, object] | None = None,
) -> DeviceInput:
    """Build a typed ``DeviceInput`` normalized view for one physical die."""
    edges = ub_peer_edges_for_rank(die.rank, links, transfer_channels)
    datapath = datapath_for_die(die, ub_peer_edges=edges)
    entries: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = (
        tuple((str(k), tuple(sorted(dict(v).items()))) for k, v in transfer_channels.items())
        if isinstance(transfer_channels, Mapping)
        else tuple((str(k), tuple(v)) for k, v in transfer_channels)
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
        provenance=tuple(sorted((str(k), v) for k, v in dict(provenance or {}).items())),
    )


def ub_peer_edges_for_rank(
    rank: int,
    links: Sequence[Link] = (),
    transfer_channels: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
) -> tuple[tuple[int, int], ...]:
    """Derive sorted directed UB direct-mesh peer edges ``(rank, peer)`` from ``links``."""
    if not links:
        return ()
    target = int(rank)
    channels: dict[str, Any] = dict(transfer_channels)
    edges: set[tuple[int, int]] = set()
    for link in links:
        if target not in link.members:
            continue
        chan_low = str(link.channel).lower()
        raw_record = channels.get(link.channel, ())
        record: dict[str, Any] = dict(raw_record) if raw_record else {}
        protocol = str(link.protocol or record.get("protocol") or "").strip().upper()
        if link.scope in {"cross_node", "host"} or record.get("scope") in {"cross_node", "host"}:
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


def _arch_capability_key(spec: ComputeArchSpec) -> tuple:
    return (
        spec.preset, spec.clock_hz,
        tuple(
            (s.name, s.unit, s.owner_axis, s.per_owner_rate, s.scale_with,
             s.resource, s.clock_hz, s.cycles_per_unit)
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
) -> tuple:
    connectivity = _ub_relative_connectivity(rank, spec.ub_peer_edges, stage_ranks)
    return spec._signature(connectivity)


def datapath_for_devices(
    devices: Sequence[Device],
    /,
    *,
    links: Sequence[Link] = (),
    transfer_channels: Mapping[str, Any] | Sequence[tuple[str, Any]] = (),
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
