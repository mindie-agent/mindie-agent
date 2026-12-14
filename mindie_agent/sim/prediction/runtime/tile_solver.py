# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact on-chip SRAM / L2 peak-liveness TileSolver with algorithm fallback ladder.

[Role] Solve ``(algorithm, tile_shape, depth, owner_partition)`` from source-
  declared tiling candidates against physical UB, L1, L0A/B/C and per-die L2
  capacities, SIMT UB carveouts, compatible buffer aliasing, N-stream L2 knees,
  stream core-control wave quantization, and legal sub-tile instruction blocks.
[Invariants] Peak liveness ``P_{u,p} = max_t sum_{live at t} align(bytes, g_p)``
  charges compatible alias groups once per instant. Shared L2 enforces
  ``buffer_units.l2 == 1``. Issued small-M FLOPs pad only to legal instruction
  blocks without empirical ``subtile_eff`` divisors; logical FLOPs stay exact.
  Infeasible candidates advance strictly along the declared fallback ladder
  (``resident_1pass -> online_reduce -> chunk_recurrence -> row_split_2pass``)
  and surface structured pool/owner/required/available diagnostics if none fits.
[Timeouts & Locks] Finite sweep over candidate intervals; no I/O or locks.
[Side-Effect Policy] Pure functional solver; never mutates inputs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, TypedDict, Unpack, runtime_checkable

from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    KernelBufferUse,
    datapath_for_die,
)
from mindie_agent.sim.schema.device_input import SubtileWaveSpec as HardwareSubtileWaveSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import WireEncoder

_TileOp: TypeAlias = LogicalOpNode | PhysicalKernelOp

_EmptyPoolMap: Mapping[str, int] = MappingProxyType({})
_PoolEntries = Mapping[str, int] | Sequence[tuple[str, int]]


@runtime_checkable
class _BufferCapacities(Protocol):
    @property
    def buffers(self) -> _PoolEntries: ...


@runtime_checkable
class _PoolCapacities(Protocol):
    @property
    def pool_capacities(self) -> Mapping[str, float] | Sequence[tuple[str, float]]: ...


@runtime_checkable
class _DatapathView(Protocol):
    @property
    def datapath(self) -> DatapathCapabilitySpec: ...


@runtime_checkable
class _BufferUnits(Protocol):
    @property
    def buffer_units(self) -> _PoolEntries: ...


@runtime_checkable
class _ComputeUnits(Protocol):
    @property
    def compute_units(self) -> int: ...


@runtime_checkable
class _CoreCount(Protocol):
    @property
    def core_count(self) -> int: ...


@runtime_checkable
class _ResourceUnits(Protocol):
    @property
    def resource_units(self) -> _PoolEntries: ...


@runtime_checkable
class _SimtCarveout(Protocol):
    @property
    def simt_ub_carveout_bytes(self) -> int: ...


@runtime_checkable
class _StreamLimits(Protocol):
    @property
    def aic_limit(self) -> int: ...
    @property
    def aiv_limit(self) -> int: ...


@runtime_checkable
class _PairedOwners(Protocol):
    def paired_owners(self, datapath: DatapathCapabilitySpec) -> tuple[tuple[int, tuple[int, ...]], ...]: ...


@runtime_checkable
class _StreamPartition(Protocol):
    @property
    def stream_owners(self) -> _StreamLimits: ...


_TileHardware = Device | DatapathCapabilitySpec | _BufferCapacities | _PoolCapacities
_ProblemGeometry = tuple[int, int, int, tuple[int, ...], str]


class _BufferCheckOptions(TypedDict, total=False):
    l2_granule_bytes: int

AlgorithmKind = Literal[
    "resident_1pass",
    "online_reduce",
    "chunk_recurrence",
    "row_split_2pass",
]
ALGORITHM_LADDER_RANK: Mapping[str, int] = MappingProxyType({
    "resident_1pass": 0,
    "online_reduce": 1,
    "chunk_recurrence": 2,
    "row_split_2pass": 3,
})
DEFAULT_POOL_GRANULE_BYTES = 32
DEFAULT_INST_BLOCK_DIM = 16
DEFAULT_L2_GRANULE_BYTES = 128
AIV_UPCAST_BYTES_PER_ELEM = 4
CHECKED_POOLS = ("ub", "l1", "l0a", "l0b", "l0c", "l2", "bt", "fb", "ssbuffer")
_POOL_ALIASES = MappingProxyType({"bias_table": "bt", "fixpipe_buffer": "fb"})
_FIXPIPE_BUFFER_ALIGNMENT_BYTES = 64
AIC_POOLS = frozenset({"l1", "l0a", "l0b", "l0c", "bt", "fb", *_POOL_ALIASES})
AIV_POOLS = frozenset({"ub"})


def ub_working_bytes(
    elements: int,
    element_bytes: int = 2,
    *,
    upcast_fp32: bool = False,
) -> int:
    """Compute UB working-set bytes, charging ``4B/elem`` (FP32) on AIV upcast."""
    if elements < 0 or element_bytes < 1:
        raise ModelingError("ub_working_bytes_invalid_dimensions")
    eff_bytes = max(int(element_bytes), AIV_UPCAST_BYTES_PER_ELEM) if upcast_fp32 else int(element_bytes)
    return int(elements) * eff_bytes


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _align_up(value: int, granule: int) -> int:
    if value <= 0 or granule <= 1:
        return max(0, value)
    return ((value + granule - 1) // granule) * granule


@dataclass(frozen=True, slots=True)
class TileShape:
    """Explicit physical tile dimensions."""

    m: int
    n: int
    k: int
    head_dim: int = 0
    v_dim: int = 0

    def __post_init__(self) -> None:
        if self.m < 0 or self.n < 0 or self.k < 0 or self.head_dim < 0 or self.v_dim < 0:
            raise ModelingError("tile_shape_negative_dimension")


@dataclass(frozen=True, slots=True)
class SubtileWaveSpec:
    """Hardware sub-tile issuance granularity for one native compute mode."""

    native_mode: str
    tile_m: int
    tile_n: int
    tile_k: int
    independently_issuable_m: int
    owner_groups: int = 1

    def __post_init__(self) -> None:
        if not self.native_mode:
            raise ModelingError("subtile_wave_mode_required")
        if (
            self.tile_m < 1 or self.tile_n < 1 or self.tile_k < 1
            or self.independently_issuable_m < 1 or self.owner_groups < 1
        ):
            raise ModelingError(f"subtile_wave_dims_invalid:{self.native_mode}")
        if self.independently_issuable_m > self.tile_m:
            raise ModelingError(f"subtile_wave_issuable_m_exceeds_tile:{self.native_mode}")


@dataclass(frozen=True, slots=True)
class LiveBufferSpec:
    """One live buffer allocation contributing to per-owner/per-pool peak liveness."""

    name: str
    pool: str
    bytes_per_owner: int
    live_start: int
    live_end: int
    owner_kind: Literal["aic", "aiv", "die"] = "aiv"
    alias_group: str = ""
    alignment_bytes: int = DEFAULT_POOL_GRANULE_BYTES
    scale_bytes: int = 0
    slots: int = 1
    upcast_fp32: bool = False
    elements_per_owner: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.pool:
            raise ModelingError("live_buffer_identity_required")
        if self.bytes_per_owner < 0 or self.scale_bytes < 0 or self.slots < 1 or self.elements_per_owner < 0:
            raise ModelingError(f"live_buffer_size_invalid:{self.name}")
        if self.live_end < self.live_start:
            raise ModelingError(f"live_buffer_interval_reversed:{self.name}")
        if self.alignment_bytes < 1:
            raise ModelingError(f"live_buffer_alignment_invalid:{self.name}")
        if self.pool in AIC_POOLS and self.owner_kind != "aic":
            raise ModelingError(
                f"live_buffer_pool_owner_mismatch:{self.name}:{self.pool}:{self.owner_kind}"
            )
        if self.pool in AIV_POOLS and self.owner_kind != "aiv":
            raise ModelingError(
                f"live_buffer_pool_owner_mismatch:{self.name}:{self.pool}:{self.owner_kind}"
            )
        if self.pool == "l2" and self.owner_kind not in {"aic", "aiv", "die"}:
            raise ModelingError(
                f"live_buffer_pool_owner_mismatch:{self.name}:{self.pool}:{self.owner_kind}"
            )

    @property
    def aligned_peak_bytes(self) -> int:
        """Return aligned per-owner byte footprint across all live slots."""
        norm_pool = _POOL_ALIASES.get(self.pool, self.pool)
        default_granule = (
            _FIXPIPE_BUFFER_ALIGNMENT_BYTES if norm_pool == "fb" else DEFAULT_POOL_GRANULE_BYTES
        )
        eff_granule = max(default_granule, self.alignment_bytes)
        payload = self.bytes_per_owner
        if norm_pool == "ub" and self.upcast_fp32 and self.elements_per_owner > 0:
            payload = max(payload, self.elements_per_owner * AIV_UPCAST_BYTES_PER_ELEM)
        return _align_up(payload + self.scale_bytes, eff_granule) * self.slots

    def check_capacity(
        self,
        hw: _TileHardware,
        *,
        uses_simt: bool = False,
        fused: bool = False,
        kernel_abi: str = "",
        simt_ub_carveout_bytes: int = 0,
    ) -> OwnerPoolPeak:
        """Verify this buffer fits ``hw`` usable pool capacity or raise ``TileInfeasibleError``."""
        peaks = check_live_buffers(
            (self,),
            hw,
            family=self.name,
            uses_simt=uses_simt,
            fused=fused,
            kernel_abi=kernel_abi,
            simt_ub_carveout_bytes=simt_ub_carveout_bytes,
        )
        if peaks:
            return peaks[0]
        norm_pool = _POOL_ALIASES.get(self.pool, self.pool)
        datapath = _resolve_datapath(hw)
        buffers = _resolve_hw_buffers(hw, datapath)
        l2_granule = _l2_granule(datapath)
        cap = _available_pool_capacity(
            norm_pool,
            hw,
            datapath=datapath,
            simt_ub_carveout_bytes=simt_ub_carveout_bytes,
            uses_simt=uses_simt,
            fused=fused,
            kernel_abi=kernel_abi,
            buffers=buffers,
            l2_granule=l2_granule,
            active_l2_streams=1,
            l2_reserved_bytes=0,
        )
        return OwnerPoolPeak(
            owner_kind="die" if norm_pool == "l2" else self.owner_kind,
            pool=norm_pool,
            peak_bytes=0,
            capacity_bytes=cap,
        )


@dataclass(frozen=True, slots=True)
class TileCandidate:
    """One source-declared numerically equivalent tiling candidate."""

    algorithm: AlgorithmKind
    tile_shape: TileShape
    depth: int
    owner_partition: tuple[int, int]
    work_items: int
    tiles_per_owner: int
    buffers: tuple[LiveBufferSpec, ...]
    logical_flops: int = 0
    issued_flops: int | Literal[False] = False
    instruction_block: tuple[int, int, int] = (
        DEFAULT_INST_BLOCK_DIM, DEFAULT_INST_BLOCK_DIM, DEFAULT_INST_BLOCK_DIM,
    )
    uses_simt: bool = False
    native_mode: str = ""
    read_bytes: int = 0
    write_bytes: int = 0
    carry_bytes: int = 0
    owner_axis: Literal["aic", "aiv"] = "aic"
    source_guard: str = ""
    fused: bool = False
    kernel_abi: str = ""
    problem_shape: TileShape | Literal[False] = False
    problem_groups: tuple[int, ...] = ()
    problem_group_axis: str = "m"

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHM_LADDER_RANK:
            raise ModelingError(f"tile_candidate_algorithm_invalid:{self.algorithm!r}")
        if self.depth < 1 or self.work_items < 0 or self.tiles_per_owner < 0:
            raise ModelingError(f"tile_candidate_counts_invalid:{self.algorithm}")
        if any(dim < 1 for dim in self.instruction_block):
            raise ModelingError("tile_candidate_instruction_block_invalid")
        if any(int(rows) < 0 for rows in self.problem_groups):
            raise ModelingError("tile_candidate_problem_groups_invalid")
        if self.problem_group_axis not in {"m", "k"}:
            raise ModelingError("tile_candidate_problem_group_axis_invalid")


@dataclass(frozen=True, slots=True)
class TilePipelineSpec:
    """Family-declared candidate sequence and hardware carveout/subtile constraints."""

    family: str
    candidates: tuple[TileCandidate, ...]
    simt_ub_carveout_bytes: int = 0
    subtile_waves: tuple[SubtileWaveSpec, ...] = ()
    pool_granules: Mapping[str, int] = field(default_factory=dict)
    active_l2_streams: int = 1
    l2_reserved_bytes: int = 0
    l2_granule_bytes: int | Literal[False] = False
    fused: bool = False
    kernel_abi: str = ""

    def __post_init__(self) -> None:
        if not self.family:
            raise ModelingError("tile_pipeline_family_required")
        if self.simt_ub_carveout_bytes < 0 or self.active_l2_streams < 1 or self.l2_reserved_bytes < 0:
            raise ModelingError("tile_pipeline_spec_invalid_constraints")
        seen_modes: set[str] = set()
        for sw in self.subtile_waves:
            if sw.native_mode in seen_modes:
                raise ModelingError(f"subtile_wave_duplicate_mode:{sw.native_mode}")
            seen_modes.add(sw.native_mode)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "family": encode(self.family),
            "candidates": encode(self.candidates),
            "simt_ub_carveout_bytes": encode(self.simt_ub_carveout_bytes),
            "subtile_waves": encode(self.subtile_waves),
            "pool_granules": encode(self.pool_granules),
            "active_l2_streams": encode(self.active_l2_streams),
            "l2_reserved_bytes": encode(self.l2_reserved_bytes),
            "l2_granule_bytes": encode(self.l2_granule_bytes),
            "fused": encode(self.fused),
            "kernel_abi": encode(self.kernel_abi),
        }


@dataclass(frozen=True, slots=True)
class OwnerPoolPeak:
    """Peak live bytes for one ``(owner_kind, pool)`` pair."""

    owner_kind: str
    pool: str
    peak_bytes: int
    capacity_bytes: int


@dataclass(frozen=True, slots=True)
class TileRejection:
    """Structured rejection reason when a tiling candidate overflows a pool."""

    algorithm: str
    pool: str
    owner_kind: str
    required_bytes: int
    available_bytes: int
    source_guard: str


class TileInfeasibleError(ModelingError):
    """Structured error raised when every declared tiling candidate overflows."""

    def __init__(self, family: str, rejections: tuple[TileRejection, ...]) -> None:
        self.family = family
        self.rejections = rejections
        detail = ";".join(
            f"{r.algorithm}:{r.pool}({r.owner_kind})={r.required_bytes}>{r.available_bytes}"
            for r in rejections
        )
        super().__init__(f"tile_infeasible:{family}:{detail}")


@dataclass(frozen=True, slots=True)
class TileSolution:
    """Accepted tiling solution with exact waves, padded issued FLOPs and pool peaks."""

    algorithm: AlgorithmKind
    tile_shape: TileShape
    depth: int
    owner_partition: tuple[int, int]
    waves: int
    active_owners: int
    total_owners: int
    tail_owners: int
    tiles_per_owner: int
    logical_flops: int
    issued_flops: int
    independently_issuable_m: int
    subtile_wave_count: int
    read_bytes: int
    write_bytes: int
    carry_bytes: int
    pool_peaks: tuple[OwnerPoolPeak, ...]
    rejections: tuple[TileRejection, ...] = ()


def pool_peak_bytes(
    buffers: Sequence[LiveBufferSpec],
    owner_kind: str,
    pool: str,
    granule: int = DEFAULT_POOL_GRANULE_BYTES,
    *,
    active_by_kind: Mapping[str, int] = _EmptyPoolMap,
) -> int:
    """Compute exact ``max_t sum_{live at t} align(bytes, g_p)`` with alias folding."""
    norm_pool = _POOL_ALIASES.get(pool, pool)
    matching = [
        buf for buf in buffers
        if _POOL_ALIASES.get(buf.pool, buf.pool) == norm_pool
        and (buf.owner_kind == owner_kind or norm_pool == "l2")
    ]
    if not matching:
        return 0
    pool_default = (
        _FIXPIPE_BUFFER_ALIGNMENT_BYTES if norm_pool == "fb" else DEFAULT_POOL_GRANULE_BYTES
    )
    base_granule = max(pool_default, granule)
    scales = active_by_kind or {"aic": 1, "aiv": 1, "die": 1}
    time_points = sorted({buf.live_start for buf in matching})
    peak = 0
    for moment in time_points:
        direct_sum = 0
        alias_peaks: dict[str, int] = {}
        for buf in matching:
            if not (buf.live_start <= moment < buf.live_end or (
                buf.live_start == buf.live_end == moment
            )):
                continue
            eff_granule = max(base_granule, buf.alignment_bytes)
            payload_bytes = buf.bytes_per_owner
            if norm_pool == "ub" and buf.upcast_fp32 and buf.elements_per_owner > 0:
                payload_bytes = max(payload_bytes, buf.elements_per_owner * AIV_UPCAST_BYTES_PER_ELEM)
            per_slot = _align_up(payload_bytes + buf.scale_bytes, eff_granule)
            total_b = per_slot * buf.slots
            if norm_pool == "l2":
                kind_scale = int(scales.get(buf.owner_kind, 1))
                total_b *= max(0, kind_scale)
            if buf.alias_group:
                prev = alias_peaks.get(buf.alias_group, 0)
                if total_b > prev:
                    alias_peaks[buf.alias_group] = total_b
            else:
                direct_sum += total_b
        instant_total = direct_sum + sum(alias_peaks.values())
        if instant_total > peak:
            peak = instant_total
    return peak


_pool_peak_bytes = pool_peak_bytes


def _resolve_datapath(hw: _TileHardware) -> Slot[DatapathCapabilitySpec]:
    if isinstance(hw, DatapathCapabilitySpec):
        return Slot.of(hw)
    if isinstance(hw, _DatapathView) and hw.datapath is not None:
        return Slot.of(hw.datapath)
    if isinstance(hw, Device):
        return Slot.of(datapath_for_die(hw))
    return EMPTY_SLOT


def _l2_granule(datapath: Slot[DatapathCapabilitySpec]) -> int:
    if datapath.present and datapath.value.memory_access.present:
        return datapath.value.memory_access.value.l2_sector_bytes
    return DEFAULT_L2_GRANULE_BYTES


def _resolve_hw_buffers(hw: _TileHardware, datapath: Slot[DatapathCapabilitySpec]) -> dict[str, int]:
    buffers: dict[str, int] = {}
    if datapath.present:
        buffers.update((_POOL_ALIASES.get(pool, pool), size) for pool, size in datapath.value.buffers)
    capacities: Mapping[str, float] | Sequence[tuple[str, float]] = (
        hw.buffers if isinstance(hw, _BufferCapacities) else ()
    )
    if not capacities and isinstance(hw, _PoolCapacities):
        capacities = hw.pool_capacities
    for pool, size in dict(capacities).items():
        buffers[_POOL_ALIASES.get(pool, pool)] = int(size)
    return buffers


def _available_pool_capacity(
    pool: str,
    hw: _TileHardware,
    *,
    datapath: Slot[DatapathCapabilitySpec],
    simt_ub_carveout_bytes: int,
    uses_simt: bool,
    fused: bool,
    kernel_abi: str,
    buffers: Mapping[str, int],
    l2_granule: int,
    active_l2_streams: int,
    l2_reserved_bytes: int,
) -> int:
    if pool not in buffers:
        return 0
    raw_cap = int(buffers[pool])
    if pool == "l2":
        buf_units = dict(hw.buffer_units) if isinstance(hw, _BufferUnits) else {}
        if buf_units.get("l2", 1) != 1:
            raise ModelingError("shared_l2_buffer_requires_one_die_owner")
        avail = max(0, raw_cap - l2_reserved_bytes)
        g = max(1, l2_granule)
        return g * (avail // (g * max(1, active_l2_streams)))
    if datapath.present:
        dp = datapath.value
        dp_raw_map = {
            _POOL_ALIASES.get(k, k): (k, int(v))
            for k, v in dp.buffers
        }
        if pool in dp_raw_map:
            dp_key, dp_raw = dp_raw_map[pool]
            abi = str(kernel_abi or "").lower()
            kernel_use = KernelBufferUse(simt=bool(uses_simt or "simt" in abi),
                                         fused=bool(fused or "fused" in abi))
            dp_usable = int(dp.usable_bytes(dp_key, kernel=kernel_use))
            dp_reserve = max(0, dp_raw - dp_usable)
            base_usable = min(dp_usable, max(0, raw_cap - dp_reserve))
            if pool == "ub" and uses_simt:
                hw_carveout = hw.simt_ub_carveout_bytes if isinstance(hw, _SimtCarveout) else 0
                extra_carveout = max(0, max(int(simt_ub_carveout_bytes), hw_carveout) - dp_reserve)
                return max(0, base_usable - extra_carveout)
            return max(0, base_usable)
    if pool == "ub" and uses_simt:
        hw_carveout = hw.simt_ub_carveout_bytes if isinstance(hw, _SimtCarveout) else 0
        carveout = max(int(simt_ub_carveout_bytes), hw_carveout)
        return max(0, raw_cap - carveout)
    return max(0, raw_cap)


def _stream_limits(hw: _TileHardware) -> Slot[_StreamLimits]:
    if isinstance(hw, _StreamPartition) and isinstance(hw.stream_owners, _StreamLimits):
        return Slot.of(hw.stream_owners)
    return EMPTY_SLOT


def _effective_owners(
    hw: _TileHardware, axis: Literal["aic", "aiv"], *, datapath: Slot[DatapathCapabilitySpec],
) -> int:
    limits = _stream_limits(hw)
    if limits.present:
        return limits.value.aic_limit if axis == "aic" else limits.value.aiv_limit
    if datapath.present:
        return datapath.value.aic_count if axis == "aic" else datapath.value.aiv_count
    count = hw.compute_units if isinstance(hw, _ComputeUnits) else hw.core_count if isinstance(hw, _CoreCount) else 0
    if axis == "aiv" and isinstance(hw, _ResourceUnits):
        units = dict(hw.resource_units)
        return units.get("vector", count)
    return count


def _active_paired_aivs(
    datapath: Slot[DatapathCapabilitySpec],
    stream_owners: Slot[_StreamLimits],
    active_aic: int,
    total_aic: int,
    total_aiv: int,
    work_items: int,
) -> int:
    if active_aic <= 0 or total_aiv <= 0:
        return 0
    pairs = datapath.value.aic_aiv_pairs if datapath.present else ()
    if pairs:
        if stream_owners.present and isinstance(stream_owners.value, _PairedOwners):
            resolved = stream_owners.value.paired_owners(datapath.value)
            if resolved:
                return min(total_aiv, sum(len(aivs) for _, aivs in resolved[:active_aic]))
            max_partners = sorted((len(aivs) for _, aivs in pairs), reverse=True)
            return min(total_aiv, sum(max_partners[:active_aic]))
        return min(total_aiv, sum(len(aivs) for _, aivs in pairs[:active_aic]))
    if total_aic > 0 and total_aiv >= total_aic:
        return min(total_aiv, active_aic * _ceil_div(total_aiv, total_aic))
    return min(work_items, total_aiv)


def _evaluate_buffer_peaks(
    buffers_spec: Sequence[LiveBufferSpec],
    hw: _TileHardware,
    *,
    datapath: Slot[DatapathCapabilitySpec],
    algorithm: str,
    buffers: Mapping[str, int],
    pool_granules: Mapping[str, int],
    l2_granule: int,
    active_l2_streams: int,
    l2_reserved_bytes: int,
    simt_ub_carveout_bytes: int,
    uses_simt: bool,
    fused: bool,
    kernel_abi: str,
    active_by_kind: Mapping[str, int],
    avail_aic: int,
    avail_aiv: int,
    source_guard: str,
) -> tuple[list[OwnerPoolPeak], Slot[TileRejection]]:
    peaks: list[OwnerPoolPeak] = []
    pool_owners = [
        (pool, "die" if pool == "l2" else "aiv" if pool in AIV_POOLS else "aic")
        for pool in CHECKED_POOLS if pool != "ssbuffer"
    ]
    pool_owners.extend(("ssbuffer", kind) for kind in dict.fromkeys(
        (buf.owner_kind for buf in buffers_spec if buf.pool == "ssbuffer"), False,
    ))
    for pool, owner_kind in pool_owners:
        default_granule = _FIXPIPE_BUFFER_ALIGNMENT_BYTES if pool == "fb" else DEFAULT_POOL_GRANULE_BYTES
        granule = int(pool_granules.get(pool, default_granule))
        peak = pool_peak_bytes(
            buffers_spec,
            owner_kind,
            pool,
            granule,
            active_by_kind=active_by_kind,
        )
        if peak <= 0:
            continue
        if (owner_kind == "aic" and avail_aic <= 0) or (owner_kind == "aiv" and avail_aiv <= 0):
            return peaks, Slot.of(TileRejection(
                algorithm=algorithm,
                pool=pool,
                owner_kind=owner_kind,
                required_bytes=peak,
                available_bytes=0,
                source_guard=source_guard or "zero_stream_owners",
            ))
        cap = _available_pool_capacity(
            pool,
            hw,
            datapath=datapath,
            simt_ub_carveout_bytes=simt_ub_carveout_bytes,
            uses_simt=uses_simt,
            fused=fused,
            kernel_abi=kernel_abi,
            buffers=buffers,
            l2_granule=l2_granule,
            active_l2_streams=active_l2_streams,
            l2_reserved_bytes=l2_reserved_bytes,
        )
        peaks.append(OwnerPoolPeak(
            owner_kind=owner_kind,
            pool=pool,
            peak_bytes=peak,
            capacity_bytes=cap,
        ))
        if peak > cap:
            return peaks, Slot.of(TileRejection(
                algorithm=algorithm,
                pool=pool,
                owner_kind=owner_kind,
                required_bytes=peak,
                available_bytes=cap,
                source_guard=("ssbuffer_capacity_open_limit" if pool == "ssbuffer" and pool not in buffers
                              else source_guard),
            ))
    return peaks, EMPTY_SLOT


def check_live_buffers(
    buffers: Sequence[LiveBufferSpec],
    hw: _TileHardware,
    *,
    family: str = "buffers",
    algorithm: AlgorithmKind = "resident_1pass",
    uses_simt: bool = False,
    fused: bool = False,
    kernel_abi: str = "",
    simt_ub_carveout_bytes: int = 0,
    pool_granules: Mapping[str, int] = _EmptyPoolMap,
    active_l2_streams: int = 1,
    l2_reserved_bytes: int = 0,
    active_by_kind: Mapping[str, int] = _EmptyPoolMap,
    source_guard: str = "",
    **options: Unpack[_BufferCheckOptions],
) -> tuple[OwnerPoolPeak, ...]:
    """Validate a set of ``LiveBufferSpec`` allocations against ``hw`` usable pool capacities."""
    datapath = _resolve_datapath(hw)
    hw_buffers = _resolve_hw_buffers(hw, datapath)
    granules = {_POOL_ALIASES.get(k, k): int(v) for k, v in dict(pool_granules or {}).items()}
    override = options.get("l2_granule_bytes")
    l2_granule = _l2_granule(datapath) if override is None else override
    avail_aic = _effective_owners(hw, "aic", datapath=datapath)
    avail_aiv = _effective_owners(hw, "aiv", datapath=datapath)
    scales = active_by_kind or {"aic": 1, "aiv": 1, "die": 1}
    peaks, overflow = _evaluate_buffer_peaks(
        tuple(buffers),
        hw,
        datapath=datapath,
        algorithm=algorithm,
        buffers=hw_buffers,
        pool_granules=granules,
        l2_granule=l2_granule,
        active_l2_streams=active_l2_streams,
        l2_reserved_bytes=l2_reserved_bytes,
        simt_ub_carveout_bytes=simt_ub_carveout_bytes,
        uses_simt=uses_simt,
        fused=fused,
        kernel_abi=kernel_abi,
        active_by_kind=scales,
        avail_aic=avail_aic,
        avail_aiv=avail_aiv,
        source_guard=source_guard,
    )
    if overflow.present:
        raise TileInfeasibleError(family, (overflow.value,))
    return tuple(peaks)




def _padded_axis_extent(extent: int, tile: int, block: int) -> int:
    """Sum fractal-padded tile extents across full and tail tiles along one axis."""
    if extent <= 0:
        return 0
    step = tile if tile > 0 else extent
    full, rem = divmod(extent, step)
    return full * _align_up(step, block) + (_align_up(rem, block) if rem > 0 else 0)


def matrix_tail_issued_flops(
    m: int,
    n: int,
    k: int,
    tile_shape: TileShape,
    block_shape: tuple[int, int, int],
    *,
    groups: Sequence[int] = (),
    group_axis: str = "m",
) -> int:
    """Exact cube issued FLOPs across per-axis full and tail tiles rounded to fractal blocks."""
    bm, bn, bk = block_shape
    if m < 0 or n < 0 or k < 0:
        raise ModelingError("tile_problem_negative_dimension")
    if group_axis not in {"m", "k"}:
        raise ModelingError(f"tile_problem_group_axis_invalid:{group_axis}")
    if n == 0 or (group_axis == "m" and (k == 0 or (not groups and m == 0))) or (
        group_axis == "k" and (m == 0 or (not groups and k == 0))
    ):
        return 0
    if groups and group_axis == "k":
        pad_m = _padded_axis_extent(m, tile_shape.m, bm)
        pad_k = sum(_padded_axis_extent(int(g), tile_shape.k, bk) for g in groups if int(g) > 0)
    elif groups:
        pad_m = sum(_padded_axis_extent(int(g), tile_shape.m, bm) for g in groups if int(g) > 0)
        pad_k = _padded_axis_extent(k, tile_shape.k, bk)
    else:
        pad_m = _padded_axis_extent(m, tile_shape.m, bm)
        pad_k = _padded_axis_extent(k, tile_shape.k, bk)
    pad_n = _padded_axis_extent(n, tile_shape.n, bn)
    return 2 * pad_m * pad_n * pad_k


def _node_problem_groups(node: LogicalOpNode, m: int, k: int) -> tuple[tuple[int, ...], str]:
    lowering = node.execution.lowering
    axis = "k" if lowering.matrix_mapping_domain.text_or("") == "k" else "m"
    axis_total = k if axis == "k" else m
    for groups in (lowering.matrix_group_rows, node.sharding.group_rows):
        if groups and sum(groups) == axis_total:
            return groups, axis
    if node.semantic_kind != "grouped_gemm":
        batch_groups = lowering.matrix_groups.value_or(1)
        if batch_groups > 1 and m > 0 and m % batch_groups == 0:
            return (m // batch_groups,) * batch_groups, "m"
    return (), "m"


def _resolve_logical_problem_geometry(candidate: TileCandidate, node: LogicalOpNode) -> Slot[_ProblemGeometry]:
    dims: tuple[int, int, int] | None = None
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        dims = (geo.m, geo.n, geo.k)
    elif node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present and len(node.execution.matrix.value.matrix_shape.value) == 3:
        m0, n0, k0 = node.execution.matrix.value.matrix_shape.value
        dims = (int(m0), int(n0), int(k0))
    if dims is None:
        return EMPTY_SLOT
    m, n, k = dims
    expected_logical = 2 * m * n * k
    rw = node.execution.lowering.resource_work
    node_flops = int(rw.value.total_aic_flops) if rw.present else 0
    if m >= 0 and n >= 0 and k >= 0 and expected_logical > 0 and (
        candidate.logical_flops == expected_logical or (candidate.logical_flops == 0 and node_flops == expected_logical)
    ):
        groups, axis = _node_problem_groups(node, m, k)
        return Slot.of((m, n, k, groups, axis))
    return EMPTY_SLOT


def _resolve_problem_geometry(candidate: TileCandidate, op: Slot[_TileOp]) -> Slot[_ProblemGeometry]:
    if candidate.problem_shape is not False and candidate.problem_shape is not None:
        ps = candidate.problem_shape
        return Slot.of((ps.m, ps.n, ps.k, candidate.problem_groups, candidate.problem_group_axis))
    if not op.present:
        return EMPTY_SLOT
    match op.value:
        case LogicalOpNode() as node:
            return _resolve_logical_problem_geometry(candidate, node)
        case PhysicalKernelOp() as phys:
            if not isinstance(phys.spec, MatrixKernelSpec):
                return EMPTY_SLOT
            m, n, k = phys.spec.m, phys.spec.n, phys.spec.k
            expected_logical = 2 * m * n * k
            if m < 0 or n < 0 or k < 0 or expected_logical <= 0 or candidate.logical_flops not in {0, expected_logical}:
                return EMPTY_SLOT
            rows = phys.spec.grouped.value.group_rows if phys.spec.grouped.present else ()
            groups = rows if rows and sum(rows) == m else ()
            return Slot.of((m, n, k, groups, "m"))


def _issued_flops_for(
    candidate: TileCandidate,
    subtile_spec: Slot[SubtileWaveSpec | HardwareSubtileWaveSpec],
    *,
    op: Slot[_TileOp] = EMPTY_SLOT,
) -> tuple[int, int, int]:
    """Return ``(issued_flops, independently_issuable_m, subtile_wave_count)``."""
    shape = candidate.tile_shape
    if subtile_spec.present:
        bm, bn, bk = subtile_spec.value.independently_issuable_m, subtile_spec.value.tile_n, subtile_spec.value.tile_k
    else:
        bm, bn, bk = candidate.instruction_block
    subtile_waves = _ceil_div(shape.m, bm) if shape.m > 0 else 0
    if candidate.issued_flops is not False and candidate.issued_flops is not None:
        return int(candidate.issued_flops), bm, subtile_waves
    if candidate.work_items == 0 and candidate.logical_flops == 0:
        return 0, bm, 0
    if shape.m == 0 or shape.n == 0 or shape.k == 0:
        return int(candidate.logical_flops), bm, subtile_waves
    problem = _resolve_problem_geometry(candidate, op)
    if problem.present:
        prob_m, prob_n, prob_k, prob_groups, prob_axis = problem.value
        issued = matrix_tail_issued_flops(
            prob_m, prob_n, prob_k, shape, (bm, bn, bk), groups=prob_groups, group_axis=prob_axis,
        )
        return max(int(candidate.logical_flops), issued), bm, subtile_waves
    per_tile_logical = 2 * shape.m * shape.n * shape.k
    per_tile_issued = 2 * _align_up(shape.m, bm) * _align_up(shape.n, bn) * _align_up(shape.k, bk)
    scale_tiles = _ceil_div(candidate.logical_flops, per_tile_logical) if candidate.logical_flops > 0 and per_tile_logical > 0 else candidate.work_items
    return max(int(candidate.logical_flops), scale_tiles * per_tile_issued), bm, subtile_waves


def solve(spec: TilePipelineSpec, op: Slot[_TileOp], hw: _TileHardware) -> TileSolution:
    """Select the first source-declared candidate fitting every on-chip and L2 pool."""
    if not spec.candidates:
        raise TileInfeasibleError(spec.family, ())

    datapath = _resolve_datapath(hw)
    stream_owners = _stream_limits(hw)
    buffers = _resolve_hw_buffers(hw, datapath)
    pool_granules = {_POOL_ALIASES.get(pool, pool): size for pool, size in spec.pool_granules.items()}
    configured_granule = spec.l2_granule_bytes
    l2_granule = (
        configured_granule if configured_granule is not False and configured_granule is not None
        else _l2_granule(datapath)
    )
    subtile_by_mode: dict[str, SubtileWaveSpec | HardwareSubtileWaveSpec] = {}
    if datapath.present:
        subtile_by_mode.update((sw.native_mode, sw) for sw in datapath.value.subtile_wave)
    subtile_by_mode.update((sw.native_mode, sw) for sw in spec.subtile_waves)
    rejections: list[TileRejection] = []
    def candidate_rank(candidate: TileCandidate) -> int:
        return ALGORITHM_LADDER_RANK[candidate.algorithm]

    for candidate in sorted(spec.candidates, key=candidate_rank):
        avail_aic, avail_aiv = _effective_owners(hw, "aic", datapath=datapath), _effective_owners(hw, "aiv", datapath=datapath)
        avail_owners = avail_aic if candidate.owner_axis == "aic" else avail_aiv
        if avail_owners <= 0:
            rejections.append(TileRejection(
                algorithm=candidate.algorithm, pool=candidate.owner_axis, owner_kind=candidate.owner_axis,
                required_bytes=1, available_bytes=0, source_guard=candidate.source_guard or "zero_stream_owners",
            ))
            continue

        part_aic, part_aiv = candidate.owner_partition
        total_aic = min(avail_aic, part_aic) if part_aic > 0 else avail_aic
        total_aiv = min(avail_aiv, part_aiv) if part_aiv > 0 else avail_aiv
        total_owners = total_aic if candidate.owner_axis == "aic" else total_aiv
        u_c = candidate.work_items
        waves = _ceil_div(u_c, total_owners) if u_c > 0 else 0
        active_owners = min(u_c, total_owners) if u_c > 0 else 0
        tail_owners = (u_c - (waves - 1) * total_owners) if waves > 0 else 0
        if u_c == 0:
            active_aic, active_aiv = 0, 0
        elif candidate.owner_axis == "aic":
            active_aic = active_owners
            active_aiv = _active_paired_aivs(datapath, stream_owners, active_aic, total_aic, total_aiv, u_c)
        else:
            active_aiv, active_aic = active_owners, min(u_c, total_aic)
        active_by_kind = {"aic": active_aic, "aiv": active_aiv, "die": 1}

        peaks, overflow = _evaluate_buffer_peaks(
            candidate.buffers, hw, datapath=datapath, algorithm=candidate.algorithm, buffers=buffers,
            pool_granules=pool_granules, l2_granule=l2_granule, active_l2_streams=spec.active_l2_streams,
            l2_reserved_bytes=spec.l2_reserved_bytes, simt_ub_carveout_bytes=spec.simt_ub_carveout_bytes,
            uses_simt=candidate.uses_simt, fused=bool(candidate.fused or spec.fused),
            kernel_abi=candidate.kernel_abi or spec.kernel_abi, active_by_kind=active_by_kind,
            avail_aic=avail_aic, avail_aiv=avail_aiv, source_guard=candidate.source_guard,
        )
        if overflow.present:
            rejections.append(overflow.value)
            continue

        sw = subtile_by_mode.get(candidate.native_mode) if candidate.native_mode else None
        issued_flops, issuable_m, subtile_waves = _issued_flops_for(
            candidate, Slot.of(sw) if sw is not None else EMPTY_SLOT, op=op,
        )
        return TileSolution(
            algorithm=candidate.algorithm, tile_shape=candidate.tile_shape, depth=candidate.depth,
            owner_partition=candidate.owner_partition, waves=waves, active_owners=active_owners,
            total_owners=total_owners, tail_owners=tail_owners, tiles_per_owner=candidate.tiles_per_owner,
            logical_flops=int(candidate.logical_flops), issued_flops=issued_flops,
            independently_issuable_m=issuable_m, subtile_wave_count=subtile_waves,
            read_bytes=int(candidate.read_bytes), write_bytes=int(candidate.write_bytes),
            carry_bytes=int(candidate.carry_bytes), pool_peaks=tuple(peaks), rejections=tuple(rejections),
        )

    raise TileInfeasibleError(spec.family, tuple(rejections))


__all__ = (
    "AIV_UPCAST_BYTES_PER_ELEM", "ALGORITHM_LADDER_RANK", "AlgorithmKind", "CHECKED_POOLS",
    "DEFAULT_INST_BLOCK_DIM", "DEFAULT_POOL_GRANULE_BYTES", "LiveBufferSpec", "OwnerPoolPeak",
    "SubtileWaveSpec", "TileCandidate", "TileInfeasibleError", "TilePipelineSpec", "TileRejection",
    "TileShape", "TileSolution", "check_live_buffers", "matrix_tail_issued_flops", "pool_peak_bytes",
    "solve", "ub_working_bytes",
)
