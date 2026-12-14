# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen L0 execution-program output contract emitted by all L3 operator physics leaves."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    DieMicroarchSpec,
    FabricPortKey,
    L2AccessIdentity,
    ModelingError,
    OccurrenceKey,
    PhysicalRouteKey,
    PortName,
    RateUnitScope,
    ResourceKey,
    cached_canonical_sha256,
    is_format_token,
)
from .leaf_linkage import (
    CaptureAndCalibrationLineage,
    CoreType,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
    UrmaQueueTrace,
)
from .op_enums import KernelFamily
from .total_values import EMPTY_SLOT, Metric, Slot

# Compact native descriptors retain their ABI limits.
MAX_LEAF_DAG_STAGES = 256  # Former inline trace size, retained for callers.
MAX_LEAF_TILE_WAVES = 128  # Former inline wave count, retained for callers.
MAX_WAVE_PHASES = 64
MAX_WAVE_SLOTS_DEPTH = 16
MAX_NATIVE_PEER_CHUNKS = 64

ComputePrecision = Literal[
    "bf16",
    "fp16",
    "fp32",
    "hf32",
    "int8",
    "int4",
    "fp8_e4m3",
    "fp8_e5m2",
    "hifloat8",
    "mxfp8",
    "mxfp4",
    "fp4_e2m1",
]

PrimaryPipeName = Literal[
    "aic",
    "aiv",
    "mte1",
    "mte2_aic",
    "mte2_aiv",
    "mte3",
    "fixpipe",
    "hbm_r",
    "hbm_w",
    "l2",
    "hccl",
    "aicpu",
]

ExtendedPipeName = Literal[
    "mte1_l0a",
    "mte1_l0b",
    "mte1_l0b_transpose",
    "mte1_l1_ub",
    "mte2_aic_l2",
    "mte2_aic_dram",
    "mte2_aiv_l2",
    "mte2_aiv_dram",
    "mte3_ub_gm",
    "mte3_ub_l1",
    "hbm_atomic_rmw",
    "reg_data_writes",
    "reg_ub_accesses",
    "reg_ub_stores",
    "reg_alu_lanes",
    "reg_special_lanes",
    "reg_reduce_lanes",
    "reg_shuffle_lanes",
    "reg_issue_slots",
    "scalar_store_issue",
    "ub_copy",
    "pipe_v_lanes",
    "pipe_v_issue",
    "ub_read_bytes",
    "ub_write_bytes",
    "pipe_s_issue",
    "simt_ops",
    "sdma",
    "h2d_dma",
    "d2h_dma",
    "offload_ssd",
    "hccl_tx",
    "hccl_rx",
    "switch_plane",
    "stars_issue",
]

PipeName = PrimaryPipeName | ExtendedPipeName
PipeCapTarget = PipeName | Literal["link"] | ResourceKey
WorkUnit = Literal["flops", "ops", "bytes", "lanes", "instructions", "calls", "ms", "row_fraction"]
BufferPoolKind = Literal["l1", "l0a", "l0b", "l0c", "ub", "l2", "hbm", "ssbuffer"]


class StageRole(StrEnum):
    """Typed semantic role of a LeafStageSpec, replacing semantic stage_id string dispatch."""

    WORK = "work"
    LAUNCH = "launch"
    FIXPIPE_SETUP = "fixpipe_setup"
    SYNC = "sync"
    AICPU = "aicpu"
    TRANSFER = "transfer"
    DMA_READ = "dma_read"
    DMA_WRITE = "dma_write"
    GM_READ = "gm_read"
    RESIDUAL_STORE = "residual_store"
    RESULT_STORE = "result_store"
    CACHE_LOAD = "cache_load"
    CACHE_STORE = "cache_store"
    LOAD_L0 = "load_l0"
    CUBE_COMPUTE = "cube_compute"
    PAIRED_VECTOR = "paired_vector"
    RECURRENT_STEP = "recurrent_step"
    RECURRENT_VERIFY = "recurrent_verify"
    WIRE_LAUNCH = "wire_launch"
    WIRE_STARTUP = "wire_startup"
    RANK_BARRIER = "rank_barrier"
    CCU_PRESYNC = "ccu_presync"
    CCU_POSTSYNC = "ccu_postsync"
    WIRE_EXCHANGE = "wire_exchange"
    WIRE_REDUCE = "wire_reduce"
    PEER_ARRIVAL = "peer_arrival"
    PUBLISH_OPERAND = "publish_operand"
    RANK_READY_SKEW = "rank_ready_skew"
    DISPATCH_SCALES = "dispatch_scales"
    DISPATCH_PAYLOAD = "dispatch_payload"

_AIC_CORE_PIPES = frozenset({"aic", "mte1", "mte2_aic", "fixpipe"})
_AIC_COPY_PIPES = frozenset({"mte2_aic", "fixpipe"})
_AIC_EXTENDED_PIPES = frozenset({
    "mte1_l0a", "mte1_l0b", "mte1_l0b_transpose", "mte1_l1_ub", "mte2_aic_l2", "mte2_aic_dram",
})
_AIV_CORE_PIPES = frozenset({"aiv", "mte2_aiv", "mte3"})
_AIV_COPY_PIPES = frozenset({"mte2_aiv", "mte3"})
_AIV_EXTENDED_PIPES = frozenset({
    "mte2_aiv_l2", "mte2_aiv_dram", "mte3_ub_gm", "mte3_ub_l1", "hbm_atomic_rmw",
    "reg_data_writes", "reg_ub_accesses", "reg_ub_stores", "reg_alu_lanes", "reg_special_lanes",
    "reg_reduce_lanes", "reg_shuffle_lanes", "reg_issue_slots", "scalar_store_issue",
    "ub_copy", "pipe_v_lanes", "pipe_v_issue", "ub_read_bytes", "ub_write_bytes",
    "pipe_s_issue", "simt_ops",
})
_FABRIC_CORE_PIPES = frozenset({"hccl", "hccl_tx", "hccl_rx", "switch_plane", "sdma", "h2d_dma", "d2h_dma", "offload_ssd"})


@dataclass(frozen=True, slots=True)
class FabricPortBinding:
    """Physical fabric port binding and optional explicit service rate for a pipe work term."""

    port: FabricPortKey
    port_rate: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.port_rate, bool) or not isfinite(self.port_rate) or self.port_rate < 0.0:
            raise ValueError("invalid_fabric_port_rate")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port": encode(self.port),
            "port_rate": encode(self.port_rate),
        }


@dataclass(frozen=True, slots=True)
class PipeWorkTerm:
    """Typed demand on a specialized A5 REG/SIMT/service-mode/DMA/HCCL pipe."""

    pipe: ExtendedPipeName
    amount: float
    unit: WorkUnit
    fabric: Slot[FabricPortBinding] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "amount": encode(self.amount),
            "fabric": encode(self.fabric),
            "pipe": encode(self.pipe),
            "unit": encode(self.unit),
        }


def fabric_pipe_work(
    pipe: ExtendedPipeName,
    amount: float,
    port: FabricPortKey,
    port_rate: float = 0.0,
    *,
    unit: WorkUnit = "bytes",
) -> PipeWorkTerm:
    """Construct a PipeWorkTerm bound to a physical fabric port."""
    return PipeWorkTerm(pipe, amount, unit, fabric=Slot.of(FabricPortBinding(port, port_rate)))


@dataclass(frozen=True, slots=True)
class RoutedBytes:
    route: PhysicalRouteKey
    byte_count: int

    def __post_init__(self) -> None:
        if type(self.byte_count) is not int or self.byte_count <= 0:
            raise ValueError("routed_byte_count_must_be_positive_integer")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "byte_count": encode(self.byte_count),
            "route": encode(self.route),
        }


@dataclass(frozen=True, slots=True)
class FabricPortWork:
    port: FabricPortKey
    service: Literal["hccl_tx", "hccl_rx", "switch_plane"]
    byte_count: int
    routes: tuple[RoutedBytes, ...] = ()
    explicit_bytes_per_ms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.service not in ("hccl_tx", "hccl_rx", "switch_plane"):
            raise ValueError("invalid_fabric_port_service")
        if type(self.byte_count) is not int or self.byte_count < 0:
            raise ValueError("fabric_byte_count_must_be_nonnegative_integer")
        if self.routes and sum(item.byte_count for item in self.routes) != self.byte_count:
            raise ValueError("fabric_route_byte_count_mismatch")
        if len(self.explicit_bytes_per_ms) > 1 or any(
            isinstance(rate, bool) or not isfinite(rate) or rate <= 0 for rate in self.explicit_bytes_per_ms
        ):
            raise ValueError("invalid_fabric_port_rate")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "byte_count": encode(self.byte_count),
            "explicit_bytes_per_ms": encode(self.explicit_bytes_per_ms),
            "port": encode(self.port),
            "routes": encode(self.routes),
            "service": encode(self.service),
        }


@dataclass(frozen=True, slots=True)
class ResourceWorkTerms:
    """Canonical Ascend hardware pipe work vector (zero untyped dict keys)."""

    aic_flops: tuple[tuple[ComputePrecision, float], ...] = ()
    aiv_ops: float = 0.0
    mte1_bytes: float = 0.0
    mte2_aic_bytes: float = 0.0
    mte2_aiv_bytes: float = 0.0
    mte3_bytes: float = 0.0
    fixpipe_bytes: float = 0.0
    hbm_read_bytes: float = 0.0
    hbm_write_bytes: float = 0.0
    l2_bytes: float = 0.0
    hccl_bytes: float = 0.0
    aicpu_ms: float = 0.0
    extended: tuple[PipeWorkTerm, ...] = ()
    aiv_ops_by_dtype: tuple[tuple[ComputePrecision, float], ...] = ()
    fabric_work: tuple[FabricPortWork, ...] = ()

    @property
    def total_aiv_ops(self) -> float:
        return sum(ops for _, ops in self.aiv_ops_by_dtype) if self.aiv_ops_by_dtype else self.aiv_ops

    def vector_time_us(
        self, peaks_tflops: dict[str, float], *, aliases: tuple[tuple[str, str], ...] = (),
    ) -> float:
        targets = dict(aliases)
        elapsed = 0.0
        for dtype, ops in self.aiv_ops_by_dtype or (("vector", self.aiv_ops),):
            if ops == 0:
                continue
            name: str = dtype
            seen: set[str] = set()
            while name not in peaks_tflops and name in targets:
                if name in seen:
                    raise ValueError(f"compute_peak_alias_cycle:{name}")
                seen.add(name)
                name = targets[name]
            peak = peaks_tflops.get(name)
            if peak is None or not isfinite(peak) or peak <= 0.0:
                raise ModelingError(f"vector_precision_rate_required:{dtype}")
            elapsed += ops / (peak * 1e6)
        return elapsed

    @property
    def total_aic_flops(self) -> float:
        return sum(flops for _, flops in self.aic_flops)

    @property
    def total_hbm_bytes(self) -> float:
        return self.hbm_read_bytes + self.hbm_write_bytes

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_flops": encode(self.aic_flops),
            "aicpu_ms": encode(self.aicpu_ms),
            "aiv_ops": encode(self.aiv_ops),
            "aiv_ops_by_dtype": encode(self.aiv_ops_by_dtype),
            "extended": encode(self.extended),
            "fabric_work": encode(self.fabric_work),
            "fixpipe_bytes": encode(self.fixpipe_bytes),
            "hbm_read_bytes": encode(self.hbm_read_bytes),
            "hbm_write_bytes": encode(self.hbm_write_bytes),
            "hccl_bytes": encode(self.hccl_bytes),
            "l2_bytes": encode(self.l2_bytes),
            "mte1_bytes": encode(self.mte1_bytes),
            "mte2_aic_bytes": encode(self.mte2_aic_bytes),
            "mte2_aiv_bytes": encode(self.mte2_aiv_bytes),
            "mte3_bytes": encode(self.mte3_bytes),
        }


@dataclass(frozen=True, slots=True)
class BufferAllocation:
    """On-chip / off-chip buffer grant or release (lowers 1:1 to Engine Allocation / MsimSlotGen)."""

    name: str
    pool: BufferPoolKind
    size_bytes: int
    units: tuple[int, ...] = (0,)
    action: Literal["acquire", "release"] = "acquire"
    lifetime: Literal["stage", "slot", "invocation"] = "stage"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "action": encode(self.action),
            "lifetime": encode(self.lifetime),
            "name": encode(self.name),
            "pool": encode(self.pool),
            "size_bytes": encode(self.size_bytes),
            "units": encode(self.units),
        }


@dataclass(frozen=True, slots=True)
class PipeCapTerm:
    """Service ceiling on a logical pipe or a bound physical resource row."""

    pipe: PipeCapTarget
    max_rate: float
    rate_scope: RateUnitScope = "chip_total"

    @property
    def pipe_name(self) -> str:
        return self.pipe.value if isinstance(self.pipe, ResourceKey) else self.pipe

    def resolved_chip_rate(self, arch: DieMicroarchSpec, *, active_units: int | Literal["installed"] = "installed") -> float:
        """Resolve this cap with the same unit conversion as the die rate table."""
        return arch.resolve_chip_rate(self.max_rate, self.rate_scope, active_units=Slot() if active_units == "installed" else Slot.of(active_units))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "max_rate": encode(self.max_rate),
            "pipe": encode(self.pipe),
            "rate_scope": encode(self.rate_scope),
        }


@dataclass(frozen=True, slots=True)
class PipePlacement:
    """Explicit unit placement mask (lowers 1:1 to Stage.placement / MsimWavePlan.core_res_units)."""

    pipe: PipeName
    units: tuple[int, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pipe": encode(self.pipe),
            "units": encode(self.units),
        }


@dataclass(frozen=True, slots=True)
class CohortSpec:
    """Symmetric merged owner cohort metadata with mid-flight split-safety descriptors."""

    cohort_size: int = 1
    widened_pipes: tuple[PipeName, ...] = ()
    member_units: tuple[tuple[PipeName, tuple[tuple[int, ...], ...]], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cohort_size": encode(self.cohort_size),
            "member_units": encode(self.member_units),
            "widened_pipes": encode(self.widened_pipes),
        }


@dataclass(frozen=True, slots=True)
class DeliveryTerm:
    """Directional byte/work delivery counter increment (lowers 1:1 to Stage.deliveries / MsimDelivery)."""

    counter_id: str
    amount: float

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "amount": encode(self.amount),
            "counter_id": encode(self.counter_id),
        }


@dataclass(frozen=True, slots=True)
class DirectionalHbmAccess:
    """Directional HBM + L2 hit/miss access record (lowers 1:1 to MsimAccess / hbm_accounting)."""

    die: int
    direction: Literal["read", "write"]
    logical_bytes: int
    aligned_bytes: int
    hit_bytes: int
    miss_bytes: int
    sector_bytes: int
    dram_service_bytes: float
    copy_pipe: PipeName
    l2_bypass: bool = False
    # A measured copy rate can include hit service in addition to the copy itself.
    l2_hits_on_copy_pipe: bool = False
    operand_port: Slot[PortName] = EMPTY_SLOT
    access_identity: Slot[L2AccessIdentity] = EMPTY_SLOT

    def __post_init__(self) -> None:
        # Validate each operand before aggregation. A negative scale tail
        # would otherwise cancel traffic from an unrelated weight tensor.
        if (not isfinite(self.dram_service_bytes) or self.dram_service_bytes < 0
                or min(self.logical_bytes, self.aligned_bytes, self.hit_bytes, self.miss_bytes) < 0):
            raise ModelingError(f"invalid_directional_hbm_traffic:{self.operand_port.entries}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "access_identity": encode(self.access_identity),
            "aligned_bytes": encode(self.aligned_bytes),
            "copy_pipe": encode(self.copy_pipe),
            "die": encode(self.die),
            "direction": encode(self.direction),
            "dram_service_bytes": encode(self.dram_service_bytes),
            "hit_bytes": encode(self.hit_bytes),
            "l2_bypass": encode(self.l2_bypass),
            "l2_hits_on_copy_pipe": encode(self.l2_hits_on_copy_pipe),
            "logical_bytes": encode(self.logical_bytes),
            "miss_bytes": encode(self.miss_bytes),
            "operand_port": encode(self.operand_port),
            "sector_bytes": encode(self.sector_bytes),
        }


@dataclass(frozen=True, slots=True)
class SyncEdge:
    """Explicit dependency, hardware barrier, or pipeline-loop lag edge."""

    src_stage: str
    dst_stage: str
    kind: Literal[
        "data",
        "control",
        "barrier_aic",
        "barrier_aiv",
        "paired_ffts",
        "stream_event",
        "cross_rank_signal",
        "loop_lag",
    ] = "data"
    iteration_lag: int = 0
    barrier_id: int | Literal["no_barrier"] = "no_barrier"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "barrier_id": encode(self.barrier_id),
            "dst_stage": encode(self.dst_stage),
            "iteration_lag": encode(self.iteration_lag),
            "kind": encode(self.kind),
            "src_stage": encode(self.src_stage),
        }


_EMPTY_WORK = ResourceWorkTerms()


@dataclass(frozen=True, slots=True)
class _LeafStageSpecFields:
    stage_id: str
    work: ResourceWorkTerms = _EMPTY_WORK
    latency_ms: float = 0.0
    latency_from_first_service: bool = False
    coupled: bool = False
    priority: int = 0
    keep_empty: bool = False
    stream_id: int = 0
    caps: tuple[PipeCapTerm, ...] = ()
    placement: tuple[PipePlacement, ...] = ()
    cohort: Slot[CohortSpec] = EMPTY_SLOT
    allocations: tuple[BufferAllocation, ...] = ()
    deliveries: tuple[DeliveryTerm, ...] = ()
    hbm_accesses: tuple[DirectionalHbmAccess, ...] = ()
    stage_role: StageRole = StageRole.WORK


@dataclass(frozen=True, slots=True, init=False)
class LeafStageSpec(_LeafStageSpecFields):
    """One atomic scheduling stage inside a DAG, parallel branch, or periodic wave phase."""

    def __init__(
        self,
        stage_id: str,
        work: ResourceWorkTerms = _EMPTY_WORK,
        latency_ms: float = 0.0,
        latency_from_first_service: bool = False,
        coupled: bool = False,
        priority: int = 0,
        keep_empty: bool = False,
        stream_id: int = 0,
        caps: tuple[PipeCapTerm, ...] = (),
        placement: tuple[PipePlacement, ...] = (),
        cohort: Slot[CohortSpec] = EMPTY_SLOT,
        allocations: tuple[BufferAllocation, ...] = (),
        deliveries: tuple[DeliveryTerm, ...] = (),
        hbm_accesses: tuple[DirectionalHbmAccess, ...] = (),
        stage_role: StageRole | str = StageRole.WORK,
    ) -> None:
        role = stage_role if type(stage_role) is StageRole else StageRole(stage_role)
        _LeafStageSpecFields.__init__(
            self, stage_id, work, latency_ms, latency_from_first_service, coupled, priority,
            keep_empty, stream_id, caps, placement, cohort, allocations, deliveries,
            hbm_accesses, role,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocations": encode(self.allocations),
            "caps": encode(self.caps),
            "cohort": encode(self.cohort),
            "coupled": encode(self.coupled),
            "deliveries": encode(self.deliveries),
            "hbm_accesses": encode(self.hbm_accesses),
            "keep_empty": encode(self.keep_empty),
            "latency_from_first_service": encode(self.latency_from_first_service),
            "latency_ms": encode(self.latency_ms),
            "placement": encode(self.placement),
            "priority": encode(self.priority),
            "stage_id": encode(self.stage_id),
            "stage_role": encode(self.stage_role),
            "stream_id": encode(self.stream_id),
            "work": encode(self.work),
        }


@dataclass(frozen=True, slots=True)
class WavePhaseSpec:
    """One repeated phase inside a periodic-wave tile schedule (maps 1:1 to PipelinePhase / MsimWavePlan)."""

    phase_id: str
    stages: tuple[LeafStageSpec, ...]
    sync_edges: tuple[SyncEdge, ...] = ()
    repeat_count: int = 1
    is_drain: bool = False

    def __post_init__(self) -> None:
        if self.repeat_count < 1:
            raise ValueError(f"wave_phase_repeat_count_invalid:{self.phase_id}:{self.repeat_count}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "is_drain": encode(self.is_drain),
            "phase_id": encode(self.phase_id),
            "repeat_count": encode(self.repeat_count),
            "stages": encode(self.stages),
            "sync_edges": encode(self.sync_edges),
        }


@dataclass(frozen=True, slots=True)
class TileWaveSpec:
    """Periodic-wave core cohort schedule directly packable into C11 MsimWavePlan."""

    wave_signature_id: int
    owner_cores: tuple[int, ...]
    phases: tuple[WavePhaseSpec, ...]
    drain_phase: Slot[WavePhaseSpec] = field(default_factory=Slot.empty)
    slots_depth: int = 2
    wave_repeats: int = 1

    def __post_init__(self) -> None:
        if not self.owner_cores:
            raise ValueError("tile_wave_requires_owner_cores")
        if len(self.phases) > MAX_WAVE_PHASES:
            raise ValueError(f"tile_wave_phase_limit_exceeded:{len(self.phases)}>{MAX_WAVE_PHASES}")
        if not (1 <= self.slots_depth <= MAX_WAVE_SLOTS_DEPTH):
            raise ValueError(f"tile_wave_slots_depth_out_of_bounds:{self.slots_depth}")
        if self.wave_repeats < 1:
            raise ValueError(f"tile_wave_repeats_invalid:{self.wave_repeats}")


    def service_runs(self) -> Iterator[tuple[LeafStageSpec, int, int]]:
        """Expose sequential repetitions separately from independent owner templates."""
        for phase in (*self.phases, *self.drain_phase.entries):
            repeats = self.wave_repeats * phase.repeat_count
            for stage in phase.stages:
                yield stage, repeats, len(self.owner_cores)

    def stage_runs(self) -> Iterator[tuple[LeafStageSpec, int]]:
        """Count each actual execution, including the drain of every template."""
        for stage, repeats, owners in self.service_runs():
            yield stage, repeats * owners

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "drain_phase": encode(self.drain_phase),
            "owner_cores": encode(self.owner_cores),
            "phases": encode(self.phases),
            "slots_depth": encode(self.slots_depth),
            "wave_repeats": encode(self.wave_repeats),
            "wave_signature_id": encode(self.wave_signature_id),
        }


@dataclass(frozen=True, slots=True)
class ParallelBranchSpec:
    """One concurrent branch in a multi-stream or split-core parallel program."""

    branch_id: str
    stream_id: int
    stages: tuple[LeafStageSpec, ...] = ()
    sync_edges: tuple[SyncEdge, ...] = ()
    tile_waves: tuple[TileWaveSpec, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "branch_id": encode(self.branch_id),
            "stages": encode(self.stages),
            "stream_id": encode(self.stream_id),
            "sync_edges": encode(self.sync_edges),
            "tile_waves": encode(self.tile_waves),
        }


@dataclass(frozen=True, slots=True)
class NativePeerProtocolSpec:
    """Declarative specification for peer-coupled native programs (MC2 / SHMEM / HCCL / DMA)."""

    protocol_kind: Literal[
        "hccl_collective",
        "mc2_fullmesh",
        "mc2_hierarchy",
        "shmem_direct_peer",
        "cache_offload_dma",
        "urma_peer",
        "ubmem_peer",
    ]
    peer_ranks: tuple[int, ...]
    local_rank: int
    chunk_bytes: int
    num_chunks: int
    hop_startup_ms: float = 0.0
    status_sync_bytes: int = 0
    comm_quant_mode: int | Literal["default"] = "default"
    independent_buffers: bool = False
    queue_trace: Slot[UrmaQueueTrace] = field(default_factory=Slot.empty)
    incoming_peer_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.queue_trace.present and not (1 <= self.num_chunks <= MAX_NATIVE_PEER_CHUNKS):
            raise ValueError(
                f"native_peer_num_chunks_out_of_bounds:{self.num_chunks}>"
                f"{MAX_NATIVE_PEER_CHUNKS}"
            )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "chunk_bytes": encode(self.chunk_bytes),
            "comm_quant_mode": encode(self.comm_quant_mode),
            "hop_startup_ms": encode(self.hop_startup_ms),
            "incoming_peer_ranks": encode(self.incoming_peer_ranks),
            "independent_buffers": encode(self.independent_buffers),
            "local_rank": encode(self.local_rank),
            "num_chunks": encode(self.num_chunks),
            "peer_ranks": encode(self.peer_ranks),
            "protocol_kind": encode(self.protocol_kind),
            "queue_trace": encode(self.queue_trace),
            "status_sync_bytes": encode(self.status_sync_bytes),
        }


@dataclass(frozen=True, slots=True)
class LowerBoundFloor:
    """Irreducible kernel launch, setup, dispatch, or barrier lower-bound floor."""

    minimum_ms: float = 0.0
    setup_ms: float = 0.0
    dispatch_floor_ms: float = 0.0
    barrier_floor_ms: float = 0.0
    provenance: Literal[
        "none",
        "hardware_invocation",
        "p15_dispatch_envelope",
        "p13_sync_barrier",
        "mix_aic_coupled_floor",
        "hccl_startup",
    ] = "none"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "barrier_floor_ms": encode(self.barrier_floor_ms),
            "dispatch_floor_ms": encode(self.dispatch_floor_ms),
            "minimum_ms": encode(self.minimum_ms),
            "provenance": encode(self.provenance),
            "setup_ms": encode(self.setup_ms),
        }


@dataclass(frozen=True, slots=True)
class MemoryFootprintDelta:
    """Single authoritative memory residency, L2 hit/miss, HBM byte, and persistent delta record."""

    workspace_peak_bytes: int = 0
    l1_peak_bytes: int = 0
    l0a_peak_bytes: int = 0
    l0b_peak_bytes: int = 0
    l0c_peak_bytes: int = 0
    ub_peak_bytes: int = 0
    l2_working_set_bytes: int = 0
    l2_hit_bytes: int = 0
    l2_miss_bytes: int = 0
    hbm_read_bytes: int = 0
    hbm_write_bytes: int = 0
    persistent_delta_bytes: int = 0
    persistent_pool: Literal[
        "none",
        "kv_cache",
        "ssm_state",
        "conv_state",
        "gdn_checkpoint",
        "megamoe_symbuf",
        "ngram_history",
        "index_cache",
    ] = "none"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "hbm_read_bytes": encode(self.hbm_read_bytes),
            "hbm_write_bytes": encode(self.hbm_write_bytes),
            "l0a_peak_bytes": encode(self.l0a_peak_bytes),
            "l0b_peak_bytes": encode(self.l0b_peak_bytes),
            "l0c_peak_bytes": encode(self.l0c_peak_bytes),
            "l1_peak_bytes": encode(self.l1_peak_bytes),
            "l2_hit_bytes": encode(self.l2_hit_bytes),
            "l2_miss_bytes": encode(self.l2_miss_bytes),
            "l2_working_set_bytes": encode(self.l2_working_set_bytes),
            "persistent_delta_bytes": encode(self.persistent_delta_bytes),
            "persistent_pool": encode(self.persistent_pool),
            "ub_peak_bytes": encode(self.ub_peak_bytes),
            "workspace_peak_bytes": encode(self.workspace_peak_bytes),
        }


@dataclass(frozen=True, slots=True)
class ShippingTilingSpec:
    tile_m: int
    tile_n: int
    tile_k: int
    split_k: int = 1
    active_cores: int = 1
    swizzle_m: int = 1
    layout_a: StorageFormat = "ND"
    layout_b: StorageFormat = "ND"
    evidence_ref: str = ""

    def __post_init__(self) -> None:
        dimensions = (self.tile_m, self.tile_n, self.tile_k, self.split_k, self.active_cores, self.swizzle_m)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ModelingError("invalid_shipping_tiling_dimensions")
        if any(not is_format_token(layout) for layout in (self.layout_a, self.layout_b)):
            raise ModelingError("invalid_shipping_tiling_layout")
        if type(self.evidence_ref) is not str:
            raise ModelingError("invalid_shipping_tiling_evidence_ref")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "tile_m": encode(self.tile_m),
            "tile_n": encode(self.tile_n),
            "tile_k": encode(self.tile_k),
            "split_k": encode(self.split_k),
            "active_cores": encode(self.active_cores),
            "swizzle_m": encode(self.swizzle_m),
            "layout_a": encode(self.layout_a),
            "layout_b": encode(self.layout_b),
            "evidence_ref": encode(self.evidence_ref),
        }


@dataclass(frozen=True, slots=True)
class ActiveCoreDoubleBufferSpec:
    active_cores: int
    total_cores: int
    buffer_slots: int = 2
    k_steps_per_tile: int = 1
    tile_waves: int = 1
    dram_read_cap_bytes_per_s: float = 0.0
    mte_read_cap_bytes_per_s: float = 0.0
    first_miss_rtt_ns: float = 0.0

    def __post_init__(self) -> None:
        counts = (self.active_cores, self.total_cores, self.buffer_slots, self.k_steps_per_tile, self.tile_waves)
        if any(type(value) is not int or value < 1 for value in counts) or self.active_cores > self.total_cores:
            raise ModelingError("invalid_active_core_double_buffer_counts")
        supply = (self.dram_read_cap_bytes_per_s, self.mte_read_cap_bytes_per_s, self.first_miss_rtt_ns)
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in supply):
            raise ModelingError("invalid_active_core_double_buffer_supply")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_cores": encode(self.active_cores),
            "total_cores": encode(self.total_cores),
            "buffer_slots": encode(self.buffer_slots),
            "k_steps_per_tile": encode(self.k_steps_per_tile),
            "tile_waves": encode(self.tile_waves),
            "dram_read_cap_bytes_per_s": encode(self.dram_read_cap_bytes_per_s),
            "mte_read_cap_bytes_per_s": encode(self.mte_read_cap_bytes_per_s),
            "first_miss_rtt_ns": encode(self.first_miss_rtt_ns),
        }


@dataclass(frozen=True, slots=True)
class LeafExecutionProgram:
    """Frozen L0 execution program emitted by every L3 OperatorPhysicsKernel.build_program()."""

    occurrence_key: OccurrenceKey
    family: KernelFamily
    implementation_id: str
    execution_kind: Literal["dag", "parallel_branches", "periodic_waves", "native_peer"]
    total_work: ResourceWorkTerms
    lineage: CaptureAndCalibrationLineage
    stream_overlap: StreamOverlapContract
    emitted_ports: tuple[TensorPortContract, ...] = ()
    stages: tuple[LeafStageSpec, ...] = ()
    sync_edges: tuple[SyncEdge, ...] = ()
    branches: tuple[ParallelBranchSpec, ...] = ()
    tile_waves: tuple[TileWaveSpec, ...] = ()
    native_peer: Slot[NativePeerProtocolSpec] = field(default_factory=Slot.empty)
    floor: LowerBoundFloor = field(default_factory=LowerBoundFloor)
    memory_delta: MemoryFootprintDelta = field(default_factory=MemoryFootprintDelta)
    hbm_bus_policy: Literal["coupled_directional", "legacy_scalar", "l2_bypass"] = (
        "coupled_directional"
    )
    use_c11_wave_accel: bool = False
    useful_flops: Metric[tuple[tuple[ComputePrecision, float], ...]] = field(default_factory=Metric.unobserved)
    schema_version: Literal["sim.leaf_program/1"] = field(
        init=False, default="sim.leaf_program/1"
    )
    shipping_tiling: Slot[ShippingTilingSpec] = EMPTY_SLOT
    double_buffer: Slot[ActiveCoreDoubleBufferSpec] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.execution_kind == "native_peer" and not self.native_peer.present:
            raise ValueError("native_peer_execution_requires_protocol_spec")
        if self.use_c11_wave_accel and not self.tile_waves and not any(
            b.tile_waves for b in self.branches
        ):
            raise ValueError("c11_wave_accel_requires_tile_waves")

    def service_runs(self) -> Iterator[tuple[LeafStageSpec, int, int]]:
        """Return a stage, its sequential repetitions and its independent owner count."""
        yield from ((stage, 1, 1) for stage in self.stages)
        for wave in self.tile_waves:
            yield from wave.service_runs()
        for branch in self.branches:
            yield from ((stage, 1, 1) for stage in branch.stages)
            for wave in branch.tile_waves:
                yield from wave.service_runs()

    def stage_runs(self) -> Iterator[tuple[LeafStageSpec, int]]:
        """Stream exact stage multiplicities without expanding periodic waves."""
        for stage, repeats, owners in self.service_runs():
            yield stage, repeats * owners

    def bind_vector_service(self, peaks_tflops: dict[str, float]) -> LeafExecutionProgram:
        """Convert tagged stage work to equivalent operations on the shared vector row."""
        if not any(stage.work.aiv_ops_by_dtype for stage, _ in self.stage_runs()):
            return self
        vector_ops_per_us = peaks_tflops["vector"] * 1e6

        def stage_service(stage: LeafStageSpec) -> LeafStageSpec:
            if not stage.work.aiv_ops_by_dtype:
                return stage
            return replace(stage, work=replace(stage.work, aiv_ops=stage.work.vector_time_us(
                peaks_tflops) * vector_ops_per_us))

        def phase_service(phase: WavePhaseSpec) -> WavePhaseSpec:
            return replace(phase, stages=tuple(map(stage_service, phase.stages)))

        def wave_service(wave: TileWaveSpec) -> TileWaveSpec:
            return replace(wave, phases=tuple(map(phase_service, wave.phases)),
                           drain_phase=Slot(tuple(map(phase_service, wave.drain_phase.entries))))

        return replace(self, stages=tuple(map(stage_service, self.stages)), tile_waves=tuple(map(wave_service, self.tile_waves)),
                       branches=tuple(replace(branch, stages=tuple(map(stage_service, branch.stages)),
                                              tile_waves=tuple(map(wave_service, branch.tile_waves)))
                                      for branch in self.branches))

    @property
    def core_type(self) -> CoreType:
        """Derive execution core class solely from scheduled stages and total work."""
        runs = tuple(self.stage_runs())
        work = self.total_work
        if (work.aicpu_ms > 0
                or any(stage.work.aicpu_ms > 0 or stage.stage_role is StageRole.AICPU
                       or any(place.pipe == "aicpu" for place in stage.placement)
                       for stage, _ in runs)):
            return "AICPU"
        has_aic = (
            work.total_aic_flops > 0 or work.mte1_bytes > 0 or work.mte2_aic_bytes > 0
            or work.fixpipe_bytes > 0
            or any(term.pipe in _AIC_EXTENDED_PIPES for term in work.extended)
            or any(
                stage.work.total_aic_flops > 0 or stage.work.mte1_bytes > 0
                or stage.work.mte2_aic_bytes > 0 or stage.work.fixpipe_bytes > 0
                or stage.stage_role is StageRole.FIXPIPE_SETUP
                or any(place.pipe in _AIC_CORE_PIPES for place in stage.placement)
                or any(access.copy_pipe in _AIC_COPY_PIPES for access in stage.hbm_accesses)
                or any(term.pipe in _AIC_EXTENDED_PIPES for term in stage.work.extended)
                for stage, _ in runs
            )
        )
        has_stage_aiv = any(
            stage.work.total_aiv_ops > 0 or stage.work.mte2_aiv_bytes > 0 or stage.work.mte3_bytes > 0
            or any(place.pipe in _AIV_CORE_PIPES for place in stage.placement)
            or any(access.copy_pipe in _AIV_COPY_PIPES for access in stage.hbm_accesses)
            or any(term.pipe in _AIV_EXTENDED_PIPES for term in stage.work.extended)
            for stage, _ in runs
        )
        has_total_aiv = (
            work.total_aiv_ops > 0 or work.mte2_aiv_bytes > 0 or work.mte3_bytes > 0
            or any(term.pipe in _AIV_EXTENDED_PIPES for term in work.extended)
        )
        has_link = (
            work.hccl_bytes > 0 or bool(work.fabric_work)
            or any(term.pipe in _FABRIC_CORE_PIPES or term.fabric.present for term in work.extended)
            or self.execution_kind == "native_peer"
            or any(
                stage.work.hccl_bytes > 0 or bool(stage.work.fabric_work)
                or any(term.pipe in _FABRIC_CORE_PIPES or term.fabric.present for term in stage.work.extended)
                for stage, _ in runs
            )
        )
        has_aiv = has_stage_aiv or (not has_link and has_total_aiv)
        if has_aic and has_aiv:
            return "MIX"
        if has_aic:
            return "AIC"
        if has_link and (
            self.execution_kind == "native_peer"
            or self.family == "moe_transport"
            or not has_stage_aiv
        ):
            return "HCCL"
        if has_aiv:
            return "AIV"
        if has_link:
            return "HCCL"
        has_any_work = (
            work.total_hbm_bytes > 0 or work.l2_bytes > 0 or bool(work.extended)
            or any(
                stage.work.total_hbm_bytes > 0 or stage.work.l2_bytes > 0
                or bool(stage.hbm_accesses) or bool(stage.work.extended) or stage.latency_ms > 0
                for stage, _ in runs
            )
        )
        if not runs and not has_any_work:
            return "LAUNCH"
        return "AIV"

    @property
    def program_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "branches": encode(self.branches),
            "double_buffer": encode(self.double_buffer),
            "emitted_ports": encode(self.emitted_ports),
            "execution_kind": encode(self.execution_kind),
            "family": encode(self.family),
            "floor": encode(self.floor),
            "hbm_bus_policy": encode(self.hbm_bus_policy),
            "implementation_id": encode(self.implementation_id),
            "lineage": encode(self.lineage),
            "memory_delta": encode(self.memory_delta),
            "native_peer": encode(self.native_peer),
            "occurrence_key": encode(self.occurrence_key),
            "schema_version": encode(self.schema_version),
            "shipping_tiling": encode(self.shipping_tiling),
            "stages": encode(self.stages),
            "stream_overlap": encode(self.stream_overlap),
            "sync_edges": encode(self.sync_edges),
            "tile_waves": encode(self.tile_waves),
            "total_work": encode(self.total_work),
            "use_c11_wave_accel": encode(self.use_c11_wave_accel),
            "useful_flops": encode(self.useful_flops),
        }
