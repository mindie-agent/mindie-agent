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
from typing import Literal

from .bindings import OccurrenceKey, cached_canonical_sha256
from .leaf_linkage import (
    CaptureAndCalibrationLineage,
    StreamOverlapContract,
    TensorPortContract,
    UrmaQueueTrace,
)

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
    "h2d_dma",
    "d2h_dma",
    "offload_ssd",
    "hccl_tx",
    "hccl_rx",
    "switch_plane",
    "stars_issue",
]

PipeName = PrimaryPipeName | ExtendedPipeName
WorkUnit = Literal["flops", "ops", "bytes", "lanes", "instructions", "calls", "ms", "row_fraction"]
BufferPoolKind = Literal["l1", "l0a", "l0b", "l0c", "ub", "l2", "hbm", "ssbuffer"]


@dataclass(frozen=True, slots=True)
class PipeWorkTerm:
    """Typed demand on a specialized A5 REG/SIMT/service-mode/DMA/HCCL pipe."""

    pipe: ExtendedPipeName
    amount: float
    unit: WorkUnit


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

    @property
    def total_aiv_ops(self) -> float:
        return sum(ops for _, ops in self.aiv_ops_by_dtype) if self.aiv_ops_by_dtype else self.aiv_ops

    def vector_time_us(self, peaks_tflops: dict[str, float]) -> float:
        if not self.total_aiv_ops:
            return 0.0
        peak = peaks_tflops["vector"]
        if self.aiv_ops_by_dtype:
            return sum(ops / (peaks_tflops.get(dtype, peak) * 1e6) for dtype, ops in self.aiv_ops_by_dtype)
        return self.aiv_ops / (peak * 1e6)

    @property
    def total_aic_flops(self) -> float:
        return sum(flops for _, flops in self.aic_flops)

    @property
    def total_hbm_bytes(self) -> float:
        return self.hbm_read_bytes + self.hbm_write_bytes


@dataclass(frozen=True, slots=True)
class BufferAllocation:
    """On-chip / off-chip buffer grant or release (lowers 1:1 to Engine Allocation / MsimSlotGen)."""

    name: str
    pool: BufferPoolKind
    size_bytes: int
    units: tuple[int, ...] = (0,)
    action: Literal["acquire", "release"] = "acquire"
    lifetime: Literal["stage", "slot", "invocation"] = "stage"


@dataclass(frozen=True, slots=True)
class PipeCapTerm:
    """Explicit per-pipe service rate ceiling (lowers 1:1 to Stage.caps / MsimWavePlan.lnk_cap)."""

    pipe: PipeName
    max_rate: float


@dataclass(frozen=True, slots=True)
class PipePlacement:
    """Explicit unit placement mask (lowers 1:1 to Stage.placement / MsimWavePlan.core_res_units)."""

    pipe: PipeName
    units: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CohortSpec:
    """Symmetric merged owner cohort metadata with mid-flight split-safety descriptors."""

    cohort_size: int = 1
    widened_pipes: tuple[PipeName, ...] = ()
    member_units: tuple[tuple[PipeName, tuple[tuple[int, ...], ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class DeliveryTerm:
    """Directional byte/work delivery counter increment (lowers 1:1 to Stage.deliveries / MsimDelivery)."""

    counter_id: str
    amount: float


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
    barrier_id: int | None = None


@dataclass(frozen=True, slots=True)
class LeafStageSpec:
    """One atomic scheduling stage inside a DAG, parallel branch, or periodic wave phase."""

    stage_id: str
    work: ResourceWorkTerms = field(default_factory=ResourceWorkTerms)
    latency_ms: float = 0.0
    latency_from_first_service: bool = False
    coupled: bool = False
    priority: int = 0
    keep_empty: bool = False
    stream_id: int = 0
    caps: tuple[PipeCapTerm, ...] = ()
    placement: tuple[PipePlacement, ...] = ()
    cohort: CohortSpec | None = None
    allocations: tuple[BufferAllocation, ...] = ()
    deliveries: tuple[DeliveryTerm, ...] = ()
    hbm_accesses: tuple[DirectionalHbmAccess, ...] = ()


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


@dataclass(frozen=True, slots=True)
class TileWaveSpec:
    """Periodic-wave core cohort schedule directly packable into C11 MsimWavePlan."""

    wave_signature_id: int
    owner_cores: tuple[int, ...]
    phases: tuple[WavePhaseSpec, ...]
    drain_phase: WavePhaseSpec | None = None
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


    def stage_runs(self) -> Iterator[tuple[LeafStageSpec, int]]:
        for phase in self.phases:
            yield from ((stage, self.wave_repeats * phase.repeat_count) for stage in phase.stages)
        if self.drain_phase is not None:
            yield from ((stage, self.drain_phase.repeat_count) for stage in self.drain_phase.stages)


@dataclass(frozen=True, slots=True)
class ParallelBranchSpec:
    """One concurrent branch in a multi-stream or split-core parallel program."""

    branch_id: str
    stream_id: int
    stages: tuple[LeafStageSpec, ...] = ()
    sync_edges: tuple[SyncEdge, ...] = ()
    tile_waves: tuple[TileWaveSpec, ...] = ()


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
    comm_quant_mode: int | None = None
    independent_buffers: bool = False
    queue_trace: UrmaQueueTrace | None = None
    incoming_peer_ranks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.queue_trace is None and not (1 <= self.num_chunks <= MAX_NATIVE_PEER_CHUNKS):
            raise ValueError(
                f"native_peer_num_chunks_out_of_bounds:{self.num_chunks}>"
                f"{MAX_NATIVE_PEER_CHUNKS}"
            )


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


@dataclass(frozen=True, slots=True)
class LeafExecutionProgram:
    """Frozen L0 execution program emitted by every L3 OperatorPhysicsKernel.build_program()."""

    occurrence_key: OccurrenceKey
    family: str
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
    native_peer: NativePeerProtocolSpec | None = None
    floor: LowerBoundFloor = field(default_factory=LowerBoundFloor)
    memory_delta: MemoryFootprintDelta = field(default_factory=MemoryFootprintDelta)
    hbm_bus_policy: Literal["coupled_directional", "legacy_scalar", "l2_bypass"] = (
        "coupled_directional"
    )
    use_c11_wave_accel: bool = False
    useful_flops: tuple[tuple[ComputePrecision, float], ...] | None = None
    schema_version: Literal["sim.leaf_program/1"] = field(
        init=False, default="sim.leaf_program/1"
    )
    _digest_cache: str = field(
        default="", init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if self.execution_kind == "native_peer" and self.native_peer is None:
            raise ValueError("native_peer_execution_requires_protocol_spec")
        if self.use_c11_wave_accel and not self.tile_waves and not any(
            b.tile_waves for b in self.branches
        ):
            raise ValueError("c11_wave_accel_requires_tile_waves")

    def stage_runs(self) -> Iterator[tuple[LeafStageSpec, int]]:
        """Stream exact stage multiplicities without expanding periodic waves."""
        yield from ((stage, 1) for stage in self.stages)
        for wave in self.tile_waves:
            yield from wave.stage_runs()
        for branch in self.branches:
            yield from ((stage, 1) for stage in branch.stages)
            for wave in branch.tile_waves:
                yield from wave.stage_runs()

    def bind_vector_service(self, peaks_tflops: dict[str, float]) -> LeafExecutionProgram:
        """Convert tagged stage work to equivalent operations on the shared vector row."""
        if not any(stage.work.aiv_ops_by_dtype for stage, _ in self.stage_runs()):
            return self
        vector_ops_per_us = peaks_tflops["vector"] * 1e6

        def stage_service(stage):
            if not stage.work.aiv_ops_by_dtype:
                return stage
            return replace(stage, work=replace(stage.work, aiv_ops=stage.work.vector_time_us(
                peaks_tflops) * vector_ops_per_us))

        def phase_service(phase):
            return replace(phase, stages=tuple(map(stage_service, phase.stages)))

        def wave_service(wave):
            return replace(wave, phases=tuple(map(phase_service, wave.phases)),
                           drain_phase=phase_service(wave.drain_phase) if wave.drain_phase is not None else None)

        return replace(self, stages=tuple(map(stage_service, self.stages)), tile_waves=tuple(map(wave_service, self.tile_waves)),
                       branches=tuple(replace(branch, stages=tuple(map(stage_service, branch.stages)),
                                              tile_waves=tuple(map(wave_service, branch.tile_waves)))
                                      for branch in self.branches))

    @property
    def program_sha256(self) -> str:
        return cached_canonical_sha256(self)
