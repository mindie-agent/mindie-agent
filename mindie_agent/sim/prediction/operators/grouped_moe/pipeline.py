# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped matrix issue and expert tile pipelines.

[Role] Issue per-owner loads, casts, Cube work and partial publications in stream order.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import gcd

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_enums import (
    ComputeKind,
    Int4Expansion,
    OperandName,
    PhysicalLayout,
    PrimitiveMode,
    TransferPipe,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalPort,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    matrix_fixpipe_terms,
    matrix_handoff_ms,
    matrix_load_cap,
    matrix_paired_aivs,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import operator_choice

from .panels import (
    _ACCUMULATOR_BYTES,
    _ANTIQ_REGISTER_BYTES,
    _CUBE_FRACTAL_BITS,
    _CUBE_FRACTAL_MN,
    _FP32_BYTES,
    _INT8_C0,
    _MX_CAST_TRANS_ID_BYTES,
    _NZ_LAYOUTS,
    _PACKED_SCALE_BYTES,
    _PING_PONG_SLOTS,
    ExpandedInt4,
    _align,
    _Antiquant,
    _bits,
    _ceildiv,
    _cold_antiquant_cap,
    _dtype,
    _expert_interval_ms,
    _MatrixWork,
    _nd_first_stripe_ms,
    _operand_bytes,
    _PostInputs,
    _row_bytes,
)

_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)


_DEQUANT_UB_LINE_BYTES = 32


_DEQUANT_CAST_SCALE_NARROW_OPS = 4
_MSD_MERGE_OPS = 5  # High ×16, low add, bias add, token multiply, BF16 cast.


_MSD_GROUP_OPS = 4  # A half cast and a scale multiply for each partial.
_MSD_API_CASTS = 2  # Only the final high/low streams are cast to float.
_MSD_SPLIT_FP16_OPS = 6  # Two casts + one arithmetic instruction per half.
_MSD_SHORT_M = 32  # GroupedMatmulTiling, short-M split and vBaseM.


_GMM_WORKSPACE_ALIGNMENT = 512  # MSD row sums and S8S4 GM segments.
_MSD_UB_ELEMENTS = 32 * 256
_MSD_UB_REST_BYTES = 9 * _MSD_UB_ELEMENTS
_MSD_MASK_BYTES = 256
_MSD_PRE_ROW_BYTES = 8  # X, packed high/low, half and aliased FP32 scratch.
_TOKEN_SCALE_OPS = 3  # Widen, scale, narrow.
_PARTIAL_BYTES = 2  # A8W4 MSD and A4W4 both publish half through Fixpipe.
_INT4_LINEAR_TILE = 24 * 1024  # Arch35 Int4{Weight,Tensor}ToInt8Preprocess.
_INT4_NZ_TILE = 2 * 16 * 64
_INT8_NZ_TILE = 16 * 32
_UNPACK_CAST_BYTES = _PARTIAL_BYTES + 1  # FP16 intermediate and signed INT8 output.
_A3_UNPACK_HALF_UB = 96 * 1024  # A8W4Pre overlays the cast/output buffers.
_S4S4_TILE_SLOTS = 4  # S4S4_MMOUT_PIPELINE
_S4S4_EPILOGUE_BYTES = 24  # CalUbDivideS4S4, bytes per 16-row vector tile element.
_S4S4_TOKEN_QUEUE_BYTES = 8
_S8S4_REDUCE_WORK_ELEMENTS = 256
_S4S4_SCALE_FILL_ELEMENTS = 256


_FOLDED_PANEL_MIN_BATCHES = 3  # Prologue (1) + steady (N-2) + tail (1) folds only batches > 3.
_TILE_OFFSET_OPS = 3  # Output tile A, B and C coordinates.


_MAX_PANEL_PIPELINE_BATCHES = 32  # Bound replay stages independently of bank size.
_A8W4_K_UNIT = 64  # Arch22 INT4 packed K-alignment (32 bytes = 64 nibbles).


_FP8_BLOCK_ACCUM_OPS = 2  # Scale multiply + running FP32 accumulate per K group.
_OPS_PER_TFLOP = 1e12


def _read(die: int, arch: DieMicroarchSpec, logical: int, hits: int = 0, *,
          vector: bool = False, bypass: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
    misses = logical - hits
    return DirectionalHbmAccess(die, "read", logical, logical, hits, misses, arch.l2_sector_bytes,
                                misses, "mte2_aiv" if vector else "mte2_aic", l2_bypass=bypass,
                                operand_port=operand_port)


def _write(die: int, arch: DieMicroarchSpec, size: int, *, vector: bool,
           operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, "write", size, size, 0, size, arch.l2_sector_bytes,
                                size, "mte3" if vector else "fixpipe", operand_port=operand_port)


def _owner_mte1_cap(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, matrix: _MatrixWork, spec: MatrixKernelSpec,
    precision: ComputePrecision, *, mx: bool,
) -> PipeCapTerm:
    """Project the slowest private LoadData stream onto the total transferred bytes."""
    service_ms = 0.0
    for a_bytes, b_bytes, scales in matrix.owner_l0_bytes:
        cap = matrix_load_cap(
            hw, arch, 1, a_bytes=a_bytes, b_bytes=b_bytes, scale_bytes=scales,
            transpose_a=spec.transpose_a, transpose_b=spec.transpose_b,
            fp4=mx and _bits(precision) == 4, native_mx=mx,
        )
        # LoadData2DMx serializes paired scales on the same owner's MTE1.
        transferred = a_bytes + b_bytes + (scales if mx else 0)
        service_ms = max(service_ms, transferred / cap.max_rate)
    return PipeCapTerm("mte1", matrix.mte1_bytes / service_ms, rate_scope="chip_total")


def _panel_pipeline(
    pipes: tuple[LeafStageSpec, ...], batches: int, *, expert_interval_ms: float = 0.0,
    prefetch_slots: int = _PING_PONG_SLOTS,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Replay panel cohorts with ordered pipes and bounded producer buffers."""
    stages = []
    edges: list[SyncEdge] = []
    panel_ids: list[tuple[str, ...]] = []
    for batch in range(batches):
        def share(amount: float, batch: int = batch) -> float:
            # Integer bytes and issue counts split exactly. Preserve the
            # fractional P09-equivalent work on the final cohort.
            end = amount if batch + 1 == batches else amount * (batch + 1) // batches
            return end - amount * batch // batches

        def access_share(access: DirectionalHbmAccess) -> DirectionalHbmAccess:
            hit, miss = int(share(access.hit_bytes)), int(share(access.miss_bytes))
            return replace(access, logical_bytes=hit + miss, aligned_bytes=hit + miss,
                           hit_bytes=hit, miss_bytes=miss, dram_service_bytes=miss)

        ids = tuple(pipe.stage_id if batch == 0 else f"{pipe.stage_id}_{batch}" for pipe in pipes[:-1])
        ids += (pipes[-1].stage_id if batch == batches - 1 else f"{pipes[-1].stage_id}_{batch}",)
        for name, pipe in zip(ids, pipes, strict=True):
            work = pipe.work
            stages.append(replace(pipe, stage_id=name, latency_ms=pipe.latency_ms / batches,
                                  work=ResourceWorkTerms(
                                      aic_flops=tuple((dtype, share(ops)) for dtype, ops in work.aic_flops),
                                      aiv_ops=share(work.aiv_ops),
                                      aiv_ops_by_dtype=tuple((dtype, share(ops)) for dtype, ops in work.aiv_ops_by_dtype),
                                      mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                                      fixpipe_bytes=share(work.fixpipe_bytes),
                                      extended=tuple(replace(term, amount=share(term.amount)) for term in work.extended),
                                  ), hbm_accesses=tuple(map(access_share, pipe.hbm_accesses))))
        edges.extend(SyncEdge(src, dst) for src, dst in pairwise(ids))
        if panel_ids:
            edges.extend(SyncEdge(src, dst) for src, dst in zip(panel_ids[-1], ids, strict=True))
        for index, dst in enumerate(ids[:-1]):
            # Three-stage L1 can refill A/B while L0 still ping-pongs.
            lag = prefetch_slots if index == 0 else _PING_PONG_SLOTS
            if batch >= lag:
                edges.append(SyncEdge(panel_ids[-lag][index + 1], dst))
        panel_ids.append(ids)
    if expert_interval_ms and batches > 1:
        # The first load has already primed the loop. Gate the final L0
        # feed on the remaining launch intervals, in parallel with all the
        # measured services. No extra issue work or wall-clock surcharge.
        ready = LeafStageSpec("expert_queue_ready", latency_ms=expert_interval_ms * (batches - 1) / batches,
                              keep_empty=True, stage_role=StageRole.SYNC)
        stages.insert(1, ready)
        edges.extend((SyncEdge(panel_ids[0][0], ready.stage_id), SyncEdge(ready.stage_id, panel_ids[-1][1])))
    return tuple(stages), tuple(edges)


def _folded_panel_pipeline(
    pipes: tuple[LeafStageSpec, ...], batches: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Fold ``batches > 3`` panel pipelines into prologue (1) + parallel steady (N-2) + tail (1).

    Conserves every resource/HBM term bit-exactly while keeping exact tandem-pipeline makespan
    and bounding total per-core stages to ``3 * len(pipes)``.
    """
    if batches <= _FOLDED_PANEL_MIN_BATCHES:
        return _panel_pipeline(pipes, batches)
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    phase_ids: list[tuple[str, ...]] = []
    bounds = ((0, 1), (1, batches - 1), (batches - 1, batches))
    for phase_idx, (lo, hi) in enumerate(bounds):
        weight = hi - lo

        def share(amount: float, lo: int = lo, hi: int = hi, weight: int = weight) -> float:
            if isinstance(amount, int):
                return amount * hi // batches - amount * lo // batches
            return amount * weight / batches

        def access_share(access: DirectionalHbmAccess, lo: int = lo, hi: int = hi) -> DirectionalHbmAccess:
            hit = access.hit_bytes * hi // batches - access.hit_bytes * lo // batches
            miss = access.miss_bytes * hi // batches - access.miss_bytes * lo // batches
            return replace(
                access, logical_bytes=hit + miss, aligned_bytes=hit + miss,
                hit_bytes=hit, miss_bytes=miss, dram_service_bytes=miss,
            )

        if phase_idx == 0:
            ids = tuple(pipe.stage_id for pipe in pipes[:-1]) + (f"{pipes[-1].stage_id}_0",)
        elif phase_idx == 1:
            ids = tuple(f"{pipe.stage_id}_steady" for pipe in pipes)
        else:
            ids = tuple(f"{pipe.stage_id}_tail" for pipe in pipes[:-1]) + (pipes[-1].stage_id,)
        for name, pipe in zip(ids, pipes, strict=True):
            work = pipe.work
            stages.append(replace(
                pipe, stage_id=name, latency_ms=pipe.latency_ms * weight / batches,
                work=ResourceWorkTerms(
                    aic_flops=tuple((dtype, share(ops)) for dtype, ops in work.aic_flops),
                    aiv_ops=share(work.aiv_ops),
                    aiv_ops_by_dtype=tuple((dtype, share(ops)) for dtype, ops in work.aiv_ops_by_dtype),
                    mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                    fixpipe_bytes=share(work.fixpipe_bytes),
                    extended=tuple(replace(term, amount=share(term.amount)) for term in work.extended),
                ),
                hbm_accesses=tuple(map(access_share, pipe.hbm_accesses)),
            ))
        if phase_idx != 1:
            edges.extend(SyncEdge(src, dst) for src, dst in pairwise(ids))
        if phase_ids:
            edges.extend(SyncEdge(src, dst) for src, dst in zip(phase_ids[-1], ids, strict=True))
        phase_ids.append(ids)
    return tuple(stages), tuple(edges)


def _sync_all(hw: ResolvedHardwareEnv, name: str, *, count: int = 1) -> LeafStageSpec:
    barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
    if not barrier.found and hw.primitive_binding.mode != PrimitiveMode.DISABLED.value:
        raise ModelingError("sync_latency_unpriced:P13_crosscore_sync:mode0_aiv_barrier_ns")
    return LeafStageSpec(name, latency_ms=count * barrier.value_or(0.0) / 1e6, keep_empty=True, stage_role=StageRole.SYNC)


@dataclass(frozen=True, slots=True)
class _GmmPath:
    msd: bool
    msd_vector: bool
    msd_cv11: bool
    unpack_bank: bool
    a4w4: bool
    mx_cast: bool
    mx_resplit: bool
    paired_gate: bool
    tensor_api: bool
    mixed_output: bool
    aligned_cast: bool
    strips: int
    workspace: int
    k_groups: int = 1
    fp8_block_k: int = 0
    has_nonempty_bias: bool = False


def _bank_bytes(spec: MatrixKernelSpec, expanded: ExpandedInt4) -> tuple[int, int]:
    """Physical source/destination sizes per bank across an INT4→INT8 pass."""
    nz = spec.layout_b in _NZ_LAYOUTS
    if nz and expanded != Int4Expansion.NONE.value:
        # Arch35 always publishes a canonical K16/N32 NZ workspace.
        c0 = _INT8_C0 if expanded == Int4Expansion.S8S4.value or spec.layout_b == PhysicalLayout.FRACTAL_NZ_C0_32.value else _A8W4_K_UNIT
        outer, inner = (spec.n, spec.k) if spec.transpose_b else (spec.k, spec.n)
        return (_align(outer, _CUBE_FRACTAL_MN) * _align(inner, c0) // 2,
                _align(spec.k, _CUBE_FRACTAL_MN) * _align(spec.n, _INT8_C0))
    return (_operand_bytes(spec.n, spec.k, "int4", nz=nz, transpose=spec.transpose_b),
            _operand_bytes(spec.n, spec.k, "int8", nz=nz, transpose=spec.transpose_b))


def _expand_int4(hw: ResolvedHardwareEnv, die: int, name: str, elements: int, packed: int,
                 port: Slot[PortName], vectors: tuple[int, ...], *, nz: bool, columns: int,
                 transposed: bool = False, c032: bool = False) -> tuple[LeafStageSpec, int]:
    """Int4{Weight,Tensor}ToInt8Preprocess and Arch22 GMM A8W4Pre use two casts via half."""
    arch = hw.microarch.value
    tile = _INT4_NZ_TILE if nz else _INT4_LINEAR_TILE
    aligned = _align(2 * packed if nz and arch.has_ub_to_l1 else elements, _A8W4_K_UNIT)
    n_halves = 0
    if arch.has_ub_to_l1:
        # One queue each for packed input, half scratch, and INT8 output.
        scratch = tile // 2 + _UNPACK_CAST_BYTES * tile + (_INT8_NZ_TILE if nz else 0)
        # KN C0=64 splits one tile in two and KN C0=32 streams both
        # halves. Transposed NZ pairs N16 blocks at the input C0 width.
        if nz and transposed == c032:
            tile //= 2
        if nz and transposed:
            # One task merges up to two adjacent N16 halves for each K block.
            n_halves = _ceildiv(columns, _CUBE_FRACTAL_MN)
            tasks = aligned // (tile // 2 * n_halves) * _ceildiv(n_halves, 2)
        else:
            tasks = _ceildiv(aligned, tile)
    else:
        scratch = 2 * _A3_UNPACK_HALF_UB
        tasks = _ceildiv(columns, _A8W4_K_UNIT)
    if scratch > arch.ub_bytes:
        raise ModelingError("grouped_int4_unpack_exceeds_ub")
    owners = vectors[:tasks]
    work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp16", aligned), ("int8", aligned)))
    cast = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
    # Work item i belongs to owner i mod P. If the last wave contains a
    # single partial item it is the only remaining work on its owner.
    if arch.has_ub_to_l1:
        full_waves, tail = divmod(aligned, len(owners) * tile)
        critical = full_waves * tile + min(tail, tile)
        if n_halves % 2:
            # The last task in every K block converts just one N16 half.
            # Count its owner progression over a single modular period.
            stride = _ceildiv(n_halves, 2)
            period = len(owners) // gcd(stride, len(owners))
            blocks = tasks // stride
            loads = [_ceildiv(tasks - i, len(owners)) * tile for i in range(len(owners))]
            for i in range(min(period, blocks)):
                loads[((i + 1) * stride - 1) % len(owners)] -= _ceildiv(blocks - i, period) * (tile // 2)
            critical = max(loads)
    else:
        # Arch22 assigns N stripes, iterating all banks on the same owner.
        full_waves, tail = divmod(columns, len(owners) * _A8W4_K_UNIT)
        critical = _ceildiv(aligned * (full_waves * _A8W4_K_UNIT + min(tail, _A8W4_K_UNIT)), columns)
    if not cast.found and hw.primitive_binding.mode != PrimitiveMode.DISABLED.value:
        raise ModelingError("grouped_int4_unpriced_cast:P09_vec_reduce_cast")
    cast_ms = _UNPACK_CAST_BYTES * critical * 1_000 / cast.value if cast.found else 0.0
    return LeafStageSpec(
        name, work, latency_ms=cast_ms, latency_from_first_service=True,
        placement=(PipePlacement("mte2_aiv", owners), PipePlacement("aiv", owners), PipePlacement("mte3", owners)),
        hbm_accesses=(_read(die, arch, packed, vector=True, operand_port=port),
                      _write(die, arch, elements, vector=True)),
    ), scratch


def _expand_channel_scales(arch: DieMicroarchSpec, die: int, elements: int, scale_bytes: int,
                           out: DTypeCode, port: Slot[PortName], vectors: tuple[int, ...]) -> LeafStageSpec:
    """A8W4FakeQuantPreProcess::ScaleProcess also visits empty banks."""
    narrowed = out == DTypeCode.BF16
    if scale_bytes not in {elements * _PACKED_SCALE_BYTES, elements * _FP32_BYTES}:
        raise ModelingError("grouped_a8w4_invalid_channel_scale_plane")
    packed = scale_bytes == elements * _PACKED_SCALE_BYTES
    # The high float of each packed uint64 pair is zero. PairReduceSum
    # extracts the channel scale, then the BF16-output kernel narrows it.
    ops: tuple[tuple[ComputePrecision, float], ...] = (("fp32", elements),) if packed else ()
    if narrowed:
        ops += (("bf16", elements),)
    return LeafStageSpec(
        "unpack_channel_scales", ResourceWorkTerms(aiv_ops_by_dtype=ops),
        placement=(
            PipePlacement("mte2_aiv", vectors[:elements]),
            PipePlacement("aiv", vectors[:elements]),
            PipePlacement("mte3", vectors[:elements]),
        ),
        hbm_accesses=(_read(die, arch, scale_bytes, vector=True, operand_port=port),
                      _write(die, arch, elements * (_PARTIAL_BYTES if narrowed else _FP32_BYTES), vector=True)),
    )


def _msd_ub(k: int, n_tile: int, banks: int, groups: int, *, offset: bool, vector: bool) -> int:
    """A8W4MSDPreProcess resets its pipe before the two-stream merge."""
    descriptor_bytes = sum(_align(banks * width, _DEQUANT_UB_LINE_BYTES) for width in (_PACKED_SCALE_BYTES, _FP32_BYTES))
    split = (_MSD_PRE_ROW_BYTES * k + descriptor_bytes + _MSD_MASK_BYTES * (1 + _FP32_BYTES)
             + offset * groups * _DEQUANT_UB_LINE_BYTES)
    # ubCalSize half pairs in, ubCalSize half outputs, FP32 scratch
    # plus one bias and one per-token queue (offset adds a second pair).
    merge = (_MSD_UB_REST_BYTES + _MSD_UB_ELEMENTS * (2 + 1) * _PARTIAL_BYTES
             + (1 + offset) * (n_tile + _MSD_SHORT_M) * _FP32_BYTES
             + vector * n_tile * _PACKED_SCALE_BYTES)
    return max(split, merge)


def _row_cast_reduce_ms(hw: ResolvedHardwareEnv, cast_bytes: int, reductions: int) -> float:
    cast = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
    reduce = hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
    if hw.primitive_binding.mode != PrimitiveMode.DISABLED.value and (not cast.found or (reductions and not reduce.found)):
        raise ModelingError("grouped_int4_unpriced_split:P09_vec_reduce_cast")
    row_seconds = cast_bytes / cast.value if cast.found else 0.0
    if reductions and reduce.found:
        row_seconds += reductions / reduce.value
    return row_seconds * 1_000


def _msd_split(hw: ResolvedHardwareEnv, die: int, live: int, k: int, groups: int, *,
               offset: bool, vectors: tuple[int, ...], port: Slot[PortName]) -> LeafStageSpec:
    """Each vector owner splits complete INT8 rows, and optionally reduces each K group."""
    arch = hw.microarch.value
    elements = live * k
    owners = vectors[:live]
    # High: cast, ×1/16, floor-cast. Low: one 16-bit AND per pair,
    # cast, subtract 8, cast. The optional sum reuses the first half cast.
    ops: tuple[tuple[ComputePrecision, float], ...] = (
        ("fp16", _MSD_SPLIT_FP16_OPS * elements), ("int8", elements // 2),
    )
    writes: tuple[DirectionalHbmAccess, ...] = (_write(die, arch, elements, vector=True),)
    if offset:
        ops += (("fp32", live * (2 * k - groups)),)
        writes += (_write(die, arch, live * groups * _FP32_BYTES, vector=True),)
    cast_bytes = k * (2 * _PARTIAL_BYTES + 1 + offset * _FP32_BYTES)
    row_ms = _row_cast_reduce_ms(hw, cast_bytes, k - groups if offset else 0)
    return LeafStageSpec(
        "split_input", ResourceWorkTerms(aiv_ops_by_dtype=ops),
        latency_ms=_ceildiv(live, len(owners)) * row_ms, latency_from_first_service=True,
        placement=(PipePlacement("mte2_aiv", owners), PipePlacement("aiv", owners), PipePlacement("mte3", owners)),
        hbm_accesses=(_read(die, arch, elements, vector=True, operand_port=port), *writes),
    )


def _partial_store_caps(hw: ResolvedHardwareEnv, fix_cap: PipeCapTerm, publications: int,
                        vector: bool) -> tuple[PipeCapTerm, ...]:
    """GetTensorC(..., loopK != 0) uses Fixpipe atomic add after the first store."""
    if publications == 1 or vector:
        return (fix_cap,)
    atomic = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s")
    if not atomic.found:
        if hw.primitive_binding.mode == PrimitiveMode.DISABLED.value:
            return (fix_cap,)
        raise ModelingError("grouped_int4_unpriced_atomic:P04_mte3_store")
    write = hw.microarch.value.hbm_write_gbps * 1e9
    rate = publications / (1 / write + (publications - 1) / min(write, atomic.value))
    # P04 measures complete read/modify/write service per updated byte.
    # Charging another MTE2 read would invent a consumer on the Cube.
    return (fix_cap, PipeCapTerm("hbm_w", rate / 1_000, rate_scope="chip_total"))


@dataclass(frozen=True, slots=True)
class _GmmGraph:
    """Per-launch stage lists. Original accesses stay intact when strips are pipelined."""

    arch: DieMicroarchSpec
    stages: list[LeafStageSpec] = field(default_factory=list)
    stages_access: list[DirectionalHbmAccess] = field(default_factory=list)
    edges: list[SyncEdge] = field(default_factory=list)
    vector_ops: list[tuple[ComputePrecision, float]] = field(default_factory=list)

    def append(self, stage: LeafStageSpec, *, serial: bool = True) -> None:
        pipes: list[PipeName] = [access.copy_pipe for access in stage.hbm_accesses]
        if stage.work.mte1_bytes:
            pipes.append("mte1")
        if stage.work.fixpipe_bytes:
            pipes.append("fixpipe")
        if stage.work.mte3_bytes:
            pipes.append("mte3")
        # The stage scheduler consumes die-wide service per millisecond.
        existing_caps = {term.pipe for term in stage.caps}
        caps = tuple(PipeCapTerm(pipe, self.arch.chip_pipe_rate(pipe) / 1_000, rate_scope="chip_total")
                     for pipe in {name: None for name in pipes} if pipe not in existing_caps)
        if self.stages and serial:
            self.edges.append(SyncEdge(self.stages[-1].stage_id, stage.stage_id))
        self.stages.append(replace(stage, caps=(*stage.caps, *caps)))
        self.stages_access.extend(stage.hbm_accesses)


@dataclass(frozen=True, slots=True)
class _GmmUsage:
    """Running workspace, UB peak, Fixpipe bytes and vector lower bound."""

    dequant_workspace: int
    ub: int
    fixpipe: int
    epilogue_us: float

    @classmethod
    def before_output(cls, workspace: int, ub: int = 0) -> _GmmUsage:
        """Only the prologue can have allocated memory before the first result tile."""
        return cls(workspace, ub, fixpipe=0, epilogue_us=0.0)


@dataclass(frozen=True, slots=True)
class _GmmLaunch:
    """Validated group list, dimensions, physical stream and expansion path."""

    op: PhysicalKernelOp
    hw: ResolvedHardwareEnv
    spec: MatrixKernelSpec
    group: GroupedMatrixParams
    abi: ResolvedAbiCapability
    arch: DieMicroarchSpec
    capture: CaptureEligibility
    dequant: bool
    die: int
    epilogue: MxQuantEpilogueParams
    fused: bool
    gated: bool
    live: int
    minimum_active: int
    mx_matrix: bool
    output_bytes: int
    path: _GmmPath
    port: TensorPortContract
    rows: tuple[int, ...]
    situ: bool
    situ_program: VectorSemantics | None
    stream: StreamOverlapContract
    width: int


@dataclass(frozen=True, slots=True)
class _GmmPorts:
    """Producer-bound activation, weight, scale and output ports plus group-list work."""

    accumulator: int
    activation_port: Slot[PortName]
    activation_scale: Slot[PortName]
    active_groups: int
    bias_port: Slot[PortName]
    descriptor_bytes: int
    epilogue: MxQuantEpilogueParams
    inputs: tuple[TensorPortContract, ...]
    output_port: Slot[PortName]
    output_scale: Slot[PortName]
    scalar_ops: int
    scale_bank_bytes: Slot[int]
    weight_offset: Slot[PortName]
    weight_port: Slot[PortName]
    weight_scale: Slot[PortName]


@dataclass(frozen=True, slots=True)
class _ExpertPlan:
    """Physical quantization groups, active expert owners and prepared accumulator extent."""

    accumulator: int
    aics: tuple[int, ...]
    antiquant: _Antiquant
    channel_bank_bytes: int
    cube_owners: tuple[int, ...]
    epilogue: MxQuantEpilogueParams
    expanded_path: ExpandedInt4
    fake_channel: bool
    half_ping_pong: bool
    int4_gmm: bool
    matrix: _MatrixWork
    matrix_spec: MatrixKernelSpec
    offset_sum: bool
    output_owners: tuple[int, ...]
    peak: float
    post: _PostInputs
    precision: ComputePrecision
    quant_groups: int
    weight_scale: Slot[PortName]


def _prepare_experts(
    launch: _GmmLaunch, ports: _GmmPorts, plan: _ExpertPlan, graph: _GmmGraph,
) -> _GmmUsage:
    """Account for the packed input prepasses and per-bank scale preparation."""
    ub, dequant_workspace = 0, launch.path.workspace
    stream, path, live = launch.stream, launch.path, launch.live
    rows, hw, arch = launch.rows, launch.hw, launch.arch
    die, spec = launch.die, launch.spec
    activation_port, weight_port, inputs = ports.activation_port, ports.weight_port, ports.inputs
    aics, offset_sum, matrix = plan.aics, plan.offset_sum, plan.matrix
    quant_groups = plan.quant_groups
    all_vectors = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    if path.mx_resplit:
        # InitMx loads the same 128-entry uint16 transpose map once
        # per launched AIV, including those that will find an empty bank.
        launched = matrix_paired_aivs(stream, arch, aics, both=True)
        lookup = len(launched) * _MX_CAST_TRANS_ID_BYTES
        shared = lookup - _MX_CAST_TRANS_ID_BYTES if hw.l2_service_bytes_per_s > 0 else 0
        graph.append(LeafStageSpec("scale_transpose_indices", hbm_accesses=(
            _read(die, arch, lookup, shared, vector=True),
        ), placement=(PipePlacement("mte2_aiv", launched),)))
    if path.msd and not launch.fused:
        # The default ND pre-pass is in-place. Only the aligned row
        # sums need workspace in addition to the partial-output ring.
        split_owners = matrix_paired_aivs(stream, arch, aics, both=not path.msd_cv11)
        split = _msd_split(hw, die, live, spec.k, quant_groups, offset=offset_sum,
                           vectors=split_owners, port=activation_port)
        graph.vector_ops.extend(split.work.aiv_ops_by_dtype)
        graph.append(split)
        graph.append(_sync_all(hw, "split_ready"))
        ub = _msd_ub(spec.k, matrix.base_n, len(rows), quant_groups, offset=offset_sum, vector=path.msd_vector)
        if ub > arch.ub_bytes:
            raise ModelingError("grouped_msd_split_or_merge_exceeds_ub")
        if offset_sum:
            dequant_workspace += _align(live * quant_groups * _FP32_BYTES, _GMM_WORKSPACE_ALIGNMENT)
    elif path.msd:
        elements = live * spec.k
        vector = ResourceWorkTerms(aiv_ops_by_dtype=(("int8", 2 * elements),))
        graph.vector_ops.extend(vector.aiv_ops_by_dtype)
        graph.append(LeafStageSpec("split_input", vector, placement=(PipePlacement("aiv", all_vectors),),
                             hbm_accesses=(_read(die, arch, elements, vector=True, operand_port=activation_port),
                                           _write(die, arch, elements, vector=True))))
        graph.append(_sync_all(hw, "split_ready"))
    elif path.unpack_bank:
        # These preprocessors enumerate declared expert banks before
        # reading the row histogram. Empty experts skip only the MMAD.
        bank_count = max(len(rows), max((p.physical_shape[0] for p in inputs
                         if p.port_name in {PhysicalPort.WEIGHT.value, PhysicalPort.WEIGHTS.value, OperandName.X2.value, PhysicalPort.W.value} and len(p.physical_shape) >= 3), default=0))
        nz = spec.layout_b in _NZ_LAYOUTS
        packed_bank, expanded_bank = _bank_bytes(spec, plan.expanded_path)
        packed, expanded = bank_count * packed_bank, bank_count * expanded_bank
        s8s4 = plan.expanded_path == Int4Expansion.S8S4.value
        unpack_bank, scratch = _expand_int4(hw, die, "unpack_bank", expanded, packed, weight_port,
                                            all_vectors, nz=nz, columns=spec.n, transposed=spec.transpose_b,
                                            c032=s8s4 or spec.layout_b == PhysicalLayout.FRACTAL_NZ_C0_32.value)
        graph.vector_ops.extend(unpack_bank.work.aiv_ops_by_dtype)
        graph.append(unpack_bank)
        ub = max(ub, scratch)
        dequant_workspace += _align(expanded, _GMM_WORKSPACE_ALIGNMENT) if s8s4 else expanded
        if plan.fake_channel:
            scales = _expand_channel_scales(arch, die, bank_count * spec.n, bank_count * plan.channel_bank_bytes,
                                             spec.output_dtype, plan.weight_scale, all_vectors)
            graph.vector_ops.extend(scales.work.aiv_ops_by_dtype)
            graph.append(scales)
            # Host reserves sizeof(float) regardless of the narrowed representation.
            dequant_workspace += bank_count * spec.n * _FP32_BYTES
        if path.a4w4:
            unpack_a, scratch = _expand_int4(hw, die, "unpack_activation", live * spec.k,
                                             live * _row_bytes(spec.k, 4), activation_port, all_vectors,
                                             nz=False, columns=spec.k)
            graph.vector_ops.extend(unpack_a.work.aiv_ops_by_dtype)
            graph.append(unpack_a)
            # Both prepasses and optional Duplicate share one TPipe
            # until SyncAll. Their scratch buffers coexist.
            ub += scratch
            dequant_workspace += live * spec.k
            if not (ports.activation_scale.present or spec.activation_scale_format):
                # InitS4S4DefaultPerTokenScale materializes FP32 ones in GM.
                fill_owners = all_vectors[:_ceildiv(live, _S4S4_SCALE_FILL_ELEMENTS)]
                fill = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", len(fill_owners) * _S4S4_SCALE_FILL_ELEMENTS),))
                graph.vector_ops.extend(fill.aiv_ops_by_dtype)
                graph.append(LeafStageSpec("unit_token_scale", fill,
                                     placement=(PipePlacement("aiv", fill_owners), PipePlacement("mte3", fill_owners)),
                                     hbm_accesses=(_write(die, arch, live * _FP32_BYTES, vector=True),)))
                dequant_workspace += live * _FP32_BYTES
                ub += _S4S4_SCALE_FILL_ELEMENTS * _FP32_BYTES
            ub = max(ub, _S4S4_EPILOGUE_BYTES * _CUBE_FRACTAL_MN * matrix.base_n
                     + _S4S4_TOKEN_QUEUE_BYTES * matrix.base_m)
        elif offset_sum:
            # S8S4RowSumPreprocess reduces each activation row once.
            row_ms = _row_cast_reduce_ms(hw, spec.k * (_PARTIAL_BYTES + _FP32_BYTES), spec.k - 1)
            row_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp16", live * spec.k), ("fp32", live * (2 * spec.k - 1))))
            graph.vector_ops.extend(row_work.aiv_ops_by_dtype)
            graph.append(LeafStageSpec("activation_row_sum", row_work,
                                 latency_ms=_ceildiv(live, len(all_vectors)) * row_ms, latency_from_first_service=True,
                                 placement=(
                                     PipePlacement("mte2_aiv", all_vectors[:live]),
                                     PipePlacement("aiv", all_vectors[:live]),
                                     PipePlacement("mte3", all_vectors[:live]),
                                 ),
                                 hbm_accesses=(_read(die, arch, live * spec.k, vector=True, operand_port=activation_port),
                                               _write(die, arch, live * _FP32_BYTES, vector=True))))
            dequant_workspace += _align(live * _FP32_BYTES, _GMM_WORKSPACE_ALIGNMENT)
        if s8s4:
            # Init precedes the optional early return in Process.
            ub += sum(_align(spec.k * w, _DEQUANT_UB_LINE_BYTES) for w in (1, _PARTIAL_BYTES, _FP32_BYTES))
            ub += _S8S4_REDUCE_WORK_ELEMENTS * _FP32_BYTES + _DEQUANT_UB_LINE_BYTES
            vm = _ceildiv(matrix.base_m, 2)
            tile = vm * _align(matrix.base_n * _PARTIAL_BYTES, _DEQUANT_UB_LINE_BYTES)
            ub = max(ub, 2 * (tile + _align(vm * _FP32_BYTES, _DEQUANT_UB_LINE_BYTES))
                     + _align(matrix.base_n * _FP32_BYTES, _DEQUANT_UB_LINE_BYTES))
        if ub > arch.ub_bytes:
            raise ModelingError("grouped_int4_prologue_or_epilogue_exceeds_ub")
        graph.append(_sync_all(hw, "bank_ready"))
    return _GmmUsage.before_output(dequant_workspace, ub)


def _expert_load(
    launch: _GmmLaunch, ports: _GmmPorts, plan: _ExpertPlan,
) -> tuple[LeafStageSpec, tuple[DirectionalHbmAccess, ...]]:
    path, arch, die = launch.path, launch.arch, launch.die
    spec = launch.spec
    weight_port, activation_scale = ports.weight_port, ports.activation_scale
    post, weight_scale, output_owners = plan.post, plan.weight_scale, plan.output_owners
    matrix = plan.matrix
    a_bytes, a_hits = matrix.activation_bytes, matrix.activation_hits
    b_bytes, b_hits = matrix.weight_bytes, matrix.weight_hits
    # An upstream weight producer can have materialized its tensor in
    # L2 before this one-strip GMM. The absence of another M strip only
    # rules out intra-kernel reuse. Keep the producer's stream visible.
    produced_weight = weight_port.present and any(
        port.port_name == weight_port.value.value and port.producer_op_id and port.producer_port_name
        for port in launch.op.input_ports
    )
    tag_bypass = matrix.bypass_weight and not (
        produced_weight or (spec.l2_weight_cache_disable and weight_port.present)
    )
    params = []
    post_params: list[DirectionalHbmAccess] = []
    if activation_scale.present and matrix.activation_scale_bytes:
        a_bytes -= matrix.activation_scale_bytes
        a_hits -= matrix.activation_scale_hits
        params.append(_read(die, arch, matrix.activation_scale_bytes, matrix.activation_scale_hits,
                            operand_port=activation_scale))
    for operand, amount, epilogue_input in (
        (weight_scale, matrix.weight_scale_bytes, post.scale),
        (ports.weight_offset, matrix.weight_offset_bytes, post.offset),
        (ports.bias_port, matrix.bias_bytes, path.msd),
    ):
        if amount and (operand.present or epilogue_input):
            hits = amount * matrix.weight_hits // matrix.weight_bytes
            b_bytes -= amount
            b_hits -= hits
            if path.mixed_output and epilogue_input:
                target = EMPTY_SLOT if plan.fake_channel and operand == weight_scale else operand
                post_params.append(_read(die, arch, amount, hits, vector=True, operand_port=target))
            else:
                params.append(_read(die, arch, amount, hits,
                                    vector=(bool(matrix.dequant_ops) and not path.mx_cast) or epilogue_input
                                    or path.mx_resplit,
                                    bypass=tag_bypass, operand_port=operand))
    load = LeafStageSpec("load", hbm_accesses=(
        _read(die, arch, a_bytes, a_hits, operand_port=EMPTY_SLOT if path.msd or (path.a4w4 and path.unpack_bank) else ports.activation_port),
        _read(die, arch, b_bytes, b_hits, vector=bool(matrix.dequant_ops),
              bypass=tag_bypass, operand_port=EMPTY_SLOT if path.unpack_bank else weight_port),
        *params), placement=(PipePlacement("mte2_aic", plan.cube_owners),))
    if output_owners and not matrix.dequant_ops and any(a.copy_pipe == TransferPipe.MTE2_AIV.value for a in load.hbm_accesses):
        load = replace(load, placement=(*load.placement, PipePlacement("mte2_aiv", output_owners)))
    return load, tuple(post_params)


def _expert_service_rates(
    launch: _GmmLaunch, plan: _ExpertPlan, graph: _GmmGraph, load: LeafStageSpec,
) -> tuple[LeafStageSpec, float]:
    """Apply per-owner DMA service, then the chip-wide cold and warm limits."""
    mx_matrix, path, hw = launch.mx_matrix, launch.path, launch.hw
    arch, spec = launch.arch, launch.spec
    matrix_spec, half_ping_pong, antiquant = plan.matrix_spec, plan.half_ping_pong, plan.antiquant
    matrix = plan.matrix
    aic_dram = next((rate for mode, rate in reversed(arch.service_mode_rates_per_s)
                     if mode == TransferPipe.MTE2_AIC_DRAM.value), None)
    aiv_dram = next((rate for mode, rate in reversed(arch.service_mode_rates_per_s)
                     if mode == TransferPipe.MTE2_AIV_DRAM.value), None)
    if half_ping_pong or mx_matrix or (matrix.dequant_ops and arch.has_ub_to_l1):
        # The controller computes addresses once per owned output tile.
        # Keep scalar dispatch separate from the independently pipelined copies.
        addresses = _TILE_OFFSET_OPS + int(bool(matrix.activation_scale_bytes)) + int(bool(matrix.weight_scale_bytes))
        graph.append(LeafStageSpec("tile_dispatch", latency_ms=matrix.owner_tiles * addresses * 1_000
                             / arch.clock_hz, stage_role=StageRole.LAUNCH))
    load_caps: list[PipeCapTerm] = []
    cold_aic = hw.cold_aic_hbm_bw(matrix.active_owners)
    cold_aic_rate = cold_aic.value if cold_aic.found else aic_dram
    warm_aic = hw.warm_aic_mte2_bw(matrix.active_owners)
    nominal_aic_mte2 = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(matrix.active_owners))
    warm_aic_rate = min(nominal_aic_mte2, warm_aic.value) if warm_aic.found else nominal_aic_mte2
    aic_misses = sum(a.miss_bytes for a in load.hbm_accesses if a.copy_pipe == TransferPipe.MTE2_AIC.value)
    aic_hits = sum(a.hit_bytes for a in load.hbm_accesses if a.copy_pipe == TransferPipe.MTE2_AIC.value)
    # A hit and a miss occupy the same GM→L1 port. P01 rates describe
    # homogeneous streams, so compose their service times on that port.
    port_rate = warm_aic_rate
    if aic_hits and aic_misses and cold_aic_rate:
        port_rate = min(port_rate, (aic_misses + aic_hits) / (
            aic_misses / cold_aic_rate + aic_hits / warm_aic_rate
        ))
    if port_rate < nominal_aic_mte2:
        load_caps.append(PipeCapTerm("mte2_aic", port_rate / 1_000, rate_scope="chip_total"))
    aiv_misses = sum(a.miss_bytes for a in load.hbm_accesses if a.copy_pipe == TransferPipe.MTE2_AIV.value)
    total_misses = aic_misses + aiv_misses
    cold_chip_rate: float | None = None
    if matrix.dequant_ops and arch.has_ub_to_l1 and not path.mx_cast:
        # Packed B uses GM-to-UB while A goes straight to L1. The cube
        # waits for both, so the cold B path adds its own service ceiling.
        if aiv_dram and matrix.weight_bytes > matrix.weight_hits:
            antiquant_cap = _cold_antiquant_cap(hw, spec, matrix, antiquant, aiv_dram)
            load_caps.append(antiquant_cap)
            cold_chip_rate = antiquant_cap.max_rate * 1_000
    elif total_misses > 0:
        if aic_misses > 0 and aiv_misses > 0 and cold_aic_rate and aiv_dram:
            cold_chip_rate = total_misses / (aic_misses / cold_aic_rate + aiv_misses / aiv_dram)
        elif aiv_misses > 0 and aiv_dram and aic_misses == 0:
            cold_chip_rate = aiv_dram
        elif cold_aic_rate:
            cold_chip_rate = cold_aic_rate
        if cold_chip_rate:
            load_caps.append(PipeCapTerm("hbm_r", cold_chip_rate / 1_000, rate_scope="chip_total"))
    if load_caps:
        load = replace(load, caps=(*load.caps, *load_caps))
    expert_interval_ms = 0.0
    if matrix.owner_load_bytes:
        total_load = sum(a.aligned_bytes for a in load.hbm_accesses)
        cold_frac = total_misses / total_load if total_load > 0 else 1.0
        # P01(n) limits the *sum* of misses, already bound to hbm_r.
        # A partially occupied final wave can use each remaining DMA
        # port at P01(1). Dividing the saturated chip BW by n again
        # here charges idle owners for traffic they never issued.
        warm_per_owner = warm_aic_rate / matrix.active_owners
        cold_per_owner = min(warm_per_owner, hw.cold_aic_hbm_bw(1).value_or(warm_per_owner))
        owner_rate = 1.0 / (cold_frac / cold_per_owner + (1.0 - cold_frac) / warm_per_owner)
        fill_ms = _nd_first_stripe_ms(hw, matrix_spec, matrix, owner_rate) if mx_matrix or half_ping_pong else 0.0
        if not launch.gated and not matrix.dequant_ops and (half_ping_pong or mx_matrix):
            expert_interval_ms = _expert_interval_ms(matrix, owner_rate, plan.peak * _OPS_PER_TFLOP / arch.aic_count, fill_ms)
        load = replace(load, latency_ms=matrix.owner_load_bytes * 1_000 / owner_rate + fill_ms,
                       latency_from_first_service=True)
    return load, expert_interval_ms


def _weight_pipeline(
    launch: _GmmLaunch, plan: _ExpertPlan, graph: _GmmGraph, usage: _GmmUsage,
    load: LeafStageSpec, consume: tuple[LeafStageSpec, ...], batches: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], _GmmUsage]:
    dequant_workspace = usage.dequant_workspace
    stream, path, hw = launch.stream, launch.path, launch.hw
    arch = launch.arch
    cube_owners, matrix = plan.cube_owners, plan.matrix
    available_pipes = dict(arch.pipe_rates_per_s)
    register_work = tuple(term for term in matrix.dequant_register_work if term.pipe in available_pipes)
    cast_owners = matrix_paired_aivs(stream, arch, cube_owners, both=not path.aligned_cast)
    aiv_cores = len(cast_owners)
    load = replace(load, placement=(*load.placement, PipePlacement("mte2_aiv", cast_owners)))
    register_caps = tuple(PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(aiv_cores)) / 1_000)
                          for term in register_work)
    if path.mx_cast:
        # P09 caps the FP4→FP8 output stream. V310's integer
        # implementation also occupies the register instruction pipes.
        cast_band = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
        alu_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
        vec_rate_per_aiv = (
            alu_band.value
            if alu_band.found and alu_band.value > 0
            else next(rate for kind, rate in reversed(hw.vector_peaks_tflops)
                      if kind == ComputeKind.VECTOR.value) * _OPS_PER_TFLOP / arch.aiv_count
        )
        cast_rate_per_aiv = (
            cast_band.value
            if cast_band.found and cast_band.value > 0
            else _ANTIQ_REGISTER_BYTES * arch.clock_hz
        )
        cast_us = matrix.dequant_bytes * 1e6 / (cast_rate_per_aiv * aiv_cores)
        equiv_ops = matrix.dequant_bytes * (vec_rate_per_aiv / cast_rate_per_aiv)
        cast_extended: tuple[PipeWorkTerm, ...] = (
            (PipeWorkTerm("ub_write_bytes", matrix.dequant_bytes, "bytes"),)
            if TransferPipe.UB_WRITE_BYTES.value in available_pipes
            else ()
        )
        cast_caps: tuple[PipeCapTerm, ...] = (
            (PipeCapTerm("ub_write_bytes", cast_rate_per_aiv * aiv_cores / 1_000, rate_scope="chip_total"),)
            if cast_extended
            else ()
        )
        cast_placement: tuple[PipePlacement, ...] = (
            (PipePlacement("aiv", cast_owners), PipePlacement("ub_write_bytes", cast_owners))
            if cast_extended
            else (PipePlacement("aiv", cast_owners),)
        )
        vector_work = ResourceWorkTerms(aiv_ops=equiv_ops, extended=(*register_work, *cast_extended))
        unpack = LeafStageSpec(
            "unpack_weight", vector_work, latency_ms=cast_us / 1_000,
            placement=cast_placement, latency_from_first_service=True,
            caps=(*register_caps, *cast_caps),
        )
    else:
        unpack_dtype = operator_choice(_dtype(launch.spec.dtype_a), _PRECISIONS)
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=((unpack_dtype, matrix.dequant_ops),), extended=register_work)
        graph.vector_ops.extend(vector_work.aiv_ops_by_dtype)
        arithmetic_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        unpack = LeafStageSpec("unpack_weight", vector_work,
                               latency_ms=arithmetic_us * arch.aiv_count / aiv_cores / 1_000,
                               placement=(PipePlacement("aiv", cast_owners),),
                               latency_from_first_service=True, caps=register_caps)
    if arch.has_ub_to_l1:
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
        transfer = LeafStageSpec(
            "weight_to_l1", ResourceWorkTerms(extended=(
                PipeWorkTerm("mte3_ub_l1", matrix.dequant_bytes + matrix.scale_to_l1_bytes, "bytes"),
            )),
            latency_ms=matrix.panel_waves * (flag_ns / 1e6 + matrix_handoff_ms(hw, local=True)),
            placement=(PipePlacement("mte3_ub_l1", cast_owners),),
        )
    else:
        dequant_workspace = aiv_cores * matrix.l0b
        transfer = LeafStageSpec("stage_weight_tile", ResourceWorkTerms(mte3_bytes=matrix.dequant_bytes))
    pipeline, dependencies = _panel_pipeline((load, unpack, transfer, *consume), batches)
    return pipeline, dependencies, replace(usage, dequant_workspace=dequant_workspace, ub=matrix.dequant_ub_bytes)


def _fp8_pipeline(
    launch: _GmmLaunch, plan: _ExpertPlan, graph: _GmmGraph, usage: _GmmUsage,
    load: LeafStageSpec, feed: LeafStageSpec, cube_only: LeafStageSpec, batches: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], _GmmUsage]:
    ub = usage.ub
    path, rows, hw = launch.path, launch.rows, launch.hw
    arch, spec = launch.arch, launch.spec
    cube_owners, output_owners, matrix = plan.cube_owners, plan.output_owners, plan.matrix
    precision = plan.precision
    # Arch35 FP8 128x128 block-quant overlaps Cube, 32-bit L0C->UB Fixpipe,
    # and paired AIV scale-accumulate across K groups.
    fixpipe = plan.accumulator * path.k_groups
    in_fixpipe_bytes = (
        matrix.issued
        // (2 * _align(spec.k, _CUBE_FRACTAL_BITS // _bits(precision)))
        * _ACCUMULATOR_BYTES
        * path.k_groups
    )
    _, setup_ms = matrix_fixpipe_terms(
        hw, arch, matrix.active_owners, in_bytes=in_fixpipe_bytes, out_bytes=fixpipe,
    )
    in_band = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
    out_band = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    nominal_fix = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(matrix.active_owners))
    full_fix_rate = in_band.value * matrix.active_owners if in_band.found else nominal_fix
    fix_cap = PipeCapTerm("fixpipe", full_fix_rate / 1_000, rate_scope="chip_total")
    # Engine's fixpipe resource is calibrated to 2:1 narrowing fixpipe_out.
    # Scale 32-bit FP32->FP32 pass-through demand by out/in so service time
    # equals fixpipe / fixpipe_in while total_work keeps physical bytes.
    fix_service_scale = (
        out_band.value / in_band.value
        if in_band.found and out_band.found and in_band.value > 0
        else 1.0
    )
    fix_stage = LeafStageSpec(
        "fixpipe_to_ub",
        ResourceWorkTerms(fixpipe_bytes=fixpipe * fix_service_scale),
        placement=(PipePlacement("fixpipe", cube_owners),),
        caps=(fix_cap,),
        latency_ms=matrix.owner_tiles * path.k_groups * setup_ms,
    )
    handoff_stage = LeafStageSpec(
        "handoff_to_aiv",
        latency_ms=matrix.owner_tiles * path.k_groups * matrix_handoff_ms(hw, local=True),
        keep_empty=True,
        stage_role=StageRole.SYNC,
    )
    dequant_work = ResourceWorkTerms(
        aiv_ops_by_dtype=(("fp32", _FP8_BLOCK_ACCUM_OPS * launch.live * spec.n * path.k_groups),),
    )
    graph.vector_ops.extend(dequant_work.aiv_ops_by_dtype)
    epilogue_us = dequant_work.vector_time_us(dict(hw.vector_peaks_tflops))
    dequant_stage = LeafStageSpec(
        "dequant_output", dequant_work, placement=(PipePlacement("aiv", output_owners),),
    )
    ub = max(ub, min(matrix.base_m, max(rows)) * matrix.base_n * _ACCUMULATOR_BYTES)
    k_batches = min(_MAX_PANEL_PIPELINE_BATCHES, max(batches, path.k_groups))
    pipeline, dependencies = _folded_panel_pipeline(
        (load, feed, cube_only, fix_stage, handoff_stage, dequant_stage), k_batches,
    )
    return pipeline, dependencies, replace(usage, ub=ub, fixpipe=fixpipe, epilogue_us=epilogue_us)


def _emit_matrix_pipeline(
    launch: _GmmLaunch, plan: _ExpertPlan, graph: _GmmGraph, usage: _GmmUsage,
    load: LeafStageSpec, expert_interval_ms: float,
) -> tuple[_GmmUsage, bool]:
    issued = ((plan.precision, plan.matrix.issued),)
    mte1 = plan.matrix.mte1_bytes
    mx_matrix, path, hw = launch.mx_matrix, launch.path, launch.hw
    arch = launch.arch
    cube_owners, peak, matrix_spec = plan.cube_owners, plan.peak, plan.matrix_spec
    matrix, precision = plan.matrix, plan.precision
    cube_ms = matrix.owner_issued * arch.aic_count / (peak * 1e9)
    mte1_cap = _owner_mte1_cap(hw, arch, matrix, matrix_spec, precision, mx=mx_matrix)
    cube = LeafStageSpec("cube", ResourceWorkTerms(aic_flops=issued, mte1_bytes=mte1),
                         caps=(mte1_cap,), placement=(PipePlacement("aic", cube_owners), PipePlacement("mte1", cube_owners)),
                         latency_ms=cube_ms, latency_from_first_service=True)
    pipeline: tuple[LeafStageSpec, ...] = ()
    dependencies: tuple[SyncEdge, ...] = ()
    # No K accumulation or scale buffer carries into the next expert.
    # Fold independent bank runs at equal K positions: one complete
    # prime/drain per serial run on the busiest owner, not per die.
    batches = min(_MAX_PANEL_PIPELINE_BATCHES, _ceildiv(matrix.panel_waves, matrix.owner_banks))
    a5_antiquant = bool(matrix.dequant_ops and arch.has_ub_to_l1)
    fp8_block_pipelined = bool(path.k_groups > 1 and path.mixed_output and arch.has_l0c_to_ub)
    a5_panel_feed = arch.has_ub_to_l1 and (
        plan.half_ping_pong or a5_antiquant or mx_matrix or fp8_block_pipelined or batches > 1
    )
    if a5_panel_feed:
        # Each K microtile issues separate LoadData instructions for A and B.
        setup_ns = hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
        # MTE2→MTE1, MTE1→MTE2 release, then the two MTE1↔M flags.
        l0_steps = matrix.owner_l0_steps
        feed_ms = 2 * (l0_steps * setup_ns + (matrix.panel_waves + l0_steps) * flag_ns) / 1e6
        feed = LeafStageSpec("operands_to_l0", ResourceWorkTerms(mte1_bytes=mte1), latency_ms=feed_ms,
                             caps=(mte1_cap,), placement=(PipePlacement("mte1", cube_owners),))
        cube_only = replace(cube, work=ResourceWorkTerms(aic_flops=issued), caps=(),
                            placement=(PipePlacement("aic", cube_owners),))
    epilogue_pipelined = False
    if matrix.dequant_ops:
        consume = (feed, cube_only) if a5_antiquant else (cube,)
        pipeline, dependencies, usage = _weight_pipeline(
            launch, plan, graph, usage, load, consume, batches,
        )
    elif fp8_block_pipelined:
        pipeline, dependencies, usage = _fp8_pipeline(
            launch, plan, graph, usage, load, feed, cube_only, batches,
        )
        epilogue_pipelined = True
    elif a5_panel_feed:
        pipeline, dependencies = _panel_pipeline(
            (load, feed, cube_only), batches, expert_interval_ms=expert_interval_ms,
            prefetch_slots=matrix.prefetch_slots,
        )
    elif batches > 1 and not (not arch.has_l0c_to_ub and launch.fused):
        # Arch22 GroupedMatmul double-buffers GM-to-L1 panels across K waves.
        pipeline, dependencies = _panel_pipeline((load, cube), batches)
    if pipeline:
        for index, stage in enumerate(pipeline):
            graph.append(stage, serial=index == 0)
        graph.edges.extend(dependencies)
    else:
        graph.append(load)
        graph.append(cube)
    return usage, epilogue_pipelined


def _publish_partials(
    launch: _GmmLaunch, ports: _GmmPorts, plan: _ExpertPlan, graph: _GmmGraph,
    usage: _GmmUsage, post_params: tuple[DirectionalHbmAccess, ...],
) -> _GmmUsage:
    ub, dequant_workspace, epilogue_us = usage.ub, usage.dequant_workspace, usage.epilogue_us
    fused, path, live = launch.fused, launch.path, launch.live
    rows, hw, arch = launch.rows, launch.hw, launch.arch
    die, spec = launch.die, launch.spec
    inputs = ports.inputs
    offset_sum, accumulator, output_owners = plan.offset_sum, plan.accumulator, plan.output_owners
    matrix, quant_groups, int4_gmm = plan.matrix, plan.quant_groups, plan.int4_gmm
    # Quantization boundaries publish independent K partials. MSD
    # spills two half streams, one per nibble of the INT8 activation.
    publications = quant_groups if path.mixed_output and int4_gmm else 1
    fixpipe = accumulator * publications
    fix_cap, setup_ms = matrix_fixpipe_terms(
        hw, arch, matrix.active_owners,
        in_bytes=matrix.issued // (2 * matrix.issued_k) * _ACCUMULATOR_BYTES * publications,
        out_bytes=fixpipe,
    )
    local = arch.has_l0c_to_ub and not (path.mixed_output and int4_gmm)
    graph.append(LeafStageSpec(
        "fixpipe_to_ub" if local else "fixpipe_to_gm",
        ResourceWorkTerms(fixpipe_bytes=fixpipe if local else 0),
        placement=(PipePlacement("fixpipe", plan.cube_owners),),
        caps=_partial_store_caps(hw, fix_cap, publications, path.msd_vector),
        latency_ms=matrix.owner_tiles * publications * setup_ms,
        hbm_accesses=() if local else (_write(die, arch, fixpipe, vector=False),),
    ))
    if not local and path.mixed_output:
        slots = 1 if arch.has_ub_to_l1 and not path.a4w4 else _S4S4_TILE_SLOTS
        partial_width = _PARTIAL_BYTES if int4_gmm and not plan.fake_channel else _ACCUMULATOR_BYTES
        dequant_workspace += slots * matrix.base_m * matrix.base_n * len(plan.aics) * partial_width
        if path.a4w4 and not arch.has_ub_to_l1:
            # GMMCalUbSize allocates the remaining aligned UB as
            # tmpBuff after the double-buffered token and IO queues.
            ub = arch.ub_bytes // _DEQUANT_UB_LINE_BYTES * _DEQUANT_UB_LINE_BYTES
    if not local and fused and (path.msd or not launch.abi.aclnn_symbol.endswith("V2")):
        graph.append(_sync_all(hw, "accumulator_ready", count=path.strips))
    else:
        graph.append(LeafStageSpec(
            "handoff_to_aiv", latency_ms=matrix.owner_tiles * (publications if path.msd_vector else 1)
            * matrix_handoff_ms(hw, local=local),
            keep_empty=True, stage_role=StageRole.SYNC,
        ))
        if not local and fused:
            graph.append(_sync_all(hw, "strip_ready", count=path.strips))
    if path.mixed_output and not local:
        reload_reads: list[DirectionalHbmAccess] = [
            _read(die, arch, fixpipe if path.msd_vector else accumulator, vector=True), *post_params,
        ]
        if path.msd:
            assist = next((p for p in inputs if p.port_name in {OperandName.WEIGHT_ASSIST_MATRIX.value, OperandName.WEIGHT_ASSIST.value}), None)
            if assist is not None:
                assist_bytes = assist.physical_bytes * ports.active_groups // len(rows)
                reload_reads.append(_read(die, arch, assist_bytes, vector=True,
                                          operand_port=Slot.of(PortName(assist.port_name))))
        if int4_gmm and (ports.activation_scale.present or spec.activation_scale_format or path.a4w4):
            reload_reads.append(_read(die, arch, live * _FP32_BYTES, vector=True,
                                      operand_port=ports.activation_scale))
        if offset_sum:
            reload_reads.append(_read(die, arch, live * quant_groups * _FP32_BYTES, vector=True))
        graph.append(LeafStageSpec("reload_partials", hbm_accesses=tuple(reload_reads),
                             placement=(PipePlacement("mte2_aiv", output_owners),)))
    if path.mixed_output:
        # Cast INT32/FP32, apply token/channel scales and narrow to output.
        operations = _DEQUANT_CAST_SCALE_NARROW_OPS
        scale_pairs = 0
        if path.msd_vector:
            # GMMA8W4MSDComputeNew: two half→float casts and two
            # channel multiplies per group, then two running sums.
            operations = _MSD_GROUP_OPS * publications + 2 * (publications - 1) + _MSD_MERGE_OPS
            scale_pairs = matrix.weight_scale_bytes // _row_bytes(1, _bits(plan.antiquant.scale_dtype))
        elif path.msd:
            operations = _MSD_API_CASTS + _MSD_MERGE_OPS + 2 * quant_groups * offset_sum
        elif int4_gmm and not plan.fake_channel:
            # Fixpipe has applied the channel scale. The AIV casts
            # half, applies the token scale, then narrows the result.
            operations = _TOKEN_SCALE_OPS + 2 * offset_sum
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", live * spec.n * operations + scale_pairs),))
        graph.vector_ops.extend(vector_work.aiv_ops_by_dtype)
        epilogue_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        graph.append(LeafStageSpec("dequant_output", vector_work, placement=(PipePlacement("aiv", output_owners),)))
        ub = max(ub, min(matrix.base_m, max(rows), _CUBE_FRACTAL_MN if int4_gmm else matrix.base_m)
                 * matrix.base_n * _ACCUMULATOR_BYTES
                 // (2 if local else 1))
    return _GmmUsage(dequant_workspace, ub, fixpipe, epilogue_us)
