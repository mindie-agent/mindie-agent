# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused and quantized attention execution.

[Role] Build the staged FIA and QFA schedule for a resolved attention kernel.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import groupby, pairwise
from math import ceil, lcm, log2, prod
from typing import Literal

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.contracts.ir.types import StageKind
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTarget,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.op_enums import (
    AccessDirection,
    AttentionStage,
    DeviceArch,
    NativeImplementation,
    OperandName,
    PhysicalLayout,
    QuantizedAttention,
    TransferPipe,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalPort,
    PlanCaptureMode,
    ScaleFormat,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from ..matrix.dense_leaf import fixpipe_transfer_rate, matrix_copy_rate, matrix_load_cap
from .tiling import (
    ARCH22_FAI_FD_N_SPLIT_HELPER,
    ARCH22_FAI_FD_Q_TILE,
    ARCH22_SPARSE_MODE_ALL_MASK,
    ARCH22_SPARSE_MODE_BAND,
    Arch22FaiFdPlan,
    CorePartition,
    FiaBatch,
    FiaPlane,
    FiaSchedule,
    FiaSpan,
    fia_schedule,
    fia_span,
    resolve_arch22_fia_gqa_tiling,
    resolve_arch35_fia_gqa_tiling,
)


def gqa_l0c_to_ub_legal(
    *, tile_m: int, tile_n: int, output_bits: int, available_ub_bytes: int,
    split_k: int, paired_mix: bool, inline_gm_post_ops: int,
) -> bool:
    """Check NZ2DN alignment, UB capacity, and the MIX publication contract."""
    return (
        tile_m > 0 and tile_n > 0 and output_bits > 0
        and tile_m % 2 == 0 and (tile_m * output_bits) % (32 * 8) == 0
        and tile_n % 32 == 0
        and 0 < tile_m * tile_n * output_bits <= available_ub_bytes * 8
        and split_k == 1
        and paired_mix
        and inline_gm_post_ops == 0
    )


def _fia_precision(dtype: DTypeCode) -> ComputePrecision:
    """The validated input dtype must also be a supported Cube precision."""
    match dtype:
        case DTypeCode.BF16:
            return "bf16"
        case DTypeCode.FP16:
            return "fp16"
        case DTypeCode.FP32:
            return "fp32"
        case DTypeCode.HF32:
            return "hf32"
        case DTypeCode.INT8:
            return "int8"
        case DTypeCode.INT4:
            return "int4"
        case DTypeCode.FP8_E4M3:
            return "fp8_e4m3"
        case DTypeCode.FP8_E5M2:
            return "fp8_e5m2"
        case DTypeCode.HIFLOAT8:
            return "hifloat8"
        case DTypeCode.FP4_E2M1:
            return "fp4_e2m1"
        case DTypeCode.MXFP8:
            return "mxfp8"
        case DTypeCode.MXFP4:
            return "mxfp4"
        case _:
            raise ModelingError(f"unsupported_dtype:{dtype}")


_PA_BSND_SEQUENCE_AXIS = -3
_FIA_TILE = 128
_QFA_SCALE_GROUP = 32
_QFA_SCALE_PAIR = 2 * _QFA_SCALE_GROUP
_MX_QUANT_OPS_PER_VALUE = 4
_SOFTMAX_CELL_OPS = 5
_SOFTMAX_STAT_OPS = 4
_QFA_KERNEL_PAGE = 512


_QFA_GROUP_QUERY_LIMIT = 80
_PAGED = frozenset({
    PhysicalLayout.PA_BSND.value, PhysicalLayout.PA_BBND.value, PhysicalLayout.PA_BNBD.value,
    PhysicalLayout.PA_NZ.value, PhysicalLayout.C8_MXFP.value,
})


_QFA_IMPLEMENTATIONS = frozenset({
    NativeImplementation.QFA_MXFP8_N2TGD.value, NativeImplementation.QFA_MXFP8_TND.value,
})
_GATHER_IMPLEMENTATION = NativeImplementation.GQA_INT8_NZ_GATHER_BF16_FIA.value
_CUBE_FRACTAL = 16
_CUBE_OPERAND_ROW_BYTES = 32
_INDEX_BYTES = 4
_FP32_BYTES = 4
_FP32_BITS = 32
_SCORE_UB_ALIGN = 32
_S2_PIPELINE_SLOTS = 2
_FIA_PREFILL_PRELOAD_SLOTS = 3
_ARCH22_FIA_PREFILL_GROUP_ROWS = 512
_FIA_DECODE_QUERY_LIMIT = 16
_FIA_SEQUENCE_DESCRIPTOR_READS = 6  # Lengths, itinerary bounds, block table and workspace.
_FIA_CV_TRANSITIONS = 3  # QK -> softmax -> PV -> output update.
_FIA_COLD_DESCRIPTOR_CYCLES = 512
_FIA_PAGE_INDEX_CYCLES = 32
_S2_SHORT_PREFILL_Q_MAX = 8
_ONLINE_STATE_SCALARS = 2
_SPLIT_MERGE_SCALAR_OPS = 5
_FIA_FP8_CACHE = frozenset({DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2})
_MX_KV_SCALE_BURST_BYTES = 512
_ARCH35_FP8_ANTIQUANT_OPS = 3  # 2x FP8->FP32 + 2x FP32->BF16/FP16 + Or + Mul (6 cyc / 128 elems)
_ARCH35_E8M0_EXPAND_OPS = 3    # Shift + 2x(Cmp+Sel) + Interleave (6 cyc / 128 E8M0 scales)
_ARCH35_ANTIQUANT_FD_BN_RATIO = 0.4
_ARCH35_ANTIQUANT_FD_GQA_MIN_KV = 2048
_ARCH35_ANTIQUANT_FD_MIN_SPLIT = 256
_FIA_GQA_WIDTH = 128
_ANTIQUANT_GQA_M_TILE = 16
_ANTIQUANT_GQA_S2_TILE = 512
_ARCH22_INT8_ANTIQUANT_CASTS = 3  # INT8 -> FP16 -> FP32 -> the cube operand.
_ARCH22_GM_MM2_BUFFERS = 2  # mm2 + v2 update workspaces in FiaTilingNonQuant.
_ARCH22_FAI_WS_BLOCK_ELEMS = 128 * 512  # WORKSPACE_BLOCK_SIZE_DB in FAInferTiling.
_ARCH22_FAI_WS_FP32_SLOTS = 3  # mm1, mm2 and update FP32 workspace buffers in FAInferTiling.
_ARCH22_SPARSE_MODE_CAUSAL = 3
_FIA_QUERY_LAYOUTS = frozenset({
    PhysicalLayout.BNSD.value, PhysicalLayout.BSND.value, PhysicalLayout.BSH.value, PhysicalLayout.TND.value,
})
_NS_PER_MS = 1_000_000.0
_MS_PER_S = 1_000


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align(value: int, quantum: int) -> int:
    return _ceil_div(value, quantum) * quantum


def qfa_query_scale(tokens: int, heads: int, kv_heads: int, width: int,
                    max_query: int) -> tuple[Literal["N2TGD", "TND"], tuple[int, ...]]:
    groups, remainder = divmod(heads, kv_heads)
    scale_tail = (_ceil_div(width, _QFA_SCALE_PAIR), 2)
    if remainder == 0 and groups * max_query <= _QFA_GROUP_QUERY_LIMIT:
        return "N2TGD", (kv_heads, tokens, groups, *scale_tail)
    return "TND", (tokens, heads, *scale_tail)


@dataclass(frozen=True, slots=True)
class _TileWork:
    useful_pairs: int
    issued_pairs: int
    kv_rows: int
    probability_rows: int
    fixpipe_score_bytes: int
    fixpipe_output_bytes: int
    page_reads: int
    qk_cube_cells: int
    pv_cube_cells: int
    pv_accumulator_rows: int
    rectangle_commands: tuple[FiaSpan, ...]
    score_tiles: frozenset[tuple[int, int]]
    unique_kv_rows: int
    unique_pages: int
    union_start: int


def _visible(lo: int, hi: int, kv: int, window: int, causal: bool) -> tuple[int, int]:
    radius = window - 1
    start = max(0, lo - radius) if window else 0
    stop = hi if causal else min(kv, hi + radius) if window else kv
    return start, stop


def _ramp_sum(start: int, stop: int, limit: int) -> int:
    """Sum min(i, limit) for start <= i < stop."""
    linear_end = max(start, min(stop, limit))
    return (linear_end - start) * (start + linear_end - 1) // 2 + (stop - linear_end) * limit


def _tiles(
    spec: AttentionKernelSpec, q: int, kv: int, *, page: int, s2: int, reduction_quantum: int,
    s1: int = _FIA_TILE, merge_group: bool = True, is_s1g: bool = True,
) -> _TileWork:
    """Collapse the inner S2 loop into interval lengths and tile counts."""
    if q <= 0 or kv < 0 or (q > kv and (spec.causal or spec.window_size)):
        raise ValueError(f"attention_sequence_geometry_invalid:{q}:{kv}")
    streams = spec.num_kv_heads if merge_group else spec.num_q_heads
    group = spec.num_q_heads // streams
    useful = q * kv if not spec.causal else q * (2 * kv - q + 1) // 2
    if spec.window_size:
        radius = spec.window_size - 1
        useful = q + _ramp_sum(kv - q, kv, radius)
        if not spec.causal:
            useful += _ramp_sum(0, q, radius)
    issued = loaded = row_visits = scores = outputs = pages = 0
    qk_cells = pv_cells = pv_accumulator_rows = 0
    rectangle_commands = []
    score_tiles: set[tuple[int, int]] = set()
    # Each KV head addresses its own Q-head group. S1 rows may end mid-token.
    for row in range(0, q * group, s1):
        rows = min(s1, q * group - row)
        span = fia_span(q, kv, group, row, rows, s2, spec.window_size, spec.causal, is_s1g)
        start, stop = span.start, span.stop
        tiles = _ceil_div(stop - start, s2)
        n = stop - start
        full, tail = divmod(n, s2)
        cube_m = _align(rows, _CUBE_FRACTAL)
        pv_accumulator_rows += cube_m * tiles
        qk_cells += cube_m * (full * _align(s2, _CUBE_FRACTAL) + _align(tail, _CUBE_FRACTAL))
        pv_cells += cube_m * (full * _align(s2, reduction_quantum) + _align(tail, reduction_quantum))
        if full:
            score_tiles.add((cube_m, _align(s2, _CUBE_FRACTAL)))
        if tail:
            score_tiles.add((cube_m, _align(tail, _CUBE_FRACTAL)))
        issued += rows * n
        loaded += n
        row_visits += rows * tiles
        scores += _align(rows, 2) * (full * _align(s2, 8) + _align(tail, 8)) * 4
        outputs += _align(rows, 2) * _align(spec.v_head_dim, 8) * 4 * tiles
        if page:
            pages += _ceil_div(stop, page) - start // page
        rectangle_commands.append(span)
    # Consecutive query rows have overlapping or adjacent visible intervals.
    lo, hi = _visible(kv - q, kv, kv, spec.window_size, spec.causal)
    union_start = lo // s2 * s2
    union_end = min(kv, _align(hi, s2))
    return _TileWork(useful * spec.num_q_heads, issued * streams,
                     loaded, row_visits * streams,
                     scores * streams, outputs * streams, pages,
                     qk_cells * streams, pv_cells * streams,
                     pv_accumulator_rows * streams,
                     tuple(rectangle_commands), frozenset(score_tiles),
                     union_end - union_start,
                     _ceil_div(union_end, page) - union_start // page if page else 0,
                     union_start)


def _fai_fd_depths(
    active: tuple[tuple[int, int], ...],
    plan: Arch22FaiFdPlan,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    page: int,
    s2: int,
) -> tuple[int, int, int, int, int, int]:
    """Derive exact per-core S2/page depths and critical cells from Arch22 FAI FD spans."""
    group = num_q_heads // num_kv_heads
    shared_boundary = lcm(page, s2) if page else 0
    s2_depth = page_depth = critical_cells = 0
    for span in plan.core_spans:
        core_s2 = core_pages = core_cells = 0
        for b_idx in range(span.start_batch, span.end_batch + 1):
            q_len, kv_len = active[b_idx]
            raw_qn_tile = (
                ((ARCH22_FAI_FD_Q_TILE // q_len) // ARCH22_FAI_FD_N_SPLIT_HELPER)
                * ARCH22_FAI_FD_N_SPLIT_HELPER
                if q_len > 0 else ARCH22_FAI_FD_Q_TILE
            )
            q_n_tile = max(1, min(raw_qn_tile, group))
            q_n_blocks_per_group = _ceil_div(group, q_n_tile)
            q_n_blocks = q_n_blocks_per_group * num_kv_heads
            q_s_blocks = _ceil_div(q_len, ARCH22_FAI_FD_Q_TILE) if q_len > 0 else 1
            k_s_blocks = _ceil_div(kv_len, s2) if kv_len > 0 else 0
            c_sn1 = span.start_n1 if b_idx == span.start_batch else 0
            c_en1 = span.end_n1 if b_idx == span.end_batch else q_n_blocks - 1
            for n1_idx in range(c_sn1, c_en1 + 1):
                n1_in_group = n1_idx % q_n_blocks_per_group
                head_start = n1_in_group * q_n_tile
                head_count = min(head_start + q_n_tile, group) - head_start
                c_ss1 = span.start_s1 if (b_idx == span.start_batch and n1_idx == span.start_n1) else 0
                c_es1 = span.end_s1 if (b_idx == span.end_batch and n1_idx == span.end_n1) else q_s_blocks - 1
                for s1_idx in range(c_ss1, c_es1 + 1):
                    q_start = s1_idx * ARCH22_FAI_FD_Q_TILE
                    q_rows = min(q_start + ARCH22_FAI_FD_Q_TILE, q_len) - q_start
                    c_ss2 = (
                        span.start_s2
                        if (b_idx == span.start_batch and n1_idx == span.start_n1 and s1_idx == span.start_s1)
                        else 0
                    )
                    c_es2 = (
                        span.end_s2
                        if (b_idx == span.end_batch and n1_idx == span.end_n1 and s1_idx == span.end_s1)
                        else k_s_blocks
                    )
                    covered = max(0, c_es2 - c_ss2)
                    if not covered:
                        continue
                    tok_start = c_ss2 * s2
                    tok_stop = min(kv_len, c_es2 * s2)
                    tok_count = max(0, tok_stop - tok_start)
                    core_s2 += covered
                    core_cells += q_rows * head_count * tok_count
                    if page and tok_count > 0:
                        touched = _ceil_div(tok_stop, page) - tok_start // page
                        shared_ends = (tok_stop - 1) // shared_boundary - tok_start // shared_boundary
                        core_pages += touched + covered - 1 - shared_ends
        s2_depth = max(s2_depth, core_s2)
        page_depth = max(page_depth, core_pages)
        critical_cells = max(critical_cells, core_cells)
    return (
        plan.used_cores, s2_depth, page_depth,
        plan.split_rows, plan.partial_rows, critical_cells,
    )


def _strided_kv_rate(hw: ResolvedHardwareEnv, row_bytes: int, stride_bytes: int) -> float | None:
    points = tuple(sorted(
        (p.stride_bytes, p.bps_p50) for p in hw.primitive_binding.strided_cold_surface
        if p.l2_cached and p.row_bytes == row_bytes
    ))
    if not points:
        return None
    if stride_bytes <= points[0][0]:
        return points[0][1]
    if stride_bytes >= points[-1][0]:
        return points[-1][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if hi > lo and lo <= stride_bytes <= hi:
            fraction = log2(stride_bytes / lo) / log2(hi / lo)
            return low_rate + fraction * (high_rate - low_rate)
    return points[-1][1]


def _s2_batch(
    stage: LeafStageSpec, start: int, stop: int, depth: int, *, periodic: bool = False,
    work_partition: tuple[int, int, int] | None = None,
) -> LeafStageSpec:
    """Partition S2 work while preserving command setup and the byte ledger."""
    lo, hi, total = work_partition if work_partition is not None else (start, stop, depth)

    def share(amount: int | float) -> int:
        if periodic:
            unit, tail = divmod(int(amount), depth)
            return unit + (tail if stop == depth else 0)
        return int(amount) * hi // total - int(amount) * lo // total

    work = stage.work
    vector = share(work.aiv_ops)
    accesses = []
    for access in stage.hbm_accesses:
        sector = access.sector_bytes
        hit = share(access.hit_bytes // sector) * sector
        miss = share(access.miss_bytes // sector) * sector
        aligned = hit + miss
        if aligned:
            # Split only at sector boundaries. Apportion payload and DRAM
            # bursts by cumulative copy/miss progress, including periodic tails.
            def before(amount: int, quantum: int = sector) -> int:
                sectors = amount // quantum
                return quantum * (start * (sectors // depth) if periodic else sectors * lo // total)

            done = before(access.hit_bytes) + before(access.miss_bytes)
            logical = ((done + aligned) * access.logical_bytes // access.aligned_bytes
                       - done * access.logical_bytes // access.aligned_bytes)
            service = 0
            if miss:
                offset = before(access.miss_bytes)
                service = (int(access.dram_service_bytes) * (offset + miss) // access.miss_bytes
                           - int(access.dram_service_bytes) * offset // access.miss_bytes)
            accesses.append(replace(access, logical_bytes=logical, aligned_bytes=aligned,
                                    hit_bytes=hit, miss_bytes=miss, dram_service_bytes=service,
                                    l2_hits_on_copy_pipe=access.l2_hits_on_copy_pipe and hit > 0))
    return replace(stage, stage_id=f"{stage.stage_id}_next" if start and not periodic else stage.stage_id,
                   hbm_accesses=tuple(accesses), latency_ms=stage.latency_ms * (stop - start) / depth,
                   work=ResourceWorkTerms(
                       aic_flops=tuple((dtype, share(flops)) for dtype, flops in work.aic_flops),
                       aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                       mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                       fixpipe_bytes=share(work.fixpipe_bytes),
                       hbm_read_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == AccessDirection.READ.value),
                       hbm_write_bytes=sum(a.dram_service_bytes for a in accesses if a.direction == AccessDirection.WRITE.value),
                   ))


def _qfa_planes(width: int, *, key: bool) -> tuple[FiaPlane, FiaPlane]:
    # [D/32,Bs,32], [Bs/16,D/64,16,2] and [D/16,Bs/64,16,2].
    return (
        FiaPlane(_QFA_KERNEL_PAGE, _ceil_div(width, _QFA_SCALE_GROUP), 1, _QFA_SCALE_GROUP),
        FiaPlane(_QFA_KERNEL_PAGE, 1, _CUBE_FRACTAL, _CUBE_FRACTAL * 2 * _ceil_div(width, _QFA_SCALE_PAIR))
        if key else
        FiaPlane(_QFA_KERNEL_PAGE, _ceil_div(width, _CUBE_FRACTAL), _QFA_SCALE_PAIR, _CUBE_FRACTAL * 2),
    )


def _qfa_batch(
    stage: LeafStageSpec, batch: FiaBatch, span: FiaSpan, spec: AttentionKernelSpec, owners: int, burst: int,
) -> LeafStageSpec:
    """One PA_NZ rectangle per owner. A short last page cannot absorb half a full tile."""
    name = stage.stage_id
    weights = batch.weights(per_key=0, per_visit=1)
    if name in {AttentionStage.QK.value, AttentionStage.SCORE_FIXPIPE.value}:
        weights = batch.weights(_CUBE_FRACTAL)
    elif name == AttentionStage.PV.value:
        weights = batch.weights(_QFA_SCALE_PAIR)
    elif name == AttentionStage.ONLINE_SOFTMAX.value:
        weights = batch.weights(per_key=_SOFTMAX_CELL_OPS, per_visit=_SOFTMAX_STAT_OPS)
    elif name == AttentionStage.PROBABILITY_MX_QUANT.value:
        weights = batch.weights()
    elif name == AttentionStage.PROBABILITY_TO_L1.value:
        weights = batch.weights(group=_QFA_SCALE_PAIR, per_group=2)
    part = _s2_batch(stage, batch.start, batch.stop, batch.depth, work_partition=weights)
    if name == AttentionStage.QK.value:
        # Re-read the entire Q rectangle for every K tile, even the tail.
        load = batch.share(stage.work.mte1_bytes, batch.weights(
            _CUBE_FRACTAL, per_visit=_align(span.rows, _CUBE_FRACTAL)))
        return replace(part, work=replace(part.work, mte1_bytes=load))
    if name not in {AttentionStage.KEY_LOAD.value, AttentionStage.VALUE_LOAD.value}:
        return part
    key = name == AttentionStage.KEY_LOAD.value
    planes = _qfa_planes(spec.head_dim if key else spec.v_head_dim, key=key)
    lo, hi, _ = batch.weights()
    transfers = []
    for idx, (access, plane) in enumerate(zip(stage.hbm_accesses, planes, strict=True)):
        logical = batch.share(access.logical_bytes, batch.weights(_QFA_SCALE_PAIR) if idx and not key else batch.weights())
        aligned = owners * plane.traffic(span.start + lo, span.start + hi, access.sector_bytes)
        dram = owners * plane.traffic(span.start + lo, span.start + hi, burst)
        transfers.append(replace(access, logical_bytes=logical, aligned_bytes=aligned, miss_bytes=aligned,
                                 dram_service_bytes=dram))
    return replace(part, hbm_accesses=tuple(transfers), work=replace(
        part.work, hbm_read_bytes=sum(a.dram_service_bytes for a in transfers)))


def _total(stages: list[LeafStageSpec], precision: ComputePrecision) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    cube = sum(term.total_aic_flops for term in work)
    vector = sum(term.total_aiv_ops for term in work)
    return ResourceWorkTerms(
        aic_flops=((precision, cube),) if cube else (), aiv_ops=vector,
        aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=sum(item.mte1_bytes for item in work),
        mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == TransferPipe.MTE2_AIC.value),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == TransferPipe.MTE2_AIV.value),
        mte3_bytes=sum(item.mte3_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == TransferPipe.MTE3.value),
        fixpipe_bytes=sum(item.fixpipe_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == TransferPipe.FIXPIPE.value),
        hbm_read_bytes=sum(item.hbm_read_bytes for item in work),
        hbm_write_bytes=sum(item.hbm_write_bytes for item in work),
        l2_bytes=sum(a.hit_bytes for a in accesses), hccl_bytes=sum(item.hccl_bytes for item in work),
    )


def _s2_stream_caps(stages: list[LeafStageSpec]) -> tuple[PipeCapTerm, ...]:
    """Serialize demand on each shared pipe at its command-specific rates."""
    capped_times: defaultdict[PipeCapTarget, float] = defaultdict(float)
    amounts: defaultdict[PipeCapTarget, float] = defaultdict(float)
    for stage in stages:
        for cap in stage.caps:
            amount: float = sum(
                access.dram_service_bytes if cap.pipe == TransferPipe.HBM_R.value else access.aligned_bytes
                for access in stage.hbm_accesses
                if (access.direction == AccessDirection.READ.value if cap.pipe == TransferPipe.HBM_R.value else access.copy_pipe == cap.pipe)
            )
            if cap.pipe == TransferPipe.FIXPIPE.value:
                amount += stage.work.fixpipe_bytes
            elif cap.pipe == TransferPipe.AIC.value:
                amount += stage.work.total_aic_flops
            elif cap.pipe == TransferPipe.AIV.value:
                amount += stage.work.total_aiv_ops
            elif cap.pipe == TransferPipe.MTE1.value:
                amount += stage.work.mte1_bytes
            elif cap.pipe == TransferPipe.MTE3.value:
                amount += stage.work.mte3_bytes
            amounts[cap.pipe] += amount
            capped_times[cap.pipe] += amount / cap.max_rate
    return tuple(PipeCapTerm(pipe, amount / capped_times[pipe]) for pipe, amount in amounts.items() if amount)


def _prefill_s2_pipeline(
    body: list[LeafStageSpec], depth: int, precision: ComputePrecision, *, critical_cells: int, tile_cells: int,
    sync_indices: frozenset[int] = frozenset(),
) -> list[LeafStageSpec]:
    """Represent the preload ring with a fill, steady state and drain."""
    fill = _FIA_PREFILL_PRELOAD_SLOTS - 1
    stop = depth - fill
    # A partial S1 or S2 tile issues a command but occupies only part of a
    # full slot's work. Size the prologue and epilogue in full-tile cells.
    fill_cells = min(fill * tile_cells, critical_cells // 2)
    stop_cells = critical_cells - fill_cells
    warm = [_s2_batch(stage, 0, fill, depth, work_partition=(0, fill_cells, critical_cells)) for stage in body]
    steady = [_s2_batch(stage, fill, stop, depth, work_partition=(fill_cells, stop_cells, critical_cells))
              for stage in body]
    drain = [_s2_batch(stage, stop, depth, depth, work_partition=(stop_cells, critical_cells, critical_cells))
             for stage in body]
    work = _total(steady, precision)
    accesses = tuple(access for stage in steady for access in stage.hbm_accesses)
    # C1 and C2 use the same Cube and Fixpipe, and Vec1 and Vec2 use the
    # same AIVs. Their demand sums on each pipe while the pipes overlap.
    pipeline = LeafStageSpec(
        "s2_pipeline", replace(work, l2_bytes=0), hbm_accesses=accesses,
        placement=tuple({place: None for stage in steady for place in stage.placement}),
        caps=_s2_stream_caps(steady),
        latency_ms=max(
            sum(stage.latency_ms for idx, stage in enumerate(steady) if idx in sync_indices),
            sum(stage.latency_ms for stage in steady if stage.work.fixpipe_bytes
                or any(access.copy_pipe == TransferPipe.FIXPIPE.value for access in stage.hbm_accesses)),
            max(stage.latency_ms for stage in steady),
        ),
        latency_from_first_service=True,
    )
    return warm + [pipeline] + drain


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(p.port_name == name for p in ports)), EMPTY_SLOT)


def _fia_query_layout(op: PhysicalKernelOp, spec: AttentionKernelSpec, *, native_c8: bool, qfa: bool) -> str:
    """Resolve the FIA query layout from bound attributes, ports, and KV format."""
    if op.logical_attrs.input_layout.present and op.logical_attrs.input_layout.value in _FIA_QUERY_LAYOUTS:
        return str(op.logical_attrs.input_layout.value)
    for port in op.input_ports:
        if port.port_name in {PhysicalPort.QUERY.value, PhysicalPort.Q.value} and port.storage_format in _FIA_QUERY_LAYOUTS:
            return str(port.storage_format)
    if native_c8:
        return "BNSD"
    if not qfa and spec.kv_layout in _FIA_QUERY_LAYOUTS:
        return str(spec.kv_layout)
    return "TND"


@dataclass(frozen=True, slots=True)
class _FiaLaunch:
    """Resolved storage layouts, precision and stream resources for one attention call."""

    op: PhysicalKernelOp
    hw: ResolvedHardwareEnv
    spec: AttentionKernelSpec
    abi: ResolvedAbiCapability
    active: tuple[tuple[int, int], ...]
    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    antiquant: bool
    arch: DieMicroarchSpec
    die: int
    elem_bytes: int | float
    fp8_kv: bool
    gather: bool
    implementation: str
    l2_capacity: int
    max_query: int
    mxfp8_kv: bool
    native_c8: bool
    page: int
    paged: PagedAttentionParams | None
    precision: ComputePrecision
    qfa: bool
    qfa_layout: tuple[Literal["N2TGD", "TND"], tuple[int, ...]] | None
    reduction_quantum: int
    s2: int
    sector: int
    sequence_geometry: tuple[tuple[int, int], ...]
    stream: StreamOverlapContract


def _fia_launch(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: AttentionKernelSpec) -> _FiaLaunch:
    abi = op.validate_executable_abi()
    implementation = abi.implementation_id
    qfa = spec.fa_quant_mode == QuantizedAttention.MXFP8_QFA.value
    if spec.phase == StageKind.MIXED.value and not qfa and op.capture_mode == PlanCaptureMode.EAGER.value and hw.soc_arch == DeviceArch.A5.value:
        raise ValueError("attention_mixed_eager_requires_separate_fia_invocations")
    sequence_geometry = spec.sequences
    if not sequence_geometry and spec.query_tokens:
        raise ValueError("attention_rank_local_sequences_required")
    active = tuple((q, kv) for q, kv in sequence_geometry if q and kv)
    max_query = max((q for q, _ in active), default=0)
    qfa_layout = qfa_query_scale(
        spec.query_tokens, spec.num_q_heads, spec.num_kv_heads, spec.head_dim, max_query,
    ) if qfa else None
    gather = implementation == _GATHER_IMPLEMENTATION
    paged = spec.paged.value if spec.paged.present else None
    page = paged.page_size if paged is not None else (
        _QFA_KERNEL_PAGE if qfa else _FIA_TILE if spec.kv_layout in _PAGED else 0
    )
    if qfa and (not page or page % _QFA_KERNEL_PAGE):
        raise ValueError(f"attention_qfa_page_must_be_multiple_of_512:{page}")
    if qfa:
        # The block table always addresses native QFA pages, even with a larger scheduler block.
        page = _QFA_KERNEL_PAGE
    if paged is not None and (paged.selection_lists or paged.selected_tokens.present):
        raise ValueError("attention_sparse_selection_requires_own_leaf")
    s2 = paged.s2_base_size if paged is not None and paged.s2_base_size else _FIA_TILE
    if qfa and s2 % _QFA_SCALE_PAIR:
        raise ModelingError("attention_qfa_s2_requires_scale_pairs")
    precision = _fia_precision(DTypeCode.MXFP8 if qfa else DTypeCode.BF16 if gather else spec.query_dtype)
    elem_bytes = 1 if qfa else 0.5 if precision == DTypeCode.MXFP4.value else dtype_bytes(precision)
    reduction_quantum = _QFA_SCALE_PAIR if qfa else int(_CUBE_OPERAND_ROW_BYTES / elem_bytes)
    if not hw.microarch.present:
        raise ValueError("attention_microarchitecture_required")
    arch = hw.microarch.value
    sector = arch.l2_sector_bytes
    has_l2_service = any(pipe == TransferPipe.L2.value for pipe, _ in arch.pipe_rates_per_s)
    l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if has_l2_service else 0
    die = op.occurrence_key[2]
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    if hw.soc_arch != DeviceArch.A5.value and (qfa or spec.kv_dtype is DTypeCode.MXFP8):
        raise ModelingError("attention_mxfp8_cache_requires_arch35")
    native_c8 = (
        spec.channel_quantization.present and spec.kv_dtype == DTypeCode.INT8
        and spec.kv_layout == PhysicalLayout.PA_NZ.value and not (gather or qfa)
    )
    has_e8m0_kv_scale = any(
        p.port_name in {
            OperandName.KEY_SCALE.value, PhysicalPort.K_DESCALE.value, OperandName.K_SCALE.value, OperandName.KEY_ANTIQUANT_SCALE.value,
            OperandName.VALUE_SCALE.value, OperandName.V_DESCALE.value, OperandName.V_SCALE.value, OperandName.VALUE_ANTIQUANT_SCALE.value,
        }
        and (p.dtype == DTypeCode.FP8_E8M0 or p.scale_plane == ScaleFormat.E8M0_BLOCK1X32.value
             or p.scale_group_size == _QFA_SCALE_GROUP)
        for p in op.input_ports
    )
    mxfp8_kv = (
        hw.soc_arch == DeviceArch.A5.value and not (gather or qfa) and precision in {DTypeCode.BF16.value, DTypeCode.FP16.value}
        and (spec.kv_dtype is DTypeCode.MXFP8 or (spec.kv_dtype in _FIA_FP8_CACHE and has_e8m0_kv_scale))
    )
    fp8_kv = (
        hw.soc_arch == DeviceArch.A5.value and not (gather or qfa) and precision in {DTypeCode.BF16.value, DTypeCode.FP16.value}
        and (spec.kv_dtype in _FIA_FP8_CACHE or spec.kv_dtype is DTypeCode.MXFP8)
    )
    antiquant = precision in {DTypeCode.BF16.value, DTypeCode.FP16.value} and (native_c8 or fp8_kv)
    return _FiaLaunch(
        op=op, hw=hw, spec=spec, abi=abi, active=active, aics=aics, aivs=aivs, antiquant=antiquant,
        arch=arch, die=die, elem_bytes=elem_bytes, fp8_kv=fp8_kv, gather=gather,
        implementation=implementation, l2_capacity=l2_capacity, max_query=max_query, mxfp8_kv=mxfp8_kv,
        native_c8=native_c8, page=page, paged=paged, precision=precision, qfa=qfa, qfa_layout=qfa_layout,
        reduction_quantum=reduction_quantum, s2=s2, sector=sector, sequence_geometry=sequence_geometry,
        stream=stream,
    )


@dataclass(frozen=True, slots=True)
class _FiaTiling:
    """Host-selected Q and KV tile geometry before lane assignment."""

    arch22_prefill: bool
    decode_schedule: bool
    explicit_splits: int
    fia_layout: str
    legacy_s1: bool
    merge_group: bool
    native: CorePartition | None
    s1: int
    s2: int


def _fia_tiling(launch: _FiaLaunch) -> _FiaTiling:
    op, hw, spec = launch.op, launch.hw, launch.spec
    active, aics, antiquant = launch.active, launch.aics, launch.antiquant
    arch, gather, max_query = launch.arch, launch.gather, launch.max_query
    native_c8, page, paged = launch.native_c8, launch.page, launch.paged
    precision, qfa, qfa_layout = launch.precision, launch.qfa, launch.qfa_layout
    s2 = launch.s2
    native = None
    legacy_s1 = False
    merge_group = True
    s1 = _FIA_TILE
    # Arch22 nonquant TND tiling packs G and S1 in one M rectangle.
    # Size the modeled QK/PV tile against the L0C accumulator capacity.
    arch22_prefill = (
        hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value} and spec.phase == StageKind.PREFILL.value and spec.kv_layout == PhysicalLayout.TND.value
        and spec.causal and not (spec.window_size or page or qfa or gather or antiquant)
        and max_query >= _FIA_TILE and spec.num_q_heads >= spec.num_kv_heads
        and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH and precision in {DTypeCode.BF16.value, DTypeCode.FP16.value}
        and spec.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}
    )
    if arch22_prefill:
        s1 = min(_ARCH22_FIA_PREFILL_GROUP_ROWS, arch.l0c_bytes // (max(s2, spec.v_head_dim) * _FP32_BYTES))
        s1 = max(_FIA_TILE, s1 // _CUBE_FRACTAL * _CUBE_FRACTAL)
    decode_schedule = (spec.phase == StageKind.DECODE.value and 0 < max_query <= _FIA_DECODE_QUERY_LIMIT
                       and not (qfa or gather))
    if paged and (paged.kv_splits < 1 or page <= 0 or paged.s2_base_size < 0):
        raise ModelingError("attention_paged_geometry_invalid")
    explicit_splits = paged.kv_splits if paged else 1
    use_native = bool(active and not gather and not (paged and paged.s2_base_size))
    fia_layout = _fia_query_layout(op, spec, native_c8=native_c8, qfa=qfa)
    sinks = bool(paged and paged.has_sinks) or any(
        p.port_name in {OperandName.LEARNABLE_SINK.value, OperandName.LEARNABLE_SINK_INPUT.value, OperandName.SINKS.value} for p in op.input_ports
    )
    if (use_native and hw.soc_arch == DeviceArch.A5.value
            and (qfa or antiquant or (precision in {DTypeCode.BF16.value, DTypeCode.FP16.value} and spec.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}))):
        native = resolve_arch35_fia_gqa_tiling(
            sequences=active, num_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim, v_head_dim=spec.v_head_dim, block_size=page,
            paged=bool(page), aic_count=len(aics), l2_bytes=arch.l2_bytes,
            causal=spec.causal, window=spec.window_size, sinks=sinks, antiquant=antiquant,
            mxfp8=qfa, qfa_merge=qfa_layout is not None and qfa_layout[0] == PhysicalLayout.N2TGD.value,
            dtype=precision, layout=fia_layout, is_decode=spec.phase == StageKind.DECODE.value,
        )
        s1, s2 = native.m_tile, native.s2_tile
        merge_group = native.merge_group
        legacy_s1 = native.legacy and not (native.s1_out_split or antiquant)
        # CANN SplitDequant runs CheckFlashDecode for single-query IFA without the PFA-merge gate.
        if (antiquant and not qfa and max_query == 1 and not (spec.window_size or sinks)
                and not native.fd_enabled):
            group_g = spec.num_q_heads // spec.num_kv_heads
            outer_rows = native.ub_souter_rows or max(1, native.m_tile // 2)
            max_kv = max(kv for _, kv in active)
            eff_s2 = _align(max_kv, page) if page else max_kv
            batch_heads = len(active) * spec.num_kv_heads
            loop_count = batch_heads * _ceil_div(group_g, outer_rows)
            if (max_kv >= 2 * native.s2_tile
                    and loop_count < _ARCH35_ANTIQUANT_FD_BN_RATIO * len(aics)
                    and (group_g == 1 or max_kv >= _ARCH35_ANTIQUANT_FD_GQA_MIN_KV)):
                kv_split_limit = max(_ARCH35_ANTIQUANT_FD_MIN_SPLIT, native.s2_tile)
                fd_splits = max(1, min(len(aics) // max(1, loop_count), eff_s2 // kv_split_limit))
                if fd_splits > 1:
                    fd_blocks = batch_heads * _ceil_div(group_g, native.m_tile)
                    fd_cores = min(len(aics), fd_blocks * fd_splits)
                    fd_vecs = min(fd_cores * 2, len(active) * spec.num_q_heads)
                    native = replace(
                        native, used_cores=fd_cores, fd_splits_per_row=fd_splits,
                        fd_enabled=True, fd_used_vec_num=fd_vecs,
                    )
    elif (use_native and hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value}
          and (spec.phase == StageKind.DECODE.value or max_query <= _FIA_DECODE_QUERY_LIMIT)
          and precision in {DTypeCode.BF16.value, DTypeCode.FP16.value} and not qfa and page):
        sparse_mode = (
            op.logical_attrs.sparse_mode.value if op.logical_attrs.sparse_mode.present
            else (ARCH22_SPARSE_MODE_BAND if spec.window_size > 0
                  else _ARCH22_SPARSE_MODE_CAUSAL if spec.causal else 0)
        )
        has_pse_shift = any(p.port_name in {OperandName.PSE_SHIFT.value, OperandName.PSE_SHIFT_CAMEL.value} for p in op.input_ports)
        full_mask = sparse_mode == ARCH22_SPARSE_MODE_ALL_MASK or has_pse_shift
        has_rope_split = (
            op.logical_attrs.qk_rope_head_dim.value_or(0) > 0
            or any(p.port_name in {OperandName.QUERY_ROPE.value, OperandName.KEY_ROPE.value} for p in op.input_ports)
        )
        rope_head_dim = op.logical_attrs.qk_rope_head_dim.value_or(1 if has_rope_split else 0)
        min_q_seqlen = min((q for q, _ in launch.sequence_geometry), default=0)
        native = resolve_arch22_fia_gqa_tiling(
            sequences=active, num_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim, v_head_dim=spec.v_head_dim,
            block_size=page, paged=bool(page), aic_count=len(aics),
            layout=fia_layout, is_decode=spec.phase == StageKind.DECODE.value or max_query <= _FIA_DECODE_QUERY_LIMIT,
            causal=spec.causal, dtype=precision,
            l1_bytes=arch.l1_bytes, l0c_bytes=arch.l0c_bytes, ub_bytes=arch.ub_bytes,
            window=spec.window_size, sinks=sinks, antiquant=antiquant,
            sparse_mode=sparse_mode, full_mask=full_mask,
            rope_head_dim=rope_head_dim, min_q_seqlen=min_q_seqlen,
            batch_count=len(launch.sequence_geometry),
        )
        s1, s2 = native.m_tile, native.s2_tile
        merge_group = native.merge_group
    elif antiquant and page and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH:
        # The PA antiquant host merges G and S1 only for single-query IFA.
        merge_group = max_query == 1
        s1 = _ANTIQUANT_GQA_M_TILE
        if not (paged and paged.s2_base_size):
            s2 = _ANTIQUANT_GQA_S2_TILE
    return _FiaTiling(
        arch22_prefill=arch22_prefill, decode_schedule=decode_schedule, explicit_splits=explicit_splits,
        fia_layout=fia_layout, legacy_s1=legacy_s1, merge_group=merge_group, native=native, s1=s1, s2=s2,
    )


@dataclass(frozen=True, slots=True)
class _FiaGrid:
    """Owners and exact split depths for the rank-local sequence rectangles."""

    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    critical_cells: int
    long_prefill: bool
    owners: int
    page_depth: int
    paired_mix: bool
    partial_rows: int
    rectangles: int
    s2_depth: int
    schedule: FiaSchedule | None
    split_rows: int
    streams: int
    tiled: tuple[tuple[int, _TileWork], ...]


def _fia_grid(launch: _FiaLaunch, tiling: _FiaTiling) -> _FiaGrid:
    hw, spec, active = launch.hw, launch.spec, launch.active
    aics, aivs, arch = launch.aics, launch.aivs, launch.arch
    max_query, page, qfa = launch.max_query, launch.page, launch.qfa
    explicit_splits, merge_group, native = tiling.explicit_splits, tiling.merge_group, tiling.native
    s1, s2 = tiling.s1, tiling.s2
    streams = spec.num_kv_heads if merge_group else spec.num_q_heads
    counts = ((shape, sum(1 for _ in run)) for shape, run in groupby(active))
    tiled = tuple((count, _tiles(spec, q, kv, page=page, s2=s2, s1=s1,
                                 reduction_quantum=launch.reduction_quantum, merge_group=merge_group,
                                 is_s1g=tiling.fia_layout != PhysicalLayout.BNSD.value))
                  for (q, kv), count in counts)
    rectangles = sum(len(item.rectangle_commands) * count for count, item in tiled) * streams
    schedule = None
    owners = s2_depth = page_depth = split_rows = partial_rows = critical_cells = 0
    if native is not None and native.fai_fd_plan is not None and explicit_splits == 1:
        owners, s2_depth, page_depth, split_rows, partial_rows, critical_cells = _fai_fd_depths(
            active, native.fai_fd_plan, num_q_heads=spec.num_q_heads, num_kv_heads=spec.num_kv_heads,
            page=page, s2=s2,
        )
    elif rectangles:
        split_limit = explicit_splits
        blocks: tuple[int, ...] = ()
        available = len(aics)
        if native is not None and explicit_splits == 1:
            split_limit = native.fd_splits_per_row
            blocks = native.core_blocks
            available = native.used_cores
        schedule = fia_schedule(
            tuple((count * streams, t.rectangle_commands) for count, t in tiled),
            owners=min(available, rectangles * split_limit), page=page, s2=s2,
            reduction=launch.reduction_quantum, core_blocks=blocks, split_limit=split_limit,
        )
        owners, s2_depth, page_depth = schedule.active, schedule.depth, schedule.page_depth
        split_rows, partial_rows = schedule.split_rows, schedule.partial_rows
        critical_cells = schedule.critical_cells
    aics = aics[:owners]
    aiv_count = min(len(aivs), len(aics) * (arch.aiv_count // arch.aic_count))
    paired_aivs = tuple(aiv for aiv in aivs if aiv // 2 in aics)
    paired_mix = len(paired_aivs) == len(aics) * 2 and arch.has_l0c_to_ub
    aivs = paired_aivs if paired_mix else aivs[:aiv_count]
    long_prefill = (
        hw.soc_arch == DeviceArch.A5.value and spec.phase == StageKind.PREFILL.value and spec.kv_layout == PhysicalLayout.TND.value
        and spec.causal and not spec.window_size and not (page or qfa or launch.gather or launch.antiquant)
        and max_query >= s1 and spec.head_dim == spec.v_head_dim == _FIA_GQA_WIDTH
        and launch.precision in {DTypeCode.BF16.value, DTypeCode.FP16.value} and paired_mix and arch.has_ub_to_l1
    )
    return _FiaGrid(
        aics=aics, aivs=aivs, critical_cells=critical_cells, long_prefill=long_prefill, owners=owners,
        page_depth=page_depth, paired_mix=paired_mix, partial_rows=partial_rows, rectangles=rectangles,
        s2_depth=s2_depth, schedule=schedule, split_rows=split_rows, streams=streams, tiled=tiled,
    )


@dataclass(frozen=True, slots=True)
class _FiaTraffic:
    """Logical operand and scale bytes, visible rows and bounded page reuse."""

    k_aq_row: int
    k_operand: int
    k_row_bytes: int
    key_scales: int
    kv_elem: int | float
    kv_rows: int
    kv_width: int
    q_operand_row: int
    q_payload: int
    q_rows: int
    query_scale: int
    raw_kv: int
    reuse: bool
    table_bytes: int
    table_hits: int
    unique_key: int
    unique_key_scales: int
    unique_kv: int
    unique_table: int
    unique_value_scales: int
    v_aq_row: int
    v_operand: int
    v_row_bytes: int
    value_scales: int
    visible_rows: int


def _fia_traffic(launch: _FiaLaunch, tiling: _FiaTiling, grid: _FiaGrid) -> _FiaTraffic:
    op, spec, antiquant = launch.op, launch.spec, launch.antiquant
    elem_bytes, implementation = launch.elem_bytes, launch.implementation
    l2_capacity, max_query, mxfp8_kv = launch.l2_capacity, launch.max_query, launch.mxfp8_kv
    native_c8, precision, qfa = launch.native_c8, launch.precision, launch.qfa
    qfa_layout = launch.qfa_layout
    s2 = tiling.s2
    owners, streams, tiled = grid.owners, grid.streams, grid.tiled
    q_rows = spec.query_tokens * spec.num_q_heads
    q_operand_row = ceil(spec.head_dim * elem_bytes)
    q_payload = q_rows * q_operand_row
    query_scale = 0
    if qfa_layout is not None:
        scale_layout, scale_shape = qfa_layout
        expected = (
            NativeImplementation.QFA_MXFP8_N2TGD
            if scale_layout == PhysicalLayout.N2TGD.value else NativeImplementation.QFA_MXFP8_TND
        )
        if max_query and implementation not in {expected.value, NativeImplementation.PAGED_MLA_QFA.value}:
            raise ValueError(f"attention_qfa_abi_does_not_match_query_layout:{implementation}:{scale_layout}")
        query_scale = prod(scale_shape)
        for port in op.input_ports:
            if port.port_name in {OperandName.QUERY_SCALE.value, PhysicalPort.Q_DESCALE.value, OperandName.Q_SCALE.value} and (
                port.storage_format != scale_layout or port.physical_shape != scale_shape
            ):
                raise ValueError("attention_qfa_query_scale_layout_mismatch")
    elif precision == DTypeCode.MXFP4.value:
        query_scale = q_rows * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
    kv_width = spec.num_kv_heads * (spec.head_dim + spec.v_head_dim)
    kv_elem = (
        1 if launch.gather or qfa or mxfp8_kv or spec.kv_dtype is DTypeCode.MXFP8
        else 0.5 if spec.kv_dtype == DTypeCode.MXFP4 else dtype_bytes(spec.kv_dtype)
    )
    kv_rows = sum(item.kv_rows * count for count, item in tiled) * (streams // spec.num_kv_heads)
    visible_rows = sum(item.unique_kv_rows * count for count, item in tiled)
    k_scale_row = spec.num_kv_heads * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
    key_scales = value_scales = unique_key_scales = unique_value_scales = 0
    if qfa:
        # PA_NZ K factors run along D, V factors along S2. Each pair
        # occupies two E8M0 bytes even at the tail of a 64-element packet.
        k_scale_row = spec.num_kv_heads * 2 * _ceil_div(spec.head_dim, _QFA_SCALE_PAIR)
        key_scales = kv_rows * k_scale_row
        unique_key_scales = visible_rows * k_scale_row
        value_scales = streams * spec.v_head_dim * 2 * sum(
            count * (_ceil_div(span.stop, _QFA_SCALE_PAIR) - span.start // _QFA_SCALE_PAIR)
            for count, tile in tiled for span in tile.rectangle_commands
        )
        unique_value_scales = spec.num_kv_heads * spec.v_head_dim * 2 * sum(
            count * (_ceil_div(tile.union_start + tile.unique_kv_rows, _QFA_SCALE_PAIR)
                     - tile.union_start // _QFA_SCALE_PAIR) for count, tile in tiled
        )
    if spec.kv_dtype == DTypeCode.MXFP4:
        value_scale_row = spec.num_kv_heads * _ceil_div(spec.v_head_dim, _QFA_SCALE_GROUP)
        key_scales = kv_rows * k_scale_row
        value_scales = kv_rows * value_scale_row
        unique_key_scales = visible_rows * k_scale_row
        unique_value_scales = visible_rows * value_scale_row
    k_aq_row = ceil(spec.head_dim * elem_bytes)
    v_aq_row = ceil(spec.v_head_dim * elem_bytes)
    if native_c8:
        key_binding, value_binding = spec.channel_quantization.value
        k_aq_row, v_aq_row = (
            ceil(prod(binding.parameter_shape) * dtype_bytes(binding.compute_dtype) / spec.num_kv_heads)
            for binding in (key_binding, value_binding)
        )
    if mxfp8_kv:
        # MXFP8 KV stores one E8M0 scale byte per 32 elements for every token row.
        k_mx_scale_row = spec.num_kv_heads * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
        v_mx_scale_row = spec.num_kv_heads * _ceil_div(spec.v_head_dim, _QFA_SCALE_GROUP)
        key_scales = kv_rows * k_mx_scale_row
        value_scales = kv_rows * v_mx_scale_row
        unique_key_scales = visible_rows * k_mx_scale_row
        unique_value_scales = visible_rows * v_mx_scale_row
        k_aq_row = k_mx_scale_row
        v_aq_row = v_mx_scale_row
    elif antiquant:
        # Each BN rectangle (or FD shard) loads its scales before traversing S2.
        scale_loads = grid.rectangles + (grid.schedule.extra_shards if grid.schedule else 0)
        key_scales = scale_loads * k_aq_row
        value_scales = scale_loads * v_aq_row
        unique_key_scales = min(owners, spec.num_kv_heads) * k_aq_row
        unique_value_scales = min(owners, spec.num_kv_heads) * v_aq_row
    table_bytes = sum(item.page_reads * count for count, item in tiled) * streams * _INDEX_BYTES
    unique_table = sum(item.unique_pages * count for count, item in tiled) * _INDEX_BYTES
    k_row_bytes = spec.num_kv_heads * ceil(spec.head_dim * kv_elem)
    v_row_bytes = spec.num_kv_heads * ceil(spec.v_head_dim * kv_elem)
    k_operand = kv_rows * k_row_bytes + key_scales
    v_operand = kv_rows * v_row_bytes + value_scales
    raw_kv = k_operand + v_operand
    unique_key = visible_rows * k_row_bytes + unique_key_scales
    unique_value = visible_rows * v_row_bytes + unique_value_scales
    unique_kv = min(raw_kv, unique_key + unique_value)
    # Sibling heads read the same index vector concurrently. Its reuse
    # distance is one live tile per owner, not the whole KV cache.
    live_rows = min(kv_rows, s2 * _S2_PIPELINE_SLOTS)
    index_window = unique_table + live_rows * owners * ceil((spec.head_dim + spec.v_head_dim) * kv_elem)
    table_hits = max(0, table_bytes - unique_table) if index_window <= l2_capacity else 0
    # BN traverses the sibling Q heads of each KV head together. A full
    # group on adjacent owners can reuse each page before advancing S2,
    # even when retaining every page for the invocation would exceed L2.
    group = spec.num_q_heads // spec.num_kv_heads
    peers = min(len(launch.active) * spec.num_kv_heads, owners // group)
    tile_working_set = s2 * peers * ceil((spec.head_dim + spec.v_head_dim) * kv_elem) * _S2_PIPELINE_SLOTS
    peer_reuse = (not tiling.merge_group and bool(owners) and owners % group == 0
                  and len(set(launch.active)) == 1
                  and all(len(item.rectangle_commands) == 1 for _, item in tiled)
                  and tile_working_set + unique_table <= l2_capacity)
    reuse = peer_reuse or unique_kv + unique_table <= l2_capacity
    return _FiaTraffic(
        k_aq_row=k_aq_row, k_operand=k_operand, k_row_bytes=k_row_bytes, key_scales=key_scales,
        kv_elem=kv_elem, kv_rows=kv_rows, kv_width=kv_width, q_operand_row=q_operand_row,
        q_payload=q_payload, q_rows=q_rows, query_scale=query_scale, raw_kv=raw_kv, reuse=reuse,
        table_bytes=table_bytes, table_hits=table_hits, unique_key=unique_key,
        unique_key_scales=unique_key_scales, unique_kv=unique_kv, unique_table=unique_table,
        unique_value_scales=unique_value_scales, v_aq_row=v_aq_row, v_operand=v_operand,
        v_row_bytes=v_row_bytes, value_scales=value_scales, visible_rows=visible_rows,
    )


@dataclass(frozen=True, slots=True)
class _FiaWork:
    """Issued cells, output bytes and per-stage service coefficients."""

    fixpipe_in: float
    fixpipe_out: float
    fixpipe_setup_ms: float
    intra_block: bool
    load_setup_ms: float
    lse_bytes: int
    out_bytes: int
    paired_sync_ms: float
    pairs: int
    partial: int
    pv_accumulator_rows: int
    pv_cells: int
    qk_cells: int
    row_visits: int
    score: int
    useful: int
    copy_hit_bps: float
    fixed_owners: bool
    vector_rate: float


def _fia_work(launch: _FiaLaunch, tiling: _FiaTiling, grid: _FiaGrid, traffic: _FiaTraffic) -> _FiaWork:
    hw, spec = launch.hw, launch.spec
    tiled = grid.tiled
    q_rows = traffic.q_rows
    score = sum(item.fixpipe_score_bytes * count for count, item in tiled)
    partial = sum(item.fixpipe_output_bytes * count for count, item in tiled)
    pairs = sum(item.issued_pairs * count for count, item in tiled)
    useful = sum(item.useful_pairs * count for count, item in tiled)
    row_visits = sum(item.probability_rows * count for count, item in tiled)
    qk_cells = sum(item.qk_cube_cells * count for count, item in tiled)
    pv_cells = sum(item.pv_cube_cells * count for count, item in tiled)
    pv_accumulator_rows = sum(item.pv_accumulator_rows * count for count, item in tiled)
    load_setup_ms = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / 1e6
    fixpipe_setup_ms = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0)) / 1e6
    intra_block = (hw.soc_arch == DeviceArch.A5.value and grid.paired_mix and hw.dispatch_envelope.present
                   and hw.dispatch_envelope.value.mode4_supported)
    sync_band = "mode4_intra_block_ns" if intra_block else "mode2_paired_ns"
    paired_sync_ms = hw.primitive_band("P13_crosscore_sync", sync_band).value_or(0.0) / 1e6
    fixpipe_in = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic").value_or(0.0)
    fixpipe_out = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value_or(0.0)
    out_bytes = int(q_rows * spec.v_head_dim * dtype_bytes(spec.output_dtype))
    lse_bytes = q_rows * _FP32_BYTES if spec.return_lse else 0
    copy_hit_bps = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core").value_or(0.0)
    # The analytic unpaged prefill ring already uses its critical
    # cells for fill/drain. It has no host SplitCore assignment.
    fixed_owners = grid.schedule is not None and (bool(launch.page) or launch.qfa or launch.antiquant or spec.phase == StageKind.DECODE.value)
    vector_rate = hw.pipe_rate_contract("vector").value.replay_rate
    return _FiaWork(
        fixpipe_in=fixpipe_in, fixpipe_out=fixpipe_out, fixpipe_setup_ms=fixpipe_setup_ms,
        intra_block=intra_block, load_setup_ms=load_setup_ms, lse_bytes=lse_bytes, out_bytes=out_bytes,
        paired_sync_ms=paired_sync_ms, pairs=pairs, partial=partial,
        pv_accumulator_rows=pv_accumulator_rows, pv_cells=pv_cells, qk_cells=qk_cells,
        row_visits=row_visits, score=score, useful=useful, copy_hit_bps=copy_hit_bps,
        fixed_owners=fixed_owners, vector_rate=vector_rate,
    )


@dataclass(frozen=True, slots=True)
class _FiaPorts:
    """Physical ports for payloads, scale planes, block tables and outputs."""

    inputs: tuple[TensorPortContract, ...]
    key_port: Slot[PortName]
    key_scale_port: Slot[PortName]
    kv_port: Slot[PortName]
    lse_port: Slot[PortName]
    output_port: Slot[PortName]
    query_port: Slot[PortName]
    table_port: Slot[PortName]
    value_port: Slot[PortName]
    value_scale_port: Slot[PortName]


def _fia_ports(launch: _FiaLaunch) -> _FiaPorts:
    op, qfa = launch.op, launch.qfa
    inputs = op.input_ports
    query_port = _operand_port(inputs, "query", "q", "payload")
    key_port = _operand_port(inputs, "key", "k", "key_cache")
    value_port = _operand_port(inputs, "value", "v", "value_cache")
    key_scale_port = _operand_port(inputs, "key_scale", "k_descale", "k_scale", "key_antiquant_scale")
    value_scale_port = _operand_port(inputs, "value_scale", "v_descale", "v_scale", "value_antiquant_scale")
    if qfa and not key_scale_port.present:
        # Scatter updates are exposed as the aliased cache "var".
        key_scale_port = _operand_port(inputs, "var")
    kv_port = _operand_port(inputs, "kv", "kv_cache")
    table_port = _operand_port(inputs, "block_table", "blocktable", "blockTable")
    output_port = _operand_port(op.output_ports, "output", "out", "attention_out", "attn_out")
    lse_port = _operand_port(op.output_ports, "lse", "softmax_lse", "softmax_lse_out")
    return _FiaPorts(
        inputs=inputs, key_port=key_port, key_scale_port=key_scale_port, kv_port=kv_port,
        lse_port=lse_port, output_port=output_port, query_port=query_port, table_port=table_port,
        value_port=value_port, value_scale_port=value_scale_port,
    )


@dataclass(frozen=True, slots=True)
class _FiaControl:
    """Decode descriptor and steady-state control work after overlapping the paired flags."""

    barrier_ms: float
    cv_fill_ms: float
    cv_steady_ms: float
    decode_schedule: bool
    flag_ms: float
    paired_sync_ms: float
    prime: int
    control_ops: int
    batch_ops: int
    batch_ms: float


def _fia_control(launch: _FiaLaunch, tiling: _FiaTiling, grid: _FiaGrid, work: _FiaWork) -> _FiaControl:
    prime = control_ops = batch_ops = 0
    cv_fill_ms = cv_steady_ms = flag_ms = batch_ms = 0.0
    hw, arch = launch.hw, launch.arch
    decode_schedule = tiling.decode_schedule
    s2_depth = grid.s2_depth
    paired_sync_ms = work.paired_sync_ms
    decode_schedule = decode_schedule and bool(grid.aivs)
    barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / 1e6
    if decode_schedule:
        cycle_ms = _MS_PER_S / arch.clock_hz
        scalar_load_ms = _FIA_COLD_DESCRIPTOR_CYCLES * cycle_ms
        descriptor_reads = _FIA_SEQUENCE_DESCRIPTOR_READS * _ceil_div(len(launch.active) * grid.streams, grid.owners)
        batch_ops = descriptor_reads * len(grid.aivs)
        batch_ms = descriptor_reads * scalar_load_ms + barrier_ms
        flag_ms = paired_sync_ms if work.intra_block else (
            hw.primitive_band("P13_crosscore_sync", "cv_flag_handshake_ns").value_or(paired_sync_ms * 1e6) / 1e6
        )
        # Fill and drain touch cold descriptors and wait for slot publication.
        # Arch22 also releases the slots through GM before their first reuse.
        prime = _FIA_CV_TRANSITIONS * (_FIA_PREFILL_PRELOAD_SLOTS + _S2_PIPELINE_SLOTS)
        gm_workspace = not (grid.paired_mix and arch.has_ub_to_l1)
        cv_fill_ms = prime * (scalar_load_ms + flag_ms)
        if gm_workspace:
            cv_fill_ms += prime * flag_ms + barrier_ms
        control_ops = _FIA_CV_TRANSITIONS * s2_depth + grid.page_depth
        # FFTS advances the ping-pong ring while the next page is fetched.
        cv_steady_ms = s2_depth * flag_ms * (_FIA_CV_TRANSITIONS if work.intra_block else 1) + (
            control_ops * _FIA_PAGE_INDEX_CYCLES * cycle_ms
        )
        paired_sync_ms = 0.0
    return _FiaControl(
        barrier_ms=barrier_ms, cv_fill_ms=cv_fill_ms, cv_steady_ms=cv_steady_ms,
        decode_schedule=decode_schedule, flag_ms=flag_ms, paired_sync_ms=paired_sync_ms, prime=prime,
        control_ops=control_ops, batch_ops=batch_ops, batch_ms=batch_ms,
    )


@dataclass(frozen=True, slots=True)
class _FiaBuffers:
    """Online state, scale expansion and antiquantization handoff resources."""

    aiv_split: int
    antiquant_sync_ms: float
    antiquant_via_gm: bool
    antiquant_workspace_in_l2: bool
    flag_mte2_v_ms: float
    flag_v_mte3_ms: float
    pipe_v_ms: float
    score_tiles: frozenset[tuple[int, int]]
    state_bytes: int
    state_rows: int
    ub_available: int
    phased_kv: bool
    command_setup_ms: float


def _fia_buffers(
    launch: _FiaLaunch, tiling: _FiaTiling, grid: _FiaGrid, work: _FiaWork, control: _FiaControl,
) -> _FiaBuffers:
    hw, spec, arch = launch.hw, launch.spec, launch.arch
    page = launch.page
    s2 = tiling.s2
    aics, s2_depth = grid.aics, grid.s2_depth
    phased_kv = launch.antiquant or launch.qfa or tiling.native is not None
    command_setup_ms = (grid.page_depth if page else s2_depth) * work.load_setup_ms
    if page and hw.soc_arch != DeviceArch.A5.value:
        # Arch22 serializes the block-table command ahead of each operand DMA.
        command_setup_ms += grid.page_depth * work.fixpipe_setup_ms
    score_tiles = frozenset(tile for _, item in grid.tiled for tile in item.score_tiles)
    state_rows = max((m for m, _ in score_tiles), default=0)
    # An Arch35 MIX block assigns half of M to each AIV. This is
    # AscendC vector code and does not reserve the SIMT scratch area.
    aiv_split = 2 if grid.paired_mix else 1
    state_bytes = _ceil_div(state_rows, aiv_split) * (spec.v_head_dim + _ONLINE_STATE_SCALARS) * _FP32_BYTES
    ub_available = arch.ub_bytes - state_bytes
    flag_mte2_v_ms = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0) / _NS_PER_MS
    flag_v_mte3_ms = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0) / _NS_PER_MS
    pipe_v_ms = (
        hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)
        or hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    ) / _NS_PER_MS
    # The AIV publishes each expanded operand into the shared L1 slot and
    # reacquires that slot only after Cube consumes the preceding operand.
    antiquant_sync_ms = s2_depth * control.paired_sync_ms
    antiquant_via_gm = launch.native_c8 and not arch.has_ub_to_l1
    antiquant_workspace_in_l2 = (
        len(aics) * s2 * (spec.head_dim + spec.v_head_dim) * launch.elem_bytes * _S2_PIPELINE_SLOTS <= launch.l2_capacity
    )
    return _FiaBuffers(
        aiv_split=aiv_split, antiquant_sync_ms=antiquant_sync_ms, antiquant_via_gm=antiquant_via_gm,
        antiquant_workspace_in_l2=antiquant_workspace_in_l2, flag_mte2_v_ms=flag_mte2_v_ms,
        flag_v_mte3_ms=flag_v_mte3_ms, pipe_v_ms=pipe_v_ms, score_tiles=score_tiles,
        state_bytes=state_bytes, state_rows=state_rows, ub_available=ub_available, phased_kv=phased_kv,
        command_setup_ms=command_setup_ms,
    )


@dataclass(frozen=True, slots=True)
class _FiaWorkspace:
    """Fixpipe destination, probability plane and live workspace footprint."""

    probability: int
    probability_via_gm: bool
    pv_via_gm: bool
    score_via_gm: bool
    v_width: int
    workspace_fits_l2: bool
    workspace_total_bytes: int


def _fia_workspace(
    launch: _FiaLaunch, tiling: _FiaTiling, grid: _FiaGrid, work: _FiaWork, buffers: _FiaBuffers,
) -> _FiaWorkspace:
    hw, spec, arch = launch.hw, launch.spec, launch.arch
    elem_bytes = launch.elem_bytes
    native, s1, s2 = tiling.native, tiling.s1, tiling.s2
    owners = grid.owners
    pairs = work.pairs
    score_tiles = buffers.score_tiles
    def direct_ub(m: int, n: int) -> bool:
        return gqa_l0c_to_ub_legal(
            tile_m=_ceil_div(m, buffers.aiv_split), tile_n=n, output_bits=_FP32_BITS, available_ub_bytes=buffers.ub_available,
            split_k=1, paired_mix=grid.paired_mix, inline_gm_post_ops=0,
        )

    # Fixpipe can publish a tail into a padded UB slot while softmax masks the unused lanes.
    score_via_gm = not all(direct_ub(m, _align(n, _SCORE_UB_ALIGN)) for m, n in score_tiles)
    v_width = _align(spec.v_head_dim, _CUBE_FRACTAL)
    pv_via_gm = spec.v_head_dim > _FIA_GQA_WIDTH or not all(direct_ub(m, v_width) for m, _ in score_tiles)
    probability_via_gm = not arch.has_ub_to_l1
    probability = ceil(pairs * elem_bytes)
    if launch.qfa:
        # One E8M0 factor per 32 probability columns, padded in pairs.
        probability += sum(count * span.rows * 2 * _ceil_div(span.stop - span.start, _QFA_SCALE_PAIR)
                           for count, item in grid.tiled for span in item.rectangle_commands) * grid.streams
    if tiling.arch22_prefill:
        # Score, probability and PV occupy separate slots in the GM ring.
        workspace_total_bytes = (
            owners * s1 * ((s2 + v_width) * _FP32_BYTES + ceil(s2 * elem_bytes)) * _S2_PIPELINE_SLOTS
        )
    elif native is not None and native.fai_fd_plan is not None:
        # Arch22 FAInferTiling reserves 3 preload slots of 128x512 for mm1/sm/mm2/update.
        workspace_total_bytes = (
            owners
            * _ARCH22_FAI_WS_BLOCK_ELEMS
            * (_ARCH22_FAI_WS_FP32_SLOTS * _FP32_BYTES + ceil(elem_bytes))
            * _FIA_PREFILL_PRELOAD_SLOTS
        )
    elif hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value}:
        # Arch22 FiaTilingNonQuant::CalcNormalWorkspaceSize reserves 3 preload slots
        # of mm1 (FP32 + elem) and mm2+v2 (2*FP32) over the 512x512 workspace grid.
        mm1_elems = max(s1 * s2, _ARCH22_FIA_PREFILL_GROUP_ROWS * _ARCH22_FIA_PREFILL_GROUP_ROWS)
        mm2_rows = max(s1, _ARCH22_FIA_PREFILL_GROUP_ROWS) if tiling.fia_layout in {PhysicalLayout.TND.value, PhysicalLayout.NTD.value} else max(s1, _FIA_TILE)
        workspace_total_bytes = (
            owners
            * (mm1_elems * (_FP32_BYTES + ceil(elem_bytes)) + mm2_rows * v_width * _ARCH22_GM_MM2_BUFFERS * _FP32_BYTES)
            * _FIA_PREFILL_PRELOAD_SLOTS
        )
    else:
        workspace_total_bytes = arch.aic_count * max(s1, _FIA_TILE) * max(s2, v_width) * _FP32_BYTES * _S2_PIPELINE_SLOTS
    workspace_fits_l2 = launch.l2_capacity > 0 and workspace_total_bytes <= launch.l2_capacity
    return _FiaWorkspace(
        probability=probability, probability_via_gm=probability_via_gm, pv_via_gm=pv_via_gm,
        score_via_gm=score_via_gm, v_width=v_width, workspace_fits_l2=workspace_fits_l2,
        workspace_total_bytes=workspace_total_bytes,
    )


@dataclass(frozen=True, slots=True)
class _FiaInputs:
    """Query and block-table preparation with the deferred combined KV read, when needed."""

    stage1_kv_bytes: int
    k_operand: int
    v_operand: int
    kv_load: LeafStageSpec | None


@dataclass(frozen=True, slots=True)
class _OperandDelivery:
    """Actual Cube input and scale-plane traffic after an optional antiquantization."""

    size: int
    scale_miss: int
    ub_peak: int
    barrier_ms: float

    @classmethod
    def direct(cls, size: int, scale_miss: int = 0) -> _OperandDelivery:
        """An operand loaded without antiquantization needs no conversion scratch or barrier."""
        return cls(size, scale_miss, ub_peak=0, barrier_ms=0.0)


@dataclass(frozen=True, slots=True)
class _FiaWindow:
    """Pipeline interval before FlashDecode reduction and the peak across K and V."""

    s2_start: int
    s2_end: int
    stage1_kv_bytes: int
    antiquant_ub_peak: int
    antiquant_barrier_total_ms: float


@dataclass(frozen=True, slots=True)
class _FiaGraph:
    """Assemble stages for one ABI binding and one resolved set of physical owners."""

    launch: _FiaLaunch
    tiling: _FiaTiling
    grid: _FiaGrid
    traffic: _FiaTraffic
    work: _FiaWork
    ports: _FiaPorts
    control: _FiaControl
    buffers: _FiaBuffers
    workspace: _FiaWorkspace
    stages: list[LeafStageSpec] = field(default_factory=list)
    handoff_sync_indices: set[int] = field(default_factory=set)

    @staticmethod
    def placements(*uses: tuple[PipeName, tuple[int, ...]]) -> tuple[PipePlacement, ...]:
        return tuple(PipePlacement(pipe, units) for pipe, units in uses if units)

    def vector_cap(self, lanes: float) -> tuple[PipeCapTerm, ...]:
        arch = self.launch.arch
        if not self.work.fixed_owners or lanes <= 0:
            return ()
        return (PipeCapTerm("aiv", self.work.vector_rate * lanes / (arch.aiv_count * _MS_PER_S)),)

    def compute(self,
        name: str, *, cube: int = 0, vector: int = 0, latency_ms: float = 0,
        caps: tuple[PipeCapTerm, ...] = (), mte1_bytes: float = 0, fixpipe_bytes: float = 0,
        mte3_bytes: float = 0, hccl_bytes: float = 0,
        aiv_units: tuple[int, ...] | None = None,
    ) -> None:
        aics, aivs = self.grid.aics, self.grid.aivs
        vec_units = aivs if aiv_units is None else aiv_units
        placement = self.placements(
            *((("aic", aics),) if cube else ()),
            *((("aiv", vec_units),) if vector else ()),
            *((("mte1", aics),) if mte1_bytes else ()),
            *((("fixpipe", aics),) if fixpipe_bytes else ()),
            *((("mte3", vec_units),) if mte3_bytes else ()),
        )
        self.stages.append(LeafStageSpec(name, ResourceWorkTerms(
            aic_flops=((self.launch.precision, cube),) if cube else (), aiv_ops=vector,
            aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
            mte1_bytes=mte1_bytes, fixpipe_bytes=fixpipe_bytes, mte3_bytes=mte3_bytes, hccl_bytes=hccl_bytes,
        ), latency_ms=latency_ms, placement=placement, caps=caps))

    def memory(self, name: str, size: int, *, write: bool = False, hit: int = 0,
               vector: bool = False, fixpipe: bool = False, latency_ms: float = 0,
               caps: tuple[PipeCapTerm, ...] = (), local_hits: bool = False,
               operand_port: Slot[PortName] = EMPTY_SLOT,
               parts: tuple[tuple[int, int, Slot[PortName]], ...] = (),
               aiv_units: tuple[int, ...] | None = None) -> None:
        sector = self.launch.sector
        aics, aivs = self.grid.aics, self.grid.aivs
        copy_hit_bps = self.work.copy_hit_bps
        if not size:
            return
        pipe: PipeName = "fixpipe" if fixpipe else "mte3" if write else "mte2_aiv" if vector else "mte2_aic"
        amounts = tuple(
            (logical, _align(logical, sector), _align(logical - hits, sector), port)
            for logical, hits, port in parts or ((size, hit, operand_port),) if logical
        )
        vec_units = aivs if aiv_units is None else aiv_units
        lanes = vec_units if pipe in {TransferPipe.MTE2_AIV.value, TransferPipe.MTE3.value} else aics
        # Tiling names eligible owners. A sector is one indivisible transfer,
        # so a sub-sector payload cannot use every owner's copy lane.
        if aiv_units is None:
            lanes = lanes[:sum(aligned // sector for _, aligned, _, _ in amounts)]
        if local_hits and pipe == TransferPipe.MTE2_AIC.value and copy_hit_bps > 0 and any(
            aligned > miss for _, aligned, miss, _ in amounts
        ):
            caps += (PipeCapTerm(pipe, copy_hit_bps * len(lanes) / _MS_PER_S),)
        copy_hits = local_hits and pipe in {TransferPipe.MTE2_AIC.value, TransferPipe.FIXPIPE.value} and any(
            cap.pipe == pipe for cap in caps
        )
        accesses = tuple(
            DirectionalHbmAccess(self.launch.die, "write" if write else "read", logical, aligned, aligned - miss,
                                 miss, sector, miss, pipe, l2_hits_on_copy_pipe=copy_hits and aligned > miss,
                                 operand_port=port)
            for logical, aligned, miss, port in amounts
        )
        miss = sum(access.miss_bytes for access in accesses)
        self.stages.append(LeafStageSpec(name, ResourceWorkTerms(
            hbm_read_bytes=0 if write else miss, hbm_write_bytes=miss if write else 0,
        ), latency_ms=latency_ms, placement=self.placements((pipe, lanes)),
            hbm_accesses=accesses, caps=caps))

    @staticmethod
    def scaled_parts(
        size: int, hit: int, scales: int, unique_scales: int,
        payload_port: Slot[PortName], scale_port: Slot[PortName],
    ) -> tuple[tuple[int, int, Slot[PortName]], ...]:
        if not scale_port.present:
            return ((size, hit, payload_port),)
        payload = size - scales
        scale_hits = min(hit, max(hit - payload, scales - unique_scales, 0))
        return ((payload, hit - scale_hits, payload_port), (scales, scale_hits, scale_port))

    def handoff(self, name: str, size: int, input_bytes: int, via_gm: bool, read_name: str, *, cached: bool) -> None:
        arch, sector = self.launch.arch, self.launch.sector
        aics, s2_depth, schedule = self.grid.aics, self.grid.s2_depth, self.grid.schedule
        fixpipe_in, fixpipe_out = self.work.fixpipe_in, self.work.fixpipe_out
        if not size:
            return
        delivered = _align(size, sector) if via_gm else size
        nominal = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(len(aics)))
        output_bps = min(nominal, fixpipe_out * len(aics)) if fixpipe_out else nominal
        input_bps = fixpipe_in * len(aics) if fixpipe_in else 2 * output_bps
        caps = (PipeCapTerm("fixpipe", fixpipe_transfer_rate(input_bytes, delivered, input_bps, output_bps)
                            / 1000),)
        if schedule and self.work.fixed_owners:
            lanes = schedule.qk_lanes if name == AttentionStage.SCORE_FIXPIPE.value else schedule.pv_lanes
            caps = (replace(caps[0], max_rate=caps[0].max_rate * lanes / self.grid.owners),)
        setup = s2_depth * self.work.fixpipe_setup_ms
        if via_gm:
            self.memory(name, size, write=True, hit=size if cached else 0,
                   fixpipe=True, latency_ms=setup, caps=caps, local_hits=self.tiling.arch22_prefill)
        else:
            self.compute(name, fixpipe_bytes=size, latency_ms=setup, caps=caps)
        # GM publication needs the forward flag. A direct UB slot also needs its release flag.
        sync_ms = s2_depth * self.control.paired_sync_ms * (0.5 if via_gm else 1)
        if sync_ms:
            self.compute(f"{name}_sync", latency_ms=sync_ms)
            self.handoff_sync_indices.add(len(self.stages) - 1)
        if via_gm:
            self.memory(read_name, size, vector=True, hit=size if cached else 0)

    def prepare(self) -> _FiaInputs:
        if self.control.decode_schedule:
            self.compute("fia_batch_schedule", vector=self.control.batch_ops, latency_ms=self.control.batch_ms)
        op, spec, active = self.launch.op, self.launch.spec, self.launch.active
        antiquant, l2_capacity, page = self.launch.antiquant, self.launch.l2_capacity, self.launch.page
        paged, qfa = self.launch.paged, self.launch.qfa
        native = self.tiling.native
        page_depth, s2_depth, split_rows = self.grid.page_depth, self.grid.s2_depth, self.grid.split_rows
        k_operand, key_scales = self.traffic.k_operand, self.traffic.key_scales
        kv_rows, kv_width = self.traffic.kv_rows, self.traffic.kv_width
        q_operand_row, q_payload = self.traffic.q_operand_row, self.traffic.q_payload
        q_rows, query_scale, raw_kv = self.traffic.q_rows, self.traffic.query_scale, self.traffic.raw_kv
        reuse, table_bytes = self.traffic.reuse, self.traffic.table_bytes
        table_hits, unique_kv = self.traffic.table_hits, self.traffic.unique_kv
        v_operand, value_scales = self.traffic.v_operand, self.traffic.value_scales
        load_setup_ms = self.work.load_setup_ms
        inputs, key_port = self.ports.inputs, self.ports.key_port
        key_scale_port, kv_port = self.ports.key_scale_port, self.ports.kv_port
        query_port, table_port = self.ports.query_port, self.ports.table_port
        value_port, value_scale_port = self.ports.value_port, self.ports.value_scale_port
        stage1_kv_bytes = raw_kv
        if self.launch.gather and kv_rows:
            blocks_per_sequence = paged.block_table_cols if paged is not None else 0
            blocks_per_sequence = blocks_per_sequence or max(_ceil_div(kv, page) for _, kv in active)
            nz_bytes = len(active) * blocks_per_sequence * page * kv_width
            dense_rows = sum(kv for _, kv in active)
            dense_bytes = dense_rows * kv_width * 2
            self.memory("gather_block_table", len(active) * blocks_per_sequence * _INDEX_BYTES,
                   vector=True, operand_port=table_port)
            key_bytes = len(active) * blocks_per_sequence * page * spec.num_kv_heads * spec.head_dim
            self.memory("gather_int8_nz", nz_bytes, vector=True, operand_port=kv_port,
                   parts=((key_bytes, 0, key_port), (nz_bytes - key_bytes, 0, value_port))
                   if key_port.present or value_port.present else ())
            key_scale_bytes = spec.num_kv_heads * spec.head_dim * 2
            self.memory("antiquant_scales", kv_width * 2, vector=True,
                   operand_port=_operand_port(inputs, "antiquant_scale", "kv_scale"),
                   parts=((key_scale_bytes, 0, key_scale_port), (kv_width * 2 - key_scale_bytes, 0, value_scale_port))
                   if key_scale_port.present or value_scale_port.present else ())
            self.compute("gather_dequant_bf16", vector=dense_rows * kv_width)
            self.memory("dense_kv_materialize", dense_bytes, write=True)
            dense_read = kv_rows * kv_width * 2
            stage1_kv_bytes = dense_read
            self.memory("dense_kv_read", dense_read, hit=dense_read if dense_bytes <= l2_capacity else 0,
                   latency_ms=2 * s2_depth * load_setup_ms)
            k_operand = kv_rows * spec.num_kv_heads * spec.head_dim * 2
            v_operand = dense_read - k_operand
        elif antiquant or qfa or native is not None:
            self.memory("block_table", table_bytes, vector=antiquant, operand_port=table_port,
                   hit=table_hits)
        else:
            working_set = unique_kv + self.traffic.unique_table
            reuse = working_set <= l2_capacity
            self.memory("block_table", table_bytes, vector=True, operand_port=table_port,
                   hit=table_hits)
            kv_hits_total = raw_kv - unique_kv if reuse else 0
            key_hits = min(kv_hits_total, max(0, kv_hits_total - v_operand, k_operand - self.traffic.unique_key))
            kv_parts: tuple[tuple[int, int, Slot[PortName]], ...] = ()
            if any(port.present for port in (key_port, value_port, key_scale_port, value_scale_port)):
                kv_parts = (
                    *self.scaled_parts(k_operand, key_hits, key_scales, self.traffic.unique_key_scales, key_port, key_scale_port),
                    *self.scaled_parts(v_operand, kv_hits_total - key_hits, value_scales, self.traffic.unique_value_scales,
                                  value_port, value_scale_port),
                )
            self.memory("kv_payload_and_scales", raw_kv, hit=kv_hits_total, operand_port=kv_port,
                   parts=kv_parts,
                   latency_ms=2 * (page_depth if page else s2_depth) * load_setup_ms, local_hits=self.tiling.arch22_prefill)
        kv_load = self.stages.pop() if kv_rows and not (antiquant or qfa or native is not None) else None
        resident = {port.port_name for port in inputs if port.onchip_ub_resident}
        query_scale_port = _operand_port(inputs, "query_scale", "q_descale", "q_scale", "activation_scales")
        if query_port.present and query_port.value.value in resident:
            q_payload = 0
        if query_scale_port.present and query_scale_port.value.value in resident:
            query_scale = 0
        reload_q = split_rows * q_operand_row if q_payload else 0
        reload_scale = split_rows * (query_scale // q_rows) if q_rows else 0
        q_fits = q_payload + query_scale <= l2_capacity
        self.memory("query", q_payload + query_scale + reload_q + reload_scale,
               parts=((q_payload + reload_q, reload_q if q_fits else 0, query_port),
                      (query_scale + reload_scale, reload_scale if q_fits else 0, query_scale_port)))
        for port in op.input_ports:
            if port.port_name in {OperandName.ATTENTION_MASK.value, OperandName.ATTEN_MASK.value} and spec.causal and (not qfa or self.launch.max_query > 1):
                self.memory("attention_mask", port.physical_bytes, vector=True, operand_port=Slot.of(PortName(port.port_name)))
        return _FiaInputs(stage1_kv_bytes, k_operand, v_operand, kv_load)

    def kv_caps(self, width: int, port: Slot[PortName]) -> tuple[PipeCapTerm, ...]:
        op, hw, spec = self.launch.op, self.launch.hw, self.launch.spec
        antiquant, arch = self.launch.antiquant, self.launch.arch
        owners = self.grid.owners
        layout = (next((physical.affine_view for contract, physical in zip(self.ports.inputs, op.inputs, strict=True)
                        if contract.port_name == port.value.value), EMPTY_SLOT) if port.present and op.inputs else EMPTY_SLOT)
        row_bytes = ceil(width * self.traffic.kv_elem)
        # PA_BNBD/PA_NZ/BNSD store adjacent rows from the same head.
        # PA_BSND/PA_BBND interleave KV heads within each token stride.
        pitch = row_bytes if spec.kv_layout in {PhysicalLayout.PA_BNBD.value, PhysicalLayout.PA_NZ.value, PhysicalLayout.BNSD.value} else row_bytes * spec.num_kv_heads
        stride = pitch
        if layout.present:
            view = layout.value
            if view.strides_bits and view.strides_bits[-1] != view.elem_bits:
                row_bytes = ceil(view.elem_bits / 8)
                stride = ceil(abs(view.strides_bits[-1]) / 8)
            elif view.strides_bits and spec.kv_layout != PhysicalLayout.PA_NZ.value:
                sequence_axis = (
                    _PA_BSND_SEQUENCE_AXIS if len(view.shape) >= abs(_PA_BSND_SEQUENCE_AXIS)
                    and view.shape[-2] == spec.num_kv_heads and spec.kv_layout != PhysicalLayout.PA_BNBD.value else -2
                )
                if len(view.strides_bits) >= -sequence_axis:
                    stride = ceil(abs(view.strides_bits[sequence_axis]) / 8)
        stripe = row_bytes
        full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
        observed = _strided_kv_rate(hw, stripe, stride) if stride > stripe else None
        rate = min(full_rate, observed) if observed is not None else full_rate
        if stride > stripe and observed is None:
            burst = arch.hbm_burst_granule_bytes
            rate *= stripe / _align(stripe, burst)
        if antiquant and self.launch.page:
            gather_bw = hw.gather_cold_bw(stripe)
            if gather_bw.found:
                rate = min(rate, gather_bw.value)
        # Only owners with a cold sector contribute to the cold-read rate.
        cold_rows = self.traffic.visible_rows if self.traffic.reuse else self.traffic.kv_rows
        readers = min(owners, max(1, _ceil_div(cold_rows * row_bytes, self.launch.sector)))
        cold = hw.cold_aic_hbm_bw(readers)
        if cold.found:
            rate = min(rate, cold.value)
        else:
            rate = min(rate, arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(readers)))
        caps_out: tuple[PipeCapTerm, ...] = (PipeCapTerm("hbm_r", rate / _MS_PER_S),)
        if antiquant:
            aiv_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0)
            if aiv_rate:
                caps_out += (PipeCapTerm("mte2_aiv", aiv_rate * len(self.grid.aivs) / _MS_PER_S),)
        return caps_out

    def kv_hits(self, size: int, row_bytes: int, scales: int, scale_row_bytes: int) -> int:
        spec = self.launch.spec
        if not self.traffic.reuse:
            return 0
        visits = size - self.traffic.visible_rows * row_bytes - scales
        if self.launch.antiquant:
            # Per-channel scales stay in the producer UB across S2 for
            # each BN rectangle. Other rectangles can still hit L2.
            visits += scales - min(scales, spec.num_kv_heads * scale_row_bytes)
        return max(0, visits)

    def page_traffic(self, plane: FiaPlane, quantum: int, *, unique: bool) -> int:
        tiled = self.grid.tiled
        if unique:
            return self.launch.spec.num_kv_heads * sum(
                count * plane.traffic(item.union_start, item.union_start + item.unique_kv_rows, quantum)
                for count, item in tiled
            )
        return self.grid.streams * sum(count * plane.traffic(span.start, span.stop, quantum)
                             for count, item in tiled for span in item.rectangle_commands)

    def qfa_load(self,
        name: str, width: int, row_bytes: int, scales: int, payload: Slot[PortName], scale: Slot[PortName],
    ) -> None:
        hw, arch, sector = self.launch.hw, self.launch.arch, self.launch.sector
        owners, schedule, streams = self.grid.owners, self.grid.schedule, self.grid.streams
        reuse = self.traffic.reuse
        if not self.traffic.kv_rows:
            return
        data, factors = _qfa_planes(width, key=name == PhysicalPort.KEY.value)
        transfers: list[DirectionalHbmAccess] = []
        for plane, size, port in ((data, self.traffic.kv_rows * row_bytes, payload), (factors, scales, scale)):
            aligned = self.page_traffic(plane, sector, unique=False)
            miss = self.page_traffic(plane, sector, unique=True) if reuse else aligned
            service = self.page_traffic(plane, arch.hbm_burst_granule_bytes, unique=reuse)
            transfers.append(DirectionalHbmAccess(
                self.launch.die, "read", size, aligned, aligned - miss, miss, sector, service, "mte2_aic", operand_port=port,
            ))
        caps = self.kv_caps(width, payload)
        # P04 describes a scatter row. Within each PA_NZ page the
        # contiguous gather unit is a D32 stripe, not a single token.
        stripes = data.strips * streams * sum(count * t.page_reads for count, t in self.grid.tiled)
        gathered = hw.gather_cold_bw(transfers[0].aligned_bytes / stripes)
        if gathered.found:
            caps = (replace(caps[0], max_rate=min(caps[0].max_rate, gathered.value / _MS_PER_S)),)
        if schedule:
            rate = matrix_copy_rate(hw, arch, owners) * schedule.kv_lanes / owners
            caps += (PipeCapTerm("mte2_aic", rate / _MS_PER_S),)
        self.stages.append(LeafStageSpec(
            name + "_load", ResourceWorkTerms(hbm_read_bytes=sum(t.dram_service_bytes for t in transfers)),
            placement=self.placements(("mte2_aic", self.grid.aics)), hbm_accesses=tuple(transfers), caps=caps,
            latency_ms=self.buffers.command_setup_ms,
        ))

    def mx_scale_load(self,
        name: str, logical_bytes: int, unique_bytes: int, width: int, scale_port: Slot[PortName],
    ) -> int:
        hw, arch, page = self.launch.hw, self.launch.arch, self.launch.page
        sector = self.launch.sector
        aivs, owners = self.grid.aivs, self.grid.owners
        reuse = self.traffic.reuse
        if not logical_bytes:
            return 0
        scale_burst = max(sector, _MX_KV_SCALE_BURST_BYTES)
        page_scale_bytes = (
            page * _ceil_div(width, _QFA_SCALE_GROUP)
            if page > 0 else _ceil_div(width, _QFA_SCALE_GROUP)
        )
        if page > 0:
            plane = FiaPlane(page, 1, 1, _ceil_div(width, _QFA_SCALE_GROUP))
            aligned = self.page_traffic(plane, scale_burst, unique=False)
            miss = self.page_traffic(plane, scale_burst, unique=True) if reuse else aligned
        else:
            aligned = _align(logical_bytes, scale_burst)
            miss = _align(unique_bytes, scale_burst) if reuse else aligned
        miss = min(aligned, miss)
        hit = aligned - miss
        full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
        gather_stripe = min(page_scale_bytes, scale_burst) if page > 0 else _ceil_div(width, _QFA_SCALE_GROUP)
        gather_bw = hw.gather_cold_bw(max(1, gather_stripe))
        rate = min(full_rate, gather_bw.value) if gather_bw.found else full_rate
        cold = hw.cold_aic_hbm_bw(owners)
        if cold.found:
            rate = min(rate, cold.value)
        else:
            rate = min(rate, arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(owners)))
        scale_caps: tuple[PipeCapTerm, ...] = (PipeCapTerm("hbm_r", rate / _MS_PER_S),)
        aiv_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0)
        if aiv_rate:
            scale_caps += (PipeCapTerm("mte2_aiv", aiv_rate * len(aivs) / _MS_PER_S),)
        access = DirectionalHbmAccess(
            self.launch.die, "read", logical_bytes, aligned, hit, miss, scale_burst, miss, "mte2_aiv",
            operand_port=scale_port,
        )
        self.stages.append(LeafStageSpec(
            name, ResourceWorkTerms(hbm_read_bytes=miss), latency_ms=self.buffers.command_setup_ms,
            placement=self.placements(("mte2_aiv", aivs)), hbm_accesses=(access,), caps=scale_caps,
        ))
        return miss

    def antiquant_operand(self, name: str, width: int, scale_miss: int) -> _OperandDelivery:
        spec, arch, elem_bytes = self.launch.spec, self.launch.arch, self.launch.elem_bytes
        mxfp8_kv = self.launch.mxfp8_kv
        s2 = self.tiling.s2
        schedule = self.grid.schedule
        kv_rows = self.traffic.kv_rows
        aiv_split, antiquant_via_gm = self.buffers.aiv_split, self.buffers.antiquant_via_gm
        flag_mte2_v_ms, flag_v_mte3_ms = self.buffers.flag_mte2_v_ms, self.buffers.flag_v_mte3_ms
        pipe_v_ms, ub_available = self.buffers.pipe_v_ms, self.buffers.ub_available
        elements = kv_rows * spec.num_kv_heads * width
        expanded_bytes = ceil(elements * elem_bytes)
        s2_per_aiv = _ceil_div(s2, aiv_split)
        scale_ub_per_row = _ceil_div(width, _QFA_SCALE_GROUP) * (1 + ceil(elem_bytes)) if mxfp8_kv else 0
        per_row_ub = ceil(width * (self.traffic.kv_elem + elem_bytes)) + scale_ub_per_row
        ub_budget = max(per_row_ub, (ub_available // 2) if ub_available > 0 else (arch.ub_bytes // 2))
        raw_split = max(1, min(s2_per_aiv, ub_budget // max(1, per_row_ub)))
        copy_split_s = (
            max(1, (raw_split // _CUBE_FRACTAL) * _CUBE_FRACTAL)
            if raw_split >= _CUBE_FRACTAL else raw_split
        )
        copy_loops = _ceil_div(s2_per_aiv, copy_split_s)
        stage_ub = copy_split_s * per_row_ub + (0 if mxfp8_kv else ceil(width * elem_bytes))
        if self.launch.fp8_kv:
            scale_expand_ops = (
                _ARCH35_E8M0_EXPAND_OPS * kv_rows * spec.num_kv_heads * _ceil_div(width, _QFA_SCALE_GROUP)
                if mxfp8_kv else 0
            )
            dequant_ops = _ARCH35_FP8_ANTIQUANT_OPS * elements + scale_expand_ops
            per_s2_barrier_ms = (
                copy_loops * (flag_mte2_v_ms + pipe_v_ms + flag_v_mte3_ms)
                + ((flag_mte2_v_ms + pipe_v_ms) if mxfp8_kv else 0.0)
            )
        else:
            # Arch35 W8 NZ casts through FP16 for BF16 queries. Arch22
            # DequantKV widens to FP32 for scale multiplication, then narrows.
            casts = _ARCH22_INT8_ANTIQUANT_CASTS if antiquant_via_gm else 1 + (self.launch.native_c8 and self.launch.precision == DTypeCode.BF16.value)
            dequant_ops = (casts + 1) * elements
            per_s2_barrier_ms = copy_loops * (flag_mte2_v_ms + flag_v_mte3_ms) if not antiquant_via_gm else 0.0
        barrier_stage_ms = self.grid.s2_depth * per_s2_barrier_ms
        self.compute(f"{name}_antiquant", vector=dequant_ops,
                mte3_bytes=0 if antiquant_via_gm else expanded_bytes,
                latency_ms=self.buffers.antiquant_sync_ms + barrier_stage_ms,
                caps=self.vector_cap(schedule.kv_lanes * aiv_split) if schedule else ())
        if antiquant_via_gm:
            hits = expanded_bytes if self.buffers.antiquant_workspace_in_l2 else 0
            self.memory(f"{name}_antiquant_workspace_write", expanded_bytes, write=True, hit=hits)
            self.memory(f"{name}_antiquant_workspace_read", expanded_bytes, hit=hits)
        return _OperandDelivery(expanded_bytes, scale_miss, stage_ub, barrier_stage_ms)

    def deliver(
        self, role: Literal[PhysicalPort.KEY, PhysicalPort.VALUE], size: int,
    ) -> _OperandDelivery:
        """Issue the selected plane with its own width, scale packing and distinct-page traffic."""
        if not self.buffers.phased_kv:
            return _OperandDelivery.direct(size)
        spec, traffic, ports = self.launch.spec, self.traffic, self.ports
        if role is PhysicalPort.KEY:
            width, row_bytes = spec.head_dim, traffic.k_row_bytes
            scales, unique_scales, scale_row = traffic.key_scales, traffic.unique_key_scales, traffic.k_aq_row
            port, factors = ports.key_port, ports.key_scale_port
        else:
            width, row_bytes = spec.v_head_dim, traffic.v_row_bytes
            scales, unique_scales, scale_row = traffic.value_scales, traffic.unique_value_scales, traffic.v_aq_row
            port, factors = ports.value_port, ports.value_scale_port
        payload = port if port.present else ports.kv_port
        scale_miss = 0
        if self.launch.qfa:
            self.qfa_load(role.value, width, row_bytes, scales, payload, factors)
        elif self.launch.mxfp8_kv:
            payload_bytes = traffic.kv_rows * row_bytes
            payload_hits = max(0, payload_bytes - traffic.visible_rows * row_bytes) if traffic.reuse else 0
            self.memory(
                f"{role.value}_load", payload_bytes, vector=True, hit=payload_hits,
                latency_ms=self.buffers.command_setup_ms, operand_port=payload, caps=self.kv_caps(width, payload),
            )
            scale_miss = self.mx_scale_load(f"{role.value}_scale_load", scales, unique_scales, width, factors)
        else:
            hits = self.kv_hits(size, row_bytes, scales, scale_row)
            self.memory(
                f"{role.value}_load", size, vector=self.launch.antiquant, latency_ms=self.buffers.command_setup_ms,
                parts=self.scaled_parts(
                    size, hits, scales, unique_scales if self.launch.antiquant else scales, payload, factors,
                ),
                caps=self.kv_caps(width, payload),
            )
        if self.launch.antiquant:
            return self.antiquant_operand(role.value, width, scale_miss)
        return _OperandDelivery.direct(size, scale_miss)

    def multiply(self, name: str, cells: int, width: int, left: int, right: int) -> None:
        arch, qfa = self.launch.arch, self.launch.qfa
        owners, schedule = self.grid.owners, self.grid.schedule
        caps: tuple[PipeCapTerm, ...] = ()
        load = left + right
        if schedule and self.work.fixed_owners and cells:
            lanes = schedule.qk_lanes if name == AttentionStage.QK.value else schedule.pv_lanes
            caps = (PipeCapTerm("aic", lanes / arch.aic_count),)
            if qfa:
                if name == AttentionStage.QK.value:
                    # The same Q is consumed from L1 on each S2 visit.
                    left = self.work.pv_accumulator_rows * width
                    right = schedule.key_rows * width
                else:
                    left = self.work.pv_cells
                    right = schedule.value_rows * width
                data = left + right
                scales = data // _QFA_SCALE_GROUP
                load = data + scales
                mte = matrix_load_cap(
                    self.launch.hw, arch, owners, a_bytes=left, b_bytes=right,
                    transpose_b=name == AttentionStage.QK.value, native_mx=True, scale_bytes=scales,
                )
                caps += (replace(mte, max_rate=mte.max_rate * lanes / owners),)
        self.compute(name, cube=2 * cells * width, mte1_bytes=load, caps=caps)

    def attention(self, prepared: _FiaInputs) -> _FiaWindow:
        """Run QK, softmax and PV with the common owner grid and per-plane source contracts."""
        s2_start = len(self.stages)
        key = self.deliver(PhysicalPort.KEY, prepared.k_operand)
        kv_load = prepared.kv_load
        spec = self.launch.spec
        key_port, kv_port, value_port = self.ports.key_port, self.ports.kv_port, self.ports.value_port
        if kv_load is not None:
            read_caps = (*self.kv_caps(spec.head_dim, key_port if key_port.present else kv_port),
                         *self.kv_caps(spec.v_head_dim, value_port if value_port.present else kv_port))
            if read_caps:
                read_cap = replace(read_caps[0], max_rate=min(cap.max_rate for cap in read_caps))
                kv_load = replace(kv_load, caps=(*kv_load.caps, read_cap))
            self.stages.append(kv_load)
        self.multiply(
            "qk", self.work.qk_cells, _align(spec.head_dim, self.launch.reduction_quantum),
            self.work.row_visits * self.traffic.q_operand_row, key.size,
        )
        schedule = self.grid.schedule
        pairs = self.work.pairs
        probability, workspace_fits_l2 = self.workspace.probability, self.workspace.workspace_fits_l2
        self.handoff("score_fixpipe", self.work.score, self.work.qk_cells * _FP32_BYTES, self.workspace.score_via_gm, "score_workspace_read",
                cached=workspace_fits_l2)
        score_caps = self.vector_cap(schedule.score_lanes) if schedule else ()
        self.compute("online_softmax", vector=_SOFTMAX_CELL_OPS * pairs + _SOFTMAX_STAT_OPS * self.work.row_visits, caps=score_caps)
        if self.launch.qfa and pairs:
            # Per active group: abs, G-1 max comparisons, one scale
            # choice, rescale and cast. Padding supplies no input values.
            self.compute("probability_mx_quant", vector=_MX_QUANT_OPS_PER_VALUE * pairs, caps=score_caps)
        if self.workspace.probability_via_gm:
            self.memory("probability_workspace_write", probability, write=True,
                   hit=probability if workspace_fits_l2 else 0)
            self.memory("probability_workspace_read", probability, hit=probability if workspace_fits_l2 else 0,
                   local_hits=self.tiling.arch22_prefill)
        else:
            self.compute("probability_to_l1", mte3_bytes=probability)
        value = self.deliver(PhysicalPort.VALUE, prepared.v_operand)
        stage1_kv_bytes = prepared.stage1_kv_bytes
        if self.launch.mxfp8_kv:
            stage1_kv_bytes = (
                self.traffic.kv_rows * (self.traffic.k_row_bytes + self.traffic.v_row_bytes)
                + key.scale_miss + value.scale_miss
            )
        row_visits = self.work.row_visits
        v_width = self.workspace.v_width
        self.multiply("pv", self.work.pv_cells, v_width, probability, value.size)
        self.handoff("pv_fixpipe", self.work.partial, self.work.pv_accumulator_rows * v_width * _FP32_BYTES,
                self.workspace.pv_via_gm, "partial_workspace_read", cached=workspace_fits_l2)
        if self.buffers.phased_kv or self.grid.long_prefill or self.tiling.arch22_prefill:
            self.compute("online_output", vector=2 * spec.v_head_dim * row_visits,
                    caps=self.vector_cap(schedule.update_lanes) if schedule else ())
        s2_end = len(self.stages)
        self.compute("normalize", vector=spec.v_head_dim * (
            self.traffic.q_rows + self.grid.split_rows + (0 if self.buffers.phased_kv or self.grid.long_prefill or self.tiling.arch22_prefill else 2 * row_visits)
        ))
        return _FiaWindow(
            s2_start, s2_end, stage1_kv_bytes, max(key.ub_peak, value.ub_peak), key.barrier_ms + value.barrier_ms,
        )

    def publish(self, window: _FiaWindow) -> tuple[int, tuple[TensorPortContract, ...]]:
        """Reduce split-KV partials before writing the final attention output and optional LSE."""
        op, hw, spec = self.launch.op, self.launch.hw, self.launch.spec
        arch = self.launch.arch
        native = self.tiling.native
        aivs, partial_rows, schedule = self.grid.aivs, self.grid.partial_rows, self.grid.schedule
        split_rows = self.grid.split_rows
        q_rows = self.traffic.q_rows
        lse_bytes, out_bytes = self.work.lse_bytes, self.work.out_bytes
        lse_port = self.ports.lse_port
        v_width = self.workspace.v_width
        partial_bytes = 0
        output_aivs = aivs
        if partial_rows:
            if schedule is None and native is not None and native.fai_fd_plan is not None:
                # Arch22 FAInferTiling stores FP32 splitLse (4B) + FP32 splitO (Dv*4B)
                # only for actually-split rows (totalSplitNodeNum > 0).
                partial_bytes = partial_rows * (spec.v_head_dim * _FP32_BYTES + _FP32_BYTES)
            else:
                # Only split M rectangles publish FD state. Both Arch22 and Arch35
                # store max and sum in two 32-byte aligned slots per participating row.
                state_per_row = 2 * _CUBE_OPERAND_ROW_BYTES
                partial_bytes = partial_rows * (v_width * _FP32_BYTES + state_per_row)
            fd_used_vec = (
                native.fd_used_vec_num if (native is not None and native.fd_used_vec_num > 0 and self.tiling.explicit_splits == 1)
                else min(len(aivs), partial_rows - split_rows)
            )
            fd_aivs = aivs[:min(len(aivs), max(1, fd_used_vec))]
            if partial_rows - split_rows == q_rows:
                output_aivs = fd_aivs
            partials_resident = self.launch.l2_capacity > 0 and (window.stage1_kv_bytes + partial_bytes) <= self.launch.l2_capacity
            partial_hits = partial_bytes if partials_resident else 0
            fd_read_caps: tuple[PipeCapTerm, ...] = ()
            if not partials_resident:
                fd_cores = max(1, _ceil_div(len(fd_aivs), max(1, arch.aiv_count // arch.aic_count)))
                full_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
                cold_fd = hw.cold_aic_hbm_bw(fd_cores)
                fd_hbm_r = min(full_rate, cold_fd.value) if cold_fd.found else min(
                    full_rate, arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(len(fd_aivs))),
                )
                fd_read_caps = (PipeCapTerm("hbm_r", fd_hbm_r / _MS_PER_S),)
            self.memory("flashdecode_partials_write", partial_bytes, write=True, hit=partial_hits)
            self.compute("flashdecode_sync", latency_ms=self.control.barrier_ms)
            self.memory("flashdecode_partials_read", partial_bytes, vector=True,
                   hit=partial_hits, caps=fd_read_caps, aiv_units=fd_aivs)
            self.compute("flashdecode_merge", vector=partial_rows * (2 * spec.v_head_dim + _SPLIT_MERGE_SCALAR_OPS),
                    aiv_units=fd_aivs, caps=self.vector_cap(schedule.merge_lanes) if schedule else ())
        self.memory("output", out_bytes + lse_bytes, write=True,
               parts=((out_bytes, 0, self.ports.output_port), (lse_bytes, 0, lse_port)), aiv_units=output_aivs)
        ports = op.output_ports or (TensorPortContract(
            "output", "TND", parse_dtype_code(spec.output_dtype),
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim),
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim), out_bytes, out_bytes,
        ),)
        if spec.return_lse and not lse_port.present:
            shape = (spec.query_tokens, spec.num_q_heads)
            ports += (TensorPortContract("lse", "ND", DTypeCode.FP32, shape, shape, lse_bytes, lse_bytes),)
        return partial_bytes, ports

    def pipeline(
        self, window: _FiaWindow,
    ) -> tuple[ResourceWorkTerms, tuple[TileWaveSpec, ...], tuple[SyncEdge, ...]]:
        """Fold only the S2 body. The preamble and FlashDecode epilogue remain singletons."""
        spec, arch, precision = self.launch.spec, self.launch.arch, self.launch.precision
        stream = self.launch.stream
        s1, s2 = self.tiling.s1, self.tiling.s2
        owners, s2_depth, tiled = self.grid.owners, self.grid.s2_depth, self.grid.tiled
        cv_steady_ms, decode_schedule = self.control.cv_steady_ms, self.control.decode_schedule
        paired_sync_ms = self.control.paired_sync_ms
        s2_start, s2_end = window.s2_start, window.s2_end
        stages = self.stages
        edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)]
        if decode_schedule:
            if self.launch.antiquant:
                cv_steady_ms += 2 * s2_depth * self.control.flag_ms + window.antiquant_barrier_total_ms
            # The controller and stream join at normalization. A deep legacy
            # S1 itinerary uses the same double-buffered service as FlashDecode.
            self.compute("fia_cv_schedule", vector=(self.control.prime + self.control.control_ops) * len(self.grid.aivs),
                    latency_ms=max(self.control.cv_fill_ms, cv_steady_ms))
            cv_edges = (SyncEdge("fia_batch_schedule", "fia_cv_schedule", "control"),
                        SyncEdge("fia_cv_schedule", "normalize", "control"))
        waves: tuple[TileWaveSpec, ...] = ()
        stage_links = any(wait.wait_stage for wait in stream.wait_events) or any(
            signal.signal_stage for signal in stream.signal_events)
        total = None
        if ((self.tiling.arch22_prefill or (self.grid.long_prefill and not (self.workspace.score_via_gm or self.workspace.pv_via_gm))) and not stage_links
                and s2_depth > 2 * (_FIA_PREFILL_PRELOAD_SLOTS - 1)):
            total = _total(stages, precision)
            stages[s2_start:s2_end] = _prefill_s2_pipeline(
                stages[s2_start:s2_end], s2_depth, precision, critical_cells=self.grid.critical_cells, tile_cells=s1 * s2,
                sync_indices=frozenset(idx - s2_start for idx in self.handoff_sync_indices if s2_start <= idx < s2_end),
            )
            edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)]
        elif decode_schedule and s2_depth >= _S2_PIPELINE_SLOTS and not stage_links:
            total = _total(stages, precision)
            body = stages[s2_start:s2_end]
            work = _total(body, precision)
            # The two slots overlap K/V DMA and Cube/Vector service. Sum
            # commands on each pipe and expose one slot's setup at the head.
            stages[s2_start:s2_end] = [LeafStageSpec(
                "s2_decode_stream", replace(work, l2_bytes=0),
                hbm_accesses=tuple(access for stage in body for access in stage.hbm_accesses),
                placement=tuple({place: None for stage in body for place in stage.placement}),
                caps=_s2_stream_caps(body),
                latency_ms=sum(stage.latency_ms for stage in body) / s2_depth,
            )]
            edges = [SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages[:-1])]
        elif ((self.tiling.legacy_s1 or (self.launch.antiquant and not self.tiling.merge_group)) and s2_depth >= _S2_PIPELINE_SLOTS
              and not stage_links):
            body = stages[s2_start:s2_end]
            loop_edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(body))
            loop_edges += tuple(SyncEdge(stage.stage_id, stage.stage_id, "loop_lag", iteration_lag=1)
                                for stage in body)
            prefix, suffix = stages[:s2_start], stages[s2_end:]
            phases = (
                WavePhaseSpec("inputs", tuple(prefix),
                              tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(prefix))),
                WavePhaseSpec("s2_tiles", tuple(_s2_batch(s, 0, 1, s2_depth, periodic=True) for s in body),
                              loop_edges, repeat_count=s2_depth - 1),
                WavePhaseSpec("s2_tail", tuple(
                    _s2_batch(s, s2_depth - 1, s2_depth, s2_depth, periodic=True) for s in body),
                    loop_edges),
            )
            drain = WavePhaseSpec("output", tuple(suffix),
                                  tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(suffix)),
                                  is_drain=True)
            waves = (TileWaveSpec(0, (0,), phases, drain_phase=Slot.of(drain) if drain is not None else Slot.empty(), slots_depth=_S2_PIPELINE_SLOTS),)
        elif (spec.phase == StageKind.DECODE.value or spec.query_tokens <= _S2_SHORT_PREFILL_Q_MAX) and s2_depth >= _S2_PIPELINE_SLOTS and not stage_links:
            # Ping-pong S2 buffers let the next load and QK run during the preceding PV.
            # Each pipe stage retains its own issue order, and the epilogue joins both batches.
            middle = _ceil_div(s2_depth, _S2_PIPELINE_SLOTS)
            body = stages[s2_start:s2_end]
            def ping_pong(start: int, stop: int) -> list[LeafStageSpec]:
                if (self.launch.qfa and s2 % self.launch.page == 0 and self.tiling.merge_group and len(tiled) == 1 and owners == self.grid.rectangles
                        and not self.grid.partial_rows and len(tiled[0][1].rectangle_commands) == 1):
                    span = tiled[0][1].rectangle_commands[0]
                    batch = FiaBatch(start, stop, s2, span.stop - span.start)
                    return [_qfa_batch(st, batch, span, spec, owners, arch.hbm_burst_granule_bytes) for st in body]
                return [_s2_batch(st, start, stop, s2_depth) for st in body]

            next_batch = ping_pong(middle, s2_depth)
            stages[s2_start:s2_end] = ping_pong(0, middle) + next_batch
            edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(body, next_batch, strict=True))
            edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(next_batch))
            # The same owners publish score and PV on one Fixpipe and reuse the paired flags.
            edges.append(SyncEdge("pv_fixpipe", "score_fixpipe_next"))
            if paired_sync_ms:
                edges.append(SyncEdge("pv_fixpipe_sync", "score_fixpipe_sync_next", "paired_ffts"))
            edges.append(SyncEdge(next_batch[-1].stage_id, "normalize"))
        if decode_schedule:
            edges.extend(cv_edges)
        total = total if total is not None else _total(stages, precision)
        return total, waves, tuple(edges)

    def build(self) -> LeafExecutionProgram:
        window = self.attention(self.prepare())
        partial_bytes, ports = self.publish(window)
        total, waves, edges = self.pipeline(window)
        link_us = 0.0
        op, hw, spec = self.launch.op, self.launch.hw, self.launch.spec
        abi, arch, precision = self.launch.abi, self.launch.arch, self.launch.precision
        aivs = self.grid.aivs
        pairs = self.work.pairs
        state_rows = self.buffers.state_rows
        stages = self.stages
        copied = tuple(access for stage in stages for access in stage.hbm_accesses)
        hits = sum(access.hit_bytes for access in copied)
        misses = sum(access.miss_bytes for access in copied)
        gm_workspace_peak = (
            (self.workspace.workspace_total_bytes if (self.workspace.score_via_gm or self.workspace.pv_via_gm or self.workspace.probability_via_gm) else 0)
            + partial_bytes
        )
        score_ub_bytes = (
            _ceil_div(state_rows, self.buffers.aiv_split) * _align(self.tiling.s2, _SCORE_UB_ALIGN) * _FP32_BYTES
            if not self.workspace.score_via_gm else 0
        )
        ub_peak = (
            min(arch.ub_bytes, self.buffers.state_bytes + max(window.antiquant_ub_peak, score_ub_bytes))
            if (aivs and pairs) else 0
        )
        memory_delta = MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, gm_workspace_peak),
            ub_peak_bytes=ub_peak,
            l2_hit_bytes=hits, l2_miss_bytes=misses,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        )
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != PlanCaptureMode.EAGER.value, op.capture_mode,
            "eager_host_dispatch" if op.capture_mode == PlanCaptureMode.EAGER.value else "aclgraph_replay",
        ))
        setup_us = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / 1000 if pairs else 0.0
        cube_us = total.total_aic_flops / (hw.native_cube_peak_tflops(precision) * 1e6) if pairs else 0.0
        vector_us = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write_us = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
        pipe_us = max(
            (amount * 1e6 / arch.chip_pipe_rate(pipe) for pipe, amount in (
                ("mte1", total.mte1_bytes),
                ("mte2_aic", total.mte2_aic_bytes),
                ("mte2_aiv", total.mte2_aiv_bytes),
                ("mte3", total.mte3_bytes),
                ("fixpipe", total.fixpipe_bytes),
                ("l2", sum(access.hit_bytes for access in copied if not access.l2_hits_on_copy_pipe)),
            ) if amount),
            default=0.0,
        )
        compute_us = max(cube_us, vector_us, pipe_us)
        bound = TheoreticalLowerBound(compute_us, hbm_us, link_us, setup_us,
                                      l_star_us=max(compute_us, hbm_us, link_us, setup_us))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage,
            self.launch.stream,
            emitted_ports=ports, stages=() if waves else tuple(stages),
            sync_edges=() if waves else edges, tile_waves=waves, use_c11_wave_accel=bool(waves),
            floor=LowerBoundFloor(setup_ms=setup_us / 1000, provenance="hardware_invocation"),
            memory_delta=memory_delta, useful_flops=Metric.present(((precision, 2 * self.work.useful * (spec.head_dim + spec.v_head_dim)),)),
        )


def _fia_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: AttentionKernelSpec,
) -> LeafExecutionProgram:
    launch = _fia_launch(op, hw, spec)
    tiling = _fia_tiling(launch)
    grid = _fia_grid(launch, tiling)
    traffic = _fia_traffic(launch, tiling, grid)
    work = _fia_work(launch, tiling, grid, traffic)
    control = _fia_control(launch, tiling, grid, work)
    buffers = _fia_buffers(launch, tiling, grid, work, control)
    workspace = _fia_workspace(launch, tiling, grid, work, buffers)
    return _FiaGraph(
        launch, tiling, grid, traffic, work, _fia_ports(launch), control, buffers, workspace,
    ).build()
