# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source SplitCoreV2 ownership for q1 dense, unmasked paged MLA.

[Role] Select AIC KV segments and AIV reduction heads from actual geometry.
[Invariants] Integer dimension scores select ownership, never elapsed service.
  Zero-KV graph padding changes storage/endpoints, not active attention work.
[Timeouts & Locks] O(batch + owners) storage; bounded physical-core search.
[Side-Effect Policy] Pure metadata; no observations, compiler or device access.
"""
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import chain, repeat
from math import ceil, gcd, isqrt
from typing import TypedDict

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, PagedAttentionParams
from mindie_agent.sim.ir.op_enums import (
    AttentionStage,
    DTypeAlias,
    OperandName,
    PhysicalLayout,
    TransferPipe,
    WeightFormat,
)
from mindie_agent.sim.ir.physical_plan import PhysicalPort, ScaleFormat
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.tiling import (
    ARCH35_CV_RATIO,
    FiaBatch,
    FiaPlane,
    FiaSchedule,
    FiaSpan,
    SparseBankRow,
    fia_schedule,
    sparse_tiles,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap, matrix_wave
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

FD_FULL_S2_COST = 20
FD_MIN_SAVED_TILE_COST = 9
FD_M_BLOCK_COST = 6
FD_M_BLOCK_ROWS = 16
FD_S2_BLOCK_COST = 10
FD_S2_BLOCK_ROWS = 64
FIA_DECODE_KEY_TILE = 128
INVERSE_TRIANGULAR_DISCRIMINANT_SCALE = 4

POLICY = 'source_split_core_v2'
SOURCE = {
    'repository': 'cann/ops-transformer',
    'revision': 'a3925fd49cd256ad478d2faf983bf2961b8ae2c8',
    'path': 'attention/common/op_host/split_core_v2.cpp',
    'sha256': '2281771228e15ce82b6881417679a57e0dacc69662f5e51217588041809fc78d',
    'caller': 'attention/fused_infer_attention_score/op_host/arch35/fia_tiling_nonquant_mla.cpp',
    'caller_lines': '297-309,359-361',
    'domain': 'q1; N2=1; heads<=64; no mask; M64/KV128; fdTolerance=9',
}


class _SplitTask(TypedDict):
    sequence: int
    m_tile: int
    splits: int


class _NativeHostDispatch(TypedDict):
    used_aic: int
    ends: list[list[int]]
    fd: list[_SplitTask]
    fd_aiv: list[list[int]]


class SourceDispatch(TypedDict):
    contexts: list[int]
    heads: int
    aic_owner_segments: list[list[list[int]]]
    aiv_merge_segments: list[list[int]]
    native_host: _NativeHostDispatch


def source_dispatch(
    contexts: tuple[int, ...], heads: int, cores: int, capacity: int | None = None,
) -> SourceDispatch:
    """Specialize the original batch/row/block assignment to one M row.

    q1 with <=64 heads has one M tile per sequence, so whole-batch and
    whole-row assignment coincide. No tensor or tile list is materialized.
    The source's no-FD alternative and FD head partition remain independent.
    """
    if not contexts or cores < 1:
        raise ValueError("paged_mla_dispatch_owner_domain")
    sizes = tuple((c + FIA_DECODE_KEY_TILE) // FIA_DECODE_KEY_TILE for c in contexts)
    normal = FD_M_BLOCK_COST * ((heads + (FD_M_BLOCK_ROWS - 1)) // FD_M_BLOCK_ROWS) + FD_FULL_S2_COST
    tails = tuple(FD_M_BLOCK_COST * ((heads + (FD_M_BLOCK_ROWS - 1)) // FD_M_BLOCK_ROWS) + FD_S2_BLOCK_COST * (((c % FIA_DECODE_KEY_TILE) + FD_S2_BLOCK_ROWS) // FD_S2_BLOCK_ROWS)
                  for c in contexts)
    costs = tuple((n - 1) * normal + tail for n, tail in zip(sizes, tails, strict=True))
    total = sum(costs)

    def assign(count: int, stream_k: bool) -> tuple[list[list[int]], int]:
        seq = tile = 0
        remaining, maximum, ends = total, 0, []
        for owner in range(count):
            if seq == len(sizes):
                break
            limit = remaining // (count - owner)
            if not stream_k:
                limit = max(limit, max(costs))
            assigned = blocks = 0
            while seq < len(sizes):
                whole = costs[seq] - tile * normal
                if assigned + whole > limit + tails[seq] // 2:
                    break
                assigned += whole
                blocks += sizes[seq] - tile
                seq, tile = seq + 1, 0
            if seq < len(sizes) and stream_k:
                current = tails[seq] if tile == sizes[seq] - 1 else normal
                take = max(0, (limit + current // 2 - assigned) // current)
                assigned += take * current
                blocks += take
                tile += take
                if blocks == 0:
                    assigned, tile = current, tile + 1
                    if tile == sizes[seq]:
                        seq, tile = seq + 1, 0
            remaining -= assigned
            maximum = max(maximum, assigned)
            ends.append([seq, 0, tile])
        return ends, maximum

    maximum = min(cores, sum(sizes))
    minimum = min((isqrt(INVERSE_TRIANGULAR_DISCRIMINANT_SCALE * sum(sizes) + 1) + 1) // 2, maximum)
    best, best_cost = assign(minimum, True)
    for count in range(minimum + 1, maximum + 1):
        ends, cost = assign(count, True)
        if cost < best_cost:
            best, best_cost = ends, cost

    def owners(ends: list[list[int]]) -> list[list[list[int]]]:
        previous, result = (0, 0), []
        for seq, _, tile in ends:
            rows = []
            for index in range(previous[0], min(seq + 1, len(sizes))):
                start = previous[1] if index == previous[0] else 0
                end = tile if index == seq else sizes[index]
                if end > start:
                    rows.append([index, start, end - start])
            result.append(rows)
            previous = seq, tile
        return result

    assigned = owners(best)
    counts = Counter(row[0] for rows in assigned for row in rows)
    if any(n > 1 for n in counts.values()):
        no_fd, no_fd_cost = assign(len(best), False)
        # CheckChooseWithFd uses the actual M row, not the capacity M64.
        if no_fd_cost - FD_MIN_SAVED_TILE_COST * normal <= best_cost:
            best, assigned = no_fd, owners(no_fd)
            counts = Counter(row[0] for rows in assigned for row in rows)

    fd: list[_SplitTask] = [{'sequence': seq, 'm_tile': 0, 'splits': n}
          for seq, n in sorted(counts.items()) if n > 1]
    fd_aiv, merge = [], []
    if fd:
        vectors = 2 * len(best)
        average = (sum(row['splits'] * heads for row in fd) + vectors - 1) // vectors
        empty = vectors - len(fd)
        for task, row in enumerate(fd):
            if not empty:
                width, count = heads, 1
            else:
                count = max(row['splits'] * heads // average, 1)
                width = (heads + count - 1) // count
                count = min((heads + width - 1) // width, empty + 1)
            for index in range(count):
                start = index * width
                length = width if index + 1 < count else heads - start
                fd_aiv.append([task, start, length])
                merge.append([row['sequence'], start, length])
            empty -= count - 1

    # The source traverses trailing zero-KV rows before the terminal endpoint.
    best[-1][0] = len(contexts) if capacity is None else capacity
    return {'contexts': list(contexts), 'heads': heads,
            'aic_owner_segments': assigned, 'aiv_merge_segments': merge,
            'native_host': {'used_aic': len(best), 'ends': best, 'fd': fd, 'fd_aiv': fd_aiv}}


FP32_BYTES = 4
CUBE_FACE_ROWS = 16
NZ_BLOCK_BYTES = 32


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def align_bytes(value: int, alignment: int = NZ_BLOCK_BYTES) -> int:
    return ceil_div(value, alignment) * alignment


# Upstream CANN FIA & FlashMLA broadcast 8 FP32 copies each of max and sum (64 B/head).
FD_SOFTMAX_STATE_SCALARS = 16
FD_REDUCE_HEAD_GRAIN = 8


# CANN split_core / split_core_v2 host tiling constants (split_core.cpp, split_core_v2.cpp).
FIA_COST_M_WEIGHT = 6
FIA_COST_M_GRAIN = 16
FIA_COST_S2_WEIGHT = 10
FIA_COST_S2_GRAIN = 64
FIA_TOLERANCE_DIVISOR = 2
FIA_MIN_CORE_OFFSET_NUM = 1
FIA_MIN_CORE_OFFSET_DEN = 4
FIA_MIN_CORE_ROUND_NUM = 1
FIA_MIN_CORE_ROUND_DEN = 2
FIA_ARCH22_M_TILE = 256
FIA_ARCH22_M_TILE_MIN = 128
FIA_ARCH22_S2_TILE = 512
FIA_ARCH35_M_TILE = 64
FIA_ARCH35_S2_TILE = 128
FIA_ARCH35_FD_TOLERANCE_BLOCKS = 9


# Arch35 FIA MLA CopyKeyAndRopeTile issues two plane copies (fia_block_cube_noquant_mla.h:257,270).
ARCH35_MLA_PLANE_COPY_CALLS = 2


MX_BLOCK = 32
MX_DEQUANT_ELEMENT_OPS = 3  # Widen, multiply, narrow.
MX_EXPAND_SCALE_OPS = 3     # Shift, compare/select, broadcast.


def _mla_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(p.port_name == name for p in ports)), EMPTY_SLOT)


@dataclass(frozen=True, slots=True)
class MlaMxCache:
    """Latent and RoPE are read once for QK. PV reuses the same latent."""

    latent: int
    rope: int
    inputs: tuple[TensorPortContract, ...]

    @property
    def groups(self) -> int:
        return ceil_div(self.latent, MX_BLOCK) + ceil_div(self.rope, MX_BLOCK)

    def dequant_ops(self, rows: int) -> int:
        return rows * (MX_DEQUANT_ELEMENT_OPS * (self.latent + self.rope) + MX_EXPAND_SCALE_OPS * self.groups)

    def reads(
        self, spans: tuple[tuple[int, int, int], ...], die: int, arch: DieMicroarchSpec, page: int,
    ) -> tuple[DirectionalHbmAccess, ...]:
        """Aggregate (first token, rows, visits) separately for every DMA plane."""
        payload = _mla_port(self.inputs, "kv_latent", "latent_cache", "kv_cache", "key", "k")
        rope = _mla_port(self.inputs, "key_rope", "k_rope", "k_pe", "kr_cache")
        scales = _mla_port(self.inputs, "kv_scale", "key_scale", "k_descale", "scale_cache", "c_kv_scale")
        rope_scales = _mla_port(self.inputs, "key_rope_scale", "k_rope_scale", "kr_scale")
        planes: tuple[tuple[int, Slot[PortName]], ...] = (
            ((self.latent, payload), (self.rope, rope)) if rope.present
            else ((self.latent + self.rope, payload),)
        )
        if rope_scales.present:
            planes += ((ceil_div(self.latent, MX_BLOCK), scales), (ceil_div(self.rope, MX_BLOCK), rope_scales))
        else:
            planes += ((self.groups, scales),)
        resident = {p.port_name for p in self.inputs if p.onchip_ub_resident}
        sectors = arch.l2_sector_bytes
        total_rows = sum(count * repeats for _, count, repeats in spans)
        accesses: list[DirectionalHbmAccess] = []
        for width, port in planes:
            if not width or not total_rows or (port.present and port.value.value in resident):
                continue
            layout = FiaPlane(page or max(start + count for start, count, _ in spans), 1, 1, width)
            aligned = sum(layout.traffic(start, start + count, sectors) * reps for start, count, reps in spans)
            service = sum(layout.traffic(start, start + count, arch.hbm_burst_granule_bytes) * reps
                          for start, count, reps in spans)
            accesses.append(DirectionalHbmAccess(
                die, "read", total_rows * width, aligned, 0, aligned, sectors, service, "mte2_aiv", operand_port=port,
            ))
        return tuple(accesses)


def mla_mx_cohorts(
    body: tuple[LeafStageSpec, ...], cache: MlaMxCache, arch: DieMicroarchSpec, die: int, *,
    slots: int, page: int, tile: int, tokens: int, owners: int, padded_rows: int, reduction: int,
    score_ops: int, update_ops: int,
) -> tuple[tuple[LeafStageSpec, ...], ...]:
    """Single consecutive S2 span on each owner, with aligned page cuts.

    Hold query and block indices across the KV loop. Reissue L0A on
    each MM1, and keep a full PV accumulator even on a one-key tail.
    """
    depth = ceil_div(tokens, tile)

    def cohort(index: int) -> tuple[LeafStageSpec, ...]:
        batch = FiaBatch(ceil_div(index * depth, slots), ceil_div((index + 1) * depth, slots), tile, tokens)
        begin, end, _ = batch.weights()
        reads = cache.reads(((begin, end - begin, owners),), die, arch, page)
        result = []
        visits = batch.weights(per_key=0, per_visit=1)
        for stage in body:
            name = stage.stage_id
            weights = visits
            accesses = stage.hbm_accesses if index == 0 else ()
            if name == AttentionStage.ATTENTION_MX_LOAD.value:
                accesses = reads
            elif name in {AttentionStage.ATTENTION_MX_ANTIQUANT.value, AttentionStage.ATTENTION_PROBABILITY_PUBLISH.value}:
                weights = batch.weights()
            elif name == AttentionStage.ATTENTION_QK.value:
                weights = batch.weights(CUBE_FACE_ROWS)
            elif name == AttentionStage.ATTENTION_SCORE_PUBLISH.value:
                weights = batch.weights(NZ_BLOCK_BYTES // FP32_BYTES)
            elif name == AttentionStage.ATTENTION_SOFTMAX.value:
                weights = batch.weights(per_key=score_ops, per_visit=update_ops)
            elif name == AttentionStage.ATTENTION_PV.value:
                weights = batch.weights(reduction)
            work = stage.work
            operands = batch.weights(CUBE_FACE_ROWS, per_visit=padded_rows) if name == AttentionStage.ATTENTION_QK.value else weights
            result.append(replace(
                stage, stage_id=f"{name}_{index}" if index else name, hbm_accesses=accesses,
                latency_ms=stage.latency_ms * (batch.stop - batch.start) / depth,
                work=ResourceWorkTerms(
                    aic_flops=tuple((d, batch.share(n, weights)) for d, n in work.aic_flops),
                    aiv_ops_by_dtype=tuple((d, batch.share(n, weights)) for d, n in work.aiv_ops_by_dtype),
                    mte1_bytes=batch.share(work.mte1_bytes, operands),
                    mte3_bytes=batch.share(work.mte3_bytes, weights),
                    fixpipe_bytes=batch.share(work.fixpipe_bytes, weights),
                    hbm_read_bytes=sum(a.dram_service_bytes for a in accesses),
                ),
            ))
        return tuple(result)

    return tuple(cohort(index) for index in range(slots))


def mla_mx_cache(
    spec: AttentionKernelSpec, ports: tuple[TensorPortContract, ...], *, arch35: bool,
) -> MlaMxCache | None:
    """A scale carried by a weight or Q does not identify a block-scaled KV cache."""
    if spec.kv_layout in {PhysicalLayout.PACKED_LATENT.value, PhysicalLayout.TURBOQUANT_SFA.value, PhysicalLayout.TURBOQUANT_V4.value}:
        return None
    mx_scales = any(
        p.port_name in {PhysicalPort.KEY.value, PhysicalPort.K.value, OperandName.KV_LATENT.value, OperandName.KV_CACHE.value, OperandName.LATENT_CACHE.value, OperandName.KV_SCALE.value, OperandName.KEY_SCALE.value,
                        PhysicalPort.K_DESCALE.value, OperandName.SCALE_CACHE.value, OperandName.C_KV_SCALE.value}
        and (p.dtype == DTypeCode.FP8_E8M0 or p.scale_plane == ScaleFormat.E8M0_BLOCK1X32.value)
        for p in ports
    )
    if not (spec.kv_dtype == DTypeCode.MXFP8 or spec.kv_layout == PhysicalLayout.C8_MXFP.value
            or (mx_scales and spec.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2, DTypeAlias.FP8_E4M3FN.value})):
        return None
    if not arch35 or spec.query_dtype not in {DTypeCode.BF16, DTypeCode.FP16}:
        raise ModelingError("mla_mx_kv_requires_arch35_antiquant_or_quant_flash_attn")
    mla = spec.mla.value
    return MlaMxCache(mla.kv_lora_rank, mla.qk_rope_head_dim, ports)


def mla_vector_caps(hw: ResolvedHardwareEnv, lanes: float) -> tuple[PipeCapTerm, ...]:
    if not lanes:
        return ()
    arch = hw.microarch.value
    rate = hw.pipe_rate_contract("vector").value.replay_rate
    return (PipeCapTerm("aiv", rate * lanes / (arch.aiv_count * MS_PER_SECOND)),)


_SFA_PRELOAD = 2  # arch22/sparse_flash_attention_vllm_kernel_mla.h:84,465-487
_SFA_KV_SLOTS = 4
_SFA_CUBE_PIPES: tuple[PipeName, ...] = ("aic", "mte1", "fixpipe")


def sparse_mla_pipeline(
    hw: ResolvedHardwareEnv, stream: StreamOverlapContract, die: int,
    widths: tuple[int, ...], heads: int, qk: int, value: int, precision: ComputePrecision,
    query: tuple[DirectionalHbmAccess, ...], cache: tuple[DirectionalHbmAccess, ...],
    index: tuple[DirectionalHbmAccess, ...], output: tuple[DirectionalHbmAccess, ...],
    *, index_slots: int, local_pairs: int, paged: bool, lse_rows: int, convert_ops: int,
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """PCP prefill and paired SFA have a local KV reader and a logical CP score budget.

    Arch22 stages kvMerge, MM1, Vec1 and MM2 via GM. Arch35 keeps the
    paired Cube/Vector handoffs on chip. The final normalization consumes
    only the last running sum, including when returning both max and sum.
    """
    arch = hw.microarch.value
    cube = stream.aic_core_partition or tuple(range(arch.aic_count))
    vector = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    direct = arch.has_l0c_to_ub and arch.has_ub_to_l1
    s2 = FIA_ARCH35_S2_TILE if direct else FIA_ARCH22_S2_TILE
    tiles = sparse_tiles(widths, heads=heads, head_tile=FIA_ARCH35_M_TILE, s2=s2,
                         owners=len(cube), value_dim=value)
    plan = tiles.schedule
    if not plan.active:
        # Reading the index and rejecting every sentinel still precedes publication.
        commit = LeafStageSpec("commit", hbm_accesses=output, placement=(PipePlacement("mte3", vector),))
        if not index and not index_slots:
            return (commit,), 0
        readers = vector[:max(1, len(widths))]
        masked = LeafStageSpec("gather", hbm_accesses=index, placement=(PipePlacement("mte2_aiv", readers),))
        return (mla_gather_control(masked, arch, readers, index_slots, 0, paged=paged), commit), 0
    cube = cube[:plan.active]
    vector = vector[:plan.active * ARCH35_CV_RATIO]
    cube_places = tuple(PipePlacement(pipe, cube) for pipe in _SFA_CUBE_PIPES)
    vector_places = (PipePlacement("aiv", vector),)
    elem = ceil(dtype_bytes(precision))
    dk, dv = align_bytes(qk, CUBE_FACE_ROWS), align_bytes(value, CUBE_FACE_ROWS)
    kv_size = sum(t.logical_bytes for t in cache)
    score, probs = tiles.fixpipe_cells * FP32_BYTES, tiles.fixpipe_cells * elem
    pv = tiles.value_rows * dv * FP32_BYTES
    local = sum(t.aligned_bytes for t in (*query, *cache, *index))
    m = align_bytes(min(heads, FIA_ARCH35_M_TILE), CUBE_FACE_ROWS)
    # Double-buffered results and the KV merge ring have different depths.
    size = _SFA_PRELOAD * m * (s2 * (FP32_BYTES + elem) + dv * FP32_BYTES) + _SFA_KV_SLOTS * s2 * dk * elem
    workspace = 0 if direct else plan.active * size
    hot = bool(hw.l2_service_bytes_per_s) and local + workspace <= arch.l2_bytes * arch.l2_effective_fraction

    def ws(amount: int, pipe: PipeName) -> tuple[DirectionalHbmAccess, ...]:
        if direct or not amount:
            return ()
        sector = arch.l2_sector_bytes
        aligned = align_bytes(amount, sector)
        miss = 0 if hot else aligned
        return (DirectionalHbmAccess(die, "write" if pipe in {TransferPipe.FIXPIPE.value, TransferPipe.MTE3.value} else "read",
                                     amount, aligned, aligned - miss, miss, sector, miss, pipe),)

    def matrix(name: str, a: int, b: int, dim: int, result: int, lanes: float,
               inputs: tuple[DirectionalHbmAccess, ...]) -> LeafStageSpec:
        cap = matrix_load_cap(hw, arch, plan.active, a_bytes=a, b_bytes=b, transpose_b=name == AttentionStage.QK.value)
        return LeafStageSpec(
            name, ResourceWorkTerms(aic_flops=((precision, 2 * tiles.issued_cells * dim),),
                                    mte1_bytes=a + b, fixpipe_bytes=result),
            hbm_accesses=(*inputs, *ws(result, "fixpipe")),
            placement=(*cube_places, PipePlacement("mte2_aic", cube)) if inputs else cube_places,
            caps=(PipeCapTerm("aic", lanes / arch.aic_count), replace(cap, max_rate=cap.max_rate * lanes / plan.active)),
            latency_ms=sync,
        )

    paired = "mode4_intra_block_ns" if direct else "mode2_paired_ns"
    sync = plan.depth * hw.primitive_band("P13_crosscore_sync", paired).value_or(0.0) / NS_PER_MS
    gather = hw.gather_cold_bw(qk * elem)
    caps = mla_vector_caps(hw, min(len(vector), plan.kv_lanes * ARCH35_CV_RATIO))
    if gather.found:
        rate = gather.value * len(vector) / arch.aiv_count
        caps += (PipeCapTerm("mte2_aiv", rate / MS_PER_SECOND),)
    fetch = LeafStageSpec(
        "gather", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", convert_ops),) if convert_ops else (),
                                    mte3_bytes=kv_size if direct else 0),
        hbm_accesses=(*query, *index, *cache, *ws(kv_size, "mte3")), caps=caps,
        placement=(*vector_places, PipePlacement("mte2_aic", cube), PipePlacement("mte2_aiv", vector),
                   PipePlacement("mte3", vector)),
    )
    fetch = mla_gather_control(fetch, arch, vector, index_slots, local_pairs, paged=paged)
    qk_stage = matrix("qk", tiles.query_rows * dk * elem, plan.key_rows * dk * elem, dk, score, plan.qk_lanes,
                      ws(kv_size, "mte2_aic"))
    softmax = LeafStageSpec(
        "online_softmax", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tiles.softmax_ops),),
                                           mte3_bytes=probs if direct else 0),
        hbm_accesses=(*ws(score, "mte2_aiv"), *ws(probs, "mte3")),
        placement=(*vector_places, PipePlacement("mte2_aiv", vector), PipePlacement("mte3", vector)),
        caps=mla_softmax_caps(hw, min(len(vector), plan.score_lanes), tiles.softmax_ops, tiles.exponentials),
        latency_ms=sync,
    )
    value_stage = matrix("pv", tiles.issued_cells * elem, plan.value_rows * dv * elem, dv, pv, plan.pv_lanes,
                         ws(probs, "mte2_aic"))
    update = LeafStageSpec(
        "normalize_output", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tiles.output_ops + 2 * lse_rows),)),
        hbm_accesses=ws(pv, "mte2_aiv"), placement=(*vector_places, PipePlacement("mte2_aiv", vector)),
        caps=mla_vector_caps(hw, min(len(vector), plan.update_lanes)), latency_ms=sync,
    )
    commit = LeafStageSpec("commit", hbm_accesses=output, placement=(PipePlacement("mte3", vector),))
    return (fetch, qk_stage, softmax, value_stage, update, commit), workspace


def mla_softmax_caps(hw: ResolvedHardwareEnv, lanes: float, ops: int, exps: int) -> tuple[PipeCapTerm, ...]:
    """The dependent ALU and exp passes use different Vector issue paths."""
    alu = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    if ops and alu.found and sfu.found and min(alu.value, sfu.value) > 0:
        seconds = (ops - exps) / alu.value + exps / sfu.value
        return (PipeCapTerm("aiv", lanes * ops / (seconds * MS_PER_SECOND)),)
    return mla_vector_caps(hw, lanes)


def _packed_bank_counts(total: int, paged: PagedAttentionParams) -> tuple[int, int]:
    """Invert the frontend's min(T,W) + min(T // R, K) for an effective row count."""
    cap = min(paged.cmp_bank_tokens, paged.selected_tokens.value_or(paged.cmp_bank_tokens))
    before_window = total - min(cap, total // (paged.cmp_ratio + 1))
    original = min(paged.ori_bank_tokens, before_window)
    return original, min(cap, total - original)


def mla_bank_counts(
    paged: PagedAttentionParams, keys: int, end: int, *, two_banks: bool, packed_tq: bool,
) -> tuple[int, int]:
    if not two_banks:
        return keys, 0
    if paged.ori_bank_tokens:
        if paged.is_mqsmla_packed and not paged.selection_lists:
            return _packed_bank_counts(end, paged)
        if paged.cmp_bank_tokens:
            original = min(end, paged.ori_bank_tokens)
            cap = min(paged.cmp_bank_tokens, paged.selected_tokens.value_or(paged.cmp_bank_tokens))
            return original, min(end - original, cap)
        return min(keys, paged.ori_bank_tokens), end // paged.cmp_ratio if paged.cmp_ratio > 1 else 0
    if paged.cmp_bank_tokens:
        return 0, min(keys, paged.cmp_bank_tokens)
    if packed_tq and paged.cmp_ratio > 1:
        if paged.selected_tokens.present and end > paged.selected_tokens.value:
            return end - paged.selected_tokens.value, paged.selected_tokens.value
        return min(keys, paged.page_size), max(0, keys - paged.page_size)
    return keys, 0


def mla_query_rows(spec: AttentionKernelSpec, paged: PagedAttentionParams) -> Iterator[tuple[int, int, int, int, int]]:
    if not spec.sequences and spec.query_tokens and not paged.selected_tokens.present and not paged.selection_lists:
        raise ValueError("paged_mla_requires_sequence_or_selection_geometry")
    sequences = spec.sequences or ((spec.query_tokens, paged.selected_tokens.value_or(0)),)
    queries = sum(q for q, _ in sequences)
    if queries != spec.query_tokens:
        raise ValueError("paged_mla_query_span_mismatch")
    if paged.page_touches and len(paged.page_touches) != queries:
        raise ValueError("paged_mla_requires_page_touches_per_query")
    if ((paged.block_table and len(paged.block_table) < len(sequences))
            or (paged.page_counts and len(paged.page_counts) < len(sequences))):
        raise ValueError("paged_mla_incomplete_page_map")
    query = 0
    for request, (q_count, kv_count) in enumerate(sequences):
        if q_count < 0 or kv_count < 0:
            raise ValueError("paged_mla_negative_sequence_length")
        if paged.is_mqsmla_packed and paged.ori_bank_tokens and not paged.selection_lists:
            original, compressed = _packed_bank_counts(kv_count, paged)
            # The packed view loses the sub-block phase past the window.
            # Use the first compatible terminal position, including all Q.
            last = max(q_count, original, compressed * paged.cmp_ratio)
            for position in range(q_count):
                token = last - q_count + position + 1 if spec.causal else last
                window = min(original, token)
                length = window + min(compressed, token // paged.cmp_ratio)
                yield query, request, token - window, length, length
                query += 1
            continue
        for position in range(q_count):
            end = max(0, kv_count - q_count + position + 1) if spec.causal and spec.sequences else kv_count
            if paged.selection_lists:
                end = len(paged.selection_lists[query])
            limit = paged.selected_tokens.value if paged.selected_tokens.present else end
            window = spec.window_size if not paged.cmp_bank_tokens else 0
            keys = min(end, limit, window or end)
            yield query, request, end - keys, keys, end
            query += 1


def _aligned_span(address: int, size: int, sector: int) -> int:
    return (ceil_div(address + size, sector) - address // sector) * sector if size else 0


def mla_selection_traffic(
    addresses: tuple[int, ...], width: int, sector: int, pairs: bool, burst: int,
) -> tuple[int, int, int, int]:
    """Each valid row issues a DMA. A repeated sector needs only one cold fetch per pair."""
    starts = tuple(address for address in addresses if address >= 0)
    if pairs and len(starts) % 2:
        starts += starts[-1:]
    aligned = hits = dram = 0
    for index, address in enumerate(starts):
        offset = address // sector
        end = ceil_div(address + width, sector)
        size = (end - offset) * sector
        cold = size
        if pairs and index % 2:
            left = starts[index - 1]
            overlap = min(end, ceil_div(left + width, sector)) - max(offset, left // sector)
            cold -= max(0, overlap) * sector
        aligned += size
        hits += size - cold
        dram += align_bytes(cold, burst)
    return len(starts) * width, aligned, hits, dram


_INDEX_ELEMENT_BYTES = 4
_PAGE_OFFSET_INSTRUCTIONS = 5  # div, rem, table load, mul, add


def mla_gather_control(
    stage: LeafStageSpec, arch: DieMicroarchSpec, vector: tuple[int, ...], entries: int, valid: int, *, paged: bool,
) -> LeafStageSpec:
    """SFAVectorService::GetTokenIdx / GetkeyOffset run on the AIV scalar pipe.

    Each slot loads an index and tests its sign. Valid indices require
    an offset addition. A PA lookup divides, takes the remainder, loads
    a page ID, then multiplies and adds the offset. Payload DMA is separate.
    """
    if not entries:
        return stage
    page_ops = _PAGE_OFFSET_INSTRUCTIONS if paged else 0
    instructions = 2 * entries + min(valid, entries) * (1 + page_ops)
    if any(pipe == TransferPipe.PIPE_S_ISSUE.value for pipe, _ in arch.pipe_rates_per_s):
        demand = PipeWorkTerm("pipe_s_issue", instructions, "instructions")
        return replace(stage, work=replace(stage.work, extended=(*stage.work.extended, demand)),
                       placement=(*stage.placement, PipePlacement("pipe_s_issue", vector)))
    # Arch22 declares no S pipe. Each dependent DMA can only start
    # after issuing its address. Bound the gather's aligned service
    # without replacing the independent dequantization barrier.
    issue_ms = ceil_div(instructions, len(vector)) * MS_PER_SECOND / arch.clock_hz
    moved = sum(a.aligned_bytes for a in stage.hbm_accesses if a.copy_pipe == TransferPipe.MTE2_AIV.value)
    if moved:
        return replace(stage, caps=(*stage.caps, PipeCapTerm("mte2_aiv", moved / issue_ms)))
    return replace(stage, latency_ms=max(stage.latency_ms, issue_ms), latency_from_first_service=True)


def mla_sparse_metadata(
    hw: ResolvedHardwareEnv, die: int, ports: tuple[TensorPortContract, ...],
    paged: PagedAttentionParams, rows: tuple[SparseBankRow, ...], *, indexed: bool,
) -> tuple[DirectionalHbmAccess, ...]:
    """GetkeyOffset reads a page ID per gathered token. Contiguous banks walk page runs.

    A physical page witness bounds cold entries. A count-only sparse
    producer gets the distinct-page upper bound within its page table.
    Original and compressed banks have independent address spaces.
    """
    arch = hw.microarch.value
    sector, page = arch.l2_sector_bytes, paged.page_size
    resident = {p.port_name for p in ports if p.onchip_ub_resident}
    reads: list[DirectionalHbmAccess] = []

    def read(size: int, unique: int, port: Slot[PortName]) -> None:
        if not size or (port.present and port.value.value in resident):
            return
        cold = align_bytes(unique, sector)
        if not hw.l2_service_bytes_per_s or cold > arch.l2_bytes * arch.l2_effective_fraction:
            cold = align_bytes(size, sector)
        aligned = max(align_bytes(size, sector), cold)
        reads.append(DirectionalHbmAccess(
            die, "read", size, aligned, aligned - cold, cold, sector,
            align_bytes(cold, arch.hbm_burst_granule_bytes), "mte2_aiv", operand_port=port,
        ))

    for bank, name in enumerate(("ori_block_table", "cmp_block_table")):
        port = _mla_port(ports, name, "bank_page_map", "block_table", "page_table")
        mapped = paged.bank_page_map[bank] if bank < len(paged.bank_page_map) else ()
        if not (port.present or mapped or paged.block_table or paged.page_counts or paged.page_touches):
            continue
        count = unique = 0
        for row in rows:
            length = row.compressed if bank else row.original
            if not length:
                continue
            original_indexed = not (paged.ori_bank_tokens or paged.cmp_bank_tokens)
            random = bool(paged.selection_lists) or (indexed and (bank or original_indexed))
            start = 0 if bank else row.start
            span = ceil_div(start + length, page) - start // page
            visits = length if random else span
            if paged.page_touches and not row.compressed:
                touched = paged.page_touches[row.query]
            elif random:
                table = mapped or (paged.block_table[row.request] if paged.block_table else ())
                touched = len(table) or (paged.page_counts[row.request] if paged.page_counts else visits)
            else:
                touched = span
            count += visits
            unique += min(visits, max(1, touched))
        read(count * _INDEX_ELEMENT_BYTES, unique * _INDEX_ELEMENT_BYTES, port)
    for p in ports:
        if p.port_name in {OperandName.METADATA.value, OperandName.ORI_TOPK_LENGTH.value, OperandName.CMP_TOPK_LENGTH.value, OperandName.SEQUSED_ORI_KV.value, OperandName.SEQUSED_CMP_KV.value,
                           OperandName.CU_SEQLENS_Q.value, OperandName.SINKS.value}:
            read(p.payload_bytes, p.payload_bytes, Slot.of(PortName(p.port_name)))
    return tuple(reads)


def mla_page_traffic(start: int, count: int, width: int, page_size: int, stride: int, sector: int,
                  table: tuple[int, ...]) -> tuple[int, int]:
    if not count:
        return 0, 0
    page, offset = divmod(start, page_size)
    first = min(page_size - offset, count)
    full, tail = divmod(count - first, page_size)
    if not table and stride % sector == 0:
        aligned = (_aligned_span(offset * width, first * width, sector)
                   + full * _aligned_span(0, page_size * width, sector) + _aligned_span(0, tail * width, sector))
        return count * width, aligned
    if table and page + 1 + full + bool(tail) > len(table):
        raise ModelingError("paged_mla_short_block_table")
    extents = chain(((offset, first),), repeat((0, page_size), full), ((0, tail),) if tail else ())
    aligned = sum(_aligned_span((table[index] if table else index) * stride + begin * width,
                               size * width, sector)
                  for index, (begin, size) in enumerate(extents, start=page))
    return count * width, aligned


def mla_paged_schedule(
    rows: tuple[tuple[int, int, int, int, int], ...], *, heads: int, head_tile: int, key_tile: int,
    page: int, owners: int, core_blocks: tuple[int, ...], splits: int, reduction: int,
) -> FiaSchedule:
    """The paged path traverses query, head-group and then contiguous KV shards."""
    spans = tuple(
        (1, tuple(FiaSpan(min(head_tile, heads - first), start, start + keys)
                  for first in range(0, heads, head_tile)))
        for _, _, start, keys, _ in rows if keys
    )
    return fia_schedule(spans, owners=owners, s2=key_tile, page=page, reduction=reduction,
                        core_blocks=core_blocks, split_limit=splits)


def fixpipe_rectangle_bytes(rows: int, columns: int) -> int:
    """Dual-destination FixPipe divides even M rows across the two AIVs."""
    return align_bytes(rows, 2) * align_bytes(columns * FP32_BYTES)


def decode_block_faces(
    arch: DieMicroarchSpec, m_tiles: int, n_tiles: int, operand_face_bytes: int,
) -> tuple[int, int]:
    """Size the M/N block in faces with K streamed in whole fractals."""
    accumulator_faces = arch.l0c_bytes // (CUBE_FACE_ROWS ** 2 * FP32_BYTES)
    m_limit = min(m_tiles, arch.l0a_bytes // operand_face_bytes)
    n_limit = min(n_tiles, arch.l0b_bytes // operand_face_bytes)
    if min(accumulator_faces, m_limit, n_limit) <= 0:
        raise ValueError("mla_decode_tile_exceeds_l0_capacity")
    # Start from a balanced accumulator and use spare capacity when one axis is short.
    m_faces = min(m_limit, max(isqrt(accumulator_faces), accumulator_faces // n_limit))
    n_faces = min(n_limit, accumulator_faces // m_faces)
    return m_faces, n_faces


def mla_precision(dtype: str) -> ComputePrecision:
    match dtype:
        case DTypeCode.BF16 | DTypeAlias.BFLOAT16.value:
            return "bf16"
        case DTypeCode.FP16 | DTypeAlias.FLOAT16.value:
            return "fp16"
        case DTypeCode.INT8 | WeightFormat.W8A8.value:
            return "int8"
        case DTypeAlias.FP8.value | DTypeCode.FP8_E4M3 | DTypeAlias.FLOAT8_E4M3FN.value:
            return "fp8_e4m3"
        case DTypeCode.FP8_E5M2 | DTypeAlias.FLOAT8_E5M2.value:
            return "fp8_e5m2"
        case DTypeCode.MXFP8.value | DTypeCode.MXFP4.value:
            return dtype
        case _:
            raise ValueError(f"mla_compute_dtype_unsupported:{dtype}")


def mla_pairs(q: int, kv: int, causal: bool, window: int) -> int:
    if not causal:
        return q * (min(kv, window) if window else kv)

    def triangle(rows: int) -> int:
        return max(0, rows) * max(0, rows + 1) // 2

    visible = triangle(kv) - triangle(kv - q)
    return visible - (triangle(kv - window) - triangle(kv - q - window) if window else 0)


def mla_decode_matrix(
    name: str, m: int, n: int, k: int, precision: ComputePrecision,
    hw: ResolvedHardwareEnv, aics: tuple[int, ...],
) -> LeafStageSpec:
    """Choose capacity-fitting blocks, then divide the N, M grids over the available owners."""
    arch = hw.microarch.value
    mx = precision in {DTypeCode.MXFP4, DTypeCode.MXFP8}
    elem = (0.5 if precision == DTypeCode.MXFP4.value else 1) if mx else dtype_bytes(precision)
    quantum = 2 * MX_BLOCK if mx else int(NZ_BLOCK_BYTES / elem)
    issued_k = align_bytes(k, quantum)
    mt, nt = ceil_div(m, CUBE_FACE_ROWS), ceil_div(n, CUBE_FACE_ROWS)
    mf, nf = decode_block_faces(arch, mt, nt, ceil(CUBE_FACE_ROWS * quantum * elem))
    nf = min(nf, ceil_div(nt, len(aics)))
    nb = ceil_div(nt, nf)
    mf = min(mf, ceil_div(mt, ceil_div(len(aics), nb)))
    mb = ceil_div(mt, mf)
    active = aics[:mb * nb]
    bits = int(elem * 8)
    wave = matrix_wave((m,), n, mf * CUBE_FACE_ROWS, nf * CUBE_FACE_ROWS, len(aics), issued_k // quantum,
                       1, a_bits=bits, b_bits=bits)
    area = mt * nt * CUBE_FACE_ROWS ** 2
    lhs = ceil(mt * CUBE_FACE_ROWS * issued_k * elem * nb)
    rhs = ceil(nt * CUBE_FACE_ROWS * issued_k * elem * mb)
    face_scales = CUBE_FACE_ROWS * (issued_k // MX_BLOCK) if mx else 0
    scales = (mt * nb + nt * mb) * face_scales
    load = matrix_load_cap(hw, arch, len(active), a_bytes=lhs, b_bytes=rhs, transpose_b=False,
                           native_mx=mx, scale_bytes=scales, fp4=precision == DTypeCode.MXFP4.value,
                           l0_fractions=wave.l0_fractions, scale_a_bytes=mt * nb * face_scales)
    caps = [PipeCapTerm("aic", wave.cube * len(active) / arch.aic_count), load]
    metric = "fixpipe_in_bytes_per_s_per_aic" if arch.has_l0c_to_ub else "fixpipe_out_bytes_per_s_per_aic"
    fix = hw.primitive_band("P03_fixpipe", metric)
    if fix.found:
        caps.append(PipeCapTerm("fixpipe", wave.output * fix.value * len(active) / MS_PER_SECOND))
    return LeafStageSpec(
        name, ResourceWorkTerms(aic_flops=((precision, 2 * area * issued_k),), mte1_bytes=lhs + rhs + scales,
                                fixpipe_bytes=area * FP32_BYTES),
        caps=tuple(caps), placement=(PipePlacement("aic", active), PipePlacement("mte1", active),
                                    PipePlacement("fixpipe", active)),
    )


@dataclass(frozen=True, slots=True)
class _FiaRowSpec:
    seq: int
    m_block: int
    m_rows: int
    tiles: int
    normal_cost: int
    tail_cost: int
    total_cost: int


@dataclass(frozen=True, slots=True)
class _FiaHostPlan:
    """Resolved CANN SplitCore / SplitCore_v2 host schedule for FIA MLA."""

    m_tile: int
    s2_tile: int
    used_cores: int
    fd_enabled: bool
    max_splits: int
    core_slices: tuple[tuple[tuple[int, int, int, int], ...], ...]
    row_splits: dict[tuple[int, int], int]
    fd_reducers: tuple[tuple[tuple[int, int, int, int, int], ...], ...]


def _fia_block_cost(m_rows: int, s2_cols: int) -> int:
    return (
        FIA_COST_M_WEIGHT * ceil_div(m_rows, FIA_COST_M_GRAIN)
        + FIA_COST_S2_WEIGHT * ceil_div(s2_cols, FIA_COST_S2_GRAIN)
    )


def _eval_fia_split_core(
    rows: tuple[_FiaRowSpec, ...],
    batch_ends: tuple[int, ...],
    core_num: int,
    *,
    stream_k: bool,
    cost_limit: int | None = None,
) -> tuple[int, int, tuple[tuple[tuple[int, int, int, int], ...], ...], list[int]]:
    """Replay CANN SplitCore / SplitCore_v2 (AssignByBatch -> Row -> Block -> Force)."""
    n_rows = len(rows)
    total_cost = sum(r.total_cost for r in rows)
    if core_num <= 0 or total_cost <= 0 or n_rows == 0:
        return 1, 0, ((),), [1] * n_rows
    max_m_cost = max(r.total_cost for r in rows)
    batch_of = [0] * n_rows
    batch_costs = [0] * len(batch_ends)
    batch_blocks = [0] * len(batch_ends)
    batch_last = [0] * len(batch_ends)
    prev_end = 0
    for b_idx, b_end in enumerate(batch_ends):
        for r_i in range(prev_end, b_end):
            batch_of[r_i] = b_idx
            batch_costs[b_idx] += rows[r_i].total_cost
            batch_blocks[b_idx] += rows[r_i].tiles
        batch_last[b_idx] = rows[b_end - 1].tail_cost
        prev_end = b_end

    r_idx = tile_idx = 0
    b_idx = 0
    b_rem_cost, b_rem_blocks = batch_costs[0], batch_blocks[0]
    r_rem_cost, r_rem_tiles = rows[0].total_cost, rows[0].tiles
    unassigned = total_cost
    max_cost = 0
    splits = [0] * n_rows
    all_slices: list[tuple[tuple[int, int, int, int], ...]] = []

    def _reload_row() -> None:
        nonlocal b_idx, b_rem_cost, b_rem_blocks, r_rem_cost, r_rem_tiles
        if r_idx >= n_rows:
            return
        new_b = batch_of[r_idx]
        if new_b != b_idx:
            b_idx = new_b
            b_rem_cost, b_rem_blocks = batch_costs[b_idx], batch_blocks[b_idx]
        r_rem_cost, r_rem_tiles = rows[r_idx].total_cost, rows[r_idx].tiles

    for c_idx in range(core_num):
        if cost_limit is not None and max_cost > cost_limit:
            return len(all_slices), max_cost, tuple(all_slices), splits
        if r_idx >= n_rows or unassigned <= 0:
            break
        avg = unassigned // (core_num - c_idx)
        limit = avg if stream_k else max(avg, max_m_cost)
        cur_cost = cur_blocks = 0
        c_slices: list[tuple[int, int, int, int]] = []

        # 1. AssignByBatch
        while r_idx < n_rows and cur_cost + b_rem_cost <= limit + batch_last[b_idx] // FIA_TOLERANCE_DIVISOR:
            b_end = batch_ends[b_idx]
            for k in range(r_idx, b_end):
                st = tile_idx if k == r_idx else 0
                cnt = rows[k].tiles - st
                if cnt > 0:
                    c_slices.append((rows[k].seq, rows[k].m_block, st, cnt))
                    splits[k] += 1
            cur_cost += b_rem_cost
            cur_blocks += b_rem_blocks
            r_idx, tile_idx = b_end, 0
            _reload_row()

        # 2. AssignByRow
        while r_idx < n_rows and cur_cost + r_rem_cost <= limit + rows[r_idx].tail_cost // FIA_TOLERANCE_DIVISOR:
            r = rows[r_idx]
            c_slices.append((r.seq, r.m_block, tile_idx, r_rem_tiles))
            splits[r_idx] += 1
            cur_cost += r_rem_cost
            cur_blocks += r_rem_tiles
            b_rem_cost -= r_rem_cost
            b_rem_blocks -= r_rem_tiles
            r_idx, tile_idx = r_idx + 1, 0
            _reload_row()

        # 3. AssignByBlock
        if stream_k and r_idx < n_rows:
            r = rows[r_idx]
            st = tile_idx
            while tile_idx < r.tiles:
                t_cost = r.tail_cost if tile_idx == r.tiles - 1 else r.normal_cost
                if cur_cost + t_cost <= limit + t_cost // FIA_TOLERANCE_DIVISOR:
                    cur_cost += t_cost
                    cur_blocks += 1
                    tile_idx += 1
                    r_rem_cost -= t_cost
                    r_rem_tiles -= 1
                    b_rem_cost -= t_cost
                    b_rem_blocks -= 1
                else:
                    break
            if tile_idx > st:
                c_slices.append((r.seq, r.m_block, st, tile_idx - st))
                splits[r_idx] += 1
                if tile_idx == r.tiles:
                    r_idx, tile_idx = r_idx + 1, 0
                    _reload_row()

        # 4. ForceAssign
        if cur_blocks == 0 and r_idx < n_rows:
            r = rows[r_idx]
            if stream_k:
                t_cost = r.tail_cost if tile_idx == r.tiles - 1 else r.normal_cost
                c_slices.append((r.seq, r.m_block, tile_idx, 1))
                splits[r_idx] += 1
                cur_cost += t_cost
                cur_blocks = 1
                tile_idx += 1
                r_rem_cost -= t_cost
                r_rem_tiles -= 1
                b_rem_cost -= t_cost
                b_rem_blocks -= 1
                if tile_idx == r.tiles:
                    r_idx, tile_idx = r_idx + 1, 0
                    _reload_row()
            else:
                c_slices.append((r.seq, r.m_block, tile_idx, r_rem_tiles))
                splits[r_idx] += 1
                cur_cost += r_rem_cost
                cur_blocks += r_rem_tiles
                b_rem_cost -= r_rem_cost
                b_rem_blocks -= r_rem_tiles
                r_idx, tile_idx = r_idx + 1, 0
                _reload_row()

        all_slices.append(tuple(c_slices))
        max_cost = max(max_cost, cur_cost)
        unassigned -= cur_cost

    return max(1, len(all_slices)), max_cost, tuple(all_slices), splits


def _assign_fia_fd_reducers(
    fd_tasks: tuple[tuple[int, int, int, int], ...],
    used_cores: int,
    aiv_per_aic: int,
    *,
    is_arch35: bool,
) -> tuple[tuple[tuple[int, int, int, int, int], ...], ...]:
    """Replay CANN SplitFD AIV assignment (split_core.cpp:659, split_core_v2.cpp:625)."""
    if not fd_tasks:
        return ()
    max_vectors = max(1, used_cores * max(1, aiv_per_aic))
    if is_arch35:
        total_load = sum(m_rows * sp for _, _, m_rows, sp in fd_tasks)
        avg_load = max(1, ceil_div(total_load, max_vectors))
        empty_vecs = max(0, max_vectors - len(fd_tasks))
        groups: list[tuple[tuple[int, int, int, int, int], ...]] = []
        for seq, m_block, m_rows, sp in fd_tasks:
            if empty_vecs == 0:
                groups.append(((seq, m_block, 0, m_rows, sp),))
                continue
            v_num = max(1, (sp * m_rows) // avg_load)
            avg_m = ceil_div(m_rows, v_num)
            v_num = min(ceil_div(m_rows, avg_m), empty_vecs + 1)
            for vid in range(v_num):
                h_off = vid * avg_m
                ch_h = m_rows - h_off if vid == v_num - 1 else avg_m
                groups.append(((seq, m_block, h_off, ch_h, sp),))
            empty_vecs -= v_num - 1
        if len(groups) > max_vectors:
            return tuple(tuple(task for group in groups[i::max_vectors] for task in group)
                         for i in range(max_vectors))
        return tuple(groups)

    units: list[tuple[int, int, int, int, int]] = []
    for seq, m_block, m_rows, sp in fd_tasks:
        parts = ceil_div(m_rows, FD_REDUCE_HEAD_GRAIN)
        for p in range(parts):
            h_off = p * FD_REDUCE_HEAD_GRAIN
            units.append((seq, m_block, h_off, min(FD_REDUCE_HEAD_GRAIN, m_rows - h_off), sp))
    vectors = min(len(units), max_vectors)
    load = sum(u[4] for u in units)
    threshold = load / vectors
    current = 0
    a22_groups: list[tuple[tuple[int, int, int, int, int], ...]] = []
    cur_group: list[tuple[int, int, int, int, int]] = []
    for unit in units:
        sp = unit[4]
        if (current > 0 and len(a22_groups) + 1 < vectors
                and sp > (threshold - current) * FIA_TOLERANCE_DIVISOR):
            a22_groups.append(tuple(cur_group))
            load -= current
            threshold = load / (vectors - len(a22_groups))
            current = 0
            cur_group = []
        cur_group.append(unit)
        current += sp
    if cur_group:
        a22_groups.append(tuple(cur_group))
    return tuple(a22_groups)


def resolve_fia_host_plan(
    *,
    sequences: tuple[tuple[int, int], ...],
    physical_heads: int,
    aic_count: int,
    aiv_per_aic: int = 2,
    is_arch35: bool,
    page_size: int = 0,
    paged: bool = False,
    s2_tile: int | None = None, kv_splits: int = 1, causal: bool = False,
) -> _FiaHostPlan:
    """Replay CANN Arch22/Arch35 FIA MLA tiling, SplitCore, and SplitFD reducer mapping."""
    batch = len(sequences)
    max_s1 = max((q for q, _ in sequences), default=1)
    if is_arch35:
        resolved_s2 = (
            min(FIA_ARCH35_S2_TILE, int(s2_tile))
            if s2_tile is not None and int(s2_tile) > 0
            else FIA_ARCH35_S2_TILE
        )
        m_tile, s2_tile_width, tol = FIA_ARCH35_M_TILE, resolved_s2, FIA_ARCH35_FD_TOLERANCE_BLOCKS
    else:
        s2_tile_width = (
            min(FIA_ARCH22_S2_TILE, int(s2_tile))
            if s2_tile is not None and int(s2_tile) > 0
            else FIA_ARCH22_S2_TILE
        )
        # fia_tiling_nonquant_mla.cpp:277-282 rounds S2 down to a multiple of PA blockSize.
        if paged and page_size > 0 and s2_tile_width > page_size and s2_tile_width % page_size != 0:
            s2_tile_width = (s2_tile_width // page_size) * page_size
        m_tile = FIA_ARCH22_M_TILE
        same_kv = len({kv for _, kv in sequences}) == 1
        s1_g = max_s1 * physical_heads
        if batch > 0 and aic_count > 0 and batch % aic_count != 0 and same_kv:
            lcm_val = (batch // gcd(batch, aic_count)) * aic_count
            split_of_s1g = lcm_val // batch
            if split_of_s1g > 0 and s1_g % split_of_s1g == 0:
                cand = s1_g // split_of_s1g
                if FIA_ARCH22_M_TILE_MIN <= cand <= m_tile:
                    m_tile = cand
        tol = 0

    rows_list: list[_FiaRowSpec] = []
    batch_ends: list[int] = []
    for seq, (q_len, kv_len) in enumerate(sequences):
        if q_len <= 0 or kv_len <= 0:
            continue
        total_m = q_len * physical_heads
        m_blocks = ceil_div(total_m, m_tile)
        for m_idx in range(m_blocks):
            m_rows = min(m_tile, total_m - m_idx * m_tile)
            end = kv_len - q_len + ceil_div(m_idx * m_tile + m_rows, physical_heads) if causal else kv_len
            tiles = ceil_div(end, s2_tile_width)
            tail_s2 = end - (tiles - 1) * s2_tile_width
            n_cost = _fia_block_cost(m_rows, s2_tile_width)
            t_cost = _fia_block_cost(m_rows, tail_s2)
            rows_list.append(_FiaRowSpec(seq, m_idx, m_rows, tiles, n_cost, t_cost, (tiles - 1) * n_cost + t_cost))
        batch_ends.append(len(rows_list))
    rows = tuple(rows_list)
    b_ends = tuple(batch_ends)
    total_blocks = sum(r.tiles for r in rows)
    if total_blocks <= 0:
        return _FiaHostPlan(m_tile, s2_tile_width, 1, False, 1, ((),), {}, ())

    if kv_splits < 1:
        raise ModelingError("mla_kv_splits_not_positive")
    if kv_splits > 1:
        row_parts = {(r.seq, r.m_block): min(kv_splits, r.tiles) for r in rows}
        used_cores = min(aic_count, sum(row_parts.values()))
        assignments: list[list[tuple[int, int, int, int]]] = [[] for _ in range(used_cores)]
        offset = 0
        for row in rows:
            parts = row_parts[row.seq, row.m_block]
            regular, tail = divmod(row.tiles, parts)
            start = 0
            for part in range(parts):
                length = regular + (part < tail)
                assignments[offset % used_cores].append((row.seq, row.m_block, start, length))
                start += length
                offset += 1
        tasks = tuple((r.seq, r.m_block, r.m_rows, n) for r in rows if (n := row_parts[r.seq, r.m_block]) > 1)
        reducers = _assign_fia_fd_reducers(tasks, used_cores, aiv_per_aic, is_arch35=is_arch35)
        return _FiaHostPlan(m_tile, s2_tile_width, used_cores, bool(tasks), max(row_parts.values()),
                            tuple(tuple(group) for group in assignments), row_parts, reducers)

    max_core = min(aic_count, total_blocks)
    root = isqrt(total_blocks * FIA_MIN_CORE_OFFSET_DEN + FIA_MIN_CORE_OFFSET_NUM)
    min_core = max(1, min((root + FIA_MIN_CORE_ROUND_NUM) // FIA_MIN_CORE_ROUND_DEN, max_core))
    best_used, best_cost, best_splits = 1, sys.maxsize, [1] * len(rows)
    best_slices: tuple[tuple[tuple[int, int, int, int], ...], ...] = ((),)
    for cores in range(min_core, max_core + 1):
        used, m_cost, slices, splits = _eval_fia_split_core(
            rows, b_ends, cores, stream_k=True, cost_limit=best_cost,
        )
        if m_cost < best_cost:
            best_used, best_cost, best_slices, best_splits = used, m_cost, slices, splits

    fd_on = max(best_splits, default=1) > 1
    if fd_on and tol > 0:
        no_used, no_cost, no_slices, no_splits = _eval_fia_split_core(rows, b_ends, best_used, stream_k=False)
        full_cost = _fia_block_cost(min(max_s1 * physical_heads, m_tile), s2_tile_width)
        if not ((no_cost - tol * full_cost) > best_cost):
            best_used, best_slices, best_splits, fd_on = no_used, no_slices, no_splits, False

    row_splits = {(r.seq, r.m_block): sp for r, sp in zip(rows, best_splits, strict=True)}
    fd_tasks = tuple(
        (r.seq, r.m_block, r.m_rows, sp)
        for r, sp in zip(rows, best_splits, strict=True) if sp > 1
    )
    fd_reducers = _assign_fia_fd_reducers(fd_tasks, best_used, aiv_per_aic, is_arch35=is_arch35)
    return _FiaHostPlan(
        m_tile, s2_tile_width, best_used, fd_on, max(best_splits, default=1),
        best_slices, row_splits, fd_reducers,
    )
