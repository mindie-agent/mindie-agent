# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed shared-KV attention work and split-core execution."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, count, pairwise
from math import ceil, isfinite, prod
from typing import Literal, ParamSpec, Protocol

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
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
    MemoryFootprintDelta,
    ParallelBranchSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, SharedKvParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import MS_PER_SECOND
from mindie_agent.sim.schema.structure_native import SPARSE_SHARED_KV_NATIVE_KIND

_NS_PER_MS = 1_000_000.0
FD_KEY_TILE_ROWS = 512
FD_M_BLOCK_COST = 6
FD_M_BLOCK_ROWS = 16
FD_S2_BLOCK_COST = 10
FD_S2_BLOCK_ROWS = 64
_FP32_BYTES = 4
SHAREDKV_HEADS = 64
SHAREDKV_WIDTH = 512
SHAREDKV_TOPK = 512
SHAREDKV_WINDOW = 128
SHAREDKV_PAGE_ROWS = 128
SHAREDKV_SCFA_RATIO = 4
SHAREDKV_CFA_RATIO = 128
SHAREDKV_METADATA_WORDS = 1024
_WORKSPACE_DIM_ALIGN = 32
_GATHER_SLOTS = 4
_GATHER_LENGTH_WORDS = 128
_SCHEDULE_FIELDS = 3
_INDEX_BYTES = 4
_SCFA_QK_QUERY_RELOAD_ROWS = 128
_SCFA_SOFTMAX_OPS_PER_SCORE = 8
_SCFA_SOFTMAX_OPS_PER_HEAD = 26
_SCFA_SOFTMAX_SFU_OPS_PER_SCORE = 1
_SCFA_SOFTMAX_SFU_OPS_PER_HEAD = 1
_SCFA_ACCUM_UPDATE_OPS_PER_ELEMENT = 3
_A5_DIRECT_UB_HEAD_DIM_LIMIT = 128
LAST_TILE_COST_INDEX = 3
OWNER_PLAN_CACHE_ENTRIES = 32
_Params = ParamSpec("_Params")
_QueryRanges = tuple[tuple[int, int], ...]


class _CachedQueryPartitions(Protocol[_Params]):
    def __call__(self, *args: _Params.args, **kwargs: _Params.kwargs) -> _QueryRanges: ...
    def cache_clear(self) -> None: ...


class _CacheDecorator(Protocol):
    def __call__(self, plan: Callable[_Params, _QueryRanges], /) -> _CachedQueryPartitions[_Params]: ...


class _CacheFactory(Protocol):
    def __call__(self, *, maxsize: int) -> _CacheDecorator: ...


_bounded_lru_cache: _CacheFactory = lru_cache


def _row_cost(position: int, context: int, window: int, ratio: float, topk: int, heads: int) -> tuple[int, int]:
    original = min(context + position + 1, window)
    selected = min(int((context + position + 1) // ratio), topk)
    m_cost = FD_M_BLOCK_COST * ((heads + (FD_M_BLOCK_ROWS - 1)) // FD_M_BLOCK_ROWS)
    cost = sum(m_cost * ((rows + (FD_KEY_TILE_ROWS - 1)) // FD_KEY_TILE_ROWS) + FD_S2_BLOCK_COST * ((rows + (FD_S2_BLOCK_ROWS - 1)) // FD_S2_BLOCK_ROWS)
               for rows in (original, selected))
    last_rows = ((selected or original) - 1) % FD_KEY_TILE_ROWS + 1
    return cost, m_cost + FD_S2_BLOCK_COST * ((last_rows + (FD_S2_BLOCK_ROWS - 1)) // FD_S2_BLOCK_ROWS)


def _cost_bands(
    query: int, context: int, window: int, ratio: float, topk: int, heads: int,
) -> tuple[tuple[int, int, int, int], ...]:
    # Every source cost transition is a 64-row boundary. The 512-row tile
    # boundary also belongs to this set, including its last-block reset.
    boundaries = {0, query}
    last_visible = context + query
    thresholds = chain(
        range(FD_S2_BLOCK_ROWS + 1, min(window, last_visible) + 1, FD_S2_BLOCK_ROWS),
        (ceil(ratio * rows) for rows in range(1, min(topk, int(last_visible // ratio)) + 1, FD_S2_BLOCK_ROWS)),
    )
    boundaries.update(position for threshold in thresholds
                      if 0 < (position := threshold - context - 1) < query)
    ordered = sorted(boundaries)
    return tuple((start, stop, *_row_cost(start, context, window, ratio, topk, heads))
                 for start, stop in pairwise(ordered))


@_bounded_lru_cache(maxsize=OWNER_PLAN_CACHE_ENTRIES)
def query_partitions(
    query: int, context: int, window: int, ratio: float, topk: int, heads: int, compute_units: int,
) -> _QueryRanges:
    """Return enabled owners' half-open query ranges, matching source metadata.

    With one sequence and no S2 split, the source first accepts the remaining
    batch if it fits. Otherwise it consumes whole rows while each next row fits
    the core limit plus half that row's last S2 block cost. Equal-cost runs can
    be consumed arithmetically without changing those integer comparisons.
    """
    if query == 0:
        return ()
    bands = _cost_bands(query, context, window, ratio, topk, heads)
    remaining = sum((stop - start) * cost for start, stop, cost, _ in bands)
    maximum = max(cost for _, _, cost, _ in bands)
    last_tolerance = bands[-1][LAST_TILE_COST_INDEX] // 2
    cursor = band_index = 0
    partitions = []
    for core in range(compute_units):
        if cursor == query:
            break
        limit = max(remaining // (compute_units - core), maximum)
        start = cursor
        if remaining <= limit + last_tolerance:
            partitions.append((start, query))
            break
        spent = 0
        while band_index < len(bands):
            _, stop, cost, last = bands[band_index]
            count = min(stop - cursor, max(0, (limit + last // 2 - spent) // cost))
            cursor += count
            spent += count * cost
            if cursor < stop:
                break
            band_index += 1
        partitions.append((start, cursor))
        remaining -= spent
    return tuple(partitions)


_SCFA_ABI = lookup_abi_signature(op_type=SPARSE_SHARED_KV_NATIVE_KIND)
if _SCFA_ABI is None or _SCFA_ABI.family != "sharedkv":
    raise RuntimeError("sharedkv_scfa_canonical_abi_missing")
_SCFA_SYMBOLS = frozenset((_SCFA_ABI.abi_id, *_SCFA_ABI.aliases))
_SCFA_ECOSYSTEM = _SCFA_ABI.ecosystem
SCFA_IMPLEMENTATION = "sharedkv_scfa"
_EMPTY_WORK = ResourceWorkTerms()
_DTYPE: dict[str, tuple[ComputePrecision, int, int]] = {
    "bf16": ("bf16", 16, 16), "fp16": ("fp16", 16, 16),
    "int8": ("int8", 8, 32), "w8a8": ("int8", 8, 32),
    "fp8": ("fp8_e4m3", 8, 32), "fp8_e4m3": ("fp8_e4m3", 8, 32),
    "fp8_e5m2": ("fp8_e5m2", 8, 32), "mxfp4": ("mxfp4", 4, 64),
}


def _align(value: int, unit: int) -> int:
    return (value + unit - 1) // unit * unit


def _row_bytes(width: int, dtype: tuple[ComputePrecision, int, int]) -> int:
    precision, bits, _ = dtype
    scales = ceil(width / 32) if precision == "mxfp4" else 0
    return ceil(width * bits / 8) + scales


@dataclass(frozen=True, slots=True)
class _Tile:
    region: Literal["prefix", "suffix", "compressed"]
    rows: int
    first: bool
    last: bool


def _tiles(prefix: int, suffix: int, compressed: bool) -> Iterator[tuple[_Tile, int]]:
    """Runs of full S2 tiles, with one online-softmax initialization and output."""
    regions: tuple[tuple[Literal["prefix", "suffix", "compressed"], int], ...] = (
        ("prefix", prefix), ("compressed" if compressed else "suffix", suffix),
    )
    first = True
    for region, rows in regions:
        full, tail = divmod(rows, FD_KEY_TILE_ROWS)
        final_region = region != "prefix" or not suffix
        if full and first:
            yield _Tile(region, FD_KEY_TILE_ROWS, True, final_region and full == 1 and not tail), 1
            first = False
            full -= 1
        if full:
            final_tile = final_region and not tail
            if full > final_tile:
                yield _Tile(region, FD_KEY_TILE_ROWS, False, False), full - final_tile
            if final_tile:
                yield _Tile(region, FD_KEY_TILE_ROWS, False, True), 1
        if tail:
            yield _Tile(region, tail, first, final_region), 1
            first = False


def _row_runs(start: int, stop: int, history: int, prefix_limit: int, suffix_limit: int,
              ratio: float, causal: bool) -> Iterator[tuple[int, int, int]]:
    """Collapse equal geometry after window or selected-row limits saturate."""
    position = start
    while position < stop:
        visible = history + (position + 1 if causal else stop)
        prefix = min(visible, prefix_limit)
        if suffix_limit > 0 and ratio > 1:
            suffix = min(int(visible // ratio), suffix_limit)
            next_suffix = max(1, ceil((suffix + 1) * ratio) - visible)
        else:
            suffix = 0
            next_suffix = stop - position
        run = stop - position
        if causal and prefix < prefix_limit:
            run = 1
        if causal and suffix < suffix_limit and ratio > 1:
            run = min(run, next_suffix)
        yield prefix, suffix, run
        position += run


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(p.port_name == name for p in ports)), EMPTY_SLOT)


def _primitive_rate(hw: ResolvedHardwareEnv, primitive: PrimitiveId, metric: str) -> float:
    band = hw.primitive_band(primitive, metric)
    if not band.found:
        band = hw.primitive_band(primitive, metric, stat="certified_upper_capacity")
    return band.value if band.found and band.value > 0 else 0.0


def _paged_burst_bytes(rows: int, row_bytes: int, page_rows: int, offset: int, burst_bytes: int) -> int:
    """Align each discontiguous page span independently to HBM burst granularity."""
    if rows <= 0 or row_bytes <= 0:
        return 0
    first = min(rows, page_rows - (offset % page_rows))
    remaining = rows - first
    full, tail = divmod(remaining, page_rows)
    return (
        _align(first * row_bytes, burst_bytes)
        + full * _align(page_rows * row_bytes, burst_bytes)
        + (_align(tail * row_bytes, burst_bytes) if tail else 0)
    )


@dataclass(frozen=True, slots=True)
class _OwnerRates:
    mte1_bytes_per_ms: float
    fixpipe_bytes_per_ms: float
    mte2_aic_bytes_per_ms: float
    cold_aic_hbm_bytes_per_ms: float
    mte2_aiv_per_aiv_bytes_per_ms: float
    mte3_per_aiv_bytes_per_ms: float
    gather_per_aiv_bytes_per_ms: float
    aiv_alu_per_aiv_ops_per_ms: float
    aiv_sfu_per_aiv_ops_per_ms: float


def _resolve_owner_rates(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, *, active_aic: int, latent_row: int,
) -> _OwnerRates:
    owners = max(1, active_aic)
    l0a = _primitive_rate(hw, "P02_load_data", "l1_to_l0a_bytes_per_s_per_aic")
    l0b = _primitive_rate(hw, "P02_load_data", "l1_to_l0b_bytes_per_s_per_aic")
    mte1_bps = arch.chip_pipe_rate("mte1", active_units=Slot.of(1))
    for measured in (l0a, l0b):
        if measured > 0:
            mte1_bps = min(mte1_bps, measured)
    fixpipe_nom = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(1))
    fixpipe_meas = _primitive_rate(hw, "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    fixpipe_bps = min(fixpipe_nom, fixpipe_meas) if fixpipe_meas > 0 else fixpipe_nom
    warm_aic = hw.warm_aic_mte2_bw(owners)
    mte2_aic_bps = (
        warm_aic.value / owners if warm_aic.found
        else arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(1))
    )
    cold_aic = hw.cold_aic_hbm_bw(owners)
    cold_aic_bps = cold_aic.value / owners if cold_aic.found else 0.0
    mte2_aiv_meas = _primitive_rate(hw, "P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    mte2_aiv_bps = (
        mte2_aiv_meas if mte2_aiv_meas > 0 else arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(1))
    )
    mte3_meas = _primitive_rate(hw, "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    mte3_bps = mte3_meas if mte3_meas > 0 else arch.chip_pipe_rate("mte3", active_units=Slot.of(1))
    gather = hw.gather_cold_bw(latent_row) if latent_row > 0 else hw.gather_cold_bw(arch.hbm_burst_granule_bytes)
    gather_per_aiv_bps = gather.value / arch.aiv_count if gather.found else 0.0
    vec_nom = arch.chip_pipe_rate("vector", active_units=Slot.of(1))
    peaks = dict(hw.vector_peaks_tflops)
    fp32_scale = peaks["vector"] / peaks["fp32"] if peaks.get("fp32") else 1.0
    alu_meas = _primitive_rate(hw, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    sfu_meas = _primitive_rate(hw, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    alu_ops_per_s = (min(vec_nom, alu_meas) if alu_meas > 0 else vec_nom) * fp32_scale
    sfu_ops_per_s = (min(vec_nom, sfu_meas) if sfu_meas > 0 else vec_nom) * fp32_scale
    return _OwnerRates(
        mte1_bytes_per_ms=mte1_bps / MS_PER_SECOND,
        fixpipe_bytes_per_ms=fixpipe_bps / MS_PER_SECOND,
        mte2_aic_bytes_per_ms=mte2_aic_bps / MS_PER_SECOND,
        cold_aic_hbm_bytes_per_ms=cold_aic_bps / MS_PER_SECOND,
        mte2_aiv_per_aiv_bytes_per_ms=mte2_aiv_bps / MS_PER_SECOND,
        mte3_per_aiv_bytes_per_ms=mte3_bps / MS_PER_SECOND,
        gather_per_aiv_bytes_per_ms=gather_per_aiv_bps / MS_PER_SECOND,
        aiv_alu_per_aiv_ops_per_ms=alu_ops_per_s / MS_PER_SECOND,
        aiv_sfu_per_aiv_ops_per_ms=sfu_ops_per_s / MS_PER_SECOND,
    )


@dataclass(frozen=True, slots=True)
class _Owner:
    die: int
    aic: int
    aivs: tuple[int, ...]
    stream: int
    sector: int
    spec: AttentionKernelSpec
    scratch_resident: bool
    input_resident: bool
    burst_bytes: int
    fixpipe_ms: float
    paired_ms: float
    cv_handoff_ms: float
    rates: _OwnerRates
    input_ports: tuple[TensorPortContract, ...]
    output_ports: tuple[TensorPortContract, ...]

    def stage(self, name: str, work: ResourceWorkTerms = _EMPTY_WORK, *,
              accesses: tuple[DirectionalHbmAccess, ...] = (), aiv: int | None = None,
              latency_ms: float = 0.0, random_gather: bool = False,
              sfu_fraction: float = 0.0) -> LeafStageSpec:
        candidates: tuple[tuple[PipeName, bool], ...] = (
            ("aic", bool(work.aic_flops)), ("mte1", bool(work.mte1_bytes)), ("fixpipe", bool(work.fixpipe_bytes)),
            ("aiv", bool(work.aiv_ops_by_dtype)), ("mte3", bool(work.mte3_bytes)),
        )
        pipes = [pipe for pipe, active in candidates if active]
        pipes.extend(access.copy_pipe for access in accesses)
        vector_owner = self.aivs if aiv is None else (self.aivs[aiv],)
        vec_units = len(vector_owner)
        placement = tuple(PipePlacement(pipe, vector_owner if pipe in {
            "aiv", "mte2_aiv", "mte3",
        } else (self.aic,)) for pipe in {pipe: None for pipe in pipes})
        rates = self.rates
        caps: list[PipeCapTerm] = []
        has_miss_read = any(access.direction == "read" and access.miss_bytes > 0 for access in accesses)
        if work.mte1_bytes and rates.mte1_bytes_per_ms > 0:
            caps.append(PipeCapTerm("mte1", rates.mte1_bytes_per_ms))
        if (work.fixpipe_bytes or any(a.copy_pipe == "fixpipe" for a in accesses)) and rates.fixpipe_bytes_per_ms > 0:
            caps.append(PipeCapTerm("fixpipe", rates.fixpipe_bytes_per_ms))
        if any(a.copy_pipe == "mte2_aic" for a in accesses):
            if rates.mte2_aic_bytes_per_ms > 0:
                caps.append(PipeCapTerm("mte2_aic", rates.mte2_aic_bytes_per_ms))
            if has_miss_read and rates.cold_aic_hbm_bytes_per_ms > 0:
                caps.append(PipeCapTerm("hbm_r", rates.cold_aic_hbm_bytes_per_ms))
        if any(a.copy_pipe == "mte2_aiv" for a in accesses):
            if rates.mte2_aiv_per_aiv_bytes_per_ms > 0:
                caps.append(PipeCapTerm("mte2_aiv", rates.mte2_aiv_per_aiv_bytes_per_ms * vec_units))
            if random_gather and has_miss_read and rates.gather_per_aiv_bytes_per_ms > 0:
                caps.append(PipeCapTerm("hbm_r", rates.gather_per_aiv_bytes_per_ms * vec_units))
        if (work.mte3_bytes or any(a.copy_pipe == "mte3" for a in accesses)) and rates.mte3_per_aiv_bytes_per_ms > 0:
            caps.append(PipeCapTerm("mte3", rates.mte3_per_aiv_bytes_per_ms * vec_units))
        if work.aiv_ops_by_dtype and rates.aiv_alu_per_aiv_ops_per_ms > 0:
            alu = rates.aiv_alu_per_aiv_ops_per_ms
            sfu = rates.aiv_sfu_per_aiv_ops_per_ms
            per_aiv = (
                1.0 / ((1.0 - sfu_fraction) / alu + sfu_fraction / sfu)
                if (sfu_fraction > 0 and sfu > 0) else alu
            )
            caps.append(PipeCapTerm("aiv", per_aiv * vec_units))
        return LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream,
                             caps=tuple(caps), placement=placement, hbm_accesses=accesses)

    def access(self, size: int, pipe: PipeName, *, direction: Literal["read", "write"] = "read",
               resident: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT,
               dram_bytes: int | None = None) -> DirectionalHbmAccess:
        # The runtime obtains copy demand from the access record for both
        # resident and off-chip traffic.
        dram = 0 if resident else (_align(size, self.burst_bytes) if dram_bytes is None else dram_bytes)
        return DirectionalHbmAccess(self.die, direction, size, size, size if resident else 0,
                                    0 if resident else size, self.sector, dram, pipe,
                                    operand_port=operand_port)

    def phase(self, tile: _Tile, repeats: int, *, prefix_offset: int) -> WavePhaseSpec:
        spec = self.spec
        heads = spec.num_q_heads
        qk, value = spec.head_dim, spec.v_head_dim
        q_dtype, kv_dtype, out_dtype = (_DTYPE[d] for d in (spec.query_dtype, spec.kv_dtype, spec.output_dtype))
        precision, _, reduction = q_dtype
        m = _align(heads, 16)
        n = _align(tile.rows, 16)
        k = _align(tile.rows, reduction)
        score_stride = _align(tile.rows, 32)
        q_b = _row_bytes(qk, q_dtype)
        k_b = _row_bytes(qk, kv_dtype)
        v_b = _row_bytes(value, kv_dtype)
        cache_resident = tile.region == "compressed" and self.scratch_resident
        score_b = m * n * 4
        pv_b = m * _align(value, 16) * 4
        state_b = heads * value * 4
        probability_b = heads * _row_bytes(score_stride, q_dtype)
        temporary = self.scratch_resident
        stages: list[LeafStageSpec] = []
        edges: list[SyncEdge] = []

        def add(
            name: str, work: ResourceWorkTerms = _EMPTY_WORK, *, predecessors: tuple[str, ...] = (),
            lagged_predecessors: tuple[str, ...] = (), accesses: tuple[DirectionalHbmAccess, ...] = (),
            aiv: int | None = None, latency_ms: float = 0.0, random_gather: bool = False,
            sfu_fraction: float = 0.0,
        ) -> None:
            stages.append(self.stage(
                name, work, accesses=accesses, aiv=aiv, latency_ms=latency_ms,
                random_gather=random_gather, sfu_fraction=sfu_fraction,
            ))
            edges.extend(SyncEdge(src, name) for src in predecessors)
            edges.extend(SyncEdge(src, name, "loop_lag", iteration_lag=1) for src in lagged_predecessors)

        def read(
            size: int, pipe: PipeName = "mte2_aic", *, resident: bool = False,
            operand_port: Slot[PortName] = EMPTY_SLOT, dram_bytes: int | None = None,
        ) -> DirectionalHbmAccess:
            return self.access(size, pipe, resident=resident, operand_port=operand_port, dram_bytes=dram_bytes)

        def write(
            size: int, pipe: PipeName = "mte3", *, resident: bool = False,
            operand_port: Slot[PortName] = EMPTY_SLOT,
        ) -> DirectionalHbmAccess:
            return self.access(size, pipe, direction="write", resident=resident, operand_port=operand_port)

        def vector(ops: int) -> ResourceWorkTerms:
            return ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),))

        publishes = []
        key_port: Slot[PortName] = EMPTY_SLOT
        value_port: Slot[PortName] = EMPTY_SLOT
        if tile.region == "compressed":
            compressed = _operand_port(self.input_ports, "cmp_kv", "compressed_kv")
            indices = _operand_port(self.input_ports, "cmp_sparse_indices", "sparse_indices", "indices")
            # ProcessVec0L assigns adjacent pairs, rounding the first half
            # up to an even split point, including partial top-k rows.
            rows_per_lane = _align(ceil(tile.rows / 2), 2)
            row_payload = k_b if spec.num_kv_heads == 1 and qk == value else k_b + v_b
            row_burst = _align(row_payload, self.burst_bytes)
            for lane, rows in enumerate((min(tile.rows, rows_per_lane), max(0, tile.rows - rows_per_lane))):
                if rows:
                    subblock = min(lane, len(self.aivs) - 1)
                    # K and V share the same payload for latent MLA. Each randomly
                    # indexed row issues its own burst-aligned HBM transaction.
                    payload = rows * row_payload
                    table = _operand_port(self.input_ports, "cmp_block_table")
                    idx_width = next((p.physical_bytes // max(1, prod(p.logical_shape)) for p in self.input_ports
                                      if indices == Slot.of(PortName(p.port_name))), _INDEX_BYTES)
                    aux: tuple[DirectionalHbmAccess, ...] = (read(rows * idx_width, "mte2_aiv", operand_port=indices),)
                    if table.present:
                        aux += (read(rows * _INDEX_BYTES, "mte2_aiv", operand_port=table),)
                    add(f"gather{lane}", accesses=(
                        read(payload, "mte2_aiv", operand_port=compressed, dram_bytes=rows * row_burst), *aux,
                    ), aiv=subblock, random_gather=True)
                    add(f"publish{lane}", accesses=(write(payload, resident=temporary),),
                        aiv=subblock, predecessors=(f"gather{lane}",), latency_ms=self.paired_ms)
                    publishes.append(f"publish{lane}")
        else:
            cache = (_operand_port(self.input_ports, "ori_kv", "prefix_kv", "kv_prefix", "kv")
                     if tile.region == "prefix" else
                     _operand_port(self.input_ports, "cmp_kv", "suffix_kv", "kv_suffix", "ori_kv", "kv"))
            key_port = cache if cache.present else _operand_port(self.input_ports, "key", "k")
            value_port = cache if cache.present else _operand_port(self.input_ports, "value", "v")

        query_port = _operand_port(self.input_ports, "query", "q")
        table_accesses: tuple[DirectionalHbmAccess, ...] = ()
        page_offset = prefix_offset if tile.region == "prefix" else 0
        if tile.region != "compressed":
            page_table = _operand_port(self.input_ports, "ori_block_table" if tile.region == "prefix" else "cmp_block_table")
            if page_table.present:
                entries = ceil((page_offset + tile.rows) / SHAREDKV_PAGE_ROWS)
                table_accesses = (read(entries * _INDEX_BYTES, operand_port=page_table),)
        k_dram = (
            _paged_burst_bytes(tile.rows, k_b, SHAREDKV_PAGE_ROWS, page_offset, self.burst_bytes)
            if table_accesses else None
        )
        add("qk_load", accesses=(read(heads * q_b, resident=self.input_resident and not tile.first, operand_port=query_port),
                                 read(tile.rows * k_b, resident=cache_resident, operand_port=key_port, dram_bytes=k_dram),
                                 *table_accesses),
            predecessors=tuple(publishes))
        add("qk", ResourceWorkTerms(aic_flops=((precision, 2 * m * n * _align(qk, reduction)),),
                                   mte1_bytes=(m * ceil(tile.rows / _SCFA_QK_QUERY_RELOAD_ROWS) + n) * q_b),
            predecessors=("qk_load",))
        add("scores", accesses=(write(score_b, "fixpipe", resident=temporary),),
            predecessors=("qk",), latency_ms=self.fixpipe_ms + self.cv_handoff_ms)
        add("score_read", accesses=(read(heads * score_stride * _FP32_BYTES, "mte2_aiv", resident=temporary),),
            predecessors=("scores",))
        softmax_ops = heads * (_SCFA_SOFTMAX_OPS_PER_SCORE * tile.rows + _SCFA_SOFTMAX_OPS_PER_HEAD)
        softmax_sfu = heads * (_SCFA_SOFTMAX_SFU_OPS_PER_SCORE * tile.rows + _SCFA_SOFTMAX_SFU_OPS_PER_HEAD)
        add("softmax", vector(softmax_ops), predecessors=("score_read",),
            lagged_predecessors=() if tile.first else ("accum_store",),
            sfu_fraction=softmax_sfu / softmax_ops if softmax_ops else 0.0)
        add("probability", accesses=(write(probability_b, resident=temporary),),
            predecessors=("softmax",), latency_ms=self.cv_handoff_ms)
        value_resident = cache_resident or (self.input_resident and key_port.present and key_port == value_port)
        # Both DataCopyPA calls look up the page table. The second call
        # reuses that owner's table entries and latent tile when resident.
        pv_tables = tuple(read(a.logical_bytes, resident=self.input_resident, operand_port=a.operand_port)
                          for a in table_accesses)
        v_dram = (
            _paged_burst_bytes(tile.rows, v_b, SHAREDKV_PAGE_ROWS, page_offset, self.burst_bytes)
            if table_accesses else None
        )
        add("pv_load", accesses=(read(tile.rows * v_b, resident=value_resident, operand_port=value_port, dram_bytes=v_dram),
                                 read(heads * _row_bytes(tile.rows, q_dtype), resident=temporary), *pv_tables),
            predecessors=("probability",))
        add("pv", ResourceWorkTerms(aic_flops=((precision, 2 * m * _align(value, 16) * k),),
                                   mte1_bytes=4 * m * _row_bytes(k, q_dtype) + k * v_b), predecessors=("pv_load",))
        add("pv_store", accesses=(write(pv_b, "fixpipe", resident=temporary),),
            predecessors=("pv",), latency_ms=self.fixpipe_ms + self.cv_handoff_ms)
        state_reads = (read(state_b, "mte2_aiv", resident=temporary),) * (1 if tile.first else 2)
        add("accum_read", accesses=state_reads, predecessors=("pv_store",))
        state_ops = 1 if tile.first else _SCFA_ACCUM_UPDATE_OPS_PER_ELEMENT
        add("accum", vector(heads * value * (state_ops + (2 if tile.last else 0))), predecessors=("accum_read",))
        output_bytes = heads * _row_bytes(value, out_dtype) if tile.last else state_b
        lse = heads * 4 if tile.last and spec.return_lse else 0
        output_port = _operand_port(self.output_ports, "output", "out", "attention_out") if tile.last else EMPTY_SLOT
        stores: tuple[DirectionalHbmAccess, ...] = (
            write(output_bytes, resident=temporary and not tile.last, operand_port=output_port),
        )
        if lse:
            stores += (write(lse, operand_port=_operand_port(self.output_ports, "lse", "softmax_lse")),)
        add("accum_store", accesses=stores, predecessors=("accum",))
        return WavePhaseSpec("s2", tuple(stages), tuple(edges), repeats)


def _branch_runs(branch: ParallelBranchSpec) -> Iterator[tuple[LeafStageSpec, int]]:
    yield from ((stage, 1) for stage in branch.stages)
    for wave in branch.tile_waves:
        yield from wave.stage_runs()


def _totals(branches: list[ParallelBranchSpec], precision: ComputePrecision) -> tuple[ResourceWorkTerms, int, int]:
    cube = vector = mte1 = 0.0
    l2 = misses = 0
    copies: Counter[PipeName] = Counter()
    dram: Counter[str] = Counter()
    for stage, mult in chain.from_iterable(map(_branch_runs, branches)):
        cube += stage.work.total_aic_flops * mult
        vector += stage.work.total_aiv_ops * mult
        mte1 += stage.work.mte1_bytes * mult
        for access in stage.hbm_accesses:
            dram[access.direction] += int(access.dram_service_bytes) * mult
            copies[access.copy_pipe] += access.aligned_bytes * mult
            l2 += access.hit_bytes * mult
            misses += access.miss_bytes * mult
    return ResourceWorkTerms(aic_flops=((precision, cube),) if cube else (),
                             aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                             mte1_bytes=mte1, mte2_aic_bytes=copies["mte2_aic"], mte2_aiv_bytes=copies["mte2_aiv"],
                             mte3_bytes=copies["mte3"], fixpipe_bytes=copies["fixpipe"], hbm_read_bytes=dram["read"],
                             hbm_write_bytes=dram["write"], l2_bytes=l2), l2, misses


def _sequence_waves(owner: _Owner, spec: AttentionKernelSpec, shared: SharedKvParams,
                    query: int, history: int, start: int, stop: int,
                    signature: Iterator[int]) -> Iterator[TileWaveSpec]:
    compressed = shared.cmp_ratio > 1 and shared.cmp_ratio != SHAREDKV_CFA_RATIO
    prefix = spec.window_size if shared.cmp_ratio > 1 else shared.prefix_tokens
    visible_history = history if spec.causal else history + query - stop
    for prefix_rows, suffix_rows, repeats in _row_runs(
        start, stop, visible_history, prefix, shared.suffix_tokens, shared.cmp_ratio, spec.causal,
    ):
        prefix_offset = max(0, visible_history + start + 1 - prefix_rows) % SHAREDKV_PAGE_ROWS
        phases = tuple(owner.phase(tile, tiles, prefix_offset=prefix_offset)
                       for tile, tiles in _tiles(prefix_rows, suffix_rows, compressed))
        start += repeats
        if phases:
            if len(phases) == 1:
                phases = (replace(phases[0], repeat_count=phases[0].repeat_count * repeats),)
                repeats = 1
            yield TileWaveSpec(next(signature), (owner.aic,), phases, slots_depth=2, wave_repeats=repeats)


_Job = tuple[int, int, int, int]


def _owner_jobs(
    spec: AttentionKernelSpec, shared: SharedKvParams, cores: tuple[int, ...],
) -> list[tuple[int, list[_Job]]]:
    """先按请求再按查询行分摊。每个核消费连续区间，不会切开 S2。"""
    window = spec.window_size if shared.cmp_ratio > 1 else shared.prefix_tokens
    args = (window, shared.cmp_ratio, shared.suffix_tokens, spec.num_q_heads)
    sequences = tuple((q, kv - q) for q, kv in spec.sequences if q)
    if not sequences:
        return []
    if len(sequences) == 1:
        q, history = sequences[0]
        spans = query_partitions(q, history, *args, len(cores))
        return [(cores[i], [(q, history, start, end)]) for i, (start, end) in enumerate(spans)]
    batches = tuple(_cost_bands(q, h, *args) for q, h in sequences)
    remaining = [sum((end - start) * cost for start, end, cost, _ in bands) for bands in batches]
    maximum = max(cost for bands in batches for _, _, cost, _ in bands)
    total, request, cursor, band = sum(remaining), 0, 0, 0
    result = []
    for index, core in enumerate(cores):
        if request == len(sequences):
            break
        budget = max(maximum, total // (len(cores) - index))
        jobs = []
        while request < len(sequences):
            q, history = sequences[request]
            bands = batches[request]
            if remaining[request] <= budget + bands[-1][LAST_TILE_COST_INDEX] // 2:
                jobs.append((q, history, cursor, q))
                budget -= remaining[request]
                total -= remaining[request]
                request += 1
                cursor = band = 0
                continue
            start = cursor
            while band < len(bands):
                _, end, cost, last = bands[band]
                count = min(end - cursor, max(0, (budget + last // 2) // cost))
                cursor += count
                budget -= count * cost
                remaining[request] -= count * cost
                total -= count * cost
                if cursor < end:
                    break
                band += 1
            if cursor > start:
                jobs.append((q, history, start, cursor))
            break
        if jobs:
            result.append((core, jobs))
    if total or request != len(sequences):
        raise ModelingError("sharedkv_owner_partition_incomplete")
    return result


def _validate_native_call(op: PhysicalKernelOp, spec: AttentionKernelSpec, shared: SharedKvParams) -> None:
    """校验 PA_ND 生产调用；SWA 仅消费窗口 ori_kv，CFA/SCFA 仅允许 cmp_ratio in {4, 128}。"""
    ratio = shared.cmp_ratio
    batch = len(spec.sequences)
    ports = {p.port_name: p for p in op.input_ports}
    swa_only = shared.suffix_tokens == 0 and "cmp_kv" not in ports
    if (spec.phase != "decode" or spec.head_dim != SHAREDKV_WIDTH or spec.num_q_heads != SHAREDKV_HEADS
            or spec.window_size != SHAREDKV_WINDOW or spec.query_dtype != "bf16"
            or spec.query_tokens != batch or batch != shared.shared_batch_size
            or batch != spec.batch_size or any(q != 1 for q, _ in spec.sequences)
            or shared.prefix_reuse_applied or shared.prefix_tokens != SHAREDKV_WINDOW):
        raise ModelingError("sharedkv_decode_geometry_unsupported")
    if swa_only:
        if ratio != 1 or "cmp_sparse_indices" in ports:
            raise ModelingError("sharedkv_decode_geometry_unsupported")
    elif ratio not in (SHAREDKV_SCFA_RATIO, SHAREDKV_CFA_RATIO):
        raise ModelingError("sharedkv_decode_geometry_unsupported")
    total = max(kv for _, kv in spec.sequences)
    suffix = 0 if swa_only else (SHAREDKV_TOPK if ratio == SHAREDKV_SCFA_RATIO else int(total // ratio))
    if shared.suffix_tokens != suffix:
        raise ModelingError("sharedkv_compressed_rows_mismatch")
    required: dict[str, tuple[str, tuple[int, ...]]] = {
        "q": ("bf16", (batch, SHAREDKV_HEADS, SHAREDKV_WIDTH)),
        "sinks": ("fp32", (SHAREDKV_HEADS,)),
        "metadata": ("int32", (SHAREDKV_METADATA_WORDS,)),
        "cu_seqlens_q": ("int32", (batch + 1,)),
        "seqused_kv": ("int32", (batch,)),
    }
    if not swa_only and ratio == SHAREDKV_SCFA_RATIO:
        required["cmp_sparse_indices"] = "int32", (batch, 1, SHAREDKV_TOPK)
    planes: tuple[tuple[str, float], ...] = (("ori", 1),) if swa_only else (("ori", 1), ("cmp", ratio))
    for kind, compression in planes:
        pages = [ceil((kv // compression) / SHAREDKV_PAGE_ROWS) for _, kv in spec.sequences]
        required[kind + "_kv"] = "bf16", (sum(pages), SHAREDKV_PAGE_ROWS, 1, SHAREDKV_WIDTH)
        required[kind + "_block_table"] = "int32", (batch, max(pages))
    if len(ports) != len(op.input_ports) or {k: (v.dtype.value, v.logical_shape) for k, v in ports.items()} != required:
        raise ModelingError("sharedkv_abi_input_shape_mismatch")
    if tuple((p.port_name, p.dtype.value, p.logical_shape) for p in op.output_ports) != (
        ("out", "bf16", (batch, SHAREDKV_HEADS, SHAREDKV_WIDTH)), ("softmax_lse", "fp32", (0,)),
    ):
        raise ModelingError("sharedkv_abi_output_shape_mismatch")


@dataclass(frozen=True, slots=True)
class SharedKvKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        if spec.kind != "attention" or spec.variant != "sharedkv" or not spec.sharedkv.present:
            raise ValueError("sharedkv_requires_attention_spec")
        shared = spec.sharedkv.value
        if not hw.microarch.present:
            raise ValueError("sharedkv_requires_die_microarchitecture")
        arch = hw.microarch.value
        port_names = frozenset(p.port_name for p in op.input_ports)
        if (not isfinite(shared.cmp_ratio) or shared.cmp_ratio < 1 or shared.prefix_tokens < 0
                or shared.suffix_tokens < 0 or shared.shared_batch_size < 1 or spec.num_kv_heads != 1
                or min(spec.num_q_heads, spec.head_dim, spec.v_head_dim) < 1
                or (shared.cmp_ratio == 1 and (shared.suffix_tokens > 0 or "cmp_kv" in port_names))
                or (shared.cmp_ratio > 1 and spec.window_size < 1)):
            raise ValueError("sharedkv_invalid_geometry")
        if spec.query_tokens and not spec.sequences:
            raise ValueError("sharedkv_requires_local_sequence_lengths")
        if not all(0 <= q <= kv for q, kv in spec.sequences):
            raise ValueError("sharedkv_invalid_sequence_lengths")
        if op.hccl_group.present or (
            spec.cp.present and (spec.cp.value.pcp_degree > 1 or spec.cp.value.dcp_degree > 1)
        ):
            raise ValueError("sharedkv_requires_local_attention")
        if any(dtype not in _DTYPE for dtype in (spec.query_dtype, spec.kv_dtype, spec.output_dtype)):
            raise ValueError("sharedkv_unsupported_dtype")
        dtype = _DTYPE[spec.query_dtype]
        if _DTYPE[spec.kv_dtype] != dtype:
            raise ValueError("sharedkv_requires_matching_q_and_kv_precision")
        peak = hw.native_cube_peak_tflops(dtype[0])
        abi = op.validate_executable_abi()
        if abi.implementation_id == SCFA_IMPLEMENTATION:
            native = abi.launch_path == "ascend_custom_ops"
            if (abi.abi_id not in _SCFA_SYMBOLS or abi.aclnn_symbol not in _SCFA_SYMBOLS
                    or (not native and abi.launch_path != _SCFA_ECOSYSTEM)):
                raise ModelingError("sharedkv_scfa_abi_symbol_mismatch")
            if (hw.soc_arch not in {"A2", "A3", "A5"} or dtype[0] not in {"bf16", "fp16"}
                    or not spec.causal or spec.head_dim != spec.v_head_dim or spec.return_lse
                    or spec.output_dtype != spec.query_dtype):
                raise ValueError("sharedkv_scfa_abi_geometry_unsupported")
            if native:
                if hw.soc_arch not in {"A3", "A5"}:
                    raise ModelingError("sharedkv_decode_architecture_unsupported")
                _validate_native_call(op, spec, shared)
            elif (shared.cmp_ratio <= 1 or spec.phase != "prefill" or len(spec.sequences) != 1):
                raise ValueError("sharedkv_scfa_abi_geometry_unsupported")
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute"))
        core_ids = stream.aic_core_partition or tuple(range(arch.aic_count))
        allowed_aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        fixpipe_ms = hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0) / _NS_PER_MS
        row = _row_bytes(spec.head_dim, dtype)
        value_row = _row_bytes(spec.v_head_dim, dtype)
        latent_row = row if spec.head_dim == spec.v_head_dim else row + value_row
        assignments = _owner_jobs(spec, shared, core_ids)
        heads = _align(spec.num_q_heads, FD_M_BLOCK_ROWS)
        # sparse_attn_sharedkv_tiling.cpp:1618-1664 reserves two score,
        # probability, PV and accumulator slots on every launched AIC.
        # Only indexed gathers reserve the additional four payload buffers.
        indexed = shared.cmp_ratio > 1 and shared.cmp_ratio != SHAREDKV_CFA_RATIO
        per_owner = 2 * heads * (
            FD_KEY_TILE_ROWS * _FP32_BYTES + _row_bytes(FD_KEY_TILE_ROWS, dtype)
            + 2 * _align(spec.v_head_dim, _WORKSPACE_DIM_ALIGN) * _FP32_BYTES
        )
        if indexed:
            per_owner += _GATHER_SLOTS * (
                FD_KEY_TILE_ROWS * latent_row + _GATHER_LENGTH_WORDS * _FP32_BYTES * 2
            )
        scratch = per_owner * arch.aic_count if assignments else 0
        # Only enabled owners touch their allocations. Keep the local K/V
        # tile and query live across QK/PV if that set fits; spills still
        # execute the same instructions through global memory.
        inputs_live = len(assignments) * (spec.num_q_heads * row + FD_KEY_TILE_ROWS * latent_row)
        capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
        active_scratch = per_owner * len(assignments)
        resident = shared.scratch_policy == "resident" and active_scratch + inputs_live <= capacity
        reuse = shared.scratch_policy == "resident" and inputs_live <= capacity
        l2_working_set = (active_scratch if resident else 0) + (inputs_live if reuse else 0)
        paired_ms = 0.0
        cv_handoff_ms = 0.0
        if assignments:
            latency = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns")
            if not latency.found:
                raise ModelingError("sync_latency_unpriced:P13_crosscore_sync:mode2_paired_ns")
            paired_ms = latency.value / _NS_PER_MS
            mode4 = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns")
            cv_handoff_ms = (
                mode4.value / _NS_PER_MS
                if (arch.has_l0c_to_ub and mode4.found and spec.head_dim <= _A5_DIRECT_UB_HEAD_DIM_LIMIT)
                else paired_ms
            )
        rates = _resolve_owner_rates(hw, arch, active_aic=len(assignments), latent_row=latent_row)
        branches = []
        signature = count()
        for branch_id, (aic, jobs) in enumerate(assignments):
            aivs = tuple(aiv for aiv in (2 * aic, 2 * aic + 1) if aiv in allowed_aivs)
            if not aivs:
                raise ValueError("sharedkv_requires_paired_aiv_partition")
            owner = _Owner(op.occurrence_key[2], aic, aivs, op.stream_id, arch.l2_sector_bytes,
                           spec, resident, reuse, arch.hbm_burst_granule_bytes, fixpipe_ms, paired_ms,
                           cv_handoff_ms, rates, op.input_ports, op.output_ports)
            sinks = tuple(owner.stage(f"sinks{lane}", aiv=lane, accesses=(owner.access(
                spec.num_q_heads * _FP32_BYTES, "mte2_aiv", operand_port=_operand_port(op.input_ports, "sinks"),
            ),)) for lane in range(len(aivs)))
            if "metadata" in port_names:
                cursor_words = _SCHEDULE_FIELDS * (1 + bool(aic))
                # Enabled owners read both endpoints (except owner zero)
                # and a pair of cumulative query lengths per request.
                schedule = owner.stage("read_schedule", accesses=(
                    owner.access((1 + cursor_words) * _INDEX_BYTES, "mte2_aic",
                                 operand_port=Slot.of(PortName("metadata"))),
                    owner.access(len(jobs) * 2 * _INDEX_BYTES, "mte2_aic",
                                 operand_port=Slot.of(PortName("cu_seqlens_q"))),
                    owner.access(len(jobs) * _INDEX_BYTES, "mte2_aic",
                                 operand_port=Slot.of(PortName("seqused_kv"))),
                ))
                sinks = (schedule, *sinks)
            waves = tuple(wave for q, history, start, stop in jobs
                          for wave in _sequence_waves(owner, spec, shared, q, history, start, stop, signature))
            branches.append(ParallelBranchSpec(f"aic{aic}_branch{branch_id}", op.stream_id, sinks, tile_waves=waves))
        work, l2, misses = _totals(branches, dtype[0])
        read_us = work.hbm_read_bytes / (arch.hbm_read_gbps * 1_000)
        write_us = work.hbm_write_bytes / (arch.hbm_write_gbps * 1_000)
        hbm = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
        vector = work.vector_time_us(dict(hw.vector_peaks_tflops))
        fixpipe = work.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe") if work.fixpipe_bytes else 0.0
        compute = max(work.total_aic_flops / (peak * 1e6), vector, fixpipe)
        if l2:
            l2_rate = (arch.chip_pipe_rate("l2") if "l2" in dict(arch.pipe_rates_per_s)
                       else hw.l2_service_bytes_per_s)
            if not isfinite(l2_rate) or l2_rate <= 0:
                raise ModelingError("sharedkv_l2_service_unpriced")
            hbm = max(hbm, l2 * 1e6 / l2_rate)
        bound = TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm))
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        ))
        lineage = CaptureAndCalibrationLineage(op.occurrence_key, op.source_logical_ids, op.family,
                                               abi.implementation_id, abi.aclnn_symbol, "MIX", capture, bound,
                                               hw.primitive_binding.manifest_sha256, abi.upstream_source_ref)
        memory = MemoryFootprintDelta(workspace_peak_bytes=max(scratch, op.workspace_bytes),
                                      l2_working_set_bytes=l2_working_set,
                                      l2_hit_bytes=l2, l2_miss_bytes=misses,
                                      hbm_read_bytes=int(work.hbm_read_bytes), hbm_write_bytes=int(work.hbm_write_bytes))
        return LeafExecutionProgram(op.occurrence_key, op.family, abi.implementation_id,
                                    "parallel_branches", work, lineage, stream, op.output_ports,
                                    branches=tuple(branches), memory_delta=memory,
                                    use_c11_wave_accel=bool(work.total_aic_flops))


SHAREDKV_DESCRIPTOR = LeafKernelDescriptor(
    "sharedkv", frozenset({"attention"}), frozenset({SCFA_IMPLEMENTATION}),
    SharedKvKernel(), supports_periodic_waves=True,
    upstream_sources=("csrc/attention/sparse_attn_sharedkv",),
)
