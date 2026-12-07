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

import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, count, pairwise
from math import ceil, isfinite, isqrt
from typing import Literal, ParamSpec, Protocol

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import ResolvedHardwareEnv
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
from mindie_agent.sim.schema.structure_native import SPARSE_SHARED_KV_NATIVE_KIND

_NS_PER_MS = 1_000_000.0
FD_KEY_TILE_ROWS = 512
FD_M_BLOCK_COST = 6
FD_M_BLOCK_ROWS = 16
FD_S2_BLOCK_COST = 10
FD_S2_BLOCK_ROWS = 64
_FP32_BYTES = 4
_SCFA_GATHER_METADATA_BYTES_PER_ROW = 8
_SCFA_QK_QUERY_RELOAD_ROWS = 128
_SCFA_SOFTMAX_OPS_PER_SCORE = 8
_SCFA_SOFTMAX_OPS_PER_HEAD = 26
_SCFA_ACCUM_UPDATE_OPS_PER_ELEMENT = 3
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
        if ratio > 1:
            suffix = min(int(visible // ratio), suffix_limit)
            next_suffix = max(1, ceil((suffix + 1) * ratio) - visible)
        else:
            suffix = min(visible - prefix, suffix_limit)
            next_suffix = prefix_limit - visible + 1 if visible < prefix_limit else 1
        run = stop - position
        if causal and prefix < prefix_limit:
            run = 1
        if causal and suffix < suffix_limit:
            run = min(run, next_suffix)
        yield prefix, suffix, run
        position += run


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(p.port_name == name for p in ports)), EMPTY_SLOT)


@dataclass(frozen=True, slots=True)
class _Owner:
    die: int
    aic: int
    aivs: tuple[int, ...]
    stream: int
    sector: int
    spec: AttentionKernelSpec
    scratch_resident: bool
    prefix_resident: bool
    fixpipe_ms: float
    paired_ms: float
    input_ports: tuple[TensorPortContract, ...]
    output_ports: tuple[TensorPortContract, ...]

    def stage(self, name: str, work: ResourceWorkTerms = _EMPTY_WORK, *,
              accesses: tuple[DirectionalHbmAccess, ...] = (), aiv: int | None = None,
              latency_ms: float = 0.0) -> LeafStageSpec:
        candidates: tuple[tuple[PipeName, bool], ...] = (
            ("aic", bool(work.aic_flops)), ("mte1", bool(work.mte1_bytes)), ("fixpipe", bool(work.fixpipe_bytes)),
            ("aiv", bool(work.aiv_ops_by_dtype)), ("mte3", bool(work.mte3_bytes)),
        )
        pipes = [pipe for pipe, active in candidates if active]
        pipes.extend(access.copy_pipe for access in accesses)
        vector_owner = (self.aivs[0 if aiv is None else aiv],)
        placement = tuple(PipePlacement(pipe, vector_owner if pipe in {
            "aiv", "mte2_aiv", "mte3",
        } else (self.aic,)) for pipe in {pipe: None for pipe in pipes})
        return LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream,
                             placement=placement, hbm_accesses=accesses)

    def access(self, size: int, pipe: PipeName, *, direction: Literal["read", "write"] = "read",
               resident: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
        # The runtime obtains copy demand from the access record for both
        # resident and off-chip traffic.
        return DirectionalHbmAccess(self.die, direction, size, size, size if resident else 0,
                                    0 if resident else size, self.sector, 0 if resident else size, pipe,
                                    operand_port=operand_port)

    def phase(self, tile: _Tile, repeats: int) -> WavePhaseSpec:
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
        cache_resident = ((tile.region == "compressed" and self.scratch_resident)
                          or (tile.region == "prefix" and self.prefix_resident))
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
            aiv: int | None = None, latency_ms: float = 0.0,
        ) -> None:
            stages.append(self.stage(name, work, accesses=accesses, aiv=aiv, latency_ms=latency_ms))
            edges.extend(SyncEdge(src, name) for src in predecessors)
            edges.extend(SyncEdge(src, name, "loop_lag", iteration_lag=1) for src in lagged_predecessors)

        def read(
            size: int, pipe: PipeName = "mte2_aic", *, resident: bool = False,
            operand_port: Slot[PortName] = EMPTY_SLOT,
        ) -> DirectionalHbmAccess:
            return self.access(size, pipe, resident=resident, operand_port=operand_port)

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
            rows_per_lane = FD_KEY_TILE_ROWS // 2
            for lane, rows in enumerate((min(tile.rows, rows_per_lane), max(0, tile.rows - rows_per_lane))):
                if rows:
                    subblock = min(lane, len(self.aivs) - 1)
                    # K and V share the same payload for latent MLA.
                    payload = rows * (k_b if spec.num_kv_heads == 1 and qk == value else k_b + v_b)
                    add(f"gather{lane}", accesses=(
                        read(payload, "mte2_aiv", operand_port=compressed),
                        read(rows * _SCFA_GATHER_METADATA_BYTES_PER_ROW, "mte2_aiv", operand_port=indices),
                    ), aiv=subblock)
                    add(f"publish{lane}", accesses=(write(payload, resident=temporary),),
                        aiv=subblock, predecessors=(f"gather{lane}",), latency_ms=self.paired_ms)
                    publishes.append(f"publish{lane}")
        else:
            cache = (_operand_port(self.input_ports, "ori_kv", "prefix_kv", "kv_prefix", "kv")
                     if tile.region == "prefix" else
                     _operand_port(self.input_ports, "suffix_kv", "kv_suffix", "ori_kv", "kv"))
            key_port = cache if cache.present else _operand_port(self.input_ports, "key", "k")
            value_port = cache if cache.present else _operand_port(self.input_ports, "value", "v")

        query_port = _operand_port(self.input_ports, "query", "q")
        add("qk_load", accesses=(read(heads * q_b, operand_port=query_port),
                                 read(tile.rows * k_b, resident=cache_resident, operand_port=key_port)),
            predecessors=tuple(publishes))
        add("qk", ResourceWorkTerms(aic_flops=((precision, 2 * m * n * _align(qk, reduction)),),
                                   mte1_bytes=(m * ceil(tile.rows / _SCFA_QK_QUERY_RELOAD_ROWS) + n) * q_b),
            predecessors=("qk_load",))
        add("scores", accesses=(write(score_b, "fixpipe", resident=temporary),),
            predecessors=("qk",), latency_ms=self.fixpipe_ms + self.paired_ms)
        add("score_read", accesses=(read(heads * score_stride * _FP32_BYTES, "mte2_aiv", resident=temporary),),
            predecessors=("scores",))
        softmax_ops = heads * (_SCFA_SOFTMAX_OPS_PER_SCORE * tile.rows + _SCFA_SOFTMAX_OPS_PER_HEAD)
        add("softmax", vector(softmax_ops), predecessors=("score_read",),
            lagged_predecessors=() if tile.first else ("accum_store",))
        add("probability", accesses=(write(probability_b, resident=temporary),),
            predecessors=("softmax",), latency_ms=self.paired_ms)
        add("pv_load", accesses=(read(tile.rows * v_b, resident=cache_resident, operand_port=value_port),
                                   read(heads * _row_bytes(tile.rows, q_dtype), resident=temporary)),
            predecessors=("probability",))
        add("pv", ResourceWorkTerms(aic_flops=((precision, 2 * m * _align(value, 16) * k),),
                                   mte1_bytes=4 * m * _row_bytes(k, q_dtype) + k * v_b), predecessors=("pv_load",))
        add("pv_store", accesses=(write(pv_b, "fixpipe", resident=temporary),),
            predecessors=("pv",), latency_ms=self.fixpipe_ms + self.paired_ms)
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


def _totals(branches: list[ParallelBranchSpec], precision: ComputePrecision) -> tuple[ResourceWorkTerms, int]:
    cube = vector = mte1 = 0.0
    l2 = 0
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
    return ResourceWorkTerms(aic_flops=((precision, cube),) if cube else (),
                             aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                             mte1_bytes=mte1, mte2_aic_bytes=copies["mte2_aic"], mte2_aiv_bytes=copies["mte2_aiv"],
                             mte3_bytes=copies["mte3"], fixpipe_bytes=copies["fixpipe"], hbm_read_bytes=dram["read"],
                             hbm_write_bytes=dram["write"], l2_bytes=l2), l2


def _sequence_waves(owner: _Owner, spec: AttentionKernelSpec, shared: SharedKvParams,
                    query: int, history: int, start: int, stop: int,
                    signature: Iterator[int]) -> Iterator[TileWaveSpec]:
    compressed = shared.cmp_ratio > 1
    prefix = spec.window_size if compressed else shared.prefix_tokens
    visible_history = history if spec.causal else history + query - stop
    for prefix_rows, suffix_rows, repeats in _row_runs(
        start, stop, visible_history, prefix, shared.suffix_tokens, shared.cmp_ratio, spec.causal,
    ):
        phases = tuple(owner.phase(tile, tiles) for tile, tiles in _tiles(prefix_rows, suffix_rows, compressed))
        if phases:
            if len(phases) == 1:
                phases = (replace(phases[0], repeat_count=phases[0].repeat_count * repeats),)
                repeats = 1
            yield TileWaveSpec(next(signature), (owner.aic,), phases, slots_depth=2, wave_repeats=repeats)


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
        if (not isfinite(shared.cmp_ratio) or shared.cmp_ratio < 1 or shared.prefix_tokens < 0
                or shared.suffix_tokens < 0 or shared.shared_batch_size < 1 or spec.num_kv_heads != 1
                or min(spec.num_q_heads, spec.head_dim, spec.v_head_dim) < 1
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
            if (abi.abi_id not in _SCFA_SYMBOLS or abi.aclnn_symbol not in _SCFA_SYMBOLS
                    or abi.launch_path != _SCFA_ECOSYSTEM):
                raise ModelingError("sharedkv_scfa_abi_symbol_mismatch")
            if (hw.soc_arch not in {"A2", "A3"} or dtype[0] not in {"bf16", "fp16"} or shared.cmp_ratio <= 1
                    or spec.phase != "prefill" or not spec.causal or len(spec.sequences) != 1
                    or spec.head_dim != spec.v_head_dim or spec.return_lse or spec.output_dtype != spec.query_dtype):
                raise ValueError("sharedkv_scfa_abi_geometry_unsupported")
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute"))
        core_ids = stream.aic_core_partition or tuple(range(arch.aic_count))
        allowed_aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        fixpipe_ms = hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0) / _NS_PER_MS
        row = _row_bytes(spec.head_dim, dtype)
        value_row = _row_bytes(spec.v_head_dim, dtype)
        latent_row = row if spec.head_dim == spec.v_head_dim else row + value_row
        if shared.cmp_ratio == 1 and shared.prefix_reuse_applied and shared.shared_batch_size > 1:
            assignments = []
            for i, start in enumerate(range(0, len(spec.sequences), shared.shared_batch_size)):
                group = spec.sequences[start:start + shared.shared_batch_size]
                jobs = [(q, kv - q, 0, q) for q, kv in group if q]
                if jobs:
                    prefix_rows = min(shared.prefix_tokens, max(q + history for q, history, _, _ in jobs))
                    assignments.append((core_ids[i % len(core_ids)], jobs, prefix_rows * latent_row))
        else:
            jobs_by_core: list[list[tuple[int, int, int, int]]] = [[] for _ in core_ids]
            for q, kv in spec.sequences:
                history = kv - q
                prefix_limit = spec.window_size if shared.cmp_ratio > 1 else shared.prefix_tokens
                partitions = query_partitions(q, history, prefix_limit, shared.cmp_ratio,
                                              shared.suffix_tokens, spec.num_q_heads, len(core_ids))
                for owner_index, (start, stop) in enumerate(partitions):
                    jobs_by_core[owner_index].append((q, history, start, stop))
            assignments = [(aic, jobs, 0) for aic, jobs in zip(core_ids, jobs_by_core, strict=True) if jobs]
        heads = _align(spec.num_q_heads, 16)
        # Two score/probability/accumulator slots and four gathered-KV slots.
        per_owner = (4 * FD_KEY_TILE_ROWS * latent_row
                     + 2 * (heads * FD_KEY_TILE_ROWS * 4 + heads * _row_bytes(FD_KEY_TILE_ROWS, dtype)
                            + 2 * heads * _align(spec.v_head_dim, 16) * 4) + 4096)
        scratch = per_owner * len(assignments)
        resident = shared.scratch_policy == "resident"
        l2_working_set = (scratch if resident else 0) + sum(size for _, _, size in assignments)
        if l2_working_set > arch.l2_bytes * arch.l2_effective_fraction:
            raise ValueError("sharedkv_working_set_exceeds_l2_capacity")
        paired_ms = 0.0
        if assignments:
            latency = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns")
            if not latency.found:
                raise ModelingError("sync_latency_unpriced:P13_crosscore_sync:mode2_paired_ns")
            paired_ms = latency.value / _NS_PER_MS
        branches = []
        signature = count()
        for branch_id, (aic, jobs, prefix_bytes) in enumerate(assignments):
            aivs = tuple(aiv for aiv in (2 * aic, 2 * aic + 1) if aiv in allowed_aivs)
            if not aivs:
                raise ValueError("sharedkv_requires_paired_aiv_partition")
            owner = _Owner(op.occurrence_key[2], aic, aivs, op.stream_id, arch.l2_sector_bytes,
                           spec, resident, bool(prefix_bytes), fixpipe_ms, paired_ms, op.input_ports, op.output_ports)
            sinks = tuple(owner.stage(f"sinks{lane}", aiv=lane, accesses=(owner.access(
                spec.num_q_heads * _FP32_BYTES, "mte2_aiv", operand_port=_operand_port(op.input_ports, "sinks"),
            ),)) for lane in range(len(aivs)))
            if prefix_bytes:
                prefix_port = _operand_port(op.input_ports, "ori_kv", "prefix_kv", "kv_prefix", "kv")
                sinks += (owner.stage("load_shared_prefix", accesses=(
                    owner.access(prefix_bytes, "mte2_aic", operand_port=prefix_port),
                )),)
            waves = tuple(wave for q, history, start, stop in jobs
                          for wave in _sequence_waves(owner, spec, shared, q, history, start, stop, signature))
            branches.append(ParallelBranchSpec(f"aic{aic}_branch{branch_id}", op.stream_id, sinks, tile_waves=waves))
        work, l2 = _totals(branches, dtype[0])
        read_us = work.hbm_read_bytes / (arch.hbm_read_gbps * 1_000)
        write_us = work.hbm_write_bytes / (arch.hbm_write_gbps * 1_000)
        hbm = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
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
                                      l2_hit_bytes=l2, l2_miss_bytes=int(work.total_hbm_bytes),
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


COST_M_WEIGHT = 6


COST_M_GRANULARITY = 16


COST_S2_WEIGHT = 10


COST_S2_GRANULARITY = 64


FA_TOLERANCE_RATIO = 2


MIN_CORE_OFFSET_NUM = 1


MIN_CORE_OFFSET_DEN = 4


MIN_CORE_ROUND_NUM = 1


MIN_CORE_ROUND_DEN = 2


ARCH22_GQA_DECODE_MAX_S1 = 16


ARCH22_GQA_GROUP_STEP = 5


ARCH22_GQA_SINNER_TABLE = (8192, 4096, 2048)


ARCH22_GQA_M_BASE_THRESHOLDS = (
    (512, 512),
    (1024, 256),
    (2048, 128),
    (4096, 64),
)


ARCH22_GQA_M_BASE_FALLBACK = 32


ARCH22_ALIGN_ELEMS = 16


ARCH22_CV_RATIO = 2


ARCH22_WIDE_PANEL = 256


ARCH22_PFA_WIDE_DIM_THRESHOLD = 200


ARCH22_PFA_WIDE_SOUTER = 64


ARCH22_PFA_STD_SOUTER = 128


ARCH22_PFA_STD_SINNER = 256


ARCH22_PFA_WIDE_SINNER = 512


ARCH22_PFA_D512_SINNER = 256


ARCH22_PFA_UB_SOUTER_ROWS = 8


ARCH22_MIN_M_TILE = 16


ARCH22_MIN_S2_TILE = 64


ARCH22_L1_BYTES = 512 * 1024


ARCH22_L0C_BYTES = 128 * 1024


ARCH22_UB_BYTES = 192 * 1024


ARCH22_L1_K_SLOTS_D512 = 2


ARCH22_L1_K_SLOTS_STD = 1


ARCH22_UB_BUFFER_SLOTS = 2


ARCH35_CV_RATIO = 2


ARCH35_SOUTER_64 = 64


ARCH35_SOUTER_32 = 32


ARCH35_SOUTER_16 = 16


ARCH35_SINNER_128 = 128


ARCH35_SINNER_256 = 256


ARCH35_MIN_S2_TILE = 64


ARCH35_GQA_DIM_128 = 128


ARCH35_WIDE_PANEL = 256


ARCH35_L2_PRESSURE_FACTOR = 2


ARCH35_BF16_BYTES = 2


ARCH35_PFA_MERGE_QG_LIMIT = 64


ARCH35_FD_TOLERANCE_BLOCKS = 9


ARCH35_FD_LEAST_BLOCKS = 0


ARCH35_L1_BYTES = 512 * 1024


ARCH35_L0C_BYTES = 256 * 1024


ARCH35_UB_BYTES = 256 * 1024


ARCH35_P_L1_SLOTS = 3


ARCH35_KV_L1_SLOTS = 2


ARCH35_PV_UB_SLOTS = 2


FP32_BYTES_SC = 4


ONLINE_STATS_BYTES_PER_ROW = 8


FIA_TILE_HALVING_DIVISOR = 2


FIA_WIDTH_BUCKETS_SC = (64, 128, 192, 256, 512)


FIA_DTYPE_ALIASES_SC = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
}


@dataclass(frozen=True, slots=True)
class CorePartition:
    """Resolved CANN host-tiling decision for one FIA GQA or MLA call."""

    m_tile: int
    s2_tile: int
    used_cores: int
    fd_splits_per_row: int
    fd_enabled: bool
    s1_out_split: bool
    pfa_merge: bool
    max_core_cost: int
    total_blocks: int
    max_blocks_per_core: int = 0
    ub_souter_rows: int = 0
    tiling_key: str = ""
    c2_via_gm: bool = False
    l1_footprint_bytes: int = 0
    ub_footprint_bytes: int = 0
    l0_footprint_bytes: int = 0


def _width_bucket_tag(dim: int) -> str:
    for limit in FIA_WIDTH_BUCKETS_SC:
        if dim <= limit:
            return f"d{limit}"
    return f"d{dim}"


def _tiling_key(arch_tag: str, *, is_decode: bool, head_dim: int, v_head_dim: int, dtype: str) -> str:
    phase_tag = "dec" if is_decode else "pref"
    token = dtype.strip().lower()
    if not token:
        raise ModelingError("fia_tiling_key_requires_dtype")
    norm_dtype = FIA_DTYPE_ALIASES_SC.get(token, token)
    return f"{arch_tag}_{phase_tag}_{_width_bucket_tag(head_dim)}_{_width_bucket_tag(v_head_dim)}_{norm_dtype}"


def block_cost(m_rows: int, s2_cols: int) -> int:
    """CANN split_core CalcCost(m, n) = 6*ceil(m/16) + 10*ceil(n/64)."""
    return (
        COST_M_WEIGHT * ceil(m_rows / COST_M_GRANULARITY)
        + COST_S2_WEIGHT * ceil(s2_cols / COST_S2_GRANULARITY)
    )


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _min_search_cores(total_blocks: int, max_cores: int) -> int:
    # Exact integer equivalent of floor(sqrt(total_blocks + 0.25) + 0.5)
    root = isqrt(total_blocks * MIN_CORE_OFFSET_DEN + MIN_CORE_OFFSET_NUM)
    candidate = (root + MIN_CORE_ROUND_NUM) // MIN_CORE_ROUND_DEN
    return max(1, min(candidate, max_cores))


@dataclass(frozen=True, slots=True)
class _RowSpec:
    tiles: int
    normal_cost: int
    tail_cost: int

    @property
    def total_cost(self) -> int:
        if self.tiles <= 0:
            return 0
        return (self.tiles - 1) * self.normal_cost + self.tail_cost

    def tile_cost(self, idx: int) -> int:
        return self.tail_cost if idx == self.tiles - 1 else self.normal_cost


def _eval_split_plan(
    rows: tuple[_RowSpec, ...],
    core_num: int,
    *,
    stream_k: bool,
    cost_limit: int | None = None,
) -> tuple[int, int, int]:
    """Replay CANN CalcSplitPlan; return (used_cores, max_cost, max_splits_on_any_row)."""
    total_cost = sum(r.total_cost for r in rows)
    if core_num <= 0 or total_cost <= 0:
        return 1, 0, 1
    max_row_cost = max((r.total_cost for r in rows), default=0)
    row_idx = 0
    tile_idx = 0
    rem_row_tiles = rows[0].tiles
    rem_row_cost = rows[0].total_cost
    unassigned = total_cost
    used = 0
    max_cost = 0
    splits_per_row = [0] * len(rows)

    for c_idx in range(core_num):
        if cost_limit is not None and max_cost > cost_limit:
            return used, max_cost, max(splits_per_row, default=1)
        if row_idx >= len(rows) or unassigned <= 0:
            break
        avg = unassigned // (core_num - c_idx)
        limit = avg if stream_k else max(avg, max_row_cost)
        cur_cost = 0
        cur_blocks = 0

        # 1. Assign whole rows while within half of the row's final block cost.
        while row_idx < len(rows) and tile_idx == 0:
            r_cost = rem_row_cost
            row_tol = rows[row_idx].tail_cost // FA_TOLERANCE_RATIO
            if limit + row_tol >= cur_cost + r_cost:
                cur_cost += r_cost
                cur_blocks += rem_row_tiles
                splits_per_row[row_idx] += 1
                row_idx += 1
                if row_idx < len(rows):
                    tile_idx = 0
                    rem_row_tiles = rows[row_idx].tiles
                    rem_row_cost = rows[row_idx].total_cost
            else:
                break

        # 2. Assign individual S2 tiles when streamK / FlashDecode is active.
        if stream_k and row_idx < len(rows):
            took_cur_row = False
            while row_idx < len(rows):
                t_cost = rows[row_idx].tile_cost(tile_idx)
                if limit + t_cost // FA_TOLERANCE_RATIO >= cur_cost + t_cost:
                    cur_cost += t_cost
                    cur_blocks += 1
                    tile_idx += 1
                    rem_row_tiles -= 1
                    rem_row_cost -= t_cost
                    if rem_row_tiles == 0:
                        splits_per_row[row_idx] += 1
                        took_cur_row = False
                        row_idx += 1
                        if row_idx < len(rows):
                            tile_idx = 0
                            rem_row_tiles = rows[row_idx].tiles
                            rem_row_cost = rows[row_idx].total_cost
                    else:
                        took_cur_row = True
                else:
                    break
            if took_cur_row and row_idx < len(rows):
                splits_per_row[row_idx] += 1

        # 3. Force at least one block (or row if no streamK) to guarantee progress.
        if cur_blocks == 0 and row_idx < len(rows):
            if stream_k:
                t_cost = rows[row_idx].tile_cost(tile_idx)
                cur_cost += t_cost
                cur_blocks += 1
                tile_idx += 1
                rem_row_tiles -= 1
                rem_row_cost -= t_cost
                if rem_row_tiles == 0:
                    splits_per_row[row_idx] += 1
                    row_idx += 1
                    if row_idx < len(rows):
                        tile_idx = 0
                        rem_row_tiles = rows[row_idx].tiles
                        rem_row_cost = rows[row_idx].total_cost
                else:
                    splits_per_row[row_idx] += 1
            else:
                cur_cost += rem_row_cost
                cur_blocks += rem_row_tiles
                splits_per_row[row_idx] += 1
                row_idx += 1
                if row_idx < len(rows):
                    tile_idx = 0
                    rem_row_tiles = rows[row_idx].tiles
                    rem_row_cost = rows[row_idx].total_cost

        used += 1
        max_cost = max(max_cost, cur_cost)
        unassigned -= cur_cost

    # Any trailing unassigned tiles fall onto the final core.
    if row_idx < len(rows) and unassigned > 0:
        max_cost = max(max_cost, unassigned)
    max_splits = max(1, max(splits_per_row, default=1))
    return max(1, used), max_cost, max_splits


def _search_split_core(
    rows: tuple[_RowSpec, ...],
    aic_count: int,
    *,
    stream_k: bool,
    fd_tolerance_blocks: int,
    fd_least_blocks: int,
    full_block_cost: int,
) -> tuple[int, int, int, bool]:
    total_blocks = sum(r.tiles for r in rows)
    if total_blocks <= 0:
        return 1, 0, 1, False
    max_core = min(aic_count, total_blocks)
    min_core = _min_search_cores(total_blocks, max_core)
    best_used = 1
    best_cost = sys.maxsize
    best_splits = 1
    for cores in range(min_core, max_core + 1):
        used, max_cost, max_splits = _eval_split_plan(
            rows, cores, stream_k=stream_k, cost_limit=best_cost,
        )
        if max_cost < best_cost:
            best_used, best_cost, best_splits = used, max_cost, max_splits
    fd_enabled = stream_k and best_splits > 1
    if fd_enabled and (fd_tolerance_blocks > 0 or fd_least_blocks > 0):
        no_used, no_cost, _ = _eval_split_plan(rows, best_used, stream_k=False)
        keep_fd = (
            no_cost > fd_least_blocks * full_block_cost
            and (no_cost - fd_tolerance_blocks * full_block_cost) > best_cost
        )
        if not keep_fd:
            return no_used, no_cost, 1, False
    return best_used, best_cost, best_splits, fd_enabled


def _build_rows(
    sequences: tuple[tuple[int, int], ...],
    num_kv_heads: int,
    group_size: int,
    m_tile: int,
    s2_tile: int,
    *,
    causal: bool = False,
    is_s1g: bool = True,
) -> tuple[_RowSpec, ...]:
    rows: list[_RowSpec] = []
    for q_len, kv_len in sequences:
        if q_len <= 0 or kv_len <= 0:
            continue
        total_m = q_len * group_size
        m_rects = ceil(total_m / m_tile)
        full_tiles = ceil(kv_len / s2_tile)
        tail_s2 = kv_len - (full_tiles - 1) * s2_tile
        for _ in range(num_kv_heads):
            for r_idx in range(m_rects):
                m_first = r_idx * m_tile
                m_rows = min(m_tile, total_m - m_first)
                if causal:
                    # split_core_v2.cpp:125-165 & split_core.cpp:128-166:
                    # right-aligned causal upper bound per M-tile (isS1G vs BNSD).
                    m_last = m_first + m_rows - 1
                    if is_s1g:
                        s1_last = m_last // group_size
                    elif m_first // q_len == m_last // q_len:
                        s1_last = m_last % q_len
                    else:
                        s1_last = q_len
                    s2_last = s1_last + (kv_len - q_len)
                    if s2_last < 0:
                        continue
                    tiles = min(s2_last, kv_len - 1) // s2_tile + 1
                else:
                    tiles = full_tiles
                row_tail_s2 = tail_s2 if tiles == full_tiles else s2_tile
                rows.append(_RowSpec(
                    tiles=tiles,
                    normal_cost=block_cost(m_rows, s2_tile),
                    tail_cost=block_cost(m_rows, row_tail_s2),
                ))
    return tuple(rows)


def _arch22_prefill_footprints(
    m_tile: int, s2_tile: int, head_dim: int, v_head_dim: int, ub_souter_rows: int,
) -> tuple[int, int, int]:
    """Compute Arch22 per-AIC (L1, L0C) and per-AIV UB footprints in bytes."""
    k_panel = min(head_dim, ARCH22_WIDE_PANEL)
    v_panel = min(v_head_dim, ARCH22_WIDE_PANEL)
    k_slots = ARCH22_L1_K_SLOTS_D512 if max(head_dim, v_head_dim) > ARCH22_WIDE_PANEL else ARCH22_L1_K_SLOTS_STD
    l1_req = (
        m_tile * head_dim * ARCH35_BF16_BYTES
        + k_slots * s2_tile * k_panel * ARCH35_BF16_BYTES
        + m_tile * s2_tile * ARCH35_BF16_BYTES
    )
    l0c_req = m_tile * max(s2_tile, v_panel) * FP32_BYTES_SC
    ub_rows = max(1, min(ub_souter_rows, max(1, m_tile // ARCH22_CV_RATIO)))
    ub_req = ARCH22_UB_BUFFER_SLOTS * (
        ub_rows * s2_tile * (FP32_BYTES_SC + ARCH35_BF16_BYTES)
        + ub_rows * v_head_dim * FP32_BYTES_SC
        + ub_rows * ONLINE_STATS_BYTES_PER_ROW
    )
    return l1_req, l0c_req, ub_req


def _arch35_prefill_footprints(
    m_tile: int, s2_tile: int, head_dim: int, v_head_dim: int, *, c2_via_gm: bool,
) -> tuple[int, int, int]:
    """Compute Arch35 per-AIC (L1, L0C) and per-AIV UB footprints in bytes."""
    k_panel = min(head_dim, ARCH35_WIDE_PANEL)
    v_panel = min(v_head_dim, ARCH35_WIDE_PANEL)
    l1_req = (
        m_tile * head_dim * ARCH35_BF16_BYTES
        + ARCH35_KV_L1_SLOTS * s2_tile * k_panel * ARCH35_BF16_BYTES
        + ARCH35_KV_L1_SLOTS * s2_tile * v_panel * ARCH35_BF16_BYTES
        + ARCH35_P_L1_SLOTS * m_tile * s2_tile * ARCH35_BF16_BYTES
    )
    l0c_req = m_tile * max(s2_tile, v_panel) * FP32_BYTES_SC
    aiv_rows = max(1, m_tile // ARCH35_CV_RATIO)
    pv_ub = aiv_rows * v_panel * FP32_BYTES_SC * (1 if c2_via_gm else ARCH35_PV_UB_SLOTS)
    ub_req = (
        aiv_rows * s2_tile * (FP32_BYTES_SC + ARCH35_BF16_BYTES)
        + aiv_rows * v_head_dim * FP32_BYTES_SC
        + pv_ub
        + aiv_rows * ONLINE_STATS_BYTES_PER_ROW
    )
    return l1_req, l0c_req, ub_req


def _fit_arch22_prefill_tile(
    *, head_dim: int, v_head_dim: int, max_s2: int, block_size: int, paged: bool,
    l1_cap: int, l0c_cap: int, ub_cap: int,
) -> tuple[int, int, int, int, int, int]:
    """Select Arch22 PFA/FIA prefill (m_base, s_inner, ub_souter_rows) fitting SRAM."""
    aligned_d = _align_up(max(head_dim, v_head_dim), ARCH22_ALIGN_ELEMS)
    if aligned_d >= ARCH22_PFA_WIDE_DIM_THRESHOLD:
        m_base = ARCH22_PFA_WIDE_SOUTER
        s_start = ARCH22_PFA_D512_SINNER if max(head_dim, v_head_dim) > ARCH22_WIDE_PANEL else ARCH22_PFA_WIDE_SINNER
        ub_rows = ARCH22_PFA_UB_SOUTER_ROWS
    else:
        m_base = ARCH22_PFA_STD_SOUTER
        s_start = ARCH22_PFA_STD_SINNER
        ub_rows = ARCH22_PFA_UB_SOUTER_ROWS
    s_inner = min(s_start, max(ARCH22_MIN_S2_TILE, max_s2))
    if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
        s_inner = max(block_size, (s_inner // block_size) * block_size)
    while True:
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(m_base, s_inner, head_dim, v_head_dim, ub_rows)
        if l1_req <= l1_cap and l0c_req <= l0c_cap and ub_req <= ub_cap:
            break
        if s_inner > ARCH22_MIN_S2_TILE:
            s_inner = max(ARCH22_MIN_S2_TILE, s_inner // FIA_TILE_HALVING_DIVISOR)
            if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
                s_inner = max(block_size, (s_inner // block_size) * block_size)
        elif m_base > ARCH22_MIN_M_TILE:
            m_base = max(ARCH22_MIN_M_TILE, m_base // FIA_TILE_HALVING_DIVISOR)
            ub_rows = min(ub_rows, max(1, m_base // ARCH22_CV_RATIO))
        else:
            break
    s_inner = min(s_inner, max(1, max_s2))
    l1_req, l0c_req, ub_req = _arch22_prefill_footprints(m_base, s_inner, head_dim, v_head_dim, ub_rows)
    return m_base, s_inner, ub_rows, l1_req, l0c_req, ub_req


def resolve_arch22_fia_gqa_tiling(
    *,
    sequences: tuple[tuple[int, int], ...],
    num_heads: int,
    num_kv_heads: int,
    block_size: int,
    paged: bool,
    aic_count: int,
    layout: str,
    causal: bool = False,
    head_dim: int = ARCH35_GQA_DIM_128,
    v_head_dim: int | None = None,
    is_decode: bool | None = None,
    dtype: str = "bf16",
    l1_bytes: int | None = None,
    l0c_bytes: int | None = None,
    ub_bytes: int | None = None,
) -> CorePartition:
    """Replay Arch22 FiaTilingNonQuant + PFA wide-D + split_core::SplitCore."""
    dv = head_dim if v_head_dim is None else v_head_dim
    group = num_heads // num_kv_heads
    max_s1 = max((q for q, _ in sequences), default=1)
    max_s2 = max((kv for _, kv in sequences), default=1)
    token_layout = layout in {"TND", "NTD"}
    is_decode_eff = (
        (max_s1 <= ARCH22_GQA_DECODE_MAX_S1 and not token_layout)
        if is_decode is None else bool(is_decode)
    )
    splitfuse = token_layout and (paged or block_size > 0) and (is_decode_eff or len(sequences) > 1)
    l1_cap = l1_bytes if (l1_bytes is not None and l1_bytes > 0) else ARCH22_L1_BYTES
    l0c_cap = l0c_bytes if (l0c_bytes is not None and l0c_bytes > 0) else ARCH22_L0C_BYTES
    ub_cap = ub_bytes if (ub_bytes is not None and ub_bytes > 0) else ARCH22_UB_BYTES
    ub_souter_rows = 0
    if is_decode_eff and not splitfuse and max_s1 <= ARCH22_GQA_DECODE_MAX_S1:
        idx = min(group // ARCH22_GQA_GROUP_STEP, len(ARCH22_GQA_SINNER_TABLE) - 1)
        s_inner = ARCH22_GQA_SINNER_TABLE[idx]
        if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
            s_inner = (s_inner // block_size) * block_size
        s_inner = min(s_inner, max(1, max_s2))
        aligned = _align_up(s_inner, ARCH22_ALIGN_ELEMS)
        m_base = ARCH22_GQA_M_BASE_FALLBACK
        for limit, m_val in ARCH22_GQA_M_BASE_THRESHOLDS:
            if aligned <= limit:
                m_base = m_val
                break
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(
            min(m_base, max_s1 * group), s_inner, head_dim, dv,
            max(1, min(m_base, max_s1 * group) // ARCH22_CV_RATIO),
        )
    else:
        m_base, s_inner, ub_souter_rows, l1_req, l0c_req, ub_req = _fit_arch22_prefill_tile(
            head_dim=head_dim, v_head_dim=dv, max_s2=max_s2,
            block_size=block_size, paged=paged,
            l1_cap=l1_cap, l0c_cap=l0c_cap, ub_cap=ub_cap,
        )

    is_s1g = layout != "BNSD"
    rows = _build_rows(sequences, num_kv_heads, group, m_base, s_inner, causal=causal, is_s1g=is_s1g)
    if splitfuse and is_decode_eff and (l1_req > l1_cap or l0c_req > l0c_cap or ub_req > ub_cap):
        raise ValueError("arch22_paged_fia_decode_tile_exceeds_sram")
    allow_stream_k = not splitfuse or len(sequences) * num_kv_heads < aic_count
    used, max_cost, splits, fd_on = _search_split_core(
        rows, aic_count, stream_k=allow_stream_k, fd_tolerance_blocks=0, fd_least_blocks=0,
        full_block_cost=block_cost(min(max_s1 * group, m_base), s_inner),
    )
    total_blocks = sum(r.tiles for r in rows)
    return CorePartition(
        m_tile=m_base, s2_tile=s_inner, used_cores=used, fd_splits_per_row=splits,
        fd_enabled=fd_on, s1_out_split=False, pfa_merge=False,
        max_core_cost=max_cost, total_blocks=total_blocks,
        max_blocks_per_core=ceil(total_blocks / max(1, used)),
        ub_souter_rows=ub_souter_rows,
        tiling_key=_tiling_key("arch22_fia", is_decode=is_decode_eff, head_dim=head_dim, v_head_dim=dv, dtype=dtype),
        c2_via_gm=True,
        l1_footprint_bytes=l1_req,
        ub_footprint_bytes=ub_req,
        l0_footprint_bytes=l0c_req,
    )


def resolve_arch35_fia_gqa_tiling(
    *,
    sequences: tuple[tuple[int, int], ...],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    block_size: int,
    paged: bool,
    aic_count: int,
    l2_bytes: int,
    causal: bool,
    is_decode: bool = True,
    layout: str | None = None,
    dtype: str = "bf16",
    l1_bytes: int | None = None,
    l0c_bytes: int | None = None,
    ub_bytes: int | None = None,
) -> CorePartition:
    """Replay Arch35 FiaTilingNonQuantArch35 + CheckS1OutSplit fallback + split_core_v2."""
    group = num_heads // num_kv_heads
    batch = len(sequences)
    max_s1 = max((q for q, _ in sequences), default=1)
    max_s2 = max((kv for _, kv in sequences), default=1)
    max_d = max(head_dim, v_head_dim)
    eff_s2 = (ceil(max_s2 / block_size) * block_size) if (paged and block_size > 0) else max_s2
    l1_cap = l1_bytes if (l1_bytes is not None and l1_bytes > 0) else ARCH35_L1_BYTES
    l0c_cap = l0c_bytes if (l0c_bytes is not None and l0c_bytes > 0) else ARCH35_L0C_BYTES
    ub_cap = ub_bytes if (ub_bytes is not None and ub_bytes > 0) else ARCH35_UB_BYTES
    c2_via_gm = (not is_decode) and v_head_dim > ARCH35_GQA_DIM_128
    tkey = _tiling_key("arch35_fia", is_decode=is_decode, head_dim=head_dim, v_head_dim=v_head_dim, dtype=dtype)

    bn_size = min(batch * num_kv_heads, aic_count)
    l2_footprint = (
        bn_size * eff_s2 * (head_dim + v_head_dim) * ARCH35_BF16_BYTES * ARCH35_L2_PRESSURE_FACTOR
    )
    s1_out_split = (l2_bytes > 0) and (l2_footprint >= l2_bytes) and (not causal)

    if s1_out_split:
        pfa_merge = (group > 1) and (max_s1 * group < ARCH35_PFA_MERGE_QG_LIMIT)
        if pfa_merge:
            # fused_infer_attention_score_tiling_impl.cpp:365: decode fallback uses M=64, S2=256.
            m_base = ARCH35_SOUTER_32 * ARCH35_CV_RATIO
            s_inner = ARCH35_SINNER_128 if max_d > ARCH35_WIDE_PANEL else ARCH35_SINNER_256
            used = min(aic_count, batch * num_kv_heads)
            rows = _build_rows(sequences, num_kv_heads, group, m_base, s_inner)
            l1_req, l0c_req, ub_req = _arch35_prefill_footprints(
                m_base, s_inner, head_dim, v_head_dim, c2_via_gm=c2_via_gm,
            )
            total_blocks = sum(r.tiles for r in rows)
            return CorePartition(
                m_tile=m_base, s2_tile=s_inner, used_cores=max(1, used),
                fd_splits_per_row=1, fd_enabled=False, s1_out_split=True, pfa_merge=True,
                max_core_cost=max((r.total_cost for r in rows), default=0),
                total_blocks=total_blocks,
                max_blocks_per_core=ceil(total_blocks / max(1, used)),
                tiling_key=tkey, c2_via_gm=c2_via_gm,
                l1_footprint_bytes=l1_req, ub_footprint_bytes=ub_req, l0_footprint_bytes=l0c_req,
            )
        s_outer = ARCH35_SOUTER_32 if max_d > ARCH35_WIDE_PANEL else ARCH35_SOUTER_64
        m_base = s_outer * ARCH35_CV_RATIO
        s_inner = ARCH35_SINNER_128
        # Long dense fallback: SplitNBSeq distributes B*H*ceil(Q/m_base) query-head rectangles over AICs.
        rects_per_head = sum(ceil(q / m_base) for q, _ in sequences)
        used = min(aic_count, rects_per_head * num_heads)
        rows = _build_rows(sequences, num_kv_heads, group, m_base, s_inner)
        l1_req, l0c_req, ub_req = _arch35_prefill_footprints(
            m_base, s_inner, head_dim, v_head_dim, c2_via_gm=c2_via_gm,
        )
        total_blocks = sum(r.tiles for r in rows)
        return CorePartition(
            m_tile=m_base, s2_tile=s_inner, used_cores=max(1, used),
            fd_splits_per_row=1, fd_enabled=False, s1_out_split=True, pfa_merge=False,
            max_core_cost=max((r.total_cost for r in rows), default=0),
            total_blocks=total_blocks,
            max_blocks_per_core=ceil(total_blocks / max(1, used)),
            tiling_key=tkey, c2_via_gm=c2_via_gm,
            l1_footprint_bytes=l1_req, ub_footprint_bytes=ub_req, l0_footprint_bytes=l0c_req,
        )

    # Preferred Arch35 GQA tiler (AdjustSinnerAndSouter + split_core_v2).
    if is_decode and max_s1 <= ARCH35_SOUTER_64 and max_s2 > ARCH35_SINNER_128 and v_head_dim <= ARCH35_GQA_DIM_128:
        s_outer = ARCH35_SOUTER_32
        s_inner = ARCH35_SINNER_256
    elif max_d > ARCH35_WIDE_PANEL:
        # Wide D > 256 (e.g. D=512): Souter=32 (M=64, 32 rows/AIV) keeps UB & L1 within Arch35 pools.
        s_outer = ARCH35_SOUTER_32
        s_inner = ARCH35_SINNER_128
    else:
        s_outer = ARCH35_SOUTER_64
        s_inner = ARCH35_SINNER_128
    m_base = s_outer * ARCH35_CV_RATIO
    if not is_decode:
        while True:
            l1_req, l0c_req, ub_req = _arch35_prefill_footprints(
                m_base, s_inner, head_dim, v_head_dim, c2_via_gm=c2_via_gm,
            )
            if l1_req <= l1_cap and l0c_req <= l0c_cap and ub_req <= ub_cap:
                break
            if s_outer > ARCH35_SOUTER_16:
                s_outer = max(ARCH35_SOUTER_16, s_outer // FIA_TILE_HALVING_DIVISOR)
                m_base = s_outer * ARCH35_CV_RATIO
            elif s_inner > ARCH35_MIN_S2_TILE:
                s_inner = max(ARCH35_MIN_S2_TILE, s_inner // FIA_TILE_HALVING_DIVISOR)
            else:
                break
    else:
        l1_req, l0c_req, ub_req = _arch35_prefill_footprints(
            min(m_base, max_s1 * group), s_inner, head_dim, v_head_dim, c2_via_gm=False,
        )
    is_s1g = layout != "BNSD"
    rows = _build_rows(sequences, num_kv_heads, group, m_base, s_inner, causal=causal, is_s1g=is_s1g)
    m_fd = min(max_s1 * group, m_base)
    used, max_cost, splits, fd_on = _search_split_core(
        rows, aic_count, stream_k=True,
        fd_tolerance_blocks=ARCH35_FD_TOLERANCE_BLOCKS,
        fd_least_blocks=ARCH35_FD_LEAST_BLOCKS,
        full_block_cost=block_cost(m_fd, s_inner),
    )
    total_blocks = sum(r.tiles for r in rows)
    return CorePartition(
        m_tile=m_base, s2_tile=s_inner, used_cores=used, fd_splits_per_row=splits,
        fd_enabled=fd_on, s1_out_split=False, pfa_merge=False,
        max_core_cost=max_cost, total_blocks=total_blocks,
        max_blocks_per_core=ceil(total_blocks / max(1, used)),
        tiling_key=tkey, c2_via_gm=c2_via_gm,
        l1_footprint_bytes=l1_req, ub_footprint_bytes=ub_req, l0_footprint_bytes=l0c_req,
    )
