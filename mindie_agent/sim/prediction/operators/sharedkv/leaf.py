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

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import chain, count
from math import ceil, isfinite
from typing import Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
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

from .sharedkv_metadata import FD_KEY_TILE_ROWS, query_partitions

SCFA_IMPLEMENTATION = "vllm_ascend_sharedkv_scfa"
ANALYTIC_IMPLEMENTATION = "sharedkv_analytic"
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
    regions = (("prefix", prefix), ("compressed" if compressed else "suffix", suffix))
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

    def stage(self, name: str, work: ResourceWorkTerms = _EMPTY_WORK, *,
              accesses: tuple[DirectionalHbmAccess, ...] = (), aiv: int | None = None,
              latency_ms: float = 0.0) -> LeafStageSpec:
        pipes = []
        for pipe, active in (
            ("aic", work.aic_flops), ("mte1", work.mte1_bytes), ("fixpipe", work.fixpipe_bytes),
            ("aiv", work.aiv_ops_by_dtype), ("mte3", work.mte3_bytes),
        ):
            if active:
                pipes.append(pipe)
        pipes.extend(access.copy_pipe for access in accesses)
        vector_owner = (self.aivs[0 if aiv is None else aiv],)
        placement = tuple(PipePlacement(pipe, vector_owner if pipe in {
            "aiv", "mte2_aiv", "mte3",
        } else (self.aic,)) for pipe in dict.fromkeys(pipes))
        return LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream,
                             placement=placement, hbm_accesses=accesses)

    def access(self, size: int, pipe: PipeName, *, direction: Literal["read", "write"] = "read",
               resident: bool = False) -> DirectionalHbmAccess:
        # The runtime obtains copy demand from the access record for both
        # resident and off-chip traffic.
        return DirectionalHbmAccess(self.die, direction, size, size, size if resident else 0,
                                    0 if resident else size, self.sector, 0 if resident else size, pipe)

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

        def add(name, work=_EMPTY_WORK, *, after=(), lag=(), **kwargs):
            stages.append(self.stage(name, work, **kwargs))
            edges.extend(SyncEdge(src, name) for src in after)
            edges.extend(SyncEdge(src, name, "loop_lag", iteration_lag=1) for src in lag)

        def read(size, pipe="mte2_aic", *, resident=False):
            return self.access(size, pipe, resident=resident)

        def write(size, pipe="mte3", *, resident=False):
            return self.access(size, pipe, direction="write", resident=resident)

        def vector(ops):
            return ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),))

        publishes = []
        if tile.region == "compressed":
            for lane, rows in enumerate((min(tile.rows, 256), max(0, tile.rows - 256))):
                if rows:
                    subblock = min(lane, len(self.aivs) - 1)
                    # K and V share the same payload for latent MLA.
                    payload = rows * (k_b if spec.num_kv_heads == 1 and qk == value else k_b + v_b)
                    add(f"gather{lane}", accesses=(read(payload + rows * 8, "mte2_aiv"),), aiv=subblock)
                    add(f"publish{lane}", accesses=(write(payload, resident=temporary),),
                        aiv=subblock, after=(f"gather{lane}",), latency_ms=self.paired_ms)
                    publishes.append(f"publish{lane}")

        add("qk_load", accesses=(read(heads * q_b), read(tile.rows * k_b, resident=cache_resident)),
            after=tuple(publishes))
        add("qk", ResourceWorkTerms(aic_flops=((precision, 2 * m * n * _align(qk, reduction)),),
                                   mte1_bytes=(m * ceil(tile.rows / 128) + n) * q_b), after=("qk_load",))
        add("scores", accesses=(write(score_b, "fixpipe", resident=temporary),),
            after=("qk",), latency_ms=self.fixpipe_ms + self.paired_ms)
        add("score_read", accesses=(read(heads * score_stride * 4, "mte2_aiv", resident=temporary),),
            after=("scores",))
        add("softmax", vector(8 * heads * tile.rows + 26 * heads), after=("score_read",),
            lag=() if tile.first else ("accum_store",))
        add("probability", accesses=(write(probability_b, resident=temporary),),
            after=("softmax",), latency_ms=self.paired_ms)
        add("pv_load", accesses=(read(tile.rows * v_b, resident=cache_resident),
                                   read(heads * _row_bytes(tile.rows, q_dtype), resident=temporary)),
            after=("probability",))
        add("pv", ResourceWorkTerms(aic_flops=((precision, 2 * m * _align(value, 16) * k),),
                                   mte1_bytes=4 * m * _row_bytes(k, q_dtype) + k * v_b), after=("pv_load",))
        add("pv_store", accesses=(write(pv_b, "fixpipe", resident=temporary),),
            after=("pv",), latency_ms=self.fixpipe_ms + self.paired_ms)
        state_reads = (read(state_b, "mte2_aiv", resident=temporary),) * (1 if tile.first else 2)
        add("accum_read", accesses=state_reads, after=("pv_store",))
        add("accum", vector(heads * value * ((1 if tile.first else 3) + (2 if tile.last else 0))),
            after=("accum_read",))
        output_bytes = heads * _row_bytes(value, out_dtype) if tile.last else state_b
        lse = heads * 4 if tile.last and spec.return_lse else 0
        add("accum_store", accesses=(write(output_bytes + lse, resident=temporary and not tile.last),),
            after=("accum",))
        return WavePhaseSpec("s2", tuple(stages), tuple(edges), repeats)


def _branch_runs(branch: ParallelBranchSpec) -> Iterator[tuple[LeafStageSpec, int]]:
    yield from ((stage, 1) for stage in branch.stages)
    for wave in branch.tile_waves:
        yield from wave.stage_runs()


def _totals(branches: list[ParallelBranchSpec], precision: ComputePrecision) -> tuple[ResourceWorkTerms, int]:
    cube = vector = mte1 = l2 = 0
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
        if spec.kind != "attention" or spec.variant != "sharedkv" or spec.sharedkv is None:
            raise ValueError("sharedkv_requires_attention_spec")
        shared = spec.sharedkv
        arch = hw.microarch
        if arch is None:
            raise ValueError("sharedkv_requires_die_microarchitecture")
        if (not isfinite(shared.cmp_ratio) or shared.cmp_ratio < 1 or shared.prefix_tokens < 0
                or shared.suffix_tokens < 0 or shared.shared_batch_size < 1 or spec.num_kv_heads != 1
                or min(spec.num_q_heads, spec.head_dim, spec.v_head_dim) < 1
                or (shared.cmp_ratio > 1 and spec.window_size < 1)):
            raise ValueError("sharedkv_invalid_geometry")
        if spec.query_tokens and not spec.sequences:
            raise ValueError("sharedkv_requires_local_sequence_lengths")
        if not all(0 <= q <= kv for q, kv in spec.sequences):
            raise ValueError("sharedkv_invalid_sequence_lengths")
        if op.hccl_group is not None:
            raise ValueError("sharedkv_requires_local_attention")
        if any(dtype not in _DTYPE for dtype in (spec.query_dtype, spec.kv_dtype, spec.output_dtype)):
            raise ValueError("sharedkv_unsupported_dtype")
        dtype = _DTYPE[spec.query_dtype]
        if _DTYPE[spec.kv_dtype] != dtype:
            raise ValueError("sharedkv_requires_matching_q_and_kv_precision")
        peak = hw.native_cube_peak_tflops(dtype[0])
        abi = op.abi_binding
        if abi.implementation_id == SCFA_IMPLEMENTATION and (
            hw.soc_arch == "A5" or dtype[0] not in {"bf16", "fp16"} or shared.cmp_ratio <= 1
            or spec.phase != "prefill" or not spec.causal or len(spec.sequences) != 1
            or spec.head_dim != spec.v_head_dim or spec.return_lse or spec.output_dtype != spec.query_dtype
        ):
            raise ValueError("sharedkv_scfa_abi_geometry_unsupported")
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute")
        core_ids = stream.aic_core_partition or tuple(range(arch.aic_count))
        allowed_aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        fixpipe_ms = (hw.primitive_band("P03_fixpipe", "setup_ns") or 0.0) / 1e6
        paired_ms = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns") or 0.0) / 1e6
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
            jobs_by_core = [[] for _ in core_ids]
            for q, kv in spec.sequences:
                history = kv - q
                prefix_limit = spec.window_size if shared.cmp_ratio > 1 else shared.prefix_tokens
                partitions = query_partitions(q, history, prefix_limit, shared.cmp_ratio,
                                              shared.suffix_tokens, spec.num_q_heads, len(core_ids))
                for owner, (start, stop) in enumerate(partitions):
                    jobs_by_core[owner].append((q, history, start, stop))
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
        l2_rate = dict(arch.pipe_rates_per_s).get("l2", 0)
        if l2_working_set and l2_rate <= 0:
            raise ValueError("sharedkv_residency_requires_l2_service")
        branches = []
        signature = count()
        for branch_id, (aic, jobs, prefix_bytes) in enumerate(assignments):
            aivs = tuple(aiv for aiv in (2 * aic, 2 * aic + 1) if aiv in allowed_aivs)
            if not aivs:
                raise ValueError("sharedkv_requires_paired_aiv_partition")
            owner = _Owner(op.occurrence_key[2], aic, aivs, op.stream_id, arch.l2_sector_bytes,
                           spec, resident, bool(prefix_bytes), fixpipe_ms, paired_ms)
            sinks = tuple(owner.stage(f"sinks{lane}", aiv=lane, accesses=(owner.access(
                spec.num_q_heads * 4, "mte2_aiv"),)) for lane in range(len(aivs)))
            if prefix_bytes:
                sinks += (owner.stage("load_shared_prefix", accesses=(owner.access(prefix_bytes, "mte2_aic"),)),)
            waves = tuple(wave for q, history, start, stop in jobs
                          for wave in _sequence_waves(owner, spec, shared, q, history, start, stop, signature))
            branches.append(ParallelBranchSpec(f"aic{aic}_branch{branch_id}", op.stream_id, sinks, tile_waves=waves))
        work, l2 = _totals(branches, dtype[0])
        read_us = work.hbm_read_bytes / (arch.hbm_read_gbps * 1_000)
        write_us = work.hbm_write_bytes / (arch.hbm_write_gbps * 1_000)
        hbm = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        vector = work.vector_time_us(dict(hw.vector_peaks_tflops))
        fixpipe_rate = dict(arch.pipe_rates_per_s)["fixpipe"]
        compute = max(work.total_aic_flops / (peak * 1e6), vector, work.fixpipe_bytes * 1e6 / fixpipe_rate)
        if l2:
            hbm = max(hbm, l2 * 1e6 / l2_rate)
        bound = TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm))
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        )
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
    "sharedkv", frozenset({"attention"}), frozenset({SCFA_IMPLEMENTATION, ANALYTIC_IMPLEMENTATION}),
    SharedKvKernel(), supports_periodic_waves=True,
    upstream_sources=("vllm-ascend/csrc/attention/sparse_attn_sharedkv",),
)
