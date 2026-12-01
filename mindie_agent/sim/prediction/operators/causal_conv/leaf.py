# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed AIV execution for depthwise causal convolution and local state copies."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import ceil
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
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CausalConvParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_SOURCE = "cann/ops-transformer:mamba/causal_conv1d"


@dataclass(frozen=True, slots=True)
class _Service:
    die: int
    sector_bytes: int
    read_cap: float | None
    write_cap: float | None
    alu_cap: float | None
    sfu_cap: float | None
    store_cap: float | None

    def copy(
        self, name: str, direction: Literal["read", "write"], size: int, *, l2: bool = False,
    ) -> LeafStageSpec:
        pipe = "mte2_aiv" if direction == "read" else "mte3"
        hbm = "hbm_r" if direction == "read" else "hbm_w"
        rate = self.read_cap if direction == "read" else self.write_cap
        caps = (PipeCapTerm(hbm, rate / 1_000),) if rate and not l2 else ()
        if direction == "write" and self.store_cap:
            caps += (PipeCapTerm("mte3", self.store_cap / 1_000),)
        hits, misses = (size, 0) if l2 else (0, size)
        return LeafStageSpec(name, caps=caps, hbm_accesses=(
            DirectionalHbmAccess(self.die, direction, size, size, hits, misses,
                                 self.sector_bytes, misses, pipe),
        ))

    def compute(self, name: str, alu: int, sfu: int = 0) -> LeafStageSpec:
        work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", alu + sfu),))
        caps = ()
        if self.alu_cap and (not sfu or self.sfu_cap):
            seconds = alu / self.alu_cap + (sfu / self.sfu_cap if sfu else 0.0)
            if seconds:
                caps = (PipeCapTerm("aiv", (alu + sfu) / seconds / 1_000),)
        return LeafStageSpec(name, work, caps=caps)


def _row_bytes(channels: int, dtype: str) -> int:
    # Microscaling packs the payload and E8M0 scale planes independently.
    width = dtype_bytes(dtype)
    if width == 17 / 32:
        return ceil(channels / 2) + ceil(channels / 32)
    if width == 33 / 32:
        return channels + ceil(channels / 32)
    return ceil(channels * width)


def _conv_program(spec: RecurrentKernelSpec, params: CausalConvParams, service: _Service):
    lengths = params.seq_lengths or spec.lengths
    slots = spec.cache_indices or (None,) * len(lengths)
    initial = spec.has_initial_state or (params.mode == "incremental",) * len(lengths)
    if params.channels < 1 or params.kernel_width < 1 or any(length < 0 for length in lengths):
        raise ValueError("invalid_causal_conv_geometry")
    skipped = {params.pad_slot_id, params.null_block_id} - {None}
    active = Counter(length for length, slot in zip(lengths, slots, strict=True)
                     if length and slot not in skipped)
    if not active:
        return (), ()

    channels, width = params.channels, params.kernel_width
    row = _row_bytes(channels, spec.dtype)
    state_row = _row_bytes(channels, spec.state_dtype)
    history = width - 1
    history_reads = sum(history for length, slot, has_state in zip(lengths, slots, initial, strict=True)
                        if length and slot not in skipped and has_state)
    batch = active.total()
    verify = (spec.speculative is not None and spec.speculative.step_role == "target_verify"
              and params.mode == "incremental")
    if params.write_state and params.state_history_slots < history:
        raise ValueError("causal_conv_history_shorter_than_kernel")
    state_writes = (sum(count * min(params.state_history_slots, history + (length - 1 if verify else 0))
                        for length, count in active.items()) if params.write_state else 0)

    # Depthwise weights are shared across sequences. Each channel's weights
    # and rolling state are retained by its AIV owner for the token loop.
    setup = service.copy("weights_and_history", "read", (width + params.has_bias) * row + history_reads * state_row)
    waves = []
    start = 0
    live = batch
    for length, completed in sorted(active.items()):
        elems = channels * live
        # Each tap is one FP32 multiply-add. SiLU executes negation, exp,
        # addition and division. Bias initializes the accumulator.
        sfu = 2 * elems if params.activation != "none" else 0
        stages = (
            service.copy("input", "read", live * row),
            service.compute("convolution", 2 * width * elems + sfu, sfu),
            service.copy("output", "write", live * row),
        )
        edges = (SyncEdge("input", "convolution"), SyncEdge("convolution", "output"),
                 SyncEdge("output", "input", kind="loop_lag", iteration_lag=2))
        phase = WavePhaseSpec("rolling_window", stages, edges, repeat_count=length - start)
        waves.append(TileWaveSpec(len(waves), (0,), (phase,), slots_depth=2))
        start, live = length, live - completed
    if state_writes:
        stage = service.copy("state_writeback", "write", state_writes * state_row)
        waves.append(TileWaveSpec(len(waves), (0,), (WavePhaseSpec("writeback", (stage,)),), slots_depth=1))
    return (setup,), tuple(waves)


def _commit_stages(spec: CacheCommitKernelSpec, service: _Service):
    rows = spec.tokens * (spec.slot_count or 1)
    write = rows * spec.row_bytes
    ratio = dtype_bytes(spec.source_dtype) / dtype_bytes(spec.cache_dtype)
    read = ceil(write * ratio)
    stages = (service.copy("state_read", "read", read),)
    if spec.source_dtype != spec.cache_dtype:
        stages += (service.compute("state_cast", ceil(write / dtype_bytes(spec.cache_dtype))),)
    return (*stages, service.copy("state_write", "write", write, l2=spec.dest_l2_resident))


@dataclass(frozen=True, slots=True)
class _CausalConvLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        arch = hw.microarch
        if arch is None:
            raise ValueError("causal_conv_requires_die_microarch")
        _, _, die, _ = op.occurrence_key
        overlap = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        aiv_count = len(overlap.aiv_core_partition) or arch.aiv_count
        store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
        alu = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
        sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
        service = _Service(
            die, arch.l2_sector_bytes,
            hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s"),
            hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s"),
            alu * aiv_count if alu else None, sfu * aiv_count if sfu else None,
            store * aiv_count if store else None,
        )
        match op.spec:
            case RecurrentKernelSpec(variant="causal_conv_prefill" | "causal_conv_update",
                                     causal_conv=CausalConvParams() as params) as spec:
                stages, waves = _conv_program(spec, params, service)
            case CacheCommitKernelSpec(variant="conv_state_commit", state_plane="conv_state") as spec:
                if spec.dest_l2_resident and not dict(arch.pipe_rates_per_s).get("l2"):
                    raise ValueError("causal_conv_l2_resident_copy_requires_l2_service")
                stages, waves = _commit_stages(spec, service), ()
            case _:
                raise ValueError("causal_conv_leaf_spec_mismatch")
        edges = tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages))
        runs = (*((stage, 1) for stage in stages), *(run for wave in waves for run in wave.stage_runs()))
        ops = sum(count * stage.work.total_aiv_ops for stage, count in runs)
        read = write = hits = mte2 = mte3 = 0
        for stage, count in runs:
            for access in stage.hbm_accesses:
                hits += count * access.hit_bytes
                if access.direction == "read":
                    read += count * access.miss_bytes
                    mte2 += count * access.aligned_bytes
                else:
                    write += count * access.miss_bytes
                    mte3 += count * access.aligned_bytes
        work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),) if ops else (),
                                 hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=hits,
                                 mte2_aiv_bytes=mte2, mte3_bytes=mte3)
        memory = MemoryFootprintDelta(hbm_read_bytes=read, hbm_write_bytes=write, l2_hit_bytes=hits,
                                      l2_miss_bytes=read + write)
        compute_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us, write_us = read / (arch.hbm_read_gbps * 1_000), write / (arch.hbm_write_gbps * 1_000)
        hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
        envelope = hw.dispatch_envelope
        minimum = envelope.min_kernel_floor_ms if envelope else 0.0
        launch_us = minimum * 1_000
        bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0, launch_us,
                                      l_star_us=max(compute_us, hbm_us, launch_us))
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "device_kernel" if op.capture_mode == "eager" else "aclgraph_replay",
        )
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, "AIV", capture, bound,
            primitive_manifest_sha256=hw.primitive_binding.manifest_sha256,
            upstream_source_ref=abi.upstream_source_ref or _SOURCE,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag",
            work, lineage, overlap, emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            tile_waves=waves, floor=LowerBoundFloor(minimum_ms=minimum, provenance="hardware_invocation"),
            memory_delta=memory, use_c11_wave_accel=bool(waves) and spec.variant == "causal_conv_prefill",
        )


CAUSAL_CONV_DESCRIPTOR = LeafKernelDescriptor(
    "causal_conv", frozenset({"recurrent", "cache_commit"}),
    frozenset({"aclnnCausalConv1d", "aclnnCausalConv1dFn", "aclnnCausalConv1dUpdate", "causal_conv1d_fn",
               "causal_conv1d_update", "causal_conv1d_arch35_fn", "ascend_causal_conv1d_update",
               "triton_noncontiguous_conv_state_copy"}),
    _CausalConvLeaf(), supports_periodic_waves=True, upstream_sources=(_SOURCE,),
)
