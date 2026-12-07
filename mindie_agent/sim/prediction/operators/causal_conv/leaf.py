# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed AIV execution for depthwise causal convolution and local state copies.

Upstream-ABI: aclnnCausalConv1d
Upstream-ABI: aclnnCausalConv1dFn
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_CALL_NAMESPACE,
)
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName, ResolvedAbiCapability
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CausalConvParams,
    RecurrentKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.physical_mechanisms import DAV_3510_PRESET

COPY_TILE_ELEMENTS = 256
CONV_TILE_CHANNELS = (4096, 2048, 1024, 512, 384, 192)


def update_geometry(batch: int, dim: int, units: int) -> tuple[int, int, int]:
    """Exact-divisor candidates take precedence over candidates with a tail."""
    def oversubscription(choice: tuple[int, int]) -> int:
        return batch * choice[1] - units

    def utilization(choice: tuple[int, int]) -> tuple[int, int]:
        return batch * choice[1], -choice[0]

    choices = [(tile, ceil(dim / tile)) for tile in CONV_TILE_CHANNELS]
    exact = [choice for choice in choices if dim % choice[0] == 0]
    candidates = exact or choices
    over = [choice for choice in candidates if batch * choice[1] >= units]
    tile, columns = min(over, key=oversubscription) if over else max(candidates, key=utilization)
    return tile, columns, min(units, batch * columns)


RING_SLOTS = 5
OUT_SLOTS = 2
CALC_SLOTS = 8
DIM_ALIGN_ELEMS = 16
MAX_DIM_TILE_SIZE = 4096
FN_UB_RESERVED_BYTES = 512
_SOURCE = "cann/ops-transformer:mamba/causal_conv1d"
# P07/P08 vector_width_bytes divided by sizeof(fp32).
_FP32_VECTOR_LANES = 64
# The source binds DataCopy channel tiles on 16-element boundaries for B16.
_DMA_BLOCK_BYTES = DIM_ALIGN_ELEMS * 2
_CANN_CONV = cann_symbols.CausalConv1d
_CANN_FN = cann_symbols.CausalConv1dFn
_CANN_UPDATE = cann_symbols.CausalConv1dUpdate
_STATE_COPY = "triton_noncontiguous_conv_state_copy"
_DEFERRED_PRIMITIVES = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")
_ABI_SYMBOLS = {
    _CANN_CONV: _CANN_CONV,
    _CANN_FN: _CANN_FN,
    _CANN_UPDATE: _CANN_UPDATE,
    "causal_conv1d_fn": _CANN_FN,
    "causal_conv1d_update": _CANN_CONV,
    "causal_conv1d_arch35_fn": _CANN_CONV,
    "ascend_causal_conv1d_update": _CANN_CONV,
    _STATE_COPY: "_copy_conv_state_kernel",
}


def _validate_binding(abi: ResolvedAbiCapability, hw: ResolvedHardwareEnv) -> None:
    symbol = _ABI_SYMBOLS.get(abi.implementation_id)
    if symbol != abi.aclnn_symbol or (abi.abi_id and abi.abi_id != symbol):
        raise ValueError(f"causal_conv_abi_symbol_mismatch:{abi.implementation_id}:{abi.aclnn_symbol}")
    if abi.implementation_id == _STATE_COPY:
        valid_launch = abi.launch_path == "triton"
    else:
        signature = lookup_abi_signature(name=abi.aclnn_symbol) if abi.launch_path != "triton" else None
        valid_launch = abi.launch_path == CANN_CALL_NAMESPACE and signature is not None and signature.ecosystem == CANN_API_BACKEND
    if not valid_launch:
        raise ValueError(f"causal_conv_abi_launch_path_mismatch:{abi.implementation_id}:{abi.launch_path}")
    arch35 = hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")
    if abi.implementation_id == "causal_conv1d_arch35_fn" and not arch35:
        raise ValueError("causal_conv1d_arch35_fn_requires_arch35")


def _align_up(amount: int, granule: int) -> int:
    return (amount + granule - 1) // granule * granule


@dataclass(frozen=True, slots=True)
class _Transfer:
    row_bytes: int
    rows: int = 1
    state: bool = False
    operand_port: Slot[PortName] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _Service:
    die: int
    sector_bytes: int
    burst_bytes: int
    owners: tuple[int, ...]
    read_cap: float
    write_cap: float
    load_per_aiv: float
    store_per_aiv: float
    alu_cap: float
    sfu_cap: float
    load_flag_ns: float
    store_flag_ns: float
    hw: ResolvedHardwareEnv

    def copy(
        self,
        name: str,
        direction: Literal["read", "write"],
        transfers: tuple[_Transfer, ...],
        owners: tuple[int, ...],
        *,
        l2: bool = False,
        flag_ns: float = 0.0,
    ) -> LeafStageSpec:
        reading = direction == "read"
        pipe: PipeName = "mte2_aiv" if reading else "mte3"
        hbm: PipeName = "hbm_r" if reading else "hbm_w"
        rate = self.read_cap if reading else self.write_cap
        local_rate = self.load_per_aiv if reading else self.store_per_aiv
        caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(pipe, local_rate * len(owners) / 1_000),) if local_rate else ()
        accesses: list[DirectionalHbmAccess] = []
        dma_bytes = 0
        dram_bytes = seconds = 0.0
        for transfer in transfers:
            if transfer.rows == 0 or transfer.row_bytes == 0:
                continue
            logical = transfer.row_bytes * transfer.rows
            aligned = _align_up(transfer.row_bytes, self.sector_bytes) * transfer.rows
            dma_bytes += _align_up(transfer.row_bytes, _DMA_BLOCK_BYTES) * transfer.rows
            dram = 0 if l2 else _align_up(
                _align_up(transfer.row_bytes, self.sector_bytes), self.burst_bytes,
            ) * transfer.rows
            accesses.append(DirectionalHbmAccess(
                self.die, direction, logical, aligned, aligned if l2 else 0, 0 if l2 else aligned,
                0 if l2 else self.sector_bytes, dram, pipe, operand_port=transfer.operand_port,
            ))
            if rate and dram:
                state_rate = self.hw.gather_cold_bw(transfer.row_bytes).value_or(0.0) if transfer.state else 0.0
                seconds += dram / (min(rate, state_rate) if state_rate else rate)
                dram_bytes += dram
        if seconds:
            caps += (PipeCapTerm(hbm, dram_bytes / seconds / 1_000),)
        work = ResourceWorkTerms(mte2_aiv_bytes=dma_bytes) if reading else ResourceWorkTerms(mte3_bytes=dma_bytes)
        return LeafStageSpec(name, work, latency_ms=flag_ns / 1e6, caps=caps,
                             placement=(PipePlacement(pipe, owners),), hbm_accesses=tuple(accesses))

    def compute(
        self, name: str, alu: int, owners: tuple[int, ...], *, sfu: int = 0, lane_ratio: float = 1.0,
    ) -> LeafStageSpec:
        work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", alu + sfu),))
        caps: tuple[PipeCapTerm, ...] = ()
        if self.alu_cap and (not sfu or self.sfu_cap):
            seconds = alu / self.alu_cap + (sfu / self.sfu_cap if sfu else 0.0)
            if seconds:
                caps = (PipeCapTerm("aiv", (alu + sfu) * lane_ratio / seconds / 1_000),)
        return LeafStageSpec(name, work, caps=caps, placement=(PipePlacement("aiv", owners),))


def _row_bytes(channels: int, dtype: str) -> int:
    # Microscaling packs the payload and E8M0 scale planes independently.
    width = dtype_bytes(dtype)
    if width == 17 / 32:
        return ceil(channels / 2) + ceil(channels / 32)
    if width == 33 / 32:
        return channels + ceil(channels / 32)
    return ceil(channels * width)


def _channel_tiles(params: CausalConvParams, batch: int, service: _Service) -> tuple[int, ...]:
    channels = params.channels
    if params.mode == "incremental":
        tile, _, _ = update_geometry(batch, channels, len(service.owners))
    elif channels <= MAX_DIM_TILE_SIZE:
        tile = channels
    else:
        # The varlen planner keeps channels together up to the UB-limited CUTBSD tile.
        bytes_per_channel = (RING_SLOTS + OUT_SLOTS) * 2 + CALC_SLOTS * 4
        ub_limit = (service.hw.microarch.value.ub_bytes - FN_UB_RESERVED_BYTES) // bytes_per_channel
        tile = min(MAX_DIM_TILE_SIZE, ub_limit // DIM_ALIGN_ELEMS * DIM_ALIGN_ELEMS)
        if tile <= 0:
            raise ValueError("causal_conv_insufficient_ub")
    return tuple(min(tile, channels - start) for start in range(0, channels, tile))


def _wave_occupancy(batch: int, tiles: tuple[int, ...], owners: tuple[int, ...]) -> tuple[tuple[int, ...], float]:
    tasks = batch * len(tiles)
    active = owners[:tasks]
    lanes = tuple(_align_up(tile, _FP32_VECTOR_LANES) for tile in tiles)
    critical_lanes = max(
        sum(lanes[task % len(tiles)] for task in range(owner, tasks, len(active)))
        for owner in range(len(active))
    )
    return active, batch * sum(tiles) / critical_lanes


def _rolling_phase(
    params: CausalConvParams, service: _Service, row: int, tokens: int,
    owners: tuple[int, ...], lane_ratio: float, depth: int, repeats: int,
    input_port: Slot[PortName], output_port: Slot[PortName],
) -> WavePhaseSpec:
    elems = params.channels * tokens
    # Each tap is one FP32 multiply-add. SiLU executes negation, exp,
    # addition and division. Bias initializes the accumulator.
    sfu = 2 * elems if params.activation != "none" else 0
    stages = (
        service.copy("input", "read", (_Transfer(row, tokens, operand_port=input_port),),
                     owners, flag_ns=service.load_flag_ns),
        service.compute("convolution", 2 * params.kernel_width * elems + sfu, owners, sfu=sfu, lane_ratio=lane_ratio),
        service.copy("output", "write", (_Transfer(row, tokens, operand_port=output_port),),
                     owners, flag_ns=service.store_flag_ns),
    )
    edges: tuple[SyncEdge, ...] = (
        SyncEdge("input", "convolution"), SyncEdge("convolution", "output"),
        SyncEdge("output", "input", kind="loop_lag", iteration_lag=depth),
    )
    if depth > 1:
        edges += (SyncEdge("convolution", "convolution", kind="loop_lag", iteration_lag=1),)
    return WavePhaseSpec("rolling_window", stages, edges, repeat_count=repeats)


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _conv_program(
    op: PhysicalKernelOp, spec: RecurrentKernelSpec, params: CausalConvParams, service: _Service,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...]]:
    lengths = params.seq_lengths or spec.lengths
    slots = tuple(index.value if index.present else None for index in spec.cache_indices) or (None,) * len(lengths)
    initial = spec.has_initial_state or (params.mode == "incremental",) * len(lengths)
    if params.channels < 1 or params.kernel_width < 1 or any(length < 0 for length in lengths):
        raise ValueError("invalid_causal_conv_geometry")
    skipped = {params.pad_slot_id, *params.null_block_id.entries}
    active = Counter(length for length, slot in zip(lengths, slots, strict=True)
                     if length and slot not in skipped)
    if not active:
        return (), ()

    input_port = _operand_port(op.input_ports, "x", "input", "activation", "mixed_qkv", "output")
    output_port = _operand_port(op.output_ports, "y", "output", "out")
    state_input = _operand_port(op.input_ports, "conv_states", "conv_state", "state", "cache")
    state_output = _operand_port(op.output_ports, "conv_states", "conv_state", "state", "cache")
    channels, width = params.channels, params.kernel_width
    row = _row_bytes(channels, spec.dtype)
    state_row = _row_bytes(channels, spec.state_dtype)
    history = width - 1
    history_reads = sum(history for length, slot, has_state in zip(lengths, slots, initial, strict=True)
                        if length and slot not in skipped and has_state)
    batch = active.total()
    verify = (spec.speculative.present and spec.speculative.value.step_role == "target_verify"
              and params.mode == "incremental")
    if params.write_state and params.state_history_slots < history:
        raise ValueError("causal_conv_history_shorter_than_kernel")
    state_windows = tuple(
        _Transfer(state_row * min(params.state_history_slots, history + (length - 1 if verify else 0)),
                  count, state=True, operand_port=state_output)
        for length, count in active.items()
    ) if params.write_state else ()

    # Depthwise weights are shared across sequences. Each channel's weights
    # and rolling state are retained by its AIV owner for the token loop.
    tiles = _channel_tiles(params, batch, service)
    if params.mode == "varlen":
        total_tokens = sum(length * count for length, count in active.items())
        token_core_budget = max(1, len(service.owners) // len(tiles))
        token_blocks = min(total_tokens, token_core_budget)
        owners, lane_ratio = _wave_occupancy(token_blocks, tiles, service.owners)
        repeats, tail = divmod(total_tokens, token_blocks)
        phases: tuple[WavePhaseSpec, ...] = (
            _rolling_phase(params, service, row, token_blocks, owners, lane_ratio, OUT_SLOTS, repeats,
                           input_port, output_port),
        )
        if tail:
            tail_owners, tail_ratio = _wave_occupancy(tail, tiles, owners)
            phases += (_rolling_phase(params, service, row, tail, tail_owners, tail_ratio, OUT_SLOTS, 1,
                                      input_port, output_port),)
        waves = [TileWaveSpec(0, (owners[0],), phases, slots_depth=OUT_SLOTS)]
    else:
        owners, _ = _wave_occupancy(batch, tiles, service.owners)
        waves = []
        start = 0
        live = batch
        for length, completed in sorted(active.items()):
            active_owners, lane_ratio = _wave_occupancy(live, tiles, owners)
            phase = _rolling_phase(params, service, row, live, active_owners, lane_ratio, 1, length - start,
                                   input_port, output_port)
            # The template carries aggregate work and the stages carry the participating AIV mask.
            waves.append(TileWaveSpec(len(waves), (active_owners[0],), (phase,), slots_depth=1))
            start, live = length, live - completed
    setup = service.copy("weights_and_history", "read", (
        _Transfer(width * row, operand_port=_operand_port(op.input_ports, "weight", "weights")),
        _Transfer(row, int(params.has_bias), operand_port=_operand_port(op.input_ports, "bias")),
        _Transfer(state_row * history, history_reads // history if history else 0, state=True, operand_port=state_input),
    ), owners, flag_ns=service.load_flag_ns)
    loads: tuple[LeafStageSpec, ...] = (setup,)
    if verify and params.write_state:
        # UPDATE reloads the retained window before advancing its rolling ring.
        reloads = tuple(replace(transfer, operand_port=state_input) for transfer in state_windows)
        loads += (service.copy("state_reload", "read", reloads, owners, flag_ns=service.load_flag_ns),)
    if any(transfer.row_bytes for transfer in state_windows):
        stage = service.copy("state_writeback", "write", state_windows, owners, flag_ns=service.store_flag_ns)
        waves.append(TileWaveSpec(len(waves), (owners[0],), (WavePhaseSpec("writeback", (stage,)),), slots_depth=1))
    return loads, tuple(waves)


def _commit_stages(op: PhysicalKernelOp, spec: CacheCommitKernelSpec, service: _Service) -> tuple[LeafStageSpec, ...]:
    rows = spec.tokens * (spec.slot_count or 1)
    cache_bytes = dtype_bytes(spec.cache_dtype)
    ratio = dtype_bytes(spec.source_dtype) / cache_bytes
    read_row = ceil(spec.row_bytes * ratio)
    channels = ceil(spec.row_bytes / cache_bytes)
    tiles = tuple(min(COPY_TILE_ELEMENTS, channels - start) for start in range(0, channels, COPY_TILE_ELEMENTS))
    owners, lane_ratio = _wave_occupancy(rows, tiles, service.owners) if rows and tiles else (service.owners[:1], 0.0)
    source = _operand_port(op.input_ports, "cache", "packed", "conv_state", "state", "input", "x")
    dest = _operand_port(op.output_ports, "cache", "packed", "conv_state", "state", "output", "y")
    stages: tuple[LeafStageSpec, ...] = (
        service.copy("state_read", "read", (_Transfer(read_row, rows, operand_port=source),), owners),
    )
    if spec.source_dtype != spec.cache_dtype:
        stages += (service.compute("state_cast", rows * channels, owners, lane_ratio=lane_ratio),)
    return (*stages, service.copy("state_write", "write", (_Transfer(spec.row_bytes, rows, operand_port=dest),), owners,
                                 l2=spec.dest_l2_resident))


@dataclass(frozen=True, slots=True)
class _CausalConvLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        for flag in (*abi.active_feature_flags, *abi.device_kernel_expansion):
            lower = flag.casefold()
            compact = lower.replace("_", "").replace("-", "")
            if lower.startswith("sk_") or any(primitive in compact for primitive in _DEFERRED_PRIMITIVES):
                raise UnmodeledCapabilityError(
                    capability="causal_conv", entry="causal_conv.build_program",
                    code="deferred_primitive", message=f"Unsupported causal convolution primitive: {flag}",
                )
        _validate_binding(abi, hw)
        if not hw.microarch.present:
            raise ValueError("causal_conv_requires_die_microarch")
        arch = hw.microarch.value
        _, _, die, _ = op.occurrence_key
        overlap = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        owners = overlap.aiv_core_partition or tuple(range(arch.aiv_count))
        if not owners or len(set(owners)) != len(owners) or any(not 0 <= owner < arch.aiv_count for owner in owners):
            raise ValueError("causal_conv_invalid_aiv_partition")
        service = _Service(
            die=die,
            sector_bytes=arch.l2_sector_bytes,
            burst_bytes=arch.hbm_burst_granule_bytes,
            owners=owners,
            read_cap=hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(0.0),
            write_cap=hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(0.0),
            load_per_aiv=hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0),
            store_per_aiv=hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0.0),
            alu_cap=hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0),
            sfu_cap=hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0),
            load_flag_ns=hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0),
            store_flag_ns=hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0),
            hw=hw,
        )
        match op.spec:
            case RecurrentKernelSpec(variant="causal_conv_prefill" | "causal_conv_update",
                                     causal_conv=Slot(entries=(CausalConvParams() as params,))) as spec if abi.implementation_id != _STATE_COPY:
                stages, waves = _conv_program(op, spec, params, service)
            case CacheCommitKernelSpec(variant="conv_state_commit", state_plane="conv_state") as spec if (
                abi.implementation_id == _STATE_COPY
            ):
                if spec.dest_l2_resident:
                    arch.chip_pipe_rate("l2")
                stages, waves = _commit_stages(op, spec, service), ()
            case VectorNormKernelSpec(variant="elementwise_generic") if abi.aclnn_symbol in {_CANN_FN, _CANN_CONV}:
                work = op.declared_work
                inputs, outputs = op.input_ports, op.output_ports
                source = Slot.of(PortName(inputs[0].port_name)) if len(inputs) == 1 else EMPTY_SLOT
                dest = Slot.of(PortName(outputs[0].port_name)) if len(outputs) == 1 else EMPTY_SLOT
                stages = (
                    service.copy("load_inputs", "read", (_Transfer(ceil(work.hbm_read_bytes), operand_port=source),), owners),
                    service.compute("compute", ceil(work.total_aiv_ops), owners, lane_ratio=float(len(owners))),
                    service.copy("store_outputs", "write", (_Transfer(ceil(work.mte3_bytes), operand_port=dest),), owners),
                )
                waves = ()
            case _:
                raise ValueError("causal_conv_leaf_spec_mismatch")
        edges = tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages))
        runs = (*((stage, 1) for stage in stages), *(run for wave in waves for run in wave.stage_runs()))
        ops = sum(count * stage.work.total_aiv_ops for stage, count in runs)
        read: float = 0
        write: float = 0
        mte2: float = 0
        mte3: float = 0
        hits = misses = 0
        for stage, count in runs:
            mte2 += count * stage.work.mte2_aiv_bytes
            mte3 += count * stage.work.mte3_bytes
            for access in stage.hbm_accesses:
                hits += count * access.hit_bytes
                misses += count * access.miss_bytes
                if access.direction == "read":
                    read += count * access.dram_service_bytes
                else:
                    write += count * access.dram_service_bytes
        work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),) if ops else (),
                                 hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=hits,
                                 mte2_aiv_bytes=mte2, mte3_bytes=mte3)
        memory = MemoryFootprintDelta(hbm_read_bytes=int(read), hbm_write_bytes=int(write), l2_hit_bytes=hits,
                                      l2_miss_bytes=misses)
        compute_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us, write_us = read / (arch.hbm_read_gbps * 1_000), write / (arch.hbm_write_gbps * 1_000)
        hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
        minimum = hw.dispatch_envelope.value.min_kernel_floor_ms if hw.dispatch_envelope.present else 0.0
        launch_us = minimum * 1_000
        bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0, launch_us,
                                      l_star_us=max(compute_us, hbm_us, launch_us))
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "device_kernel" if op.capture_mode == "eager" else "aclgraph_replay",
        ))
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
    "causal_conv", frozenset({"recurrent", "cache_commit", "vector_norm"}),
    frozenset(_ABI_SYMBOLS),
    _CausalConvLeaf(), supports_periodic_waves=True, upstream_sources=(_SOURCE,),
)
