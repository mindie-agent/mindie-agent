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
from enum import StrEnum
from itertools import pairwise
from math import ceil, prod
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
from mindie_agent.sim.ir.op_enums import StepRole
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.physical_mechanisms import DAV_3510_PRESET
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

# Ascend compiler scheduling model (HardwareConfig): GM load response and
# MTE3 startup in core cycles. GetValue serializes the issuing scalar pipe.
_GM_LOAD_CYCLES = 200
_MTE3_STARTUP_CYCLES = 40
_VECTOR_STARTUP_CYCLES = 35
COPY_TILE_ELEMENTS = 256
_ARCH35_CHANNEL_UTILIZATION = (4, 5)
_ARCH35_ROW_UTILIZATION = (7, 10)
CONV_TILE_CHANNELS = (4096, 2048, 1024, 512, 384, 192)
_PLE_TRITON_BLOCK_C = 512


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
_CANN_CONV_SYMBOLS = frozenset({_CANN_FN, _CANN_CONV, _CANN_UPDATE})
_VARLEN_CONV_IDS = frozenset({_CANN_FN, "causal_conv1d_fn", "causal_conv1d_arch35_fn"})
_CONV_INPUT_PORT_NAMES = ("x", "input", "activation", "mixed_qkv", "output")
_CONV_WEIGHT_PORT_NAMES = ("weight", "weights")
_CONV_STATE_PORT_NAMES = ("conv_states", "conv_state", "state", "cache")
_CONV_STATE_3D_RANK = 3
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


def _uses_arch35(hw: ResolvedHardwareEnv) -> bool:
    return hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")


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
    arch35 = _uses_arch35(hw)
    if abi.implementation_id == "causal_conv1d_arch35_fn" and not arch35:
        raise ValueError("causal_conv1d_arch35_fn_requires_arch35")


def _align_up(amount: int, granule: int) -> int:
    return (amount + granule - 1) // granule * granule


@dataclass(frozen=True, slots=True)
class _Transfer:
    row_bytes: int
    rows: int = 1
    state: bool = False
    indexed: bool = False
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
                ceiling = rate
                if transfer.state:
                    surface = self.hw.gather_cold_bw(transfer.row_bytes, scatter=transfer.indexed)
                    ceiling = min(rate, surface.value_or(rate))
                seconds += dram / ceiling
                dram_bytes += dram
        if seconds:
            # P01 and the gather surface describe the installed die, while
            # each transfer is issued by only the current channel owners.
            active = len(owners) / self.hw.microarch.value.aiv_count
            caps += (PipeCapTerm(hbm, active * dram_bytes / seconds / MS_PER_SECOND),)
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


@dataclass(frozen=True, slots=True)
class _ConvGrid:
    tiles: tuple[int, ...]
    token_blocks: int
    tokens_per_block: int
    ub_bytes: int = 0

    @property
    def block_dim(self) -> int:
        return len(self.tiles) * self.token_blocks


def _arch35_grid(
    params: CausalConvParams, tokens: int, batch: int, *, cores: int, item: int,
    ub_bytes: int, line_bytes: int, indexed: bool,
) -> _ConvGrid:
    """Resolve CANN Arch35 CUTBSD from ring, output and FP32 accumulator capacities."""
    # ops-transformer mamba/causal_conv1d/op_host/causal_conv1d_tiling.cpp
    # ComputeUbLimitedBaseDim + ChooseBaseDim. All widths share the same
    # update/Fn template. Only a row that cannot fit in UB is channel split.
    dim, taps = params.channels, params.kernel_width
    if min(dim, taps, tokens, batch, cores, item, line_bytes) <= 0:
        raise ValueError("causal_conv_invalid_grid")
    channel_bytes = (taps + 1 + OUT_SLOTS) * item + (taps + params.has_bias) * 4
    alignment = line_bytes // item
    lines = ub_bytes // (alignment * channel_bytes)
    if not lines:
        raise ValueError("causal_conv_insufficient_ub")
    limit = alignment << (lines.bit_length() - 1)
    tile, co_batch = dim, 1
    if dim > limit:
        best = 0
        tile = limit
        candidate = limit
        while candidate >= alignment:
            columns = ceil(dim / candidate)
            available = cores // columns
            if not available:
                break
            busy = columns * ceil(tokens / ceil(tokens / available))
            if busy > best:
                tile, best = candidate, busy
            numerator, denominator = _ARCH35_CHANNEL_UTILIZATION
            if busy >= cores * numerator // denominator:
                break
            candidate //= 2
        if not best:
            raise ValueError("causal_conv_channels_exceed_grid")
    elif not indexed:
        co_batch = min(limit // dim, batch)
        while batch % co_batch:
            co_batch -= 1
    row_limit = cores // ceil(dim / tile)
    span = ceil(tokens / row_limit)
    aligned = _align_up(span, co_batch)
    numerator, denominator = _ARCH35_ROW_UTILIZATION
    if denominator * ceil(tokens / aligned) >= numerator * ceil(tokens / span):
        span = aligned
    else:
        co_batch = 1
    tiles = tuple(min(tile, dim - start) for start in range(0, dim, tile))
    return _ConvGrid(tiles, ceil(tokens / span), span, tile * co_batch * channel_bytes)


def _channel_tiles(
    spec: RecurrentKernelSpec, params: CausalConvParams, tokens: int, batch: int, service: _Service,
) -> _ConvGrid:
    channels = params.channels
    if _uses_arch35(service.hw):
        hw = service.hw.microarch.value
        return _arch35_grid(
            params, tokens, batch, cores=len(service.owners), item=ceil(dtype_bytes(spec.dtype)),
            ub_bytes=hw.ub_bytes, line_bytes=hw.l2_sector_bytes,
            indexed=bool(params.mode == _ConvMode.VARLEN.value or spec.cache_indices or spec.has_initial_state or spec.speculative.present),
        )
    # Arch22 retains five ring and two output rows in the activation
    # precision. The rolling SET_FLAG layout also keeps FP32 working rows.
    bytes_per_channel = (RING_SLOTS + OUT_SLOTS) * ceil(dtype_bytes(spec.dtype)) + CALC_SLOTS * 4
    ub_limit = (service.hw.microarch.value.ub_bytes - FN_UB_RESERVED_BYTES) // bytes_per_channel
    available = min(MAX_DIM_TILE_SIZE, ub_limit // DIM_ALIGN_ELEMS * DIM_ALIGN_ELEMS)
    if available <= 0:
        raise ValueError("causal_conv_insufficient_ub")
    if params.mode == _ConvMode.INCREMENTAL.value:
        tile, _, _ = update_geometry(batch, channels, len(service.owners))
        tile = min(tile, available)
    else:
        tile = min(channels, available)
    tiles = tuple(min(tile, channels - start) for start in range(0, channels, tile))
    blocks = min(tokens, max(1, len(service.owners) // len(tiles)))
    size = _align_up(max(tiles), DIM_ALIGN_ELEMS) * bytes_per_channel + FN_UB_RESERVED_BYTES
    return _ConvGrid(tiles, blocks, ceil(tokens / blocks), size)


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
    input_port: Slot[PortName], output_port: Slot[PortName], residual_port: Slot[PortName],
    channel_tiles: int = 1,
) -> WavePhaseSpec:
    alu, sfu = params.rolling_work(tokens)
    reads: tuple[_Transfer, ...] = (_Transfer(row, tokens, operand_port=input_port),)
    if params.has_residual_add:
        reads += (_Transfer(row, tokens, operand_port=residual_port),)
    convolution = service.compute("convolution", alu, owners, sfu=sfu, lane_ratio=lane_ratio)
    if params.mode == _ConvMode.INCREMENTAL.value and not _uses_arch35(service.hw):
        arch = service.hw.microarch.value
        cast_rate = service.hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
        # Cast the ring tap to FP32 before the dependent accumulator update.
        # lane_ratio is useful channels / critical owner's issued channels.
        channels = params.channels * tokens / lane_ratio
        cast_ms = channels * dtype_bytes("fp32") * MS_PER_SECOND / cast_rate.value if cast_rate.found else 0.0
        barrier = service.hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)
        startup = _VECTOR_STARTUP_CYCLES * MS_PER_SECOND / arch.clock_hz
        # Each owner's separate channel tiles must also drain their tap chains.
        tile_waves = ceil(tokens * channel_tiles / len(owners))
        latency = params.kernel_width * (cast_ms + tile_waves * (2 * startup + barrier / NS_PER_MS))
        convolution = replace(convolution, latency_ms=latency)
    stages = (
        service.copy("input", "read", reads,
                     owners, flag_ns=service.load_flag_ns),
        convolution,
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


def _fn_history(
    lengths: tuple[int, ...], slots: tuple[int | None, ...], initial: tuple[bool, ...], skipped: set[int],
    grid: _ConvGrid, history: int,
) -> tuple[int, int]:
    """Count the ring seed for each new token block, including intra-sequence restarts."""
    warm_rows = input_rows = offset = 0
    for length, slot, warm in zip(lengths, slots, initial, strict=True):
        if length and slot not in skipped:
            warm_rows += history * warm
            boundary = _align_up(offset + 1, grid.tokens_per_block)
            for token in range(boundary, offset + length, grid.tokens_per_block):
                previous = min(history, token - offset)
                input_rows += previous
                warm_rows += (history - previous) * warm
        offset += length
    return warm_rows, input_rows


def _state_rows(
    spec: RecurrentKernelSpec, tiles: tuple[int, ...], rows: int, port: Slot[PortName],
) -> tuple[_Transfer, ...]:
    """Each history row and each channel stripe is an independently addressed DMA."""
    return tuple(
        _Transfer(_row_bytes(channels, spec.state_dtype), rows * count, state=True,
                  indexed=bool(spec.cache_indices), operand_port=port)
        for channels, count in Counter(tiles).items() if rows
    )


class _ConvMode(StrEnum):
    VARLEN = "varlen"
    INCREMENTAL = "incremental"


def _rolling_waves(
    op: PhysicalKernelOp, spec: RecurrentKernelSpec, params: CausalConvParams, service: _Service,
    active: Counter[int], total_tokens: int, ple_spec_writeback: bool, input_port: Slot[PortName], row: int,
) -> tuple[_ConvGrid, tuple[int, ...], list[TileWaveSpec]]:
    """Build separate PLE token waves, ragged Fn tails or rolling Update ownership."""
    batch = active.total()
    channels, width = params.channels, params.kernel_width
    output_port = _operand_port(op.output_ports, "y", "output", "out")
    residual_port = _operand_port(op.input_ports, "residual")
    if ple_spec_writeback:
        # Triton _ple_conv_spec_kernel[(T, cdiv(C, BLOCK_C))] evaluates every
        # speculative token in parallel against immutable conv_state, followed
        # by _ple_conv_spec_writeback_kernel[(num_reqs, cdiv(C, BLOCK_C))].
        tiles = tuple(min(_PLE_TRITON_BLOCK_C, channels - start) for start in range(0, channels, _PLE_TRITON_BLOCK_C))
        token_blocks = total_tokens
        grid = _ConvGrid(tiles, token_blocks, 1, _PLE_TRITON_BLOCK_C * (width + 2) * ceil(dtype_bytes(spec.dtype)))
        owners, lane_ratio = _wave_occupancy(total_tokens, tiles, service.owners)
        waves = [
            TileWaveSpec(
                0, (owners[0],),
                (_rolling_phase(params, service, row, total_tokens, owners, lane_ratio, 1, 1,
                                input_port, output_port, residual_port, len(tiles)),),
                slots_depth=1,
            ),
        ]
    else:
        grid = _channel_tiles(spec, params, total_tokens, batch, service)
        tiles, token_blocks = grid.tiles, grid.token_blocks
        available = service.owners[:grid.block_dim] if _uses_arch35(service.hw) else service.owners
        if params.mode == _ConvMode.VARLEN.value:
            owners, lane_ratio = _wave_occupancy(token_blocks, tiles, available)
            repeats, tail = divmod(total_tokens, token_blocks)
            phases: tuple[WavePhaseSpec, ...] = (
                _rolling_phase(params, service, row, token_blocks, owners, lane_ratio, OUT_SLOTS, repeats,
                               input_port, output_port, residual_port),
            )
            if tail:
                tail_owners, tail_ratio = _wave_occupancy(tail, tiles, owners)
                phases += (_rolling_phase(params, service, row, tail, tail_owners, tail_ratio, OUT_SLOTS, 1,
                                          input_port, output_port, residual_port),)
            waves = [TileWaveSpec(0, (owners[0],), phases, slots_depth=OUT_SLOTS)]
        else:
            owners, _ = _wave_occupancy(batch, tiles, available)
            waves = []
            start = 0
            live = batch
            for length, completed in sorted(active.items()):
                active_owners, lane_ratio = _wave_occupancy(live, tiles, owners)
                phase = _rolling_phase(params, service, row, live, active_owners, lane_ratio, 1, length - start,
                                       input_port, output_port, residual_port, len(tiles))
                # The template carries aggregate work and the stages carry the participating AIV mask.
                waves.append(TileWaveSpec(len(waves), (active_owners[0],), (phase,), slots_depth=1))
                start, live = length, live - completed
    return grid, owners, waves


def _conv_program(
    op: PhysicalKernelOp, spec: RecurrentKernelSpec, params: CausalConvParams, service: _Service,
    *, in_place_state_port: bool = False, kernel_floor_ms: float = 0.0,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...], int, int, int]:
    lengths = params.seq_lengths or spec.lengths
    slots = tuple(index.value if index.present else None for index in spec.cache_indices) or (None,) * len(lengths)
    initial = spec.has_initial_state or (params.mode == _ConvMode.INCREMENTAL.value,) * len(lengths)
    if params.channels < 1 or params.kernel_width < 1 or any(length < 0 for length in lengths):
        raise ValueError("invalid_causal_conv_geometry")
    skipped = {params.pad_slot_id, *params.null_block_id.entries}
    active = Counter(params.active_lengths(spec.lengths, spec.cache_indices))
    if not active:
        return (), (), 0, 0, 1

    input_port = _operand_port(op.input_ports, "x", "input", "activation", "mixed_qkv", "output")
    state_input = _operand_port(op.input_ports, "conv_states", "conv_state", "state", "cache")
    state_output = _operand_port(op.output_ports, "conv_states", "conv_state", "state", "cache")
    if in_place_state_port and not state_output.present:
        state_output = state_input
    channels, width = params.channels, params.kernel_width
    row = _row_bytes(channels, spec.dtype)
    state_row = _row_bytes(channels, spec.state_dtype)
    history = width - 1
    history_reads = sum(history for length, slot, has_state in zip(lengths, slots, initial, strict=True)
                        if length and slot not in skipped and has_state)
    batch = active.total()
    verify = (spec.speculative.present and spec.speculative.value.step_role == StepRole.TARGET_VERIFY.value
              and params.mode == _ConvMode.INCREMENTAL.value)
    ple_spec_writeback = verify and params.write_state and params.has_residual_add
    if params.write_state and params.state_history_slots < history:
        raise ValueError("causal_conv_history_shorter_than_kernel")
    saved_rows = tuple(
        (min(params.state_history_slots, history + (length - 1 if verify else 0)), count)
        for length, count in active.items()
    ) if params.write_state else ()

    # Depthwise weights are shared across sequences. Each channel's weights
    # and rolling state are retained by its AIV owner for the token loop.
    total_tokens = sum(length * count for length, count in active.items())
    grid, owners, waves = _rolling_waves(
        op, spec, params, service, active, total_tokens, ple_spec_writeback, input_port, row,
    )
    tiles, token_blocks = grid.tiles, grid.token_blocks
    state_windows = _state_rows(spec, tiles, sum(size * count for size, count in saved_rows), state_output)
    workspace = restart_rows = 0
    arch35 = _uses_arch35(service.hw)
    prefix: tuple[LeafStageSpec, ...] = ()
    weight_port = _operand_port(op.input_ports, "weight", "weights")
    bias_port = _operand_port(op.input_ports, "bias")
    if arch35 and params.mode == _ConvMode.VARLEN.value:
        # Fn snapshots all warm histories on token block zero. Every
        # participating block then waits before reading its own ring seed.
        history_reads, restart_rows = _fn_history(lengths, slots, initial, skipped, grid, history)
        if spec.has_initial_state:
            warm = sum(seed for n, seed, slot in zip(lengths, initial, slots, strict=True) if n and slot not in skipped)
            lines = params.state_rows or max(len(lengths), max((i + 1 for i in slots if i is not None), default=0))
            area = params.state_history_slots * state_row
            workspace = lines * area
            first = owners[:len(tiles)]
            if warm:
                rows = params.state_history_slots * warm
                snapshot = _state_rows(spec, tiles, rows, state_input)
                scratch = tuple(replace(t, indexed=False, operand_port=EMPTY_SLOT) for t in snapshot)
                prefix = (
                    service.copy("snapshot_read", "read", snapshot, first, flag_ns=service.load_flag_ns),
                    service.copy("snapshot_write", "write", scratch, first, flag_ns=service.store_flag_ns),
                )
            sync = service.hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
            prefix += (LeafStageSpec("snapshot_sync", latency_ms=sync / NS_PER_MS, keep_empty=True),)
            state_input = EMPTY_SLOT
    elif arch35:
        # Update's InitRing always loads K - 1 rows from the selected state.
        history_reads = batch * history
    setup = service.copy("weights_and_history", "read", (
        _Transfer(width * row, operand_port=weight_port),
        _Transfer(row, int(params.has_bias), operand_port=bias_port),
        *_state_rows(spec, tiles, history_reads, state_input),
        _Transfer(row, restart_rows, operand_port=input_port),
    ), owners, flag_ns=service.load_flag_ns)
    loads = (*prefix, setup)
    if arch35 and token_blocks > 1:
        # Each token block loads the same weight stripe once. Repeated
        # copies consume MTE2 and L2 capacity, without another cold read.
        loads += (service.copy("weight_reuse", "read", (
            _Transfer(width * row, token_blocks - 1, operand_port=weight_port),
            _Transfer(row, (token_blocks - 1) * params.has_bias, operand_port=bias_port),
        ), owners, l2=True),)
    if params.mode == _ConvMode.INCREMENTAL.value:
        # Packed sequences have two boundary offsets. Cache index, initial
        # state flag and speculative accepted-token offset are optional GM reads.
        packed = any(port.logical_shape and len(port.logical_shape) == 2 and Slot.of(PortName(port.port_name)) == input_port
                     for port in op.input_ports)
        fields = 2 * bool(packed or params.seq_lengths or verify) + bool(spec.cache_indices) + bool(spec.has_initial_state) + verify
        owner_waves = ceil((total_tokens if ple_spec_writeback else batch) * len(tiles) / len(owners))
        scalar_ms = owner_waves * fields * _GM_LOAD_CYCLES * MS_PER_SECOND / service.hw.microarch.value.clock_hz
        loads = (LeafStageSpec("read_sequence_metadata", latency_ms=scalar_ms), *loads)
    if setup_work := params.setup_work(batch):
        setup_owners, setup_ratio = _wave_occupancy(batch, tiles, owners)
        setup_stage = service.compute("rolling_setup", setup_work, setup_owners, lane_ratio=setup_ratio)
        if params.mode == _ConvMode.INCREMENTAL.value:
            cast = service.hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
            cast_ms = setup_work * dtype_bytes("fp32") * MS_PER_SECOND / (setup_ratio * cast.value) if cast.found else 0.0
            setup_stage = replace(setup_stage, latency_ms=cast_ms, latency_from_first_service=True)
        loads += (setup_stage,)
    if ple_spec_writeback and state_windows:
        wb_owners, _ = _wave_occupancy(batch, tiles, service.owners)
        wb_reads: tuple[_Transfer, ...] = (
            *_state_rows(spec, tiles, batch * max(0, history - 1), state_input),
            _Transfer(row, total_tokens, operand_port=input_port),
        )
        wb_launch = LeafStageSpec("spec_writeback_launch", latency_ms=kernel_floor_ms, keep_empty=True)
        wb_read = service.copy("spec_writeback_read", "read", wb_reads, wb_owners, flag_ns=service.load_flag_ns)
        wb_write = service.copy("state_writeback", "write", state_windows, wb_owners, flag_ns=service.store_flag_ns)
        wb_edges = (
            SyncEdge("spec_writeback_launch", "spec_writeback_read"),
            SyncEdge("spec_writeback_read", "state_writeback"),
        )
        waves.append(TileWaveSpec(
            len(waves), (wb_owners[0],),
            (WavePhaseSpec("spec_writeback", (wb_launch, wb_read, wb_write), wb_edges),),
            slots_depth=1,
        ))
        return loads, tuple(waves), grid.ub_bytes, workspace, 2
    if verify and params.write_state and not _uses_arch35(service.hw):
        # Arch35 writes the dead ring slots directly. Arch22 reloads the retained window.
        reloads = tuple(replace(transfer, operand_port=state_input) for transfer in state_windows)
        loads += (service.copy("state_reload", "read", reloads, owners, flag_ns=service.load_flag_ns),)
    if state_windows:
        stage = service.copy("state_writeback", "write", state_windows, owners, flag_ns=service.store_flag_ns)
        if params.mode == _ConvMode.INCREMENTAL.value:
            max_slots = max(size for size, _ in saved_rows)
            startup_ms = _MTE3_STARTUP_CYCLES * MS_PER_SECOND / service.hw.microarch.value.clock_hz
            # Flush the output queue before copying history rows, then drain
            # state writes before the next sequence can reuse the rolling ring.
            stage = replace(stage, latency_ms=owner_waves * (max_slots * startup_ms + 2 * service.store_flag_ns / NS_PER_MS))
        waves.append(TileWaveSpec(len(waves), (owners[0],), (WavePhaseSpec("writeback", (stage,)),), slots_depth=1))
    return loads, tuple(waves), grid.ub_bytes, workspace, 1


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


def _history_slots(port: TensorPortContract, channels: int) -> int:
    """Both [slots, history, C] and the transposed [slots, C, history] view are used."""
    left, right = port.logical_shape[-2:]
    if right == channels:
        return left
    if left == channels:
        return right
    raise ValueError("causal_conv_state_channel_mismatch")


def _derive_causal_conv_from_vector(
    op: PhysicalKernelOp, spec: VectorNormKernelSpec, abi: ResolvedAbiCapability,
) -> tuple[RecurrentKernelSpec, CausalConvParams]:
    """Derive typed CausalConv1d geometry from a vector-spec op and its port contracts."""
    x_port = next(
        (port for port in op.input_ports if port.port_name in _CONV_INPUT_PORT_NAMES),
        op.input_ports[0] if op.input_ports else None,
    )
    w_port = next((port for port in op.input_ports if port.port_name in _CONV_WEIGHT_PORT_NAMES), None)
    bias_port = next((port for port in op.input_ports if port.port_name == "bias"), None)
    residual_port = next((port for port in op.input_ports if port.port_name == "residual"), None)
    state_in = next((port for port in op.input_ports if port.port_name in _CONV_STATE_PORT_NAMES), None)
    state_out = next((port for port in op.output_ports if port.port_name in _CONV_STATE_PORT_NAMES), None)

    x_shape = x_port.logical_shape if x_port is not None else ()
    channels = spec.width or (x_shape[-1] if x_shape else 0)
    tokens = spec.rows or (prod(x_shape[:-1]) if len(x_shape) >= 2 else (1 if x_shape else 0))
    if channels < 1 or tokens < 0:
        raise ValueError("invalid_causal_conv_geometry")

    if w_port is not None and w_port.logical_shape:
        w_shape = w_port.logical_shape
        if len(w_shape) == 2:
            kernel_width = (
                w_shape[0] if w_shape[1] == channels
                else w_shape[1] if w_shape[0] == channels
                else min(w_shape)
            )
        else:
            w_elems = prod(w_shape)
            kernel_width = w_elems // channels if w_elems % channels == 0 else w_shape[-1]
    elif op.logical_attrs.k.present:
        kernel_width = op.logical_attrs.k.value
    elif spec.reduction_extent > 0:
        kernel_width = spec.reduction_extent
    elif state_in is not None and len(state_in.logical_shape) >= 2:
        kernel_width = _history_slots(state_in, channels) + 1
    else:
        raise ValueError("causal_conv_requires_kernel_width")

    if kernel_width < 1:
        raise ValueError("invalid_causal_conv_geometry")

    is_prefill = abi.aclnn_symbol == _CANN_FN or abi.implementation_id in _VARLEN_CONV_IDS
    mode: Literal["varlen", "incremental"] = "varlen" if is_prefill else "incremental"
    seq_count = op.logical_attrs.sequence_count.value_or(0)
    if not is_prefill and seq_count <= 0 and tokens > 1:
        if (state_in is not None and len(state_in.logical_shape) == _CONV_STATE_3D_RANK
                and 0 < state_in.logical_shape[0] <= tokens):
            seq_count = state_in.logical_shape[0]
        else:
            seq_count = tokens
    if seq_count > 1 and tokens > 0:
        base_len, rem = divmod(tokens, seq_count)
        lengths = tuple(base_len + (index < rem) for index in range(seq_count))
    else:
        lengths = (tokens,) if tokens else ()

    if state_in is not None and len(state_in.logical_shape) >= 2:
        history_slots = _history_slots(state_in, channels)
    elif state_out is not None and len(state_out.logical_shape) >= 2:
        history_slots = _history_slots(state_out, channels)
    else:
        history_slots = max(0, kernel_width - 1)

    act_kind = op.logical_attrs.activation_kind.value_or("none")
    activation: Literal["none", "silu", "swish"] = (
        "silu" if (act_kind == "silu" or spec.is_sfu)
        else "swish" if act_kind == "swish"
        else "none"
    )
    has_bias = (
        spec.has_bias or bias_port is not None
        or op.logical_attrs.has_bias.value_or(False) or op.logical_attrs.bias.value_or(False)
    )
    has_residual = spec.has_residual_add or residual_port is not None
    state_dtype = (
        state_in.dtype if state_in is not None
        else state_out.dtype if state_out is not None
        else spec.input_dtype
    )
    params = CausalConvParams(
        channels=channels,
        kernel_width=kernel_width,
        mode=mode,
        has_bias=has_bias,
        activation=activation,
        write_state=(state_out is not None) or (not is_prefill and state_in is not None),
        state_history_slots=history_slots,
        seq_lengths=lengths,
        has_residual_add=has_residual,
    )
    recurrent_spec = RecurrentKernelSpec(
        variant="causal_conv_prefill" if is_prefill else "causal_conv_update",
        lengths=lengths,
        dtype=spec.input_dtype,
        state_dtype=state_dtype,
        speculative=spec.speculative,
        causal_conv=Slot.of(params),
        has_initial_state=(state_in is not None,) * len(lengths),
    )
    return recurrent_spec, params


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
        minimum = hw.dispatch_envelope.value.min_kernel_floor_ms if hw.dispatch_envelope.present else 0.0
        if not minimum:
            minimum = next((ms for role, ms in arch.invocation_floors_ms if role == "vector"), 0.0)
        ub_bytes = workspace = 0
        kernel_launches = 1
        conv_variant = ""
        match op.spec:
            case RecurrentKernelSpec(variant="causal_conv_prefill" | "causal_conv_update",
                                     causal_conv=Slot(entries=(CausalConvParams() as params,))) as spec if abi.implementation_id != _STATE_COPY:
                conv_variant = spec.variant
                stages, waves, ub_bytes, workspace, kernel_launches = _conv_program(
                    op, spec, params, service, kernel_floor_ms=minimum,
                )
            case CacheCommitKernelSpec(variant="conv_state_commit", state_plane="conv_state") as spec if (
                abi.implementation_id == _STATE_COPY
            ):
                if spec.dest_l2_resident:
                    arch.chip_pipe_rate("l2")
                stages, waves = _commit_stages(op, spec, service), ()
            case VectorNormKernelSpec() as vec_spec if abi.aclnn_symbol in _CANN_CONV_SYMBOLS:
                conv_spec, params = _derive_causal_conv_from_vector(op, vec_spec, abi)
                conv_variant = conv_spec.variant
                stages, waves, ub_bytes, workspace, kernel_launches = _conv_program(
                    op, conv_spec, params, service, in_place_state_port=True, kernel_floor_ms=minimum,
                )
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
                                      l2_miss_bytes=misses, ub_peak_bytes=ub_bytes, workspace_peak_bytes=max(workspace, op.workspace_bytes))
        compute_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us, write_us = read / (arch.hbm_read_gbps * 1_000), write / (arch.hbm_write_gbps * 1_000)
        hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
        total_floor_ms = kernel_launches * minimum
        launch_us = total_floor_ms * 1_000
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
            tile_waves=waves, floor=LowerBoundFloor(minimum_ms=total_floor_ms, provenance="hardware_invocation"),
            memory_delta=memory, use_c11_wave_accel=bool(waves) and conv_variant == "causal_conv_prefill",
        )


CAUSAL_CONV_DESCRIPTOR = LeafKernelDescriptor(
    "causal_conv", frozenset({"recurrent", "cache_commit", "vector_norm"}),
    frozenset(_ABI_SYMBOLS),
    _CausalConvLeaf(), supports_periodic_waves=True, upstream_sources=(_SOURCE,),
)
