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
    input_port: Slot[PortName], output_port: Slot[PortName], residual_port: Slot[PortName],
    channel_tiles: int = 1,
) -> WavePhaseSpec:
    alu, sfu = params.rolling_work(tokens)
    reads: tuple[_Transfer, ...] = (_Transfer(row, tokens, operand_port=input_port),)
    if params.has_residual_add:
        reads += (_Transfer(row, tokens, operand_port=residual_port),)
    convolution = service.compute("convolution", alu, owners, sfu=sfu, lane_ratio=lane_ratio)
    if params.mode == "incremental":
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


def _conv_program(
    op: PhysicalKernelOp, spec: RecurrentKernelSpec, params: CausalConvParams, service: _Service,
    *, in_place_state_port: bool = False,
) -> tuple[tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...]]:
    lengths = params.seq_lengths or spec.lengths
    slots = tuple(index.value if index.present else None for index in spec.cache_indices) or (None,) * len(lengths)
    initial = spec.has_initial_state or (params.mode == "incremental",) * len(lengths)
    if params.channels < 1 or params.kernel_width < 1 or any(length < 0 for length in lengths):
        raise ValueError("invalid_causal_conv_geometry")
    skipped = {params.pad_slot_id, *params.null_block_id.entries}
    active = Counter(params.active_lengths(spec.lengths, spec.cache_indices))
    if not active:
        return (), ()

    input_port = _operand_port(op.input_ports, "x", "input", "activation", "mixed_qkv", "output")
    output_port = _operand_port(op.output_ports, "y", "output", "out")
    residual_port = _operand_port(op.input_ports, "residual")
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
                           input_port, output_port, residual_port),
        )
        if tail:
            tail_owners, tail_ratio = _wave_occupancy(tail, tiles, owners)
            phases += (_rolling_phase(params, service, row, tail, tail_owners, tail_ratio, OUT_SLOTS, 1,
                                      input_port, output_port, residual_port),)
        waves = [TileWaveSpec(0, (owners[0],), phases, slots_depth=OUT_SLOTS)]
    else:
        owners, _ = _wave_occupancy(batch, tiles, service.owners)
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
    setup = service.copy("weights_and_history", "read", (
        _Transfer(width * row, operand_port=_operand_port(op.input_ports, "weight", "weights")),
        _Transfer(row, int(params.has_bias), operand_port=_operand_port(op.input_ports, "bias")),
        _Transfer(state_row * history, history_reads // history if history else 0, state=True, operand_port=state_input),
    ), owners, flag_ns=service.load_flag_ns)
    loads: tuple[LeafStageSpec, ...] = (setup,)
    if params.mode == "incremental":
        # Packed sequences have two boundary offsets. Cache index, initial
        # state flag and speculative accepted-token offset are optional GM reads.
        packed = any(port.logical_shape and len(port.logical_shape) == 2 and Slot.of(PortName(port.port_name)) == input_port
                     for port in op.input_ports)
        fields = 2 * bool(packed or params.seq_lengths or verify) + bool(spec.cache_indices) + bool(spec.has_initial_state) + verify
        owner_waves = ceil(batch * len(tiles) / len(owners))
        scalar_ms = owner_waves * fields * _GM_LOAD_CYCLES * MS_PER_SECOND / service.hw.microarch.value.clock_hz
        issue = service.hw.dispatch_envelope.value.aiv_first_issue_ms if service.hw.dispatch_envelope.present else 0.0
        loads = (LeafStageSpec("update_issue", latency_ms=issue),
                 LeafStageSpec("read_sequence_metadata", latency_ms=scalar_ms), setup)
    if setup_work := params.setup_work(batch):
        setup_stage = service.compute("rolling_setup", setup_work, owners)
        if params.mode == "incremental":
            _, setup_ratio = _wave_occupancy(batch, tiles, owners)
            cast = service.hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
            cast_ms = setup_work * dtype_bytes("fp32") * MS_PER_SECOND / (setup_ratio * cast.value) if cast.found else 0.0
            setup_stage = replace(setup_stage, latency_ms=cast_ms, latency_from_first_service=True)
        loads += (setup_stage,)
    if verify and params.write_state:
        # UPDATE reloads the retained window before advancing its rolling ring.
        reloads = tuple(replace(transfer, operand_port=state_input) for transfer in state_windows)
        loads += (service.copy("state_reload", "read", reloads, owners, flag_ns=service.load_flag_ns),)
    if any(transfer.row_bytes for transfer in state_windows):
        stage = service.copy("state_writeback", "write", state_windows, owners, flag_ns=service.store_flag_ns)
        if params.mode == "incremental":
            max_slots = max(transfer.row_bytes // state_row for transfer in state_windows)
            startup_ms = _MTE3_STARTUP_CYCLES * MS_PER_SECOND / service.hw.microarch.value.clock_hz
            # Flush the output queue before copying history rows, then drain
            # state writes before the next sequence can reuse the rolling ring.
            stage = replace(stage, latency_ms=owner_waves * (max_slots * startup_ms + 2 * service.store_flag_ns / NS_PER_MS))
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
        kernel_width = state_in.logical_shape[-2] + 1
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
        history_slots = state_in.logical_shape[-2]
    elif state_out is not None and len(state_out.logical_shape) >= 2:
        history_slots = state_out.logical_shape[-2]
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
        conv_variant = ""
        match op.spec:
            case RecurrentKernelSpec(variant="causal_conv_prefill" | "causal_conv_update",
                                     causal_conv=Slot(entries=(CausalConvParams() as params,))) as spec if abi.implementation_id != _STATE_COPY:
                conv_variant = spec.variant
                stages, waves = _conv_program(op, spec, params, service)
            case CacheCommitKernelSpec(variant="conv_state_commit", state_plane="conv_state") as spec if (
                abi.implementation_id == _STATE_COPY
            ):
                if spec.dest_l2_resident:
                    arch.chip_pipe_rate("l2")
                stages, waves = _commit_stages(op, spec, service), ()
            case VectorNormKernelSpec() as vec_spec if abi.aclnn_symbol in _CANN_CONV_SYMBOLS:
                conv_spec, params = _derive_causal_conv_from_vector(op, vec_spec, abi)
                conv_variant = conv_spec.variant
                stages, waves = _conv_program(op, conv_spec, params, service, in_place_state_port=True)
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
        if not minimum:
            minimum = next((ms for role, ms in arch.invocation_floors_ms if role == "vector"), 0.0)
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
            memory_delta=memory, use_c11_wave_accel=bool(waves) and conv_variant == "causal_conv_prefill",
        )


CAUSAL_CONV_DESCRIPTOR = LeafKernelDescriptor(
    "causal_conv", frozenset({"recurrent", "cache_commit", "vector_norm"}),
    frozenset(_ABI_SYMBOLS),
    _CausalConvLeaf(), supports_periodic_waves=True, upstream_sources=(_SOURCE,),
)
