# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Vector tile traffic and service bounds.

[Role] Bind physical DMA sectors and tile waves to the assigned vector lanes.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
)
from mindie_agent.sim.ir.leaf_linkage import (
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.op_enums import AccessDirection, ComputeKind, OperandTag
from mindie_agent.sim.ir.physical_plan import PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

_MX_BYTES = MappingProxyType({"mxfp8": 1.0, "mxfp4": 0.5, "fp4_e2m1": 0.5, "fp4_e1m2": 0.5})


_STREAM_SLOTS = 2


@dataclass(frozen=True, slots=True)
class _UbTiles:
    count: int
    ub_bytes: int
    queue_planes: int
    full_wave_fraction: float = 0.0


def _compute_precision(dtype: str) -> ComputePrecision:
    match canonical_format(dtype):
        case DTypeCode.BOOL | DTypeCode.UINT8:
            return "int8"
        case DTypeCode.INT32 | DTypeCode.INT64:
            return "fp32"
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
        case DTypeCode.MXFP8:
            return "mxfp8"
        case DTypeCode.MXFP4:
            return "mxfp4"
        case DTypeCode.FP4_E2M1:
            return "fp4_e2m1"
    raise ModelingError(f"vector_compute_dtype_unsupported:{dtype}")


def _bytes_per_element(dtype: str) -> float:
    mode = canonical_format(dtype)
    return _MX_BYTES[mode] if mode in _MX_BYTES else dtype_bytes(mode)


def _separate_scales(ports: tuple[TensorPortContract, ...]) -> set[str]:
    return {port.producer_op_id for port in ports if port.port_name in {PhysicalPort.ACTIVATION_SCALES.value, OperandTag.SCALE.value}
            or port.producer_port_name in {PhysicalPort.ACTIVATION_SCALES.value, OperandTag.SCALE.value}}


def _port_bytes(ports: tuple[TensorPortContract, ...]) -> int:
    separate_scales = _separate_scales(ports)
    return sum(port.physical_bytes + (0 if port.producer_op_id in separate_scales else port.scale_bytes)
               for port in ports if not port.onchip_ub_resident)


def _split_access(access: DirectionalHbmAccess, count: int, fraction: float, *, tail: bool) -> DirectionalHbmAccess:
    repeats, sector = count - 1, access.sector_bytes
    hit = floor(access.hit_bytes * fraction / sector) * sector
    miss = floor(access.miss_bytes * fraction / sector) * sector
    aligned = hit + miss
    tail_aligned = access.aligned_bytes - repeats * aligned
    logical = max(min(aligned, floor(access.logical_bytes * fraction)), ceil((access.logical_bytes - tail_aligned) / repeats))
    dram = floor(access.dram_service_bytes * fraction)
    if tail:
        return replace(access, logical_bytes=access.logical_bytes - repeats * logical, aligned_bytes=tail_aligned,
                       hit_bytes=access.hit_bytes - repeats * hit, miss_bytes=access.miss_bytes - repeats * miss,
                       dram_service_bytes=access.dram_service_bytes - repeats * dram)
    return replace(access, logical_bytes=logical, aligned_bytes=aligned, hit_bytes=hit, miss_bytes=miss,
                   dram_service_bytes=dram)


def _vector_wave(
    reads: tuple[LeafStageSpec, ...],
    compute: tuple[LeafStageSpec, ...],
    writes: tuple[LeafStageSpec, ...],
    edges: tuple[SyncEdge, ...],
    tiles: _UbTiles,
) -> TileWaveSpec:
    # Iteration i reads tile i, computes tile i-1 and stores tile i-2.
    # The input slot becomes free after compute and the output slot after
    # store. The two queues can reuse their slots independently.
    read_ids, compute_ids, write_ids = ({stage.stage_id for stage in group} for group in (reads, compute, writes))
    intra = tuple(edge for edge in edges if any(
        edge.src_stage in group and edge.dst_stage in group for group in (read_ids, compute_ids, write_ids)
    ))
    roots = sorted(compute_ids - {edge.dst_stage for edge in intra})
    sinks = sorted(compute_ids - {edge.src_stage for edge in intra})
    lags = (
        *(SyncEdge(reads[-1].stage_id, root, "loop_lag", 1) for root in roots),
        *(SyncEdge(sink, dst, "loop_lag", 1) for sink in sinks for dst in (reads[0].stage_id, *sorted(write_ids), *roots)),
        *(SyncEdge(writer, root, "loop_lag", 1) for writer in sorted(write_ids) for root in roots),
    )

    count = tiles.count
    full = tiles.full_wave_fraction or 1 / count

    def tile(group: tuple[LeafStageSpec, ...], *, tail: bool = False) -> tuple[LeafStageSpec, ...]:
        fraction = 1 - (count - 1) * full if tail else full
        return tuple(replace(
            stage,
            work=replace(
                stage.work, aiv_ops=stage.work.aiv_ops * fraction,
                aiv_ops_by_dtype=tuple((dtype, amount * fraction) for dtype, amount in stage.work.aiv_ops_by_dtype),
                mte2_aiv_bytes=stage.work.mte2_aiv_bytes * fraction,
                extended=tuple(replace(term, amount=term.amount * fraction) for term in stage.work.extended),
            ),
            latency_ms=stage.latency_ms * fraction,
            hbm_accesses=tuple(_split_access(access, count, full, tail=tail) for access in stage.hbm_accesses),
        ) for stage in group)

    def phase(name: str, work: tuple[LeafStageSpec, ...], repeats: int = 1) -> WavePhaseSpec:
        ids = {stage.stage_id for stage in work}
        return WavePhaseSpec(name, work, tuple(
            edge for edge in (*intra, *lags) if edge.dst_stage in ids and (edge.iteration_lag or edge.src_stage in ids)
        ), repeat_count=repeats)

    load, transform, store = (tile(group) for group in (reads, compute, writes))
    tail_load, tail_compute, tail_store = (tile(group, tail=True) for group in (reads, compute, writes))
    phases = [phase("ub_fill", load), phase("ub_second", (*(tail_load if count == 2 else load), *transform))]
    steady_repeats = count - _STREAM_SLOTS - 1
    if steady_repeats > 0:
        phases.append(phase("ub_ping_pong", (*load, *transform, *store), steady_repeats))
    if count > 2:
        phases.append(phase("ub_last_read", (*tail_load, *transform, *store)))
    phases.extend((phase("ub_last_compute", (*tail_compute, *store)), phase("ub_drain", tail_store)))
    return TileWaveSpec(0, (0,), tuple(phases), slots_depth=_STREAM_SLOTS)


def _dma_stage(
    name: str, direction: Literal["read", "write"], logical_bytes: int, hw: ResolvedHardwareEnv,
    die: int, active: int, operand_port: Slot[PortName] = EMPTY_SLOT,
    *, stage_role: StageRole = StageRole.WORK,
) -> LeafStageSpec:
    arch = hw.microarch.value
    sector = arch.l2_sector_bytes
    copy = align_up(logical_bytes, sector)
    dram = align_up(logical_bytes, arch.hbm_burst_granule_bytes)
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == AccessDirection.READ.value else "mte3"
    caps = (PipeCapTerm(pipe, arch.chip_pipe_rate(pipe, active_units=Slot.of(active)) / 1_000),) if active else ()
    access = DirectionalHbmAccess(die, direction, logical_bytes, copy, 0, copy, sector, dram, pipe,
                                  operand_port=operand_port)
    return LeafStageSpec(name, caps=caps, hbm_accesses=(access,), stage_role=stage_role)


def _operand_dma(
    name: str, direction: Literal["read", "write"], size: int, ports: tuple[TensorPortContract, ...],
    hw: ResolvedHardwareEnv, die: int, active: int, *, stage_role: StageRole = StageRole.WORK,
) -> LeafStageSpec:
    accesses: list[DirectionalHbmAccess] = []
    separate_scales = _separate_scales(ports)
    for port in ports:
        if port.onchip_ub_resident:
            continue
        amount = min(size, port.physical_bytes + (0 if port.producer_op_id in separate_scales else port.scale_bytes))
        if amount:
            accesses.extend(_dma_stage(name, direction, amount, hw, die, active,
                                       Slot.of(PortName(port.port_name))).hbm_accesses)
            size -= amount
    stage = _dma_stage(name, direction, size, hw, die, active, stage_role=stage_role)
    return replace(stage, hbm_accesses=(*accesses, *stage.hbm_accesses) if size else tuple(accesses))


def _directional_hbm_us(arch: DieMicroarchSpec, read: float, write: float) -> float:
    read_us = read / (arch.hbm_read_gbps * 1_000)
    write_us = write / (arch.hbm_write_gbps * 1_000)
    return hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)


def _vector_invocation_floor_ms(arch: DieMicroarchSpec, *, norm: bool = False) -> float:
    if norm:
        norm_floor = next((ms for role, ms in reversed(arch.invocation_floors_ms) if role == PhysicalPort.NORM.value), 0.0)
        if norm_floor > 0.0:
            return norm_floor
    return next((ms for role, ms in reversed(arch.invocation_floors_ms) if role == ComputeKind.VECTOR.value), 0.0)
