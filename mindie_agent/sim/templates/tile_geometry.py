# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Shared tile liveness and ring-credit constraints for kernel templates."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.ring_buffer import RingBuffer
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIC_POOLS,
    LiveBufferSpec,
    TileCandidate,
    TilePipelineSpec,
    TileSolution,
    solve,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec

from .contracts import TileLangLoweringProfile


def validate_live_buffer_owners(buffers: Sequence[LiveBufferSpec]) -> None:
    for buffer in buffers:
        allowed = (
            {"aiv"} if buffer.pool == "ub" else {"aic"} if buffer.pool in AIC_POOLS
            else {"aic", "aiv", "die"} if buffer.pool == "l2" else set()
        )
        if buffer.owner_kind not in allowed:
            raise ModelingError(f"live_buffer_pool_owner_mismatch:{buffer.name}:{buffer.pool}:{buffer.owner_kind}")


@dataclass(frozen=True, slots=True)
class _TileSupply:
    datapath: DatapathCapabilitySpec
    buffers: dict[str, int]
    buffer_units: dict[str, int]


class _TileAdmission(Protocol):
    @property
    def granule_bytes(self) -> int: ...

    def reserved_bytes(self, die: int) -> int: ...

    def active_stream_count(self, die: int) -> int: ...


def solve_template_tile(
    datapath: DatapathCapabilitySpec, family: str, candidate: TileCandidate, *,
    state: Slot[_TileAdmission] = EMPTY_SLOT, die: int = 0, reserved: int = 0,
    tilelang_profile: Slot[TileLangLoweringProfile] = EMPTY_SLOT,
) -> TileSolution:
    validate_live_buffer_owners(candidate.buffers)
    if candidate.uses_simt and datapath.simt_ub_carveout_bytes <= 0:
        raise ModelingError("template_simt_carveout_required")
    existing = 0
    streams = 1
    if state.present:
        existing = state.value.reserved_bytes(die)
        streams = max(1, state.value.active_stream_count(die))
    capacity = dict(datapath.buffers)
    simt_carveout = datapath.simt_ub_carveout_bytes if candidate.uses_simt else 0
    if tilelang_profile.present:
        profile = tilelang_profile.value
        capacity["ub"] = profile.simd_ub_ceiling_bytes
        if candidate.uses_simt:
            simt_carveout = max(
                int(datapath.simt_ub_carveout_bytes),
                max(0, capacity["ub"] - profile.ub_ceiling_bytes),
            )
    if reserved < 0 or reserved + existing > capacity.get("l2", 0):
        raise ModelingError(f"template_l2_reservation_overflow:{family}")
    modes: set[str] = set()
    for wave in datapath.subtile_wave:
        if wave.native_mode in modes:
            raise ModelingError(f"subtile_wave_duplicate_mode:{wave.native_mode}")
        modes.add(wave.native_mode)
    pipeline = TilePipelineSpec(
        family, (candidate,),
        simt_ub_carveout_bytes=simt_carveout,
        active_l2_streams=streams, l2_reserved_bytes=reserved + existing,
        fused=candidate.fused, kernel_abi=candidate.kernel_abi,
    )
    if state.present:
        pipeline = replace(pipeline, l2_granule_bytes=state.value.granule_bytes)
    hw = _TileSupply(datapath, capacity, {"l2": 1})
    solution = solve(pipeline, EMPTY_SLOT, hw)
    if candidate.buffers and not solution.pool_peaks:
        raise ModelingError(f"template_live_buffers_without_pool_peaks:{family}")
    return solution


def ring_credit(ring: RingBuffer, generation: int) -> str:
    return ring.initial_credit(ring.slot(generation)) if generation < ring.depth else ring.last_use(generation - ring.depth)
