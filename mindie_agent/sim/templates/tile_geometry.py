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
from types import SimpleNamespace

from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIC_POOLS,
    LiveBufferSpec,
    TilePipelineSpec,
    solve,
)
from mindie_agent.sim.schema.common import ModelingError

from .contracts import TileLangLoweringProfile


def validate_live_buffer_owners(buffers: Sequence[LiveBufferSpec]) -> None:
    for buffer in buffers:
        allowed = (
            {"aiv"} if buffer.pool == "ub" else {"aic"} if buffer.pool in AIC_POOLS
            else {"aic", "aiv", "die"} if buffer.pool == "l2" else set()
        )
        if buffer.owner_kind not in allowed:
            raise ModelingError(f"live_buffer_pool_owner_mismatch:{buffer.name}:{buffer.pool}:{buffer.owner_kind}")


def solve_template_tile(
    datapath, family, candidate, *, state=None, die=0, reserved=0,
    tilelang_profile: TileLangLoweringProfile | None = None,
):
    validate_live_buffer_owners(candidate.buffers)
    if candidate.uses_simt and datapath.simt_ub_carveout_bytes <= 0:
        raise ModelingError("template_simt_carveout_required")
    existing = state.reserved_bytes(die) if state is not None else 0
    capacity = dict(datapath.buffers)
    simt_carveout = datapath.simt_ub_carveout_bytes if candidate.uses_simt else 0
    if tilelang_profile is not None:
        capacity["ub"] = tilelang_profile.simd_ub_ceiling_bytes
        if candidate.uses_simt:
            simt_carveout = max(
                int(datapath.simt_ub_carveout_bytes),
                max(0, capacity["ub"] - tilelang_profile.ub_ceiling_bytes),
            )
    if reserved < 0 or reserved + existing > capacity.get("l2", 0):
        raise ModelingError(f"template_l2_reservation_overflow:{family}")
    streams = max(1, state.active_stream_count(die)) if state is not None else 1
    options = dict(l2_granule_bytes=state.granule_bytes) if state is not None else {}
    pipeline = TilePipelineSpec(
        family, (candidate,),
        simt_ub_carveout_bytes=simt_carveout,
        subtile_waves=datapath.subtile_wave,
        active_l2_streams=streams, l2_reserved_bytes=reserved + existing,
        fused=candidate.fused, kernel_abi=candidate.kernel_abi, **options,
    )
    hw = SimpleNamespace(datapath=datapath, buffers=capacity, buffer_units={"l2": 1})
    solution = solve(pipeline, None, hw)
    if candidate.buffers and not solution.pool_peaks:
        raise ModelingError(f"template_live_buffers_without_pool_peaks:{family}")
    return solution


def ring_credit(ring, generation):
    return ring.initial_credit(ring.slot(generation)) if generation < ring.depth else ring.last_use(generation - ring.depth)
