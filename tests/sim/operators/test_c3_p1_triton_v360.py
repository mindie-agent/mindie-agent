# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock offline invariants for triton-ascend@v3.6.0 engine and per-kernel profiles."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedHardwareEnv
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, PipeName
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.triton.engine import (
    evaluate_triton_program,
    resolve_dynamic_cv_pipeline,
    resolve_triton_buffers,
    resolve_ub_capacity_bytes,
)
from mindie_agent.sim.prediction.operators.triton.profiles import (
    GatedLayerNormGeometry,
    GdnGatingGeometry,
    L2NormGeometry,
    MergeGeometry,
    PenaltyGeometry,
    RopeGeometry,
    TileGeometry,
    TritonDot,
    TritonExtendedKernel,
    TritonKernel,
    TritonProgramSpec,
    TritonProgramWork,
    TritonTransfer,
    profile_triton_kernel,
    rope_requires_qk_clone,
)

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def hw_a3_9362() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend910_9362")


@pytest.fixture(scope="module")
def hw_a3_9382() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend910_9382")


@pytest.fixture(scope="module")
def hw_a5() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend950DT_9582")


@pytest.fixture(scope="module")
def hw_a2() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend910B4")


def _max_placed_units(program: LeafExecutionProgram, pipe: PipeName) -> int:
    return max(
        (len(place.units) for stage, _ in program.stage_runs() for place in stage.placement if place.pipe == pipe),
        default=0,
    )


def _stage_caps(program: LeafExecutionProgram, suffix: str) -> dict[str, float]:
    stage = next(s for s, _ in program.stage_runs() if s.stage_id.endswith(suffix))
    return {cap.pipe_name: cap.max_rate for cap in stage.caps}


def test_v360_multibuffer_dynamic_cv_and_nonpersistent_slots(
    hw_a2: ResolvedHardwareEnv, hw_a3_9362: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv,
) -> None:
    work = TritonProgramWork(
        reads=(TritonTransfer(1, 4096),), writes=(TritonTransfer(1, 4096),),
        vector_ops=4096, ub_working_bytes=32768, buffered_bytes=16384,
    )
    spec = TritonProgramSpec("v360_probe", 128, work, buffers=1)
    assert resolve_triton_buffers(spec, hw_a3_9362) == 2
    assert resolve_triton_buffers(spec, hw_a5) == 2
    hw_cann85 = replace(hw_a5, runtime_env=Slot.of(replace(hw_a5.runtime_env.value, cann_version=parse_cann_version("8.5"))))
    assert resolve_triton_buffers(spec, hw_cann85) == 1
    assert resolve_dynamic_cv_pipeline(spec, hw_a5) is True
    assert resolve_dynamic_cv_pipeline(spec, hw_a3_9362) is False
    assert resolve_dynamic_cv_pipeline(spec, hw_a2) is False

    for hw in (hw_a3_9362, hw_a5):
        prog = evaluate_triton_program(spec, hw)
        assert prog.tile_waves
        assert all(wave.slots_depth == 1 for wave in prog.tile_waves)
        assert all(stage.placement for stage, _ in prog.stage_runs())


def test_mix_dot_aic_cap_subblock_gm_direct_mte2_and_floor(
    hw_a2: ResolvedHardwareEnv, hw_a3_9362: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv,
) -> None:
    dot = TritonDot(64, 64, 64, "bf16")
    gm_work = TritonProgramWork(dots=(dot,), epilogue_ops=4096, writes=(TritonTransfer(1, 8192),), ub_working_bytes=16384)
    one_prog = evaluate_triton_program(TritonProgramSpec("mix_dot_1", 1, gm_work), hw_a3_9362)
    assert _max_placed_units(one_prog, "aic") == 1
    assert _max_placed_units(one_prog, "aiv") == 2

    full_prog = evaluate_triton_program(TritonProgramSpec("mix_dot_40", 40, gm_work), hw_a3_9362)
    assert _max_placed_units(full_prog, "aic") == 20
    assert _max_placed_units(full_prog, "aiv") == 40
    assert full_prog.tile_waves[0].phases[0].repeat_count == 2
    assert full_prog.total_work.mte2_aic_bytes > 0
    assert not any(stage.stage_id.endswith("_stage_operands") for stage, _ in full_prog.stage_runs())
    assert not any(stage.stage_id.endswith("_ub_to_l1") for stage, _ in full_prog.stage_runs())
    # Pure GM-sourced dot without post-dot writes produces zero MTE3 traffic.
    pure_gm = TritonProgramWork(dots=(dot,), ub_working_bytes=4096)
    pure_prog = evaluate_triton_program(TritonProgramSpec("mix_pure_gm", 4, pure_gm), hw_a5)
    assert pure_prog.total_work.mte2_aic_bytes > 0
    assert pure_prog.total_work.mte3_bytes == 0

    for hw in (hw_a2, hw_a3_9362, hw_a5):
        prog = evaluate_triton_program(TritonProgramSpec("mix_floor", 2, pure_gm), hw)
        floors = dict(hw.microarch.value.invocation_floors_ms)
        assert prog.floor.minimum_ms == max(floors.get("mix", 0.0), floors.get("cube", 0.0), floors.get("vector", 0.0))
        assert prog.floor.minimum_ms > 0.0

    # A5 dynamic_cv_pipeline uses mode4_intra_block_ns (< A3 paired_sync_ms).
    aiv_dot = TritonProgramWork(vector_ops=4096, epilogue_ops=4096, dots=(dot,), ub_working_bytes=16384)
    p_a3 = evaluate_triton_program(TritonProgramSpec("mix_sync", 2, aiv_dot), hw_a3_9362)
    p_a5 = evaluate_triton_program(TritonProgramSpec("mix_sync", 2, aiv_dot), hw_a5)
    sync_a3 = next(s.latency_ms for s, _ in p_a3.stage_runs() if s.stage_id.endswith("_aic_to_aiv"))
    sync_a5 = next(s.latency_ms for s, _ in p_a5.stage_runs() if s.stage_id.endswith("_aic_to_aiv"))
    assert 0.0 < sync_a5 < sync_a3


def test_a5_three_ub_regimes_and_degrade_before_spill(hw_a5: ResolvedHardwareEnv) -> None:
    arch = hw_a5.microarch.value
    simd_work = TritonProgramWork(vector_ops=1024, ub_working_bytes=1024)
    mix_work = TritonProgramWork(vector_ops=1024, simt_instructions=64, ub_working_bytes=1024)
    simt_only = TritonProgramWork(simt_instructions=64, ub_working_bytes=1024)
    assert resolve_ub_capacity_bytes(simd_work, arch) == 248 * 1024
    assert resolve_ub_capacity_bytes(mix_work, arch) == 216 * 1024
    assert resolve_ub_capacity_bytes(simt_only, arch) == 120 * 1024

    # 200 KiB + 80 KiB = 280 KiB > 248 KiB -> drops buffers 2 -> 1 with zero spill.
    degrade = TritonProgramWork(
        reads=(TritonTransfer(1, 4096),), writes=(TritonTransfer(1, 4096),),
        vector_ops=4096, ub_working_bytes=200 * 1024, buffered_bytes=80 * 1024,
    )
    prog_ok = evaluate_triton_program(TritonProgramSpec("ub_degrade", 2, degrade, buffers=2), hw_a5)
    assert prog_ok.memory_delta.workspace_peak_bytes == 0
    assert prog_ok.memory_delta.ub_peak_bytes == 200 * 1024

    # 260 KiB > 248 KiB even after degrading 2 -> 1 -> spills only (260 - 248) = 12 KiB/core.
    overflow = replace(degrade, ub_working_bytes=260 * 1024, buffered_bytes=40 * 1024)
    prog_spill = evaluate_triton_program(TritonProgramSpec("ub_spill", 2, overflow, buffers=2), hw_a5)
    assert prog_spill.memory_delta.ub_peak_bytes == 248 * 1024
    assert prog_spill.memory_delta.workspace_peak_bytes == (12 * 1024) * 2


def test_rope_and_siso_token_parallelism_and_nightly_clone(
    hw_a3_9362: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv,
) -> None:
    for kernel in (TritonKernel.ROPE, TritonExtendedKernel.ROPE_SISO):
        bs1 = profile_triton_kernel(kernel, RopeGeometry(1, 32, 8, 128, 64)).program
        bs8 = profile_triton_kernel(kernel, RopeGeometry(8, 32, 8, 128, 64)).program
        bs64 = profile_triton_kernel(kernel, RopeGeometry(64, 32, 8, 128, 64)).program
        assert (bs1.grid_programs, bs8.grid_programs, bs64.grid_programs) == (1, 8, 64)
        p1_a3 = evaluate_triton_program(bs1, hw_a3_9362)
        p64_a3 = evaluate_triton_program(bs64, hw_a3_9362)
        assert _max_placed_units(p1_a3, "aiv") == 1
        assert _max_placed_units(p64_a3, "aiv") == 40
        assert p1_a3.total_work.hbm_read_bytes < p64_a3.total_work.hbm_read_bytes
        assert all(transfer.pattern == "strided" for transfer in bs1.work.reads)

    rc1_stack = SealedStackState(stack_revision=Slot.of(StackReleasePin.ASCEND_V0340RC1))
    nightly_stack = SealedStackState(stack_revision=Slot.of(StackReleasePin.ASCEND_NIGHTLY))
    assert rope_requires_qk_clone(rc1_stack) is False
    assert rope_requires_qk_clone(nightly_stack) is True
    p_rc1 = evaluate_triton_program(profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(4, 32, 8, 128, 64)).program, hw_a5)
    p_nightly = evaluate_triton_program(
        profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(4, 32, 8, 128, 64, include_qk_clone=True)).program, hw_a5,
    )
    clone_bytes = 4 * 40 * 128 * 2
    assert p_nightly.total_work.hbm_read_bytes >= p_rc1.total_work.hbm_read_bytes + clone_bytes
    assert p_nightly.total_work.hbm_write_bytes >= p_rc1.total_work.hbm_write_bytes + clone_bytes


def test_gdn_gating_and_l2norm_single_core_collapse(hw_a3_9382: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv) -> None:
    gdn_1 = evaluate_triton_program(
        profile_triton_kernel(TritonExtendedKernel.FUSED_GDN_GATING, GdnGatingGeometry(1, 32, aiv_count=48)).program,
        hw_a3_9382,
    )
    gdn_64 = evaluate_triton_program(
        profile_triton_kernel(TritonExtendedKernel.FUSED_GDN_GATING, GdnGatingGeometry(64, 32, aiv_count=64)).program,
        hw_a5,
    )
    gdn_65 = evaluate_triton_program(
        profile_triton_kernel(TritonExtendedKernel.FUSED_GDN_GATING, GdnGatingGeometry(65, 32, aiv_count=64)).program,
        hw_a5,
    )
    assert _max_placed_units(gdn_1, "mte2_aiv") == 1
    assert _max_placed_units(gdn_64, "mte2_aiv") == 1
    assert _max_placed_units(gdn_65, "mte2_aiv") == 2

    l2_69 = evaluate_triton_program(
        profile_triton_kernel(TritonExtendedKernel.L2NORM, L2NormGeometry(69, 128, aiv_count=64)).program, hw_a5,
    )
    l2_70 = evaluate_triton_program(
        profile_triton_kernel(TritonExtendedKernel.L2NORM, L2NormGeometry(70, 128, aiv_count=64)).program, hw_a5,
    )
    assert _max_placed_units(l2_69, "mte2_aiv") == 1
    assert _max_placed_units(l2_70, "mte2_aiv") == 2
    assert l2_70.total_work.hbm_read_bytes > l2_69.total_work.hbm_read_bytes


def test_split_qkv_simt_mrope_and_gated_layernorm(hw_a3_9362: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv) -> None:
    for kernel in (TritonKernel.SPLIT_QKV_SIMT, TritonExtendedKernel.SPLIT_QKV_MROPE):
        spec = profile_triton_kernel(kernel, RopeGeometry(4, 16, 4, 128, 64)).program
        assert spec.work.simt_instructions == 0
        assert spec.work.vector_ops > 0
        for hw in (hw_a3_9362, hw_a5):
            prog = evaluate_triton_program(spec, hw)
            assert not any(stage.stage_id.endswith("_simt") for stage, _ in prog.stage_runs())
            assert _max_placed_units(prog, "aiv") == 4

    ln_16 = profile_triton_kernel(
        TritonExtendedKernel.LAYER_NORM_GATED, GatedLayerNormGeometry(16, 2048, group_size=128),
    ).program
    ln_128 = profile_triton_kernel(
        TritonExtendedKernel.LAYER_NORM_GATED, GatedLayerNormGeometry(128, 2048, group_size=128),
    ).program
    assert ln_16.grid_programs == 16
    assert ln_128.grid_programs == 32
    p_ln16 = evaluate_triton_program(ln_16, hw_a5)
    assert _max_placed_units(p_ln16, "aiv") == 16
    y_bytes = 16 * 2048 * 2
    rstd_bytes = 16 * 16 * 4
    write_logical = sum(
        access.logical_bytes for stage, rep in p_ln16.stage_runs() for access in stage.hbm_accesses
        if access.direction == "write" for _ in range(rep)
    )
    assert write_logical == y_bytes + rstd_bytes


def test_penalties_pack_mask_bincount_and_fused_merge(
    hw_a3_9382: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv,
) -> None:
    pen_1 = profile_triton_kernel(TritonKernel.PENALTIES, PenaltyGeometry(1, 151936)).program
    pen_2 = profile_triton_kernel(TritonKernel.PENALTIES, PenaltyGeometry(2, 151936)).program
    assert pen_1.grid_programs == 38
    assert pen_2.grid_programs == 76
    assert _max_placed_units(evaluate_triton_program(pen_1, hw_a5), "aiv") == 38
    assert _max_placed_units(evaluate_triton_program(pen_2, hw_a5), "aiv") == 64

    mask_spec = profile_triton_kernel(TritonKernel.PACK_PROMPT_MASK, TileGeometry(128, 128)).program
    assert all(transfer.pattern == "contiguous" for transfer in mask_spec.work.reads)
    mask_prog = evaluate_triton_program(mask_spec, hw_a5)
    assert not any(stage.stage_id.endswith("_gather") for stage, _ in mask_prog.stage_runs())

    bc_spec = profile_triton_kernel(TritonKernel.BINCOUNT, TileGeometry(1024, 1024, index_bytes=4)).program
    assert len(bc_spec.work.reads) == 1
    assert bc_spec.work.atomic_updates == 1024
    bc_prog = evaluate_triton_program(bc_spec, hw_a3_9382)
    read_logical = sum(
        access.logical_bytes for stage, rep in bc_prog.stage_runs() for access in stage.hbm_accesses
        if access.direction == "read" for _ in range(rep)
    )
    assert read_logical == 1024 * 4
    atomic_caps = _stage_caps(bc_prog, "_atomic_rmw")
    expected_atomic_ms = hw_a3_9382.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value / 1_000.0
    assert atomic_caps["hbm_w"] == pytest.approx(expected_atomic_ms)
    rec_spec = profile_triton_kernel(TritonKernel.RECORD_EXPERT_TOKENS, TileGeometry(64, 64)).program
    assert rec_spec.work.atomic_updates == 0

    merge_spec = profile_triton_kernel(TritonKernel.FUSED_MERGE, MergeGeometry(128, 128, 4, input_bytes=2)).program
    merge_prog = evaluate_triton_program(merge_spec, hw_a3_9382)
    lse_transfer = merge_spec.work.reads[1]
    assert lse_transfer.pattern == "strided" and lse_transfer.row_bytes == 4 and lse_transfer.stride_bytes == 512
    assert merge_spec.work.writes[0].row_bytes == 128 * 4
    load_caps = _stage_caps(merge_prog, "_load")
    hbm_read_ms = hw_a3_9382.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value / 1_000.0
    assert load_caps["hbm_r"] < hbm_read_ms
    # Gather cold surface caps indirect loads below sequential HBM read ceiling.
    gather_spec = profile_triton_kernel(TritonKernel.MAP_EXPERTS, TileGeometry(1024, 1024, index_bytes=4)).program
    gather_prog = evaluate_triton_program(gather_spec, hw_a3_9382)
    assert _stage_caps(gather_prog, "_gather")["hbm_r"] < hbm_read_ms
    assert merge_spec.work.vector_precision.value == DTypeCode.FP32
