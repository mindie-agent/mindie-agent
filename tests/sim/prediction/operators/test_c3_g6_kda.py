# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RecurrentKda and ChunkKdaFwd source-level scheduling invariants."""

from __future__ import annotations

import importlib
import os
import time
from dataclasses import replace
from itertools import pairwise
from typing import Literal

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, StageRole
from mindie_agent.sim.ir.leaf_specs import KdaParams, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.kda import KDA_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PARAMS = KdaParams(
    1, 1, 128, 128, state_v_first=True, has_a_log=True, has_dt_bias=True,
    gate_dtype=DTypeCode.BF16, use_qk_l2norm_in_kernel=True,
)


def _build(
    soc: str, lengths: tuple[int, ...], *, p: KdaParams = _PARAMS, indexed: bool = True,
    preprocessed: bool = False, chunk: bool = False, units: tuple[int, ...] = (),
    initial: tuple[bool, ...] = (), state: DTypeCode = DTypeCode.FP32,
) -> LeafExecutionProgram:
    impl = "kda_recurrent_fp32_preprocessed_beta" if preprocessed else "kda_recurrent_raw_beta"
    launch: Literal["fla_npu", "aclnn"] = "fla_npu" if chunk else "aclnn"
    symbol = "fla_npu_stable::npu_chunk_kda_fwd" if chunk else "aclnnRecurrentKda"
    abi = ResolvedAbiCapability("kda_chunk_fla" if chunk else impl, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT)
    spec = RecurrentKernelSpec(
        variant="kda_chunk_prefill" if chunk else "kda_recurrent_decode", lengths=lengths,
        state_dtype=state, kda=Slot.of(p), has_initial_state=initial,
        cache_indices=tuple(Slot.of(i) for i, _ in enumerate(lengths)) if indexed else (),
    )
    hw = resolve_hardware_env(soc)
    op = PhysicalKernelOp(
        (0, 0, 0, "kda"), ("kda",), "kda", abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        stream_overlap=Slot.of(StreamOverlapContract(0, "compute_main", aiv_core_partition=units)),
    )
    program = KDA_DESCRIPTOR.kernel.build_program(op, hw)
    assert lower_leaf_program(program, hw).source is program
    return program


def _stages(program: LeafExecutionProgram, suffix: str) -> list[LeafStageSpec]:
    return [stage for stage in program.stages if stage.stage_id.endswith(suffix)]


def _bytes(program: LeafExecutionProgram, suffix: str) -> int:
    return sum(a.logical_bytes for stage in _stages(program, suffix) for a in stage.hbm_accesses)


@pytest.mark.tier0
@pytest.mark.parametrize("soc", [_A3, _A5])
def test_ragged_serial_depth_and_empty_task_slots(soc: str) -> None:
    uniform = _build(soc, (2, 2))
    ragged = _build(soc, (1, 0, 3), units=(2, 4, 6))
    assert uniform.total_work.total_aiv_ops == ragged.total_work.total_aiv_ops
    assert _bytes(uniform, ".state_load") == _bytes(ragged, ".state_load") == 2 * 128 * 128 * 4
    assert _bytes(ragged, ".checkpoint") == 4 * 128 * 128 * 4
    assert _bytes(ragged, ".out") == 4 * 128 * 2
    steps = [s for s in ragged.stages if s.stage_role == StageRole.RECURRENT_STEP]
    chains = {i: [s.stage_id for s in steps if i in s.placement[0].units] for i in (2, 4, 6)}
    assert [len(chains[i]) for i in chains] == [len(steps) // 4, 0, len(steps) * 3 // 4]
    edges = {(e.src_stage, e.dst_stage) for e in ragged.sync_edges}
    assert all(a.split(".")[0] == b.split(".")[0] for a, b in edges)
    assert all((a, b) in edges for a, b in pairwise(chains[6]) if a.split(".v")[1].split(".")[0] == b.split(".v")[1].split(".")[0])
    assert sum(s.stage_role == StageRole.RECURRENT_STEP for s in uniform.stages) * 2 == len(steps)


@pytest.mark.tier0
@pytest.mark.parametrize("soc", [_A3, _A5])
def test_seed_presence_and_snapshot_lifetime(soc: str) -> None:
    warm = _build(soc, (3, 1), initial=(True, True))
    cold = _build(soc, (3, 1), initial=(False, True))
    assert _bytes(warm, ".state_load") - _bytes(cold, ".state_load") == 128 * 128 * 4
    assert _bytes(warm, ".checkpoint") == _bytes(cold, ".checkpoint") == 4 * 128 * 128 * 4
    dense = _build(soc, (3, 1), indexed=False)
    assert _bytes(dense, ".checkpoint") == (2 if soc == _A5 else 4) * 128 * 128 * 4
    assert warm.total_work.hbm_read_bytes == sum(
        a.dram_service_bytes for s in warm.stages for a in s.hbm_accesses if a.direction == "read"
    )
    assert warm.memory_delta.l2_miss_bytes == sum(a.miss_bytes for s in warm.stages for a in s.hbm_accesses)


@pytest.mark.tier0
def test_a5_two_value_slices_reuse_bias_and_serialize_on_one_aiv() -> None:
    split = _build(_A5, (1,), p=replace(_PARAMS, dv=256), units=(3, 7))
    heads = _build(_A5, (1,), p=replace(_PARAMS, heads=2), units=(3, 7))
    assert split.total_work.total_aiv_ops == heads.total_work.total_aiv_ops
    assert _bytes(split, ".input") + 4 * (128 + 1) == _bytes(heads, ".input")
    assert _bytes(split, ".state_load") == _bytes(heads, ".state_load") == 2 * 128 * 128 * 4
    assert [s.placement[0].units for s in _stages(split, ".update")] == [(3,), (3,)]
    assert [s.placement[0].units for s in _stages(heads, ".update")] == [(3, 7)]
    assert split.memory_delta.ub_peak_bytes == heads.memory_delta.ub_peak_bytes == 210688
    assert not any(s.stage_role == StageRole.LAUNCH for s in split.stages)


@pytest.mark.tier0
def test_a5_beta_stride_and_fp32_preprocessed_mode() -> None:
    raw = _build(_A5, (5,))
    prepared = _build(_A5, (5,), preprocessed=True)
    assert [len(_stages(program, ".out")) for program in (raw, prepared)] == [2, 2]
    for program, size in ((raw, 2), (prepared, 4)):
        beta = [stage.hbm_accesses[4] for stage in _stages(program, ".input")]
        arch = resolve_hardware_env(_A5).microarch.value
        assert [a.logical_bytes for a in beta] == [4 * size, size]
        assert [a.aligned_bytes for a in beta] == [4 * arch.l2_sector_bytes, arch.l2_sector_bytes]
        assert [a.dram_service_bytes for a in beta] == [4 * arch.hbm_burst_granule_bytes, arch.hbm_burst_granule_bytes]
    assert raw.total_work.total_aiv_ops - prepared.total_work.total_aiv_ops == 5 * 4
    assert raw.total_work.mte2_aiv_bytes == prepared.total_work.mte2_aiv_bytes


@pytest.mark.tier0
def test_arch22_balance_and_packed_beta_window() -> None:
    p = replace(_PARAMS, heads=5)
    stream = (1, 3, 5, 7)
    short = _build(_A3, (8,), p=p, units=stream)
    # ceil(5/4) tasks per core, ceil(5/2) occupied cores, then 2,2,1.
    assert {i for stage in _stages(short, ".update") for i in stage.placement[0].units} == {1, 3, 5}
    per_head = 8 * 4 * 128 * 2 + (1 + 128) * 4
    assert _bytes(short, ".input") == 5 * per_head + 3 * 8 * 5 * 2
    long = _build(_A3, (9,), p=p, units=stream)
    slices = sum(len(s.placement[0].units) for s in _stages(long, ".state_load"))
    # Each V slice replays two packed input windows and two beta blocks.
    assert _bytes(long, ".input") == slices * (9 * (4 * 128 * 2 + 5 * 2) + 2 * (1 + 128) * 4)
    assert _bytes(long, ".state_load") == _bytes(short, ".state_load") == 5 * 128 * 128 * 4
    assert 0 < long.memory_delta.ub_peak_bytes <= resolve_hardware_env(_A3).microarch.value.ub_bytes


@pytest.mark.tier0
@pytest.mark.parametrize("soc", [_A3, _A5])
@pytest.mark.parametrize("rows", [1, 15, 16, 63, 64, 65])
def test_varlen_chunk_boundaries_keep_tail_on_the_correct_pipe(soc: str, rows: int) -> None:
    program = _build(soc, (rows,), chunk=True)
    runs = tuple(program.stage_runs())
    stages = {s.stage_id: s for s, _ in runs}
    assert all(s.stage_role != StageRole.LAUNCH for s, _ in runs)
    assert [s.stage_id for s, _ in runs if s.stage_role == StageRole.SYNC and s.latency_ms > 0][:5] == [
        "gate_done", "prepare_done", "post_wu_done", "state_begin", "initial_snapshots_ready",
    ]
    full, tail = divmod(rows, 64)
    padded_tail = (tail + 15) // 16 * 16
    # PostWU uses the vector tail on 950 even at 63. Output and state use
    # the 16-row threshold, while 910 uses the Cube for every output.
    cube_wu = full * 64 * 64 + (padded_tail**2 if soc == _A3 else 0)
    assert stages["prepare_wu"].work.total_aic_flops == 4 * 128 * cube_wu
    output = full * 64 * (128 + 64)
    if soc == _A3 or tail >= 16:
        output += padded_tail * (128 + padded_tail)
    assert stages["output_products"].work.total_aic_flops == 2 * 128 * output
    assert stages["finalize_output"].work.hbm_write_bytes == rows * 128 * 2
    if rows == 64:
        # Two dependent IEEE products per merge in the 16 -> 32 -> 64 tree.
        assert stages["inverse_merges"].work.aic_flops == (("fp32", 4 * (2 * 16**3 + 32**3)),)
        assert stages["output_products"].work.hbm_write_bytes == 2 * rows * 128 * 4
    snapshots = sum(s.work.hbm_write_bytes * r for s, r in runs if s.stage_id == "publish_state")
    assert snapshots == (full + bool(tail)) * 128 * 128 * 4 + ((rows - 1) // 64) * 128 * 128 * 2
    if rows <= 64:
        c1, c2 = stages["state_residual_product"], stages["state_update_product"]
        assert bool(c1.work.total_aic_flops) == bool(c2.work.total_aic_flops) == (rows >= 16)
        assert c1.work.hbm_write_bytes == (rows * 128 * 4 if soc == _A3 or rows < 16 else 0)
        assert c2.work.hbm_write_bytes == (128 * 128 * 4 if soc == _A3 else 0)
        assert ("drain_c1" in stages) == ("drain_c2" in stages) == (soc == _A3 and rows >= 16)


@pytest.mark.tier0
def test_varlen_state_workspace_and_prepare_owners_follow_host_block_dim() -> None:
    p = replace(_PARAMS, gate_dtype=DTypeCode.FP32, heads=2)
    fused = _build(_A5, (64, 0, 64), p=p, chunk=True)
    generic = _build(_A3, (64, 0, 64), p=p, chunk=True)
    for leaf, count in ((fused, 2), (generic, 4)):
        scores = next(s for s in leaf.stages if s.stage_id == "causal_scores")
        assert len(next(pl.units for pl in scores.placement if pl.pipe == "aic")) == count
        assert {cap.pipe for cap in scores.caps} >= {"mte1", "fixpipe"}
        assert any(s.stage_id == "post_wu_done" for s in leaf.stages)
        assert sum(s.work.hbm_write_bytes * r for s, r in leaf.stage_runs()
                   if s.stage_id == "publish_state") == 4 * 128 * 128 * 4
    assert not any(s.stage_id == "gate_done" for s in fused.stages)
    assert any(s.stage_id == "gate_done" for s in generic.stages)
    # Removing the empty request leaves all work intact but decreases A5
    # host blockDim by two. Independently sum the per-block scratch sizes.
    compact = _build(_A5, (64, 64), p=p, chunk=True)
    solve = 4 * 5 * 64 * 64 * 4
    score = 4 * 3 * 64 * 128 * 2
    fwd = 2 * (3 * 64 * 128 + 128 * 128) * 4
    assert fused.memory_delta.workspace_peak_bytes - compact.memory_delta.workspace_peak_bytes == 2 * (solve + score + fwd)
    assert fused.total_work == compact.total_work


@pytest.mark.tier0
def test_a5_chunk_recurrence_does_not_merge_adjacent_requests() -> None:
    serial = _build(_A5, (128,), chunk=True)
    independent = _build(_A5, (64, 64), chunk=True)
    assert serial.total_work.total_aic_flops == independent.total_work.total_aic_flops
    for leaf, sizes in ((serial, [1, 1]), (independent, [2])):
        owners = [len(pl.units) for s, _ in leaf.stage_runs() if s.stage_id == "state_update_product"
                  for pl in s.placement if pl.pipe == "aic"]
        assert owners == sizes
    seed = "initial_state_and_snapshot"
    assert sum(s.work.hbm_read_bytes * r for s, r in serial.stage_runs() if s.stage_id == seed) == 128**2 * 4
    assert sum(s.work.hbm_read_bytes * r for s, r in independent.stage_runs() if s.stage_id == seed) == 2 * 128**2 * 4


@pytest.mark.tier0
@pytest.mark.parametrize("soc", [_A3, "Ascend910_9362", _A5])
def test_large_batch_recurrent_schedule_bounded_and_conserved(soc: str) -> None:
    """Folded B=32 schedules keep O(1) stages/time while conserving work, bytes and HBM read caps."""
    p = replace(_PARAMS, heads=64)
    arch = resolve_hardware_env(soc).microarch.value
    ref_t1 = _build(soc, (1,), p=p)
    ref_t24 = _build(soc, (24,), p=p)

    t0 = time.perf_counter()
    b32_t1 = _build(soc, (1,) * 32, p=p)
    b32_t24 = _build(soc, (24,) * 32, p=p)
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 5.0
    assert len(b32_t1.stages) < 400
    assert len(b32_t24.stages) < 1200
    assert b32_t1.total_work.total_aiv_ops == 32 * ref_t1.total_work.total_aiv_ops
    assert b32_t24.total_work.total_aiv_ops == 32 * ref_t24.total_work.total_aiv_ops
    assert _bytes(b32_t1, ".state_load") == 32 * 64 * 128 * 128 * 4
    assert _bytes(b32_t1, ".checkpoint") == 32 * 64 * 128 * 128 * 4
    assert _bytes(b32_t1, ".out") == 32 * 64 * 128 * 2
    assert _bytes(b32_t24, ".state_load") == 32 * 64 * 128 * 128 * 4
    assert _bytes(b32_t24, ".checkpoint") == 32 * 64 * 24 * 128 * 128 * 4
    assert _bytes(b32_t24, ".out") == 32 * 64 * 24 * 128 * 2
    assert b32_t1.total_work.hbm_read_bytes == sum(
        a.dram_service_bytes for s in b32_t1.stages for a in s.hbm_accesses if a.direction == "read"
    )
    assert b32_t1.total_work.hbm_write_bytes == sum(
        a.dram_service_bytes for s in b32_t1.stages for a in s.hbm_accesses if a.direction == "write"
    )
    assert b32_t1.memory_delta.l2_miss_bytes == sum(
        a.miss_bytes for s in b32_t1.stages for a in s.hbm_accesses
    )
    assert b32_t1.memory_delta.ub_peak_bytes == ref_t1.memory_delta.ub_peak_bytes
    assert b32_t1.floor.minimum_ms > 0.0
    assert b32_t1.floor.provenance == "hardware_invocation"

    hbm_read_bpms = arch.hbm_read_gbps * 1e6
    state_load_caps = [
        cap.max_rate for stage in _stages(b32_t1, ".state_load")
        for cap in stage.caps if cap.pipe_name == "hbm_r"
    ]
    assert state_load_caps
    assert all(rate <= hbm_read_bpms + 1e-6 for rate in state_load_caps)

    partial = _build(soc, (1,), p=replace(_PARAMS, heads=8))
    partial_caps = [
        cap.max_rate for stage in _stages(partial, ".state_load")
        for cap in stage.caps if cap.pipe_name == "hbm_r"
    ]
    assert partial_caps
    assert all(rate <= hbm_read_bpms * (8 / arch.aiv_count) + 1e-6 for rate in partial_caps)
    if soc == _A5:
        assert all(s.latency_ms > 0.0 for s in _stages(b32_t1, ".coefficients"))
        assert all(s.latency_ms > 0.0 for s in _stages(b32_t1, ".update"))


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned Ascend die")
def test_live_recurrent_kda_indexed_snapshots_and_sequence_reset() -> None:
    """A one-hot key isolates the scalar update h'=(h+v)/2 in the first state column."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    try:
        recurrent = importlib.import_module("fla_npu.ops.ascendc").recurrent_kda
    except (ModuleNotFoundError, AttributeError) as exc:
        pytest.fail(f"live prerequisite fla_npu.ops.ascendc.recurrent_kda missing: {exc}")
    device = torch.device("npu", torch.npu.current_device())
    q = torch.zeros((1, 3, 1, 128), dtype=torch.bfloat16)
    q[..., 0] = 1
    v = torch.tensor([2.0, 3.0, 6.0], dtype=q.dtype).view(1, 3, 1, 1).expand_as(q).contiguous()
    state = torch.zeros((4, 1, 128, 128), dtype=torch.float32, device=device)
    output, _ = recurrent(
        q.to(device), q.clone().to(device), v.to(device), torch.zeros_like(q).to(device),
        torch.full((1, 3, 1), 0.5, dtype=torch.float32, device=device), state,
        cu_seqlens=torch.tensor([0, 2, 3], dtype=torch.int32, device=device),
        ssm_state_indices=torch.tensor([2, 1, 3], dtype=torch.int32, device=device),
        layout="BSND", scale=1.0, output_final_state=False, inplace_final_state=True,
        state_v_first=True, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, safe_gate=False,
    )
    torch.npu.synchronize()
    expected = torch.tensor([1.0, 2.0, 3.0], dtype=q.dtype).view(1, 3, 1, 1).expand_as(q)
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
    slots = torch.zeros(state.shape, dtype=torch.float32)
    slots[[2, 1, 3], 0, :, 0] = expected[0, :, 0, :].float()
    torch.testing.assert_close(state.cpu(), slots, atol=0, rtol=0)
