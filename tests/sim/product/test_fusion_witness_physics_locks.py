# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physics, memory-admission, Paged-MLA ABI, compact lowering, and ladder locks for forward witnesses."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from _support.axes import GEN5_DT_SKU, REPRESENTATIVE_SKUS, STREAM_CORE_CASES
from _support.hardware import machine
from mindie_agent.sim import api
from mindie_agent.sim.optimization.framework_solver import FrameworkSolveResult
from mindie_agent.sim.optimization.fusion_witness import (
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE, WITNESS_FAMILY_MOE_BLOCK, WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
    WitnessCandidate, _WitnessCompileMemo, _WitnessScenarioContext, _build_grouped_catlass_problem,
    _compile_vector_chain_ub_witness, _datapath_cache_key, _enumerate_dsl_specs,
    _enumerate_top_catlass_specs, _resolve_linear_region_geometry, _resolve_moe_region_histogram,
    check_grouped_gemm_tail_split_legality, evaluate_forward_witnesses, generate_forward_witness_candidates,
    materialize_candidate_workspace_grants, recompute_witness_memory_receipt,
    validate_fuse_region_hardware_legality, validate_linear_attn_wy_and_state_equivalence,
)
from mindie_agent.sim.optimization.ladder import _stage_memory_allocation_descriptor, solve_five_level_ladder, solve_unified_regions
from mindie_agent.sim.prediction.capacity import Memory, ResidentGrantEntry
from mindie_agent.sim.prediction.operators.linear_attention.common import build_recover_ssm_verify
from mindie_agent.sim.prediction.operators.mc2.megamoe import MEGAMOE_BUFFERS, check_megamoe_physical_feasibility
from mindie_agent.sim.prediction.operators.paged_mla.common import DSL_MQS_ABI, FIA_ABI, FLASH_ABI, MQS_ABI, resolve_paged_mla_native_abi
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
    BUFFERS as PAGED_MLA_BUFFERS, FLASH_BUFFERS as FLASH_MLA_BUFFERS, Spec as PagedMlaSpec,
    check_flash_mla_physical_feasibility, resolve_paged_mla_sync_contract,
)
from mindie_agent.sim.prediction.program.stages import Stage
from mindie_agent.sim.prediction.results import OpOccurrence, OperatorSequenceRow, StepEvaluation, StepRequest
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun, AddressRunPlan, AdmissionMemoryView, MemoryAccessPattern, ReuseKey, VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.tile_solver import LiveBufferSpec, TileShape
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.public.errors import UnmodeledCapabilityError
from mindie_agent.sim.rewrite.apply import RankOps
from mindie_agent.sim.rewrite.oracle import ScenarioRequest, prepare_scenario
from mindie_agent.sim.rewrite.schema import empty_plan
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.subgraphs import SemanticRegion, StateSlotRef
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.catlass_catalog import CatlassProblem
from mindie_agent.sim.templates.contracts import (
    CatlassKernelSpec, EdgeRouteBinding, FusedRegionSummary,
    SemanticWorkItem, TensorRangeObligation, ceil_div,
)
from mindie_agent.sim.templates.dsl_catalog import MLA_PROLOG, MlaPrologProblem, resolve_step_request_views
from mindie_agent.sim.templates.fuse_region import _CompactVectorRowProgram, compile_fuse_region

pytestmark = pytest.mark.tier1

MIB = 1024 * 1024
WS_SIX_MIB = 6 * MIB
HEADROOM_EIGHT_MIB = 8 * MIB
TIGHT_UTILIZATION = 0.9
DECODE_CTX = 128
PROMPT_SMALL = 64
OUTPUT_SMALL = 16
KIMI_PROMPT = 128
KIMI_LAYERS = 4
MOE_ASYM_INTER = 320
MOE_ASYM_HIDDEN = 128
HIST_DEAD_TAIL = (8, 8, 0, 0)
HIST_LIVE_TAIL = (0, 16, 0, 16)
HIST_ALL_EMPTY = (0, 0, 0, 0)
WS_REP0_EXPECTED = sum(HIST_DEAD_TAIL) * 2 * MOE_ASYM_INTER * 4
WS_REP1_EXPECTED = sum(HIST_LIVE_TAIL) * 2 * MOE_ASYM_INTER * 4
GMM_LARGE_ROWS = 8192
GMM_LARGE_INTER = 4096
GMM_LARGE_HIDDEN = 2048
GMM_EXPECTED_WS_BYTES = GMM_LARGE_ROWS * 2 * GMM_LARGE_INTER * 4
MLA_HEADS = 64
MLA_PAGE_SIZE = 128
MLA_KVR = 576
MLA_NOPE = 128
PERF_ROWS_32K = 32768
PERF_WIDTH_2K = 2048
PERF_OVERFLOW_WIDTH = 262144
PERF_VEC_OPS_PER_ELEM = 4
PERF_EXPECTED_32K_LOGICAL_BYTES = PERF_ROWS_32K * PERF_WIDTH_2K * 3
PERF_MAX_COMPILE_SEC = 0.5
RECOVER_Q = 4
RECOVER_HEAD_DIM = 128
RECOVER_EXPECTED_RING_BYTES = 69648
NS_PER_MS_INT = 1_000_000


def _make_catlass_spec(
    ws_bytes: int, *, template_id: str = "catlass.grouped_slice_m",
    l1_tile: tuple[int, int, int] = (128, 128, 64), scheduler: str = "pingpong",
) -> CatlassKernelSpec:
    return CatlassKernelSpec(
        template_id=template_id, arch_tag="Ascend950", dispatch_policy=scheduler,
        dtype_a="bf16", dtype_b="bf16", dtype_c="bf16", dtype_acc="fp32",
        layout_a="row_major", layout_b="row_major", layout_c="row_major",
        prologue_a=None, prologue_b=None, mx_scale_group=0, scale_layout=None,
        l1_scale_factor_k=1, l1_tile_shape=l1_tile, l0_tile_shape=l1_tile,
        stages=(2, 2, 2, 2, 1), has_bias=False, enable_unit_flag=False, enable_l1_resident=False,
        scheduler=scheduler, splitk_factor=1, swizzle_offset=1, swizzle_direction="Zn",
        l2_cache_hint_b="normal", epilogue_kind="none", evg_tree=(),
        workspace_bytes=ws_bytes, simt_thread_block_dim=None, aic_budget=8, aiv_budget=16, source_refs=(),
    )


def _make_region_summary(
    region_id: str, op_id: str, ws_bytes: int, *, replica: int = 0, stage: int = 0, die: int = 0,
) -> FusedRegionSummary:
    return FusedRegionSummary(
        tier="K2", region_id=region_id, op_ids=(op_id,),
        semantic_work=(SemanticWorkItem(op_id, "matrix_mac", "bf16", 1024, die=die, replica=replica, pp_stage=stage),),
        issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(), read_obligations=(), write_obligations=(),
        logical_transfer_bytes=0, issued_copy_bytes=0, dram_sector_bytes=0,
        turnaround_service_bytes=Fraction(), realized_l2_hit_bytes=0, comm_wire_bytes_by_link=(),
        stars_launch_count=1, aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(("l1", 1024),),
        spec=_make_catlass_spec(ws_bytes),
    )


def _make_step_eval(
    req: StepRequest, rows: tuple[tuple[str, str, float, float, int, int, int], ...],
) -> StepEvaluation:
    ops = tuple(
        OperatorSequenceRow(
            OpOccurrence(rep, stg, rk, oid), idx, "gemm", "catlass", (), stream,
            (128, 128, 64), "bf16", (), s_ms, s_ms, e_ms,
        )
        for idx, (oid, stream, s_ms, e_ms, rep, stg, rk) in enumerate(rows)
    )
    return StepEvaluation("synthetic", req, "device", max((r[3] for r in rows), default=0.0), ops, ())


def _tight_headroom_case(base_case, req: StepRequest, headroom_bytes: int):
    empty = empty_plan(base_graph_sha256="g", framing_sha256="f")
    base_rec, rej = recompute_witness_memory_receipt(
        base_case, req, plan=empty, applied=None, region_summaries=(),
        step_eval=_make_step_eval(req, ()), candidate_id="probe",
    )
    assert rej is None
    die_hbm = math.ceil((max(d.historical_peak_bytes for d in base_rec.dies) + headroom_bytes) / TIGHT_UTILIZATION)
    return replace(
        base_case,
        machine=replace(base_case.machine, dies=tuple(replace(d, memory_bytes=die_hbm) for d in base_case.machine.dies)),
        runtime=replace(base_case.runtime, gpu_memory_utilization=TIGHT_UTILIZATION),
    )


def _mk_op(op_id: str, family: str, phase: str, sh: tuple[int, ...], dtype: str = "bf16", **kw) -> OpSpec:
    return OpSpec(
        op_id=op_id, family=family, phase=phase, stage=0, layer=0, requests=("r0",),
        semantic_shape=sh, local_shape=sh, padded_shape=sh, launch_shape=sh, dtype=dtype, **kw,
    )


def _make_moe_ops(hist: tuple[int, ...], *, inter: int = MOE_ASYM_INTER, hidden: int = MOE_ASYM_HIDDEN) -> tuple[OpSpec, OpSpec]:
    rows = sum(hist)
    up = _mk_op(
        "l0.moe_up", "gemm", "prefill", (rows, 2 * inter, hidden),
        flops=float(2 * rows * (2 * inter) * hidden),
        metadata=(("matrix_group_rows", hist), ("local_experts", len(hist)), ("active_experts", 2)),
    )
    act = _mk_op("l0.moe_act", "swiglu", "prefill", (rows, inter), deps=(up.op_id,), vector_ops=float(rows * inter))
    return up, act


def _make_vec_chain(prefix: str, rows: int, width: int) -> tuple[OpSpec, OpSpec]:
    vec = float(rows * width * PERF_VEC_OPS_PER_ELEM)
    norm = _mk_op(f"{prefix}.norm", "rmsnorm", "prefill", (rows, width), vector_ops=vec, mte2_bytes=float(rows * width * 2))
    quant = _mk_op(f"{prefix}.quant", "quantize", "prefill", (rows, width), "int8", deps=(norm.op_id,), vector_ops=vec, mte3_bytes=float(rows * width))
    return norm, quant


KIMI_LADDER_SKUS = (STREAM_CORE_CASES[1][0], GEN5_DT_SKU)


@pytest.mark.parametrize("sku", KIMI_LADDER_SKUS)
@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_kimi_four_layer_ladder_semantic_origin_preserves_soundness_order(sku: str, phase: str) -> None:
    """4L kimi-k3.1 A3/A5 prefill & decode certify L_global <= L_cur_ship <= T_sim and <= L_cur_fused <= U_fused."""
    case = api.compose_case("kimi-k3.1", sku, options=dict(
        layers=KIMI_LAYERS, tp=1, dp=1, pp=1, ep=1, num_devices=1,
        prompt_tokens=KIMI_PROMPT, output_tokens=OUTPUT_SMALL, concurrency=1,
    ))
    req = StepRequest(phase, KIMI_PROMPT if phase == "prefill" else 1, 0 if phase == "prefill" else KIMI_PROMPT, 1, scope="body")
    b = solve_five_level_ladder(case, req, primitive_table=load_primitives(sku), max_trials=0).dual_track_bounds
    assert 0 < b.l_global_ns <= b.l_cur_ship_ns <= b.u_cur_ns <= b.t_sim_ns
    assert b.l_global_ns <= b.l_cur_fused_ns <= b.u_fused_ns


def test_placed_workspace_grants_pp2_colocated_sequential_aliased_and_rejection() -> None:
    """pp=2 gives [6,6] MiB; colocated sums to 12 MiB; sequential/aliased stay 6 MiB; unknown placement rejects."""
    sku = REPRESENTATIVE_SKUS["a5"]
    req = StepRequest("prefill", PROMPT_SMALL, 0, 1, scope="body")
    plan = empty_plan(base_graph_sha256="g", framing_sha256="f")
    pp2_case = api.compose_case("qwen3-32b", sku, options=dict(
        layers=2, tp=1, dp=1, ep=1, pp=2, num_devices=2, quant="bf16",
        prompt_tokens=PROMPT_SMALL, output_tokens=OUTPUT_SMALL, concurrency=1,
    ))
    s0 = _make_region_summary("reg_s0", "op_s0", WS_SIX_MIB, replica=0, stage=0, die=0)
    s1 = _make_region_summary("reg_s1", "op_s1", WS_SIX_MIB, replica=0, stage=1, die=1)
    pp2_eval = _make_step_eval(req, (("op_s0", "main", 0.0, 1.0, 0, 0, 0), ("op_s1", "main", 0.0, 1.0, 0, 1, 1)))
    pp2_rec, pp2_rej = recompute_witness_memory_receipt(pp2_case, req, plan=plan, applied=None, region_summaries=(s0, s1), step_eval=pp2_eval, candidate_id="pp2")
    assert pp2_rej is None and [d.dynamic_grant_bytes for d in pp2_rec.dies] == [WS_SIX_MIB, WS_SIX_MIB]

    single = _tight_headroom_case(api.compose_case("qwen3-32b", sku, options=dict(
        layers=1, tp=1, dp=1, ep=1, pp=1, num_devices=1, quant="bf16",
        prompt_tokens=PROMPT_SMALL, output_tokens=OUTPUT_SMALL, concurrency=1,
    )), req, HEADROOM_EIGHT_MIB)
    sa, sb = _make_region_summary("reg_a", "op_a", WS_SIX_MIB), _make_region_summary("reg_b", "op_b", WS_SIX_MIB)
    ov_eval = _make_step_eval(req, (("op_a", "main", 0.0, 1.0, 0, 0, 0), ("op_b", "aux", 0.0, 1.0, 0, 0, 0)))
    ov_rec, ov_rej = recompute_witness_memory_receipt(single, req, plan=plan, applied=None, region_summaries=(sa, sb), step_eval=ov_eval, candidate_id="coloc")
    assert ov_rej is not None and ov_rej.reason == "resident_memory_oom" and ov_rec.dies[0].dynamic_grant_bytes == 2 * WS_SIX_MIB

    seq_eval = _make_step_eval(req, (("op_a", "main", 0.0, 1.0, 0, 0, 0), ("op_b", "main", 1.0, 2.0, 0, 0, 0)))
    seq_rec, seq_rej = recompute_witness_memory_receipt(single, req, plan=plan, applied=None, region_summaries=(sa, sb), step_eval=seq_eval, candidate_id="seq")
    assert seq_rej is None and seq_rec.dies[0].dynamic_grant_bytes == WS_SIX_MIB

    g_a = ResidentGrantEntry("ws:a", "rewrite_workspace", "shared_ws", tier="hbm", runtime_bytes=WS_SIX_MIB, allocated_bytes=WS_SIX_MIB, valid_bytes=WS_SIX_MIB, lifetime="r:a", reclaimable=True, release_event="a", replica=0, stage=0, rank=0, die_id=0, acquire_ns=0, release_ns=NS_PER_MS_INT)
    g_b = replace(g_a, grant_id="ws:b", physical_backing_id="ws:b", alias_of="ws:a", release_event="b")
    al_rec, al_rej = recompute_witness_memory_receipt(single, req, plan=plan, applied=None, region_summaries=(), step_eval=ov_eval, extra_grants=(g_a, g_b), candidate_id="alias")
    assert al_rej is None and al_rec.dies[0].dynamic_grant_bytes == WS_SIX_MIB
    d0, g0 = _stage_memory_allocation_descriptor(single, req, region_summaries=(), step_eval=ov_eval)
    d1, g1 = _stage_memory_allocation_descriptor(single, req, region_summaries=(sa, sb), step_eval=ov_eval)
    assert d1 != d0 and len(g0) == 0 and len(g1) >= 2

    unplaced = WitnessCandidate("unplaced", WITNESS_FAMILY_MOE_BLOCK, ("r",), (), extra_hbm_workspace_bytes=WS_SIX_MIB)
    _, rej_u = materialize_candidate_workspace_grants(((unplaced, ("missing_op",)),), (), ov_eval, case=single)
    _, rej_u1 = materialize_candidate_workspace_grants(((unplaced, ()),), (), ov_eval, case=single)
    _, rej_u2 = materialize_candidate_workspace_grants(((unplaced, ()),), (), pp2_eval, case=pp2_case)
    assert all(r is not None and r.reason == "witness_workspace_placement_unknown" for r in (rej_u, rej_u1, rej_u2))
    placed_c = WitnessCandidate("placed_c", WITNESS_FAMILY_MOE_BLOCK, ("r",), (), placed_hbm_workspaces=(
        ResidentGrantEntry("g0", "rewrite_workspace", "workspace:reg_s0:r0.s0.d0", tier="hbm", runtime_bytes=WS_SIX_MIB, allocated_bytes=WS_SIX_MIB, valid_bytes=WS_SIX_MIB, replica=0, stage=0, rank=0, die_id=0),
        ResidentGrantEntry("g1", "rewrite_workspace", "workspace:reg_s0:r0.s1.d1", tier="hbm", runtime_bytes=WS_SIX_MIB, allocated_bytes=WS_SIX_MIB, valid_bytes=WS_SIX_MIB, replica=0, stage=1, rank=0, die_id=1),
    ))
    mat_grants, mat_rej = materialize_candidate_workspace_grants(((placed_c, ("op_s0", "op_s1")),), (s0,), pp2_eval, case=pp2_case)
    assert mat_rej is None and len(mat_grants) == 1 and mat_grants[0].die_id == 1


def test_shared_moe_all_replica_intersection_asymmetric_ws_empty_participant_and_oom_search() -> None:
    """Shared MoE emits exact per-replica [40960,81920] B, conjunction tail-split, post-cap K2, 0 B empty, and OOM gate."""
    a3_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a3"]).dies[0])
    a5_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    up0, act0 = _make_moe_ops(HIST_DEAD_TAIL)
    up1, act1 = _make_moe_ops(HIST_LIVE_TAIL)
    region = SemanticRegion("target:s0:l0:moe_asym", "moe_block", "routed_experts", "target", 0, 0, (up0.op_id, act0.op_id),
                            moe_phase_op_ids=(("grouped_expert_gemm_up", (up0.op_id,)), ("gated_activation", (act0.op_id,))))
    asym_scen = SimpleNamespace(atomic_ops=(RankOps(0, (up0, act0)), RankOps(1, (up1, act1))), semantic_regions=(region,))
    assert _resolve_moe_region_histogram((up1,), (), _WitnessScenarioContext()) == HIST_LIVE_TAIL
    assert check_grouped_gemm_tail_split_legality(HIST_LIVE_TAIL).tail_split_permitted is True
    assert _build_grouped_catlass_problem(up1, HIST_LIVE_TAIL).groups == HIST_LIVE_TAIL

    shared, _ = generate_forward_witness_candidates(asym_scen, datapath=a3_dp, aic_budget=a3_dp.aic_count, aiv_budget=a3_dp.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,))
    gmm = next(c for c in shared if c.candidate_id.startswith("moe_grouped_act:"))
    assert [g.allocated_bytes for g in gmm.placed_hbm_workspaces] == [WS_REP0_EXPECTED, WS_REP1_EXPECTED]
    assert dict(gmm.provenance)["tail_split_permitted"] == "false"
    r1_only, _ = generate_forward_witness_candidates(asym_scen, datapath=a3_dp, aic_budget=a3_dp.aic_count, aiv_budget=a3_dp.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,), replica=1)
    assert dict(next(c for c in r1_only if c.candidate_id.startswith("moe_grouped_act:")).provenance)["tail_split_permitted"] == "true"

    v1, v2 = _make_catlass_spec(4096, l1_tile=(128, 128, 64)), _make_catlass_spec(8192, l1_tile=(64, 128, 64))
    v3_r0, v3_r1 = _make_catlass_spec(WS_REP0_EXPECTED, l1_tile=(64, 64, 64)), _make_catlass_spec(WS_REP1_EXPECTED, l1_tile=(64, 64, 64))
    with patch('mindie_agent.sim.optimization.fusion_witness.builtin_template_catalog') as mock_cat:
        mock_cat.return_value.enumerate.side_effect = lambda _t, prob, _d, **_k: (v1, v2, v3_r0) if prob.groups == HIST_DEAD_TAIL else (v3_r1,)
        k2_shared, _ = generate_forward_witness_candidates(asym_scen, datapath=a5_dp, aic_budget=a5_dp.aic_count, aiv_budget=a5_dp.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,))
    k2_cands = [c for c in k2_shared if c.candidate_id.startswith("moe_k2:")]
    assert len(k2_cands) == 1 and k2_cands[0].catlass_spec.l1_tile_shape == (64, 64, 64)
    assert [g.allocated_bytes for g in k2_cands[0].placed_hbm_workspaces] == [WS_REP0_EXPECTED, WS_REP1_EXPECTED]

    up_e, act_e = _make_moe_ops(HIST_ALL_EMPTY)
    emp_cands, _ = generate_forward_witness_candidates(
        SimpleNamespace(atomic_ops=(RankOps(0, (up_e, act_e)), RankOps(1, (up1, act1))), semantic_regions=(region,)),
        datapath=a3_dp, aic_budget=a3_dp.aic_count, aiv_budget=a3_dp.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,),
    )
    emp_gmm = next(c for c in emp_cands if c.candidate_id.startswith("moe_grouped_act:"))
    assert [g.allocated_bytes for g in emp_gmm.placed_hbm_workspaces] == [0, WS_REP1_EXPECTED]
    assert not any(c.candidate_id.startswith("moe_k2:") for c in emp_cands)

    up_big, act_big = _make_moe_ops((GMM_LARGE_ROWS // 2, GMM_LARGE_ROWS // 2), inter=GMM_LARGE_INTER, hidden=GMM_LARGE_HIDDEN)
    big_cands, _ = generate_forward_witness_candidates(SimpleNamespace(atomic_ops=(up_big, act_big), semantic_regions=(region,)), datapath=a3_dp, aic_budget=a3_dp.aic_count, aiv_budget=a3_dp.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,))
    assert next(c for c in big_cands if c.candidate_id.startswith("moe_grouped_act:")).extra_hbm_workspace_bytes == GMM_EXPECTED_WS_BYTES

    sku_a5 = REPRESENTATIVE_SKUS["a5"]
    pt = load_primitives(sku_a5)
    tp2_case = api.compose_case("qwen3-32b", sku_a5, options=dict(
        layers=1, tp=2, dp=1, ep=1, pp=1, num_devices=2, quant="bf16",
        prompt_tokens=PROMPT_SMALL, output_tokens=OUTPUT_SMALL, concurrency=1, raw_eager=True,
    ))
    req = StepRequest("prefill", PROMPT_SMALL, 0, 1, scope="body")
    dossier = prepare_scenario(ScenarioRequest(tp2_case, req, "raw-eager", primitive_table=pt), primitive_table=pt)
    base_res = evaluate_forward_witnesses(dossier, (), primitive_table=pt)
    real_cands, _ = generate_forward_witness_candidates(dossier, datapath=a5_dp, aic_budget=a5_dp.aic_count, aiv_budget=a5_dp.aiv_count)
    usable = min(d.usable_hbm_bytes for d in base_res.memory_receipt.dies)
    oom_cand = replace(real_cands[0], candidate_id="synthetic_oom", extra_hbm_workspace_bytes=usable + MIB, placed_hbm_workspaces=())
    fw_seed = FrameworkSolveResult(base_res.best_plan, base_res.best_eval, base_res.best_wall_ns, base_res.best_wall_ns, base_res.best_wall_ns, (), (), 0)
    mem_inits, orig_mem = 0, Memory

    def _count_mem(*a, **kw):
        nonlocal mem_inits
        mem_inits += 1
        return orig_mem(*a, **kw)

    with patch('mindie_agent.sim.optimization.ladder.generate_forward_witness_candidates', return_value=((oom_cand,), ())):
        with patch('mindie_agent.sim.optimization.fusion_witness.Memory', side_effect=_count_mem):
            unified = solve_unified_regions(dossier, fw_seed, max_trials=4, allow_target_synthesis=True)
    assert unified.best_wall_ns == base_res.best_wall_ns and mem_inits == 1
    assert any(r.reason == "resident_memory_oom" and r.candidate_id == "synthetic_oom" for r in unified.witness_rejections)


def _compile_vec_pair(dp, rows: int, width: int, *, base_off: int = 0, stride_extra: int = 0, n_owners=None, mem_view=None):
    in_b, out_b = width * 2, width
    in_run = AddressRun(base_off, rows, in_b, in_b + stride_extra) if stride_extra else AddressRun(base_off, 1, rows * in_b, rows * in_b)
    live_in = (TensorRangeObligation(0, "vec:in", 0, (), "hbm_cold", "owner", address_runs=(in_run,)),)
    live_out = (TensorRangeObligation(0, "vec:out", 0, ((0, rows * out_b),), "onchip_resident", "device"),)
    edges = (EdgeRouteBinding("n", 0, "n->q", "q", "tile_pipelined", "ub->ub", "aiv", "aiv", "bf16", "contiguous", 2),)
    bufs = (LiveBufferSpec("in", "ub", in_b, 0, 1, owner_kind="aiv", slots=2), LiveBufferSpec("fp32", "ub", width * 4, 0, 2, owner_kind="aiv", slots=1), LiveBufferSpec("out", "ub", out_b, 1, 2, owner_kind="aiv", slots=2))
    vec = float(width * PERF_VEC_OPS_PER_ELEM)
    pl = {"vector": n_owners} if n_owners else {}
    return compile_fuse_region(
        "vec", ("n", "q"), dp, dependencies={"n": (), "q": ("n",)},
        op_stages={"n": Stage("n", {"vector": vec}, placement=pl), "q": Stage("q", {"vector": vec})},
        edge_routes=edges, edge_bytes={"n->q": in_b}, live_buffers=bufs, tile_shape=TileShape(1, width, 1), tile_count=rows,
        reduction_class="resident_1pass", backend="dsl_vec", live_in_obligations=live_in, live_out_obligations=live_out,
        semantic_work=(SemanticWorkItem("n", "vector_reduce", "bf16", int(vec) * rows, ("aiv_simd",)), SemanticWorkItem("q", "vector_reduce", "int8", int(vec) * rows, ("aiv_simd",))),
        edge_owners={"n->q": (0, 0)}, memory_view=mem_view,
    )


def test_compact_row_lowering_bit_exact_parity_fallbacks_and_32k_perf() -> None:
    """Compact row lowering is bit-exact at A-1..2A+1 and 32K, falls back on edge cases, and compiles 32K in <0.5s."""
    dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    aiv = dp.aiv_count
    for rows in (aiv - 1, aiv, aiv + 1, 2 * aiv, 2 * aiv + 1):
        c_spec, c_low = _compile_vec_pair(dp, rows, PERF_WIDTH_2K)
        with patch('mindie_agent.sim.templates.fuse_region._try_compact_vector_row_lowering', return_value=None):
            l_spec, l_low = _compile_vec_pair(dp, rows, PERF_WIDTH_2K)
        assert isinstance(c_low.program, _CompactVectorRowProgram) and c_spec == l_spec
        assert c_spec.tile_solution.tile_shape == TileShape(1, PERF_WIDTH_2K, 1)
        assert c_spec.tile_solution.active_owners == min(rows, aiv) and c_spec.tile_solution.waves == ceil_div(rows, aiv)
        cs, ls = c_low.summary, l_low.summary
        assert (cs.logical_transfer_bytes, cs.issued_copy_bytes, cs.dram_sector_bytes, cs.turnaround_service_bytes,
                cs.sram_peaks_bytes, cs.vector_ops_by_pipe, c_low.stages_count) == (
               ls.logical_transfer_bytes, ls.issued_copy_bytes, ls.dram_sector_bytes, ls.turnaround_service_bytes,
               ls.sram_peaks_bytes, ls.vector_ops_by_pipe, l_low.stages_count)
        assert c_low.program.stages == l_low.program.stages

    warm_view = AdmissionMemoryView({0: dict(dp.buffers).get("l2", 0)}, memory_access=dp.memory_access)
    sec = dp.memory_access.sector_bytes if dp.memory_access is not None else 32
    warm_view.admit_access(MemoryAccessPattern(
        "vec:in", 0, 0, 0, "read", "mte2_aiv", PERF_WIDTH_2K * 2,
        AddressRunPlan((AddressRun(0, 1, PERF_WIDTH_2K * 2, PERF_WIDTH_2K * 2),), sector_bytes=sec),
        ReuseKey(0, "vec:in", 0, reuse_stream="vec:in:0"), None, VisibilityContract("device"),
    ))
    for kw in (dict(base_off=16), dict(stride_extra=64), dict(n_owners=(0, 1)), dict(mem_view=warm_view)):
        assert not isinstance(_compile_vec_pair(dp, aiv + 1, PERF_WIDTH_2K, **kw)[1].program, _CompactVectorRowProgram)

    t0 = time.perf_counter()
    spec_32k, low_32k = _compile_vec_pair(dp, PERF_ROWS_32K, PERF_WIDTH_2K)
    assert time.perf_counter() - t0 < PERF_MAX_COMPILE_SEC and isinstance(low_32k.program, _CompactVectorRowProgram)
    assert spec_32k.tile_solution.tile_shape == TileShape(1, PERF_WIDTH_2K, 1)
    assert spec_32k.tile_solution.active_owners == aiv and spec_32k.tile_solution.waves == ceil_div(PERF_ROWS_32K, aiv)
    assert low_32k.summary.logical_transfer_bytes == PERF_EXPECTED_32K_LOGICAL_BYTES

    t1 = time.perf_counter()
    w_spec, w_rej = _compile_vector_chain_ub_witness(_make_vec_chain("l0", PERF_ROWS_32K, PERF_WIDTH_2K), dp, region_id="vec:32k", family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=("r",))
    assert time.perf_counter() - t1 < PERF_MAX_COMPILE_SEC and w_rej is None and w_spec is not None and w_spec.tile_solution.tile_shape == TileShape(1, PERF_WIDTH_2K, 1)
    ovf_spec, ovf_rej = _compile_vector_chain_ub_witness(_make_vec_chain("ovf", PERF_ROWS_32K, PERF_OVERFLOW_WIDTH), dp, region_id="vec:ovf", family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=("r",))
    assert ovf_spec is None and ovf_rej is not None


def test_witness_compile_memo_structural_datapath_key_hits_and_misses_all_four_tables() -> None:
    """Equal distinct DatapathCapabilitySpecs hit all 4 memo tables; single-field deltas miss."""
    dp_a = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    dp_eq = replace(dp_a)
    assert dp_a is not dp_eq and _datapath_cache_key(dp_a) == _datapath_cache_key(dp_eq)
    deltas = (
        replace(dp_a, memory_access=replace(dp_a.memory_access, sector_bytes=dp_a.memory_access.sector_bytes * 2)),
        replace(dp_a, ub_peer_edges=dp_a.ub_peer_edges + ((0, 1),)),
        replace(dp_a, simt_ub_carveout_bytes=dp_a.simt_ub_carveout_bytes + 4096),
        replace(dp_a, buffers=tuple((k, v - 4096 if k == "ub" else v) for k, v in dp_a.buffers)),
        replace(dp_a, aic_aiv_pairs=dp_a.aic_aiv_pairs[:-1]),
    )
    assert all(_datapath_cache_key(dp_m) != _datapath_cache_key(dp_a) for dp_m in deltas)

    memo = _WitnessCompileMemo()
    chain = _make_vec_chain("m0", 64, 512)
    _compile_vector_chain_ub_witness(chain, dp_a, region_id="r0", family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=("r0",), compile_memo=memo)
    n0 = len(memo.vector_ub)
    _compile_vector_chain_ub_witness(chain, dp_eq, region_id="r1", family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=("r1",), compile_memo=memo)
    assert len(memo.vector_ub) == n0
    _compile_vector_chain_ub_witness(chain, deltas[3], region_id="r2", family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=("r2",), compile_memo=memo)
    assert len(memo.vector_ub) == n0 + 1

    dsl_prob = MlaPrologProblem(tokens=16, dim=2048, q_lora=1536, kvr=576, heads=16, q_nope=128, rope=64)
    _enumerate_dsl_specs(dsl_prob, dp_a, template_id=MLA_PROLOG, aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, candidate_id="d0", family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=("r",), compile_memo=memo)
    d0 = len(memo.dsl_specs)
    _enumerate_dsl_specs(dsl_prob, dp_eq, template_id=MLA_PROLOG, aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, candidate_id="d1", family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=("r",), compile_memo=memo)
    assert len(memo.dsl_specs) == d0
    _enumerate_dsl_specs(dsl_prob, deltas[2], template_id=MLA_PROLOG, aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, candidate_id="d2", family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=("r",), compile_memo=memo)
    assert len(memo.dsl_specs) == d0 + 1

    c_prob = CatlassProblem(m=64, n=128, k=128)
    _enumerate_top_catlass_specs(c_prob, {}, dp_a, dp_a.aic_count, dp_a.aiv_count, compile_memo=memo)
    c0 = len(memo.catlass_top)
    _enumerate_top_catlass_specs(c_prob, {}, dp_eq, dp_a.aic_count, dp_a.aiv_count, compile_memo=memo)
    assert len(memo.catlass_top) == c0
    _enumerate_top_catlass_specs(c_prob, {}, deltas[0], dp_a.aic_count, dp_a.aiv_count, compile_memo=memo)
    assert len(memo.catlass_top) == c0 + 1

    up_m, act_m = _make_moe_ops(HIST_LIVE_TAIL)
    m_reg = SemanticRegion("target:s0:l0:m", "moe_block", "routed_experts", "target", 0, 0, (up_m.op_id, act_m.op_id), moe_phase_op_ids=(("grouped_expert_gemm_up", (up_m.op_id,)), ("gated_activation", (act_m.op_id,))))
    m_scen = SimpleNamespace(atomic_ops=(up_m, act_m), semantic_regions=(m_reg,))
    generate_forward_witness_candidates(m_scen, datapath=dp_a, aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,), compile_memo=memo)
    m0 = len(memo.catlass_moe)
    assert m0 >= 1
    generate_forward_witness_candidates(m_scen, datapath=dp_eq, aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,), compile_memo=memo)
    assert len(memo.catlass_moe) == m0
    generate_forward_witness_candidates(m_scen, datapath=deltas[4], aic_budget=dp_a.aic_count, aiv_budget=dp_a.aiv_count, families=(WITNESS_FAMILY_MOE_BLOCK,), compile_memo=memo)
    assert len(memo.catlass_moe) == m0 + 1


def test_paged_mla_abi_precedence_empty_views_and_z2_zero_route_calls() -> None:
    """RC-9 resolves ABI via single owner; RC-7 skips empty views; Z-2 rejects cross-owner L1 with 0 route calls."""
    a5_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    a3_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a3"]).dies[0])
    ub_wall = int(a5_dp.usable_bytes("ub"))
    assert not check_flash_mla_physical_feasibility(is_flash=False, score_slots=1, release_stages=("score_release0",), required_ub_bytes=int(PAGED_MLA_BUFFERS["ub"]), available_ub_bytes=max(ub_wall, int(PAGED_MLA_BUFFERS["ub"]))).feasible
    assert check_flash_mla_physical_feasibility(is_flash=False, score_slots=2, release_stages=("score_release0", "score_release1"), required_ub_bytes=int(PAGED_MLA_BUFFERS["ub"]), available_ub_bytes=max(ub_wall, int(PAGED_MLA_BUFFERS["ub"]))).feasible

    concat_op = _mk_op("l0.mla_concat", "copy", "decode", (1, MLA_HEADS, MLA_KVR))
    geom_base = {"contexts": (DECODE_CTX,), "heads": MLA_HEADS, "kv_splits": 1, "page_size": MLA_PAGE_SIZE}
    slot = StateSlotRef("l0.mla_kv", "mla_latent_rope", "target", 0, "target.l0.mla_kv")

    def _mla_op(oid: str, meta: tuple[tuple[str, object], ...]) -> OpSpec:
        return _mk_op(oid, "attention", "decode", (1, MLA_HEADS, MLA_NOPE), deps=(concat_op.op_id,), metadata=meta)

    def _run_mla(op: OpSpec, dp):
        reg = SemanticRegion(f"target:s0:l0:{op.op_id}", "latent_attention", "mla_attention", "target", 0, 0, (concat_op.op_id, op.op_id), state_slots=(slot,))
        return generate_forward_witness_candidates(SimpleNamespace(atomic_ops=(concat_op, op), semantic_regions=(reg,)), datapath=dp, aic_budget=dp.aic_count, aiv_budget=dp.aiv_count, families=(WITNESS_FAMILY_ATTENTION_MLA_SPARSE,))

    undecl = _mla_op("l0.mla_u", (("paged_mla_geometry", dict(geom_base)),))
    assert PagedMlaSpec.parse(undecl, a5_dp.aic_count).native_abi == FIA_ABI
    assert PagedMlaSpec.parse(undecl, a5_dp.aic_count, arch_id=str(a5_dp.arch_id)).native_abi == FLASH_ABI
    assert PagedMlaSpec.parse(undecl, a3_dp.aic_count, arch_id=str(a3_dp.arch_id)).native_abi == FIA_ABI
    c_a5, r_a5 = _run_mla(undecl, a5_dp)
    assert not r_a5 and next(c for c in c_a5 if c.candidate_id.startswith("flash_mla:")).operations[0].kernel_boundaries[0].abi_id == FLASH_ABI
    _, r_a3_nat = _run_mla(undecl, a3_dp)
    assert any(r.reason == "ub_capacity_overflow" and "is_flash=False:slots=2:stages=score_release0,score_release1" in r.detail for r in r_a3_nat)
    a3_wide = replace(a3_dp, buffers=tuple((k, max(v, int(PAGED_MLA_BUFFERS["ub"]))) if k == "ub" else (k, v) for k, v in a3_dp.buffers))
    c_a3, r_a3 = _run_mla(undecl, a3_wide)
    assert not r_a3 and next(c for c in c_a3 if c.candidate_id.startswith("paged_mla:")).operations[0].kernel_boundaries[0].abi_id == FIA_ABI

    fia_op = _mla_op("l0.mla_fia", (("paged_mla_geometry", {**geom_base, "native_abi": FIA_ABI}),))
    c_fia, _ = _run_mla(fia_op, a5_dp)
    assert any(c.candidate_id.startswith("paged_mla:") and c.operations[0].kernel_boundaries[0].abi_id == FIA_ABI for c in c_fia)
    if int(FLASH_MLA_BUFFERS["ub"]) <= ub_wall:
        assert any(c.candidate_id.startswith("flash_mla_alt:") and c.operations[0].kernel_boundaries[0].abi_id == FLASH_ABI for c in c_fia)

    fia_disp = _mla_op("l0.mla_disp", (("paged_mla_geometry", {
        **geom_base, "native_abi": FIA_ABI,
        "dispatch": {"contexts": (DECODE_CTX,), "heads": MLA_HEADS, "aic_owner_segments": (((0, 0, 1),), ((0, 1, 1),)), "aiv_merge_segments": ((0, 0, MLA_HEADS),)},
    }),))
    c_disp, r_disp = _run_mla(fia_disp, a5_dp)
    assert not any(c.candidate_id.startswith("flash_mla_alt:") for c in c_disp)
    assert any(r.reason == "paged_mla_flash_mla_does_not_support_fia_dispatch" for r in r_disp)

    conflict_op = _mla_op("l0.mla_cf", (("aclnn_symbol", FLASH_ABI), ("paged_mla_contract", {"abi": FIA_ABI})))
    with pytest.raises(UnmodeledCapabilityError, match="paged_mla_abi_conflict"):
        resolve_paged_mla_native_abi(conflict_op, arch_id=str(a5_dp.arch_id))
    assert any(r.reason == "paged_mla_abi_conflict" for r in _run_mla(conflict_op, a5_dp)[1])

    mqs_n = _mla_op("l0.mqs_n", (("paged_mla_contract", {"abi": MQS_ABI}),))
    mqs_d = _mla_op("l0.mqs_d", (("paged_mla_contract", {"abi": DSL_MQS_ABI}), ("aclnn_symbol", MQS_ABI)))
    assert resolve_paged_mla_sync_contract(mqs_n, arch_id=str(a5_dp.arch_id)).native_abi == MQS_ABI
    assert resolve_paged_mla_sync_contract(mqs_d, arch_id=str(a5_dp.arch_id)).native_abi == DSL_MQS_ABI
    with pytest.raises(UnmodeledCapabilityError, match="paged_mla_dense_spec_rejects_sparse_abi"):
        PagedMlaSpec.parse(_mla_op("l0.mqs_g", (("paged_mla_contract", {"abi": MQS_ABI}), ("paged_mla_geometry", dict(geom_base)))), a5_dp.aic_count)

    v1 = check_megamoe_physical_feasibility(arch_family="A5", datapath=a5_dp, num_experts=64, ep_world_size=8, hidden_dim=2048, activation="geglu", required_sram_bytes=int(MEGAMOE_BUFFERS["ub"]), available_sram_bytes=ub_wall)
    v2 = check_megamoe_physical_feasibility(arch_family="A5", datapath=a5_dp, num_experts=64, ep_world_size=8, hidden_dim=2048, activation="gelu_pytorch_tanh", required_sram_bytes=int(MEGAMOE_BUFFERS["ub"]), available_sram_bytes=ub_wall)
    assert v1.feasible and v1 == v2
    assert not validate_linear_attn_wy_and_state_equivalence(operation="gdn_recurrent", lengths=(RECOVER_Q,), hq=1, hk=1, hv=1, dk=RECOVER_HEAD_DIM, dv=RECOVER_HEAD_DIM, chunk_tokens=RECOVER_Q, datapath=a5_dp, is_recover_ssm=True, rollback_depth=1, recover_family="gdn").passed
    ok_ring = validate_linear_attn_wy_and_state_equivalence(operation="gdn_recurrent", lengths=(RECOVER_Q,), hq=1, hk=1, hv=1, dk=RECOVER_HEAD_DIM, dv=RECOVER_HEAD_DIM, chunk_tokens=RECOVER_Q, datapath=a5_dp, is_recover_ssm=True, rollback_depth=RECOVER_Q, recover_family="gdn")
    ref = build_recover_ssm_verify("gdn", RECOVER_HEAD_DIM, RECOVER_HEAD_DIM, q=RECOVER_Q, heads=1, sequences=1, state_dtype="fp32", kg_dtype="bf16")
    assert ok_ring.passed and ok_ring.snapshot_ring_bytes == ref.state_read_bytes + ref.record_write_bytes == RECOVER_EXPECTED_RING_BYTES
    assert len(resolve_step_request_views(StepRequest("decode", 1, DECODE_CTX, (2, 3), scope="model"), replica=1)) == 3
    lin_op = _mk_op("l0.gdn", "gdn", "decode", (4, 128))
    lin_reg = SemanticRegion("target:s0:l0:lin", "linear_attention", "gdn_linear_attn", "target", 0, 0, (lin_op.op_id,))
    assert _resolve_linear_region_geometry(lin_reg, (lin_op,), _WitnessScenarioContext(replica_request_views={0: ()})) is None
    assert _resolve_linear_region_geometry(lin_reg, (lin_op,), _WitnessScenarioContext(replica_request_views={0: (RequestView("pad", 0, 0, False, "decode", padding=True),)})) is None

    with patch.object(type(a5_dp), "route", wraps=a5_dp.route) as route_spy:
        spec, low, rej = validate_fuse_region_hardware_legality(
            "z2_priv_l1", ("op0",), a5_dp, dependencies={"op0": ()}, op_stages={"op0": Stage("op0", {"vector": 1.0})},
            edge_routes=(), edge_bytes={}, extra_route_checks=(("l0c", "l1", "bf16", (0, 1), "v_cross"),),
        )
    assert spec is None and low is None and rej is not None
    assert rej.reason == "fuse_region_private_l1_unreachable" and route_spy.call_count == 0
