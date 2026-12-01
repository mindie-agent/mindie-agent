# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Formal dual-certificate soundness locks for semantic choice, PP DAG, coverage, cast, and comm.

[Role] Lock all six mathematical and physical certificate invariants in ``dual_cert.py``:
  semantic-origin choice specialization, separator-keyed PP causal DAG, unified byte-interval
  coverage algebra, lossless identity cast propagation, physical contraction disjointness and
  exact ``gcd`` K-injectivity, and strict per-occurrence communication binding.
[Invariants] Zero mocks, zero clamping, zero SKU literals outside ``tests/_support/axes.py``,
  and exact runnable counterexample coverage for every invariant.
[Timeouts & Locks] Deterministic CPU-only unit verification; no locks or host mutation.
[Side-Effect Policy] Pure in-memory tests; writes nothing to disk.
"""
from __future__ import annotations

import ast
from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path
import pickle
from types import MappingProxyType, SimpleNamespace

import pytest

from _support.axes import GEN5_DT_SKU, STREAM_CORE_CASES
from mindie_agent.sim import api
from mindie_agent.sim.catalog.ops import cache_store_op, comm_op, vector_op
from mindie_agent.sim.optimization.contracts import BilinearContractionSpec as OptBilinearContractionSpec
from mindie_agent.sim.optimization.dual_bound import certify_lower_bound
from mindie_agent.sim.optimization.ladder import solve_five_level_ladder
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.frontend.ports import bind_contraction_operands, build_semantic_regions
from mindie_agent.sim.prediction.results import StepRequest
from mindie_agent.sim.prediction.runtime.engine_submit import resolve_admission_cold_read_rtt_ms
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView, bind_memory_access
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    CACHE_POLICY_DISABLE,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    VisibilityContract,
    measure_directional_hbm_union,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives, resolve_gather_cold_bw
from mindie_agent.sim.rewrite import dual_cert as dc
from mindie_agent.sim.rewrite.apply import _project_semantic_regions, resolve_scenario
from mindie_agent.sim.rewrite.reload_bounds import (
    compute_compulsory_hbm_cut,
    direct_mac_pebble_reload_bound,
    measure_logical_bytes,
)
from mindie_agent.sim.schema.bench_matrix import (
    BenchObservationV2,
    CampaignCaseRecord,
    CanonicalKernelKey,
    HardwareNominalSpec,
    normalize_collective_family,
    resolve_fabric_collective_abi,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, Link
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import AxisPartition, ParallelSpec, ReshardAction, TensorShardingSpec, derive_reshard
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.templates.contracts import (
    BilinearContractionSpec,
    FusedRegionSummary,
    SemanticWorkItem,
    TensorRangeObligation,
)

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "src" if (REPO_ROOT / "mindie_agent" / "sim").is_dir() else REPO_ROOT
GEN3_KDA_SKU = STREAM_CORE_CASES[1][0]
MIB = 1024 * 1024
CACHE_STORE_BYTES = 64 * MIB


def _empty_quant_plan() -> RuntimeQuantPlan:
    return RuntimeQuantPlan(checkpoint_digest="dual-cert-soundness-checkpoint", stack_id="vllm-ascend")


def _a5_machine(num_devices: int, *, pp: int = 1, ep: int = 1, dp: int = 1) -> object:
    case = api.compose_case(
        "qwen3.8-flash-next", GEN5_DT_SKU,
        options={"layers": max(1, pp), "tp": 1, "ep": ep, "dp": dp, "pp": pp, "num_devices": num_devices},
    )
    return parse_case(case).machine


def _cert_ns(program, dag) -> int:
    return certify_lower_bound(program, dag)[0].l_star_lean_ns


def _ship_from_origin(origin):
    mainline = origin.mainline_step
    return replace(
        origin, atomic_step=mainline, atomic_ops=mainline.graph.executable,
        semantic_regions=_project_semantic_regions(mainline, origin.stack_id),
    )


def _dual_pair_ns(scen, pt, *, rate_mode: str = "engine_ceiling", semantic_origin=None) -> tuple[int, int]:
    lg = _cert_ns(*dc.build_global_pre_lowering_inputs(scen, primitive_table=pt, rate_mode=rate_mode)[:2])
    lc = _cert_ns(*dc.build_dual_inputs_from_scenario(
        scen, primitive_table=pt, rate_mode=rate_mode, semantic_origin=semantic_origin,
    )[:2])
    return lg, lc


def _summary(region_id: str, op_ids: tuple[str, ...] = (), *, tier: str = "K1", work=(), reads=(), writes=(),
             logical: int = 0, issued: int = 0, sectors: int = 0, launches: int = 0) -> FusedRegionSummary:
    return FusedRegionSummary(
        tier=tier, region_id=region_id, op_ids=op_ids, semantic_work=work,
        issued_cube_flops_by_dtype=(), vector_ops_by_pipe=(), read_obligations=reads, write_obligations=writes,
        logical_transfer_bytes=logical, issued_copy_bytes=issued, dram_sector_bytes=sectors,
        turnaround_service_bytes=Fraction(), realized_l2_hit_bytes=0, comm_wire_bytes_by_link=(),
        stars_launch_count=launches, aicpu_metadata_ms=Fraction(), sram_peaks_bytes=(), spec=None,
    )


def _make_cache_store(op_id: str = "l0.kv_store", *, byte_size: int = CACHE_STORE_BYTES, metadata: tuple = ()) -> OpSpec:
    base = cache_store_op(
        op_id=op_id, deps=(), stage=0, layer=0, requests=("r0",),
        phase="prefill", recipe="kv_cache_store", rows=byte_size // 65_536, row_bytes=65_536, dtype="bf16", kind="kv",
    )
    return replace(base, metadata=base.metadata + metadata) if metadata else base


def _make_vec_op(op_id: str, stage: int, die: int, *, deps: tuple[str, ...] = (), vec_ops: float = 128.0 * MIB,
                 metadata: tuple = ()) -> OpSpec:
    return OpSpec(
        op_id, "rmsnorm", "decode", stage, stage, ("r0",), (1, 16), (1, 16), (1, 16), (1, 16),
        deps=deps, dtype="bf16", vector_ops=vec_ops, metadata=(("die", die),) + metadata,
    )


def _make_pp_op(op_id: str, stage: int, die: int, dst_stage: int, *, deps: tuple[str, ...] = ()) -> OpSpec:
    return OpSpec(
        op_id, "pp_p2p", "decode", stage, stage, ("r0",), (1, 16), (1, 16), (1, 16), (1, 16),
        deps=deps, link_bytes=32.0, metadata=(("die", die), ("destination_stage", dst_stage)),
    )


@pytest.mark.parametrize("sku", (GEN3_KDA_SKU, GEN5_DT_SKU))
@pytest.mark.parametrize(("phase", "tokens", "context"), (("decode", 1, 128), ("prefill", 128, 0)))
def test_semantic_origin_choice_specialization_and_ladder(sku: str, phase: str, tokens: int, context: int) -> None:
    """One semantic-origin choice program specializes cleanly to ship & unmerge on hybrid KDA/AttnRes."""
    opts = dict(layers=4, tp=1, dp=1, pp=1, ep=1, num_devices=1, prompt_tokens=128, output_tokens=16, concurrency=1)
    case = api.compose_case("kimi-k3.1", sku, options=opts)
    req = StepRequest(phase=phase, tokens=tokens, context=context, sequences=1, scope="body")
    pt = load_primitives(sku)
    origin = resolve_scenario(case, req, primitive_table=pt)
    ship = _ship_from_origin(origin)
    lg_origin, lc_unmerge = _dual_pair_ns(origin, pt, rate_mode="certified_upper_capacity", semantic_origin=origin)
    lg_ship, lc_ship = _dual_pair_ns(ship, pt, rate_mode="certified_upper_capacity", semantic_origin=origin)
    assert lg_origin == lg_ship > 0 and lg_origin <= lc_unmerge and lg_origin <= lc_ship
    b = solve_five_level_ladder(case, req, primitive_table=pt, max_trials=0).dual_track_bounds
    assert 0 < b.l_global_ns <= b.l_cur_ship_ns <= b.u_cur_ns <= b.t_sim_ns
    assert b.l_global_ns <= b.l_cur_fused_ns <= b.u_fused_ns


@pytest.mark.parametrize("sku", (GEN3_KDA_SKU, GEN5_DT_SKU))
def test_unseen_synthetic_kda_attnres_generalization(sku: str) -> None:
    """Altered synthetic (H=2048, D=2048, r=64, residual_block_size=2) generalizes cleanly across seeds."""
    opts = dict(layers=4, tp=1, dp=1, pp=1, ep=1, num_devices=1, prompt_tokens=128, output_tokens=16, concurrency=1)
    parsed = parse_case(api.compose_case("kimi-k3.1", sku, options=opts))
    new_plans = tuple(
        replace(
            p,
            linear_heads=32 if p.linear_heads else 0,
            linear_head_dim=64 if p.linear_head_dim else 0,
            linear_key_heads=32 if p.linear_key_heads else 0,
            linear_key_head_dim=64 if p.linear_key_head_dim else 0,
            linear_value_heads=32 if p.linear_value_heads else 0,
            residual_block_size=2 if p.residual_block_size else 0,
        )
        for p in parsed.model.layer_plans
    )
    syn_case = replace(parsed, model=replace(parsed.model, hidden_size=2048, layer_plans=new_plans))
    req = StepRequest(phase="decode", tokens=1, context=128, sequences=1, scope="body")
    pt = load_primitives(sku)
    origin = resolve_scenario(syn_case, req, primitive_table=pt)
    ship = _ship_from_origin(origin)
    lg_u, lc_u = _dual_pair_ns(origin, pt, rate_mode="certified_upper_capacity", semantic_origin=origin)
    lg_m, lc_m = _dual_pair_ns(ship, pt, rate_mode="certified_upper_capacity", semantic_origin=origin)
    assert lg_u == lg_m > 0 and lg_u <= lc_u and lg_u <= lc_m


def test_ladder_single_global_certificate_call_contract() -> None:
    """Ladder certifies L_global once with no two-baseline min hack."""
    ladder_src = (SIM_SRC_ROOT / "mindie_sim" / "optimization" / "ladder.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(ladder_src).body if isinstance(n, ast.FunctionDef) and n.name == "solve_five_level_ladder")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "certify_global_pre_lowering_bound"]
    assert len(calls) == 1 and "ship_global_cert" not in ladder_src


def test_separator_keyed_pp_disconnected_bridge_and_explicit_coexistence() -> None:
    """Disconnected PP chains stay unbridged (19,857 ns); b->y serializes; explicit events coexist."""
    pt_a5, machine = load_primitives(GEN5_DT_SKU), _a5_machine(3, pp=3)
    op_a, s01 = _make_vec_op("a", 0, 0), _make_pp_op("s01", 0, 0, 1, deps=("a",))
    op_b, op_y = _make_vec_op("b", 1, 1, deps=("s01",)), _make_vec_op("y", 1, 1)
    s12, op_c = _make_pp_op("s12", 1, 1, 2, deps=("y",)), _make_vec_op("c", 2, 2, deps=("s12",))
    disc = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a, s01, op_b, op_y, s12, op_c)),))
    conn = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a, s01, op_b, replace(op_y, deps=("b",)), s12, op_c)),))
    lg_disc, lc_disc = _dual_pair_ns(disc, pt_a5)
    lg_conn, lc_conn = _dual_pair_ns(conn, pt_a5)
    assert lg_disc == lc_disc == 19_857 and lg_conn == lc_conn >= 2 * lg_disc - 20

    ev0 = _make_vec_op("ev0", 0, 0, vec_ops=16.0, metadata=(("mandatory_event_quantum_ns", 50_000),))
    ev1 = _make_vec_op("ev1", 0, 0, vec_ops=16.0, metadata=(("mandatory_event_quantum_ns", 30_000), ("mandatory_event_deps", (("ev0", 10_000),))))
    coex = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a, s01, op_b, op_y, s12, op_c, ev0, ev1)),))
    c_prog, c_dag, _ = dc.build_dual_inputs_from_scenario(coex, primitive_table=pt_a5)
    assert _cert_ns(c_prog, c_dag) == 89_991 and len(c_dag.node_quantum_ns) >= 8


def test_pp_causal_dag_aux_dma_microbatches_repeated_stages_and_shared_sector() -> None:
    """Aux DMA overlaps, serial chain sums, repeated stages split cleanly, shared cold sector never doubles."""
    pt_a5, machine, pref_b = load_primitives(GEN5_DT_SKU), _a5_machine(2, pp=2), 64 * MIB
    op_a, s01, op_b = _make_vec_op("a", 0, 0, vec_ops=16.0), _make_pp_op("pp_0_1", 0, 0, 1, deps=("a",)), _make_vec_op("b", 1, 1, deps=("pp_0_1",), vec_ops=16.0)
    aux0 = OpSpec("aux0", "prefetch", "decode", 0, 0, ("r0",), (1, pref_b), (1, pref_b), (1, pref_b), (1, pref_b), hbm_bytes=float(pref_b), mte2_bytes=float(pref_b), metadata=(("die", 0),))
    aux1 = OpSpec("aux1", "prefetch", "decode", 1, 1, ("r0",), (1, pref_b), (1, pref_b), (1, pref_b), (1, pref_b), hbm_bytes=float(pref_b), mte2_bytes=float(pref_b), metadata=(("die", 1),))
    scen_unord = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a, s01, op_b, aux0, aux1)),))
    for builder in (dc.build_global_pre_lowering_inputs, dc.build_dual_inputs_from_scenario):
        cert, _ = certify_lower_bound(*builder(scen_unord, primitive_table=pt_a5)[:2])
        assert cert.farkas.lower_bound_ns > 10_000 and cert.l_star_lean_ns == cert.farkas.lower_bound_ns

    aux0_s = replace(aux0, metadata=(("die", 0), ("read_obligations", (TensorRangeObligation(0, "p0", 0, ((0, pref_b),), "hbm_cold", "owner"),))))
    aux1_s = replace(aux1, deps=("b",), mte2_bytes=0.0, mte3_bytes=float(pref_b), metadata=(("die", 1), ("write_obligations", (TensorRangeObligation(1, "p1", 0, ((0, pref_b),), "onchip_resident", "device"),))))
    scen_ser = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(aux0_s, replace(op_a, deps=("aux0",)), s01, op_b, aux1_s)),))
    for builder in (dc.build_global_pre_lowering_inputs, dc.build_dual_inputs_from_scenario):
        prog_s, dag_s, _ = builder(scen_ser, primitive_table=pt_a5)
        nz = [q for q in dag_s.node_quantum_ns if q > 10_000]
        assert len(nz) == 2 and _cert_ns(prog_s, dag_s) >= sum(nz)

    shared_w = TensorRangeObligation(0, "shared_wt", 0, ((0, pref_b),), "hbm_cold", "owner")
    r0a = _make_vec_op("r0a", 0, 0, vec_ops=64.0 * MIB, metadata=(("read_obligations", (shared_w,)),))
    sp01, r1 = _make_pp_op("sp01", 0, 0, 1, deps=("r0a",)), _make_vec_op("r1", 1, 1, deps=("sp01",), vec_ops=64.0 * MIB)
    sp10, r0b = _make_pp_op("sp10", 1, 1, 0, deps=("r1",)), _make_vec_op("r0b", 0, 0, deps=("sp10",), vec_ops=64.0 * MIB, metadata=(("read_obligations", (shared_w,)),))
    m1a, m1p, m1b = _make_vec_op("m1a", 0, 0, vec_ops=64.0 * MIB), _make_pp_op("m1p", 0, 0, 1, deps=("m1a",)), _make_vec_op("m1b", 1, 1, deps=("m1p",), vec_ops=64.0 * MIB)
    scen_rep = SimpleNamespace(
        machine=_a5_machine(4, pp=2, dp=2),
        atomic_ops=(SimpleNamespace(replica=0, ops=(r0a, sp01, r1, sp10, r0b, m1a, m1p, m1b)), SimpleNamespace(replica=1, ops=(r0a, sp01, r1, sp10, r0b))),
    )
    gp, gd, _ = dc.build_global_pre_lowering_inputs(scen_rep, primitive_table=pt_a5)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen_rep, primitive_table=pt_a5)
    assert _cert_ns(gp, gd) == _cert_ns(cp, cd) and max(gd.node_quantum_ns) < 10_000


@pytest.mark.parametrize(
    ("spec", "exp_rem", "exp_ranges", "exp_cut"),
    (
        (None, CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), CACHE_STORE_BYTES),
        ((0, "cache_store:r0.p0:l0.kv_store", 0, 64, "device"), CACHE_STORE_BYTES - 64, ((64, CACHE_STORE_BYTES),), CACHE_STORE_BYTES),
        ((0, "cache_store:r0.p0:l0.kv_store", 0, CACHE_STORE_BYTES, "device"), 0, (), CACHE_STORE_BYTES),
        ((1, "cache_store:r0.p0:l0.kv_store", 0, CACHE_STORE_BYTES, "device"), CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), CACHE_STORE_BYTES),
        ((0, "cache_store:r0.p0:l0.kv_store", 1, CACHE_STORE_BYTES, "device"), CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), 2 * CACHE_STORE_BYTES),
        ((0, "scratch", 0, CACHE_STORE_BYTES, "device"), CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), 2 * CACHE_STORE_BYTES),
        ((0, "cache_store:r0.p0:l0.kv_store", 0, CACHE_STORE_BYTES, "owner"), CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), CACHE_STORE_BYTES),
        ((0, "cache_store:r0.p0:l0.kv_store", 0, CACHE_STORE_BYTES, "die"), CACHE_STORE_BYTES, ((0, CACHE_STORE_BYTES),), CACHE_STORE_BYTES),
    ),
)
def test_interval_coverage_algebra_cache_store_and_sector_cut(spec, exp_rem: int, exp_ranges: tuple, exp_cut: int) -> None:
    """Exact byte-interval residual subtraction and identical sector cut across L_cur and L_global."""
    pt_a5, machine = load_primitives(GEN5_DT_SKU), _a5_machine(2)
    explicit = () if spec is None else (TensorRangeObligation(spec[0], spec[1], spec[2], ((0, spec[3]),), "onchip_resident", spec[4]),)
    kv = _make_cache_store(metadata=(("write_obligations", explicit),) if explicit else ())
    req = dc._persistent_cache_write(kv, dict(kv.metadata), 0, 0, 0)
    assert req is not None
    residuals = dc._uncovered_obligations((req,), explicit, direction="write")
    assert measure_logical_bytes(residuals) == exp_rem and (residuals[0].ranges if residuals else ()) == exp_ranges
    assert compute_compulsory_hbm_cut((_summary("chk", writes=explicit + residuals),))[0].write_bytes == exp_cut
    scen = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(kv,)),))
    gp, gd, gn = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt_a5)
    cp, cd, cn = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt_a5)
    assert dict(zip(gn, gp.global_work))["hbm_bus_w@r0.p0.d0"] == dict(zip(cn, cp.global_work))["hbm_bus_w@r0.p0.d0"]
    assert 15_000 < _cert_ns(gp, gd) <= _cert_ns(cp, cd)


def test_interval_coverage_host_vis_partial_summary_conflict_and_moe_weights() -> None:
    """Host visibility, partial fused summary, residency conflict, cold weight symmetry & MoE splits."""
    pt_a5, machine = load_primitives(GEN5_DT_SKU), _a5_machine(1)
    host_req = TensorRangeObligation(0, "host_out", 0, ((0, CACHE_STORE_BYTES),), "onchip_resident", "host")
    dev_only = TensorRangeObligation(0, "host_out", 0, ((0, CACHE_STORE_BYTES),), "onchip_resident", "device")
    assert measure_logical_bytes(dc._uncovered_obligations((host_req,), (dev_only,), direction="write")) == CACHE_STORE_BYTES

    kv = _make_cache_store()
    partial_w = TensorRangeObligation(0, "cache_store:r0.p0:l0.kv_store", 0, ((0, 64),), "onchip_resident", "device")
    partial_sum = _summary(
        "partial_kv", ("l0.kv_store",), tier="K2",
        work=(SemanticWorkItem("kv_vec", "vector_alu", "fp32", int(kv.vector_ops), ("aiv_simd",), die=0),),
        writes=(partial_w,), logical=64, issued=64, sectors=512, launches=1,
    )
    scen_kv = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(kv,)),))
    gp, gd, _ = dc.build_global_pre_lowering_inputs(scen_kv, primitive_table=pt_a5)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen_kv, region_summaries=(partial_sum,), primitive_table=pt_a5)
    assert 15_000 < _cert_ns(gp, gd) <= _cert_ns(cp, cd)

    c_cold = TensorRangeObligation(0, "dup_buf", 0, ((0, 1024),), "hbm_cold", "owner")
    c_warm = TensorRangeObligation(0, "dup_buf", 0, ((512, 1536),), "l2_warm", "owner")
    scen_bad = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(_make_vec_op("c_op", 0, 0, vec_ops=64.0, metadata=(("read_obligations", (c_cold, c_warm)),)),)),))
    for builder in (dc.build_global_pre_lowering_inputs, dc.build_dual_inputs_from_scenario):
        with pytest.raises(ModelingError, match="dual_cert_contradictory_initial_residency"):
            builder(scen_bad, primitive_table=pt_a5)

    routed_b, total_b = 6 * MIB, 8 * MIB
    moe_op = OpSpec("l0.moe", "grouped_gemm", "decode", 0, 0, ("r0",), (16, 4096, 1024), (16, 4096, 1024), (16, 4096, 1024), (16, 4096, 1024),
                    dtype="bf16", flops=float(2 * 16 * 4096 * 1024), mte2_bytes=float(9 * MIB), hbm_bytes=float(9 * MIB),
                    metadata=(("routed_weight_read_bytes", float(routed_b)), ("weight_bytes", float(total_b))))
    cold = dc._cold_weight_read(moe_op, dict(moe_op.metadata), die=0)
    assert cold is not None and cold.ranges == ((0, routed_b), (routed_b, total_b)) and measure_logical_bytes((cold,)) == total_b
    slot_op = replace(moe_op, metadata=moe_op.metadata + (("packed_weight_bytes", float(routed_b)), ("expert_slot_active_weight_bytes", float(routed_b))))
    cold_slot = dc._cold_weight_read(slot_op, dict(slot_op.metadata), die=0)
    assert cold_slot is not None and measure_logical_bytes((cold_slot,)) == routed_b


def test_lossless_identity_cast_roundtrip_propagation_and_negatives() -> None:
    """Terminal BF16->FP32->BF16 gives 521 == 521 ns; observed, lossy, and non-sink chains do not contract."""
    pt_a5, machine, out_b = load_primitives(GEN5_DT_SKU), _a5_machine(1), 2 * MIB
    term_w = TensorRangeObligation(0, "term_out", 0, ((0, out_b),), "onchip_resident", "device")
    mid_w = TensorRangeObligation(0, "mid_out", 0, ((0, out_b),), "onchip_resident", "device")
    fp32_w = TensorRangeObligation(0, "fp32_out", 0, ((0, 2 * out_b),), "onchip_resident", "device")
    base_v = replace(
        vector_op(op_id="v", deps=(), stage=0, layer=0, requests=("r0",), elements=MIB, ops_per_element=0.0, dtype="bf16", family="elementwise", phase="decode", recipe="scale"),
        vector_ops=16.0, mte3_bytes=float(out_b), hbm_bytes=float(out_b), metadata=(("write_obligations", (term_w,)),),
    )
    mid_v = replace(base_v, metadata=(("write_obligations", (mid_w,)),))
    up = replace(vector_op(op_id="up", deps=("v",), stage=0, layer=0, requests=("r0",), elements=MIB, ops_per_element=2.0, dtype="fp32", family="cast", phase="decode", recipe="cast_fp32"),
                 mte2_bytes=float(out_b), mte3_bytes=float(2 * out_b), hbm_bytes=float(3 * out_b), metadata=(("write_obligations", (fp32_w,)),))
    dn = replace(vector_op(op_id="dn", deps=("up",), stage=0, layer=0, requests=("r0",), elements=MIB, ops_per_element=2.0, dtype="bf16", family="cast", phase="decode", recipe="cast_bf16"),
                 mte2_bytes=float(2 * out_b), mte3_bytes=float(out_b), hbm_bytes=float(3 * out_b), metadata=(("write_obligations", (term_w,)),))
    gb_p, gb_d, gb_n = dc.build_global_pre_lowering_inputs(SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(base_v,)),)), primitive_table=pt_a5)
    gc_p, gc_d, gc_n = dc.build_global_pre_lowering_inputs(SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(mid_v, up, dn)),)), primitive_table=pt_a5)
    cc_p, cc_d, _ = dc.build_dual_inputs_from_scenario(SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(mid_v, up, dn)),)), primitive_table=pt_a5)
    assert _cert_ns(gb_p, gb_d) == _cert_ns(gc_p, gc_d) == 521 and 521 < _cert_ns(cc_p, cc_d)
    assert dict(zip(gb_n, gb_p.global_work))["hbm_bus_w@r0.p0.d0"] == dict(zip(gc_n, gc_p.global_work))["hbm_bus_w@r0.p0.d0"]

    obs = _make_vec_op("obs", 0, 0, deps=("up",), vec_ops=16.0)
    assert not dc._propagate_lossless_cast_roundtrips([(0, o, dict(o.metadata)) for o in (mid_v, up, dn, obs)], {})[0]
    lossy = (replace(mid_v, dtype="fp32"), replace(up, op_id="dn_bf16", dtype="bf16"), replace(dn, op_id="up_fp32", deps=("dn_bf16",), dtype="fp32"))
    assert not dc._propagate_lossless_cast_roundtrips([(0, o, dict(o.metadata)) for o in lossy], {})[0]
    ns_p, ns_d, ns_n = dc.build_global_pre_lowering_inputs(
        SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(mid_v, up, replace(dn, metadata=()), _make_vec_op("cons", 0, 0, deps=("dn",), vec_ops=64.0 * MIB))),)),
        primitive_table=pt_a5,
    )
    assert not any(n.startswith("hbm_bus_w@") for n in ns_n) and _cert_ns(ns_p, ns_d) > 0


def test_fused_cut_elision_and_recurrent_lowering_invariance() -> None:
    """Fused summary removes interior spills; recurrent_scan vector vs WY Cube keeps L_global invariant."""
    pt_a5, machine = load_primitives(GEN5_DT_SKU), _a5_machine(1)
    norm = OpSpec("norm", "rmsnorm", "decode", 0, 0, ("r0",), (128, 4096), (128, 4096), (128, 4096), (128, 4096),
                  dtype="bf16", vector_ops=float(128 * 4096), hbm_bytes=float(MIB), mte3_bytes=float(MIB),
                  metadata=(("write_obligations", (TensorRangeObligation(0, "nq_tmp", 0, ((0, MIB),), "onchip_resident", "device"),)),))
    quant = OpSpec("quant", "quantize", "decode", 0, 0, ("r0",), (128, 4096), (128, 4096), (128, 4096), (128, 4096),
                   deps=("norm",), dtype="bf16", vector_ops=float(128 * 4096), hbm_bytes=float(MIB), mte2_bytes=float(MIB),
                   metadata=(("read_obligations", (TensorRangeObligation(0, "nq_tmp_in", 0, ((0, MIB),), "hbm_cold", "owner"),)),))
    scen_nq = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(norm, quant)),))
    fused = _summary("fused_nq", ("norm", "quant"), tier="K2",
                     work=(SemanticWorkItem("nq_vec", "vector_alu", "fp32", 2 * 128 * 4096, ("aiv_simd",), die=0),), launches=1)
    sp, sd, sn = dc.build_dual_inputs_from_scenario(scen_nq, primitive_table=pt_a5)
    fp, fd, fn = dc.build_dual_inputs_from_scenario(scen_nq, region_summaries=(fused,), primitive_table=pt_a5)
    assert any(n.startswith(("hbm_bus_r@", "hbm_bus_w@")) for n in sn) and not any(n.startswith(("hbm_bus_r@", "hbm_bus_w@")) for n in fn)
    assert _cert_ns(fp, fd) < _cert_ns(sp, sd)

    rec_meta = (("heads", 16), ("dk", 128), ("dv", 128), ("sequence_tokens", (4, 4)), ("state_dtype", "fp32"))
    state_ops = 2 * 8 * 16 * 128 * 128
    rec_ship = OpSpec("rec", "recurrent_scan", "decode", 0, 0, ("r0",), (8, 16, 128), (8, 16, 128), (8, 16, 128), (8, 16, 128), dtype="bf16", vector_ops=float(4 * state_ops), metadata=rec_meta)
    rec_wy = OpSpec("rec", "recurrent_scan", "decode", 0, 0, ("r0",), (8, 16, 128), (8, 16, 128), (8, 16, 128), (8, 16, 128), dtype="bf16", matrix_flops=(("bf16", float(2 * state_ops)),), vector_ops=float(state_ops // 8), metadata=rec_meta + (("wy_cube_verify", True),))
    lg_s, lc_s = _dual_pair_ns(SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(rec_ship,)),)), pt_a5)
    lg_w, lc_w = _dual_pair_ns(SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(rec_wy,)),)), pt_a5)
    assert lg_s == lg_w > 0 and lg_s <= lc_s and lg_s <= lc_w


def test_physical_contraction_disjointness_gcd_k_injectivity_and_catalog_gemm() -> None:
    """Physical (allocation_id, byte_intervals) disjointness, exact gcd stride K-injectivity, and catalog GEMM."""
    assert not hasattr(dc, "_MatrixContraction") and OptBilinearContractionSpec is BilinearContractionSpec
    defaults = BilinearContractionSpec("d", 0, 64, 64, 64, 16, 16, 32, 4096)
    assert not defaults.distinct_operands and not defaults.address_injective_across_k and not direct_mac_pebble_reload_bound(defaults).eligible

    def _mm(oid: str, shape: tuple[int, int, int], ports: tuple | None) -> BilinearContractionSpec:
        m, n, k = shape
        op = OpSpec(oid, "gemm", "prefill", 0, 0, ("r",), shape, shape, shape, shape, dtype="bf16", flops=float(2 * m * n * k),
                    metadata=(("program_kind", "matmul"),) + ((("typed_inputs", ports),) if ports is not None else ()))
        spec = dc._matrix_op_contraction(op, dict(op.metadata), replica=0, stage=0, die=0, capacity_bytes=32_768)
        assert isinstance(spec, BilinearContractionSpec)
        return spec

    c_gram = _mm("gram", (1, 1, 12_288), ({"producer": "x", "port": "out", "allocation_id": "ax", "shape": (1, 12_288), "strides": (12_288, 1)},) * 2)
    assert not c_gram.distinct_operands and direct_mac_pebble_reload_bound(c_gram).min_io_bytes == 0
    assert not _mm("alias", (64, 64, 64), (
        {"producer": "p0", "port": "a", "allocation_id": "sbuf", "offset": 0, "shape": (64, 64), "strides": (64, 1)},
        {"producer": "p1", "port": "b", "allocation_id": "sbuf", "offset": 32, "shape": (64, 64), "strides": (64, 1)},
    )).distinct_operands
    assert not _mm("ver", (64, 64, 64), (
        {"producer": "p0", "port": "a", "allocation_id": "rbuf", "version": 0, "offset": 0, "shape": (64, 64), "strides": (64, 1)},
        {"producer": "p1", "port": "b", "allocation_id": "rbuf", "version": 1, "offset": 0, "shape": (64, 64), "strides": (64, 1)},
    )).distinct_operands
    c_disj = _mm("disj", (64, 64, 64), (
        {"producer": "p0", "port": "a", "allocation_id": "sbuf", "offset": 0, "shape": (64, 64), "strides": (64, 1)},
        {"producer": "p1", "port": "b", "allocation_id": "sbuf", "offset": 4096, "shape": (64, 64), "strides": (64, 1)},
    ))
    assert c_disj.distinct_operands and c_disj.address_injective_across_k
    c_bcast = _mm("bcast", (64, 64, 64), (
        {"producer": "p0", "port": "a", "allocation_id": "ba", "shape": (64, 64), "strides": (64, 0)},
        {"producer": "p1", "port": "b", "allocation_id": "bb", "shape": (64, 64), "strides": (64, 1)},
    ))
    assert c_bcast.distinct_operands and not c_bcast.address_injective_across_k
    c_gcd = _mm("gcd_hit", (4, 4, 4), (
        {"producer": "p0", "port": "a", "allocation_id": "ba", "shape": (4, 4), "strides": (2, 3)},
        {"producer": "p1", "port": "b", "allocation_id": "bb", "shape": (4, 4), "strides": (4, 1)},
    ))
    assert c_gcd.distinct_operands and not c_gcd.address_injective_across_k
    c_bare = _mm("bare", (2048, 2048, 2048), None)
    assert not c_bare.distinct_operands and not c_bare.address_injective_across_k

    case = api.compose_case("qwen3.8-flash-next", GEN5_DT_SKU, options=dict(layers=1, tp=1, dp=1, pp=1, ep=1, num_devices=1))
    origin = resolve_scenario(case, StepRequest(phase="prefill", tokens=256, context=0, sequences=1, scope="body"), primitive_table=load_primitives(GEN5_DT_SKU))
    rep_ops = origin.atomic_ops[0].ops
    bound = bind_contraction_operands(rep_ops, quant_plan=origin.runtime_quant_plan)
    gemm_op = next(o for o in rep_ops if o.op_id in bound and len(o.local_shape) == 3 and min(o.local_shape) >= 256)
    c_cat = dc._matrix_op_contraction(gemm_op, dict(gemm_op.metadata), replica=0, stage=0, die=0, capacity_bytes=256 * 1024, operand_pair=bound[gemm_op.op_id])
    assert c_cat is not None and c_cat.distinct_operands and c_cat.address_injective_across_k and direct_mac_pebble_reload_bound(c_cat).min_io_bytes > 0


def test_hbm_pebble_surplus_copy_false_prevents_mte2_inversion() -> None:
    """HBM pebble surplus uses copy=False so dropping interior cuts never inverts L_global > L_cur."""
    pt_a5, m, n, k = load_primitives(GEN5_DT_SKU), 4096, 4096, 4096
    dev = Device(
        rank=0, compute_units=1, memory_bytes=1 << 32,
        rates=(("hbm", 4 * 10**12), ("mte2", 10**10), ("mte2_aic", 5 * 10**9), ("mte2_aiv", 5 * 10**9),
               ("fixpipe", 5 * 10**9), ("mte3", 5 * 10**9), ("l2", 8 * 10**12), ("vector", 10**15)),
        compute_peaks=(("bf16", 10**15),), buffers=(("l2", 4 * MIB), ("l1", 64 * 1024), ("ub", 64 * 1024)),
    )
    wt_b, act_b = n * k * 2, m * k * 2
    pre = OpSpec("pre", "rmsnorm", "prefill", 0, 0, ("r0",), (m, k), (m, k), (m, k), (m, k), dtype="bf16", vector_ops=16.0,
                 mte3_bytes=float(16 * MIB), hbm_bytes=float(16 * MIB), metadata=(("write_obligations", (TensorRangeObligation(0, "mid_spill", 0, ((0, 16 * MIB),), "onchip_resident", "device"),)),))
    ports = ({"producer": "pre", "port": "out", "allocation_id": "act_buf", "shape": (m, k), "strides": (k, 1)},
             {"producer": "wt", "port": "w", "allocation_id": "wt_buf", "shape": (n, k), "strides": (k, 1)})
    gemm = OpSpec("mm", "gemm", "prefill", 0, 0, ("r0",), (m, n, k), (m, n, k), (m, n, k), (m, n, k), dtype="bf16", flops=float(2 * m * n * k), deps=("pre",),
                  mte2_bytes=float(act_b + wt_b), hbm_bytes=float(act_b + wt_b), metadata=(("program_kind", "matmul"), ("packed_weight_bytes", float(wt_b)),
                  ("matrix_groups", 1), ("weight_representation", "bf16"), ("typed_inputs", ports),
                  ("read_obligations", (TensorRangeObligation(0, "mid_spill_in", 0, ((0, 16 * MIB),), "hbm_cold", "owner"),))))
    scen = SimpleNamespace(machine=SimpleNamespace(dies=(dev,), links=()), atomic_ops=(SimpleNamespace(replica=0, ops=(pre, gemm)),))
    gp, gd, gn = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt_a5)
    cp, cd, _ = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt_a5)
    assert 0 < _cert_ns(gp, gd) <= _cert_ns(cp, cd)
    hbm_r, mte2 = {i for i, x in enumerate(gn) if x.startswith("hbm_bus_r@")}, {i for i, x in enumerate(gn) if x.startswith("mte2_total@")}
    assert all(all(mode[j] == 0 for j in mte2) for modes in gp.site_modes for mode in modes if any(mode[i] > 0 for i in hbm_r))


def test_subbyte_packets_strict_comm_binding_and_unbound_invariance() -> None:
    """FP4 packets pack whole bytes (0/1/3 -> 0/1/2), op_id binds strictly, unbound actions never hit comm_ops[0]."""
    spec = TensorShardingSpec("payload", (3,), (AxisPartition("stage", "pp", 1),))
    wire = lambda cnt: derive_reshard(spec, spec, elem_bytes=0.5, pp_stage_delta=1, remote_slice_shape=(cnt,)).directional_bytes_per_rank
    assert [wire(cnt) for cnt in (0, 1, 3)] == [0, 1, 2] and wire(1) + wire(1) == 2

    pt_a5 = load_primitives(GEN5_DT_SKU)
    devs = tuple(Device(rank=r, compute_units=1, memory_bytes=1 << 30, rates=(("hbm", 10**12), ("vector", 10**12)), compute_peaks=(("bf16", 10**12),)) for r in (0, 1))
    machine = SimpleNamespace(dies=devs, links=(
        Link(name="intra", capacity_bytes_per_ms=100 * MIB, members=(0, 1), scope="node", semantics="per_port"),
        Link(name="inter", capacity_bytes_per_ms=10 * MIB, members=(0, 1), scope="cross_node", semantics="per_port"),
    ))
    op_intra = replace(comm_op(op_id="c_intra", deps=(), stage=0, layer=0, requests=("r0",), family="allreduce", phase="decode", recipe="tp_allreduce", link_bytes=float(2 * MIB), shape=(128, 1024), metadata=(("die", 0),)), link_scope="node")
    op_inter = replace(comm_op(op_id="c_inter", deps=("c_intra",), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="ep_dispatch", link_bytes=float(4 * MIB), shape=(128, 1024), metadata=(("die", 1),)), link_scope="cross_node")
    op_uncov = replace(comm_op(op_id="c_uncov", deps=("c_inter",), stage=0, layer=0, requests=("r0",), family="allreduce", phase="decode", recipe="extra_ar", link_bytes=float(8 * MIB), shape=(128, 1024), metadata=(("die", 1),)), link_scope="node")
    reg_bound = SemanticRegion(
        "reg0", "moe_block", "mlp", "target", 0, 0, ("c_intra", "c_inter"), (), ("c_inter",),
        irreducible_reshards=(ReshardAction("allreduce", "tp", 2, 2 * MIB, True, "tp_ar", op_id="c_intra"),
                              ReshardAction("alltoall", "ep", 2, 4 * MIB, True, "ep_a2a", op_id="c_inter")),
    )
    scen = SimpleNamespace(machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_intra, op_inter, op_uncov)),), semantic_regions=(reg_bound,))
    gp, gd, gn = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt_a5)
    cp, cd, cn = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt_a5)
    gm, cm = dict(zip(gn, gp.global_work)), dict(zip(cn, cp.global_work))
    assert gm["link_egress@r0.p0.d0"] == cm["link_egress@r0.p0.d0"] and gm["link_egress@r0.p0.d1"] == cm["link_egress@r0.p0.d1"]
    assert gm["link_egress@r0.p0.d1"] > gm["link_egress@r0.p0.d0"] and _cert_ns(gp, gd) == _cert_ns(cp, cd) > 0

    u_a, u_b = ReshardAction("allreduce", "tp", 2, 2 * MIB, True, "tp_ar", op_id=""), ReshardAction("alltoall", "ep", 2, 4 * MIB, True, "ep_a2a", op_id="")
    p1, _, n1 = dc.build_global_pre_lowering_inputs(SimpleNamespace(machine=machine, atomic_ops=scen.atomic_ops, semantic_regions=(replace(reg_bound, irreducible_reshards=(u_a, u_b)),)), primitive_table=pt_a5)
    p2, _, n2 = dc.build_global_pre_lowering_inputs(SimpleNamespace(machine=machine, atomic_ops=scen.atomic_ops, semantic_regions=(replace(reg_bound, irreducible_reshards=(u_b, u_a)),)), primitive_table=pt_a5)
    assert dict(zip(n1, p1.global_work)) == dict(zip(n2, p2.global_work)) == gm
    bad = SimpleNamespace(machine=machine, atomic_ops=scen.atomic_ops, semantic_regions=(replace(reg_bound, irreducible_reshards=(ReshardAction("allreduce", "tp", 2, MIB, True, "x", op_id="missing_op"),)),))
    with pytest.raises(ModelingError, match="dual_cert_dangling_reshard_op_id"):
        dc.build_global_pre_lowering_inputs(bad, primitive_table=pt_a5)

    work = vector_op(op_id="l0.pre", deps=(), stage=0, layer=0, requests=("r0",), elements=128 * 4096, ops_per_element=2.0, dtype="bf16", family="rmsnorm", phase="decode", recipe="rmsnorm")
    local_a2a = replace(comm_op(op_id="l0.ep_a2a", deps=(work.op_id,), stage=0, layer=0, requests=("r0",), family="alltoallv", phase="decode", recipe="expert_dispatch", link_bytes=0.0, shape=(128, 4096), metadata=(("group_axis", "ep"), ("comm_group_size", 2))), dtype="bf16")
    regs = build_semantic_regions((work, local_a2a), parallel=ParallelSpec(dp=2, tp=1, ep=2, pp=1), quant_plan=_empty_quant_plan())
    ep_scen = SimpleNamespace(machine=_a5_machine(2, ep=2, dp=2), atomic_ops=(SimpleNamespace(replica=0, ops=(work, local_a2a)), SimpleNamespace(replica=1, ops=(work, local_a2a))), semantic_regions=regs)
    for mode in ("engine_ceiling", "certified_upper_capacity"):
        lg, lc = _dual_pair_ns(ep_scen, pt_a5, rate_mode=mode)
        assert 0 < lg <= lc


def _make_rtt_engine(
    l2_cap: int,
    *,
    cold_read_rtt_ms: float = 0.001,
    embedded_read_rtt_ms: float = 0.0,
) -> tuple[Engine, AdmissionMemoryView, HbmBusSpec]:
    eng = Engine([
        Resource("mte2_aiv@d0", 2e9, units=2),
        Resource("mte3@d0", 2e9, units=2),
        Resource("l2@d0", 2e9, units=1),
        Resource("hbm_bus_r@d0", 1.0, units=1),
        Resource("hbm_bus_w@d0", 1.0, units=1),
    ])
    view = AdmissionMemoryView({0: l2_cap})
    bus = HbmBusSpec(
        0, read_bytes_per_ms=1e6, write_bytes_per_ms=1e6, alpha_rw=0.5,
        cold_read_rtt_ms=cold_read_rtt_ms, embedded_read_rtt_ms=embedded_read_rtt_ms,
    )
    return eng, view, bus


def _access_pattern(
    alloc: str,
    base: int,
    width: int,
    *,
    direction: str = "read",
    version: int = 0,
    owner: int = 0,
    stream: str = "main",
    cache_policy: str = "normal",
    live_out: bool = False,
    private_workspace: bool = False,
    blocking: bool = True,
    embedded_rtt_ms: float = 0.0,
) -> MemoryAccessPattern:
    pipe = "mte2_aiv" if direction == "read" else "mte3"
    return MemoryAccessPattern(
        tensor_id=alloc, version=version, die=0, owner=owner,
        direction=direction, pipe=pipe, logical_bytes=width,
        runs=AddressRunPlan((AddressRun(base, 1, width, width),), sector_bytes=32),
        reuse_key=ReuseKey(0, alloc, version, stream),
        visibility=VisibilityContract(live_out=live_out, private_workspace=private_workspace),
        cache_policy=cache_policy,
        blocking=blocking,
        embedded_rtt_ms=embedded_rtt_ms,
    )


def _bind_pattern(pat: MemoryAccessPattern, view: AdmissionMemoryView, bus: HbmBusSpec):
    pipe_row = f"{pat.pipe}@d0"
    return bind_memory_access(
        pat, view, hbm_bus=bus, copy_hit_bytes_per_ms=1e9, copy_miss_bytes_per_ms=1e9,
        l2_bytes_per_ms=2e9, pipe_row_id=pipe_row, l2_row_id="l2@d0", commit=False,
    )


def test_admission_exposed_blocking_cold_read_miss_rtt_locks() -> None:
    """B13: cold read-miss RTT applies strictly on exposed blocking misses; 0 on warm hits/writes/writebacks."""
    rtt_ms, svc_ms = 0.001, 128.0 / 1e6

    # 1. Two independent cold read misses overlap their first-line RTT (1 RTT, not 2).
    eng_ind, view_ind, bus_ind = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms)
    p1 = _access_pattern("buf", 0, 128, owner=0, stream="s0")
    p2 = _access_pattern("buf", 128, 128, owner=1, stream="s1")
    e1 = eng_ind.submit_bound_access("r1", _bind_pattern(p1, view_ind, bus_ind), memory_state=view_ind, pattern=p1)
    e2 = eng_ind.submit_bound_access("r2", _bind_pattern(p2, view_ind, bus_ind), memory_state=view_ind, pattern=p2)
    eng_ind.advance()
    wall_ind = max(e1.time, e2.time)
    assert math.isclose(wall_ind, rtt_ms + 2.0 * svc_ms, rel_tol=1e-9, abs_tol=1e-12)

    # 2. One dependent cold read miss pays a second exposed blocking RTT after predecessor completes.
    eng_dep, view_dep, bus_dep = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms)
    d1 = eng_dep.submit_bound_access("r1", _bind_pattern(p1, view_dep, bus_dep), memory_state=view_dep, pattern=p1)
    d2 = eng_dep.submit_bound_access("r2", _bind_pattern(p2, view_dep, bus_dep), after=(d1,), memory_state=view_dep, pattern=p2)
    eng_dep.advance()
    assert math.isclose(d2.time, 2.0 * rtt_ms + 2.0 * svc_ms, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(d2.time - wall_ind, rtt_ms, rel_tol=1e-9, abs_tol=1e-12)

    # 3. Warm hit after cold fill pays 0 RTT (both sequential dependent and concurrent fill-wait).
    eng_warm, view_warm, bus_warm = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms)
    w1 = eng_warm.submit_bound_access("cold", _bind_pattern(p1, view_warm, bus_warm), memory_state=view_warm, pattern=p1)
    w2 = eng_warm.submit_bound_access("warm", _bind_pattern(p1, view_warm, bus_warm), after=(w1,), memory_state=view_warm, pattern=p1)
    eng_warm.advance()
    assert math.isclose(w1.time, rtt_ms + svc_ms, rel_tol=1e-9, abs_tol=1e-12)
    assert 0.0 < (w2.time - w1.time) < (0.01 * rtt_ms)

    eng_fill, view_fill, bus_fill = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms)
    p1_dup = _access_pattern("buf", 0, 128, owner=1, stream="s1")
    f1 = eng_fill.submit_bound_access("f1", _bind_pattern(p1, view_fill, bus_fill), memory_state=view_fill, pattern=p1)
    f2 = eng_fill.submit_bound_access("f2", _bind_pattern(p1_dup, view_fill, bus_fill), memory_state=view_fill, pattern=p1_dup)
    eng_fill.advance()
    assert 0.0 < (f2.time - f1.time) < (0.01 * rtt_ms)

    # 4. Posted writes and dirty L2 eviction writebacks pay 0 RTT.
    eng_wb, view_wb, bus_wb = _make_rtt_engine(256, cold_read_rtt_ms=rtt_ms)
    pw_direct = _access_pattern("out", 0, 128, direction="write", live_out=True)
    ew_dir = eng_wb.submit_bound_access("w_dir", _bind_pattern(pw_direct, view_wb, bus_wb), memory_state=view_wb, pattern=pw_direct)
    eng_wb.advance()
    assert math.isclose(ew_dir.time, svc_ms, rel_tol=1e-9, abs_tol=1e-12)

    eng_ev, view_ev, bus_ev = _make_rtt_engine(256, cold_read_rtt_ms=rtt_ms)
    pw_dirty = _access_pattern("dirty_t", 0, 128, direction="write", live_out=False, private_workspace=True)
    pw_evict = _access_pattern("evict_t", 0, 256, direction="write", live_out=False, private_workspace=True)
    wb_seen: list[tuple[int, float]] = []
    ev_a = eng_ev.submit_bound_access("w_dirty", _bind_pattern(pw_dirty, view_ev, bus_ev), memory_state=view_ev, pattern=pw_dirty)
    ev_b = eng_ev.submit_bound_access(
        "w_evict", _bind_pattern(pw_evict, view_ev, bus_ev), after=(ev_a,),
        memory_state=view_ev, pattern=pw_evict,
        on_writeback_service=lambda p, s: wb_seen.append((p, s)),
    )
    eng_ev.advance()
    assert wb_seen and wb_seen[0][0] == 128 and ev_b.time < rtt_ms

    # 5. Non-blocking reads and service-embedded RTT never double-bill.
    eng_nb, view_nb, bus_nb = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms)
    p_nb = _access_pattern("nb", 0, 128, blocking=False)
    e_nb = eng_nb.submit_bound_access("nb", _bind_pattern(p_nb, view_nb, bus_nb), memory_state=view_nb, pattern=p_nb)
    eng_nb.advance()
    assert math.isclose(e_nb.time, svc_ms, rel_tol=1e-9, abs_tol=1e-12)

    eng_emb, view_emb, bus_emb = _make_rtt_engine(4096, cold_read_rtt_ms=rtt_ms, embedded_read_rtt_ms=0.0004)
    e_part = eng_emb.submit_bound_access("part", _bind_pattern(p1, view_emb, bus_emb), memory_state=view_emb, pattern=p1)
    eng_emb.advance()
    assert math.isclose(e_part.time, 0.0006 + svc_ms, rel_tol=1e-9, abs_tol=1e-12)

    p_full_emb = _access_pattern("emb_full", 0, 128, embedded_rtt_ms=0.0015)
    b_full_emb = _bind_pattern(p_full_emb, view_emb, bus_emb)
    assert resolve_admission_cold_read_rtt_ms(p_full_emb, b_full_emb.ledger, bus_emb) == 0.0


def test_directional_interval_union_residency_and_writeback_locks() -> None:
    """B9: preserve directional (die, alloc, version, sector interval) identity (128B same vs 256B disjoint)."""
    eng, view, bus = _make_rtt_engine(256, cold_read_rtt_ms=0.0)
    r_same_a = _access_pattern("slot_tbl", 0, 128, cache_policy=CACHE_POLICY_DISABLE)
    r_same_b = _access_pattern("slot_tbl", 0, 128, cache_policy=CACHE_POLICY_DISABLE)
    r_disjoint = _access_pattern("slot_tbl", 128, 128, cache_policy=CACHE_POLICY_DISABLE)
    w_same = _access_pattern("slot_tbl", 0, 128, direction="write", live_out=True, cache_policy=CACHE_POLICY_DISABLE)
    r_ver1 = _access_pattern("slot_tbl", 0, 128, version=1, cache_policy=CACHE_POLICY_DISABLE)

    b_a = _bind_pattern(r_same_a, view, bus)
    b_b = _bind_pattern(r_same_b, view, bus)
    b_d = _bind_pattern(r_disjoint, view, bus)
    b_w = _bind_pattern(w_same, view, bus)
    b_v1 = _bind_pattern(r_ver1, view, bus)
    assert b_a.access_record is not None and b_a.access_record.ranges == ((0, 128),)
    assert b_a.ledger.dram_sector_bytes + b_b.ledger.dram_sector_bytes == 256
    assert measure_directional_hbm_union((b_a, b_b)) == {0: (128, 0)}
    assert measure_directional_hbm_union((b_a, b_d)) == {0: (256, 0)}
    assert measure_directional_hbm_union((b_a, b_w)) == {0: (128, 128)}
    assert measure_directional_hbm_union((b_a, b_v1)) == {0: (256, 0)}

    # Cross-check exact agreement with rewrite/reload_bounds.py:compute_compulsory_hbm_cut.
    same_cut = compute_compulsory_hbm_cut((
        _summary("s1", reads=(TensorRangeObligation(0, "slot_tbl", 0, b_a.access_record.ranges, "hbm_cold", "owner"),)),
        _summary("s2", reads=(TensorRangeObligation(0, "slot_tbl", 0, b_b.access_record.ranges, "hbm_cold", "owner"),)),
    ))
    disj_cut = compute_compulsory_hbm_cut((
        _summary("s1", reads=(TensorRangeObligation(0, "slot_tbl", 0, b_a.access_record.ranges, "hbm_cold", "owner"),)),
        _summary("s2", reads=(TensorRangeObligation(0, "slot_tbl", 0, b_d.access_record.ranges, "hbm_cold", "owner"),)),
    ))
    assert same_cut[0].read_bytes == 128 and disj_cut[0].read_bytes == 256

    # End-to-end runtime admission + dirty writeback preserves directional sector unions.
    e1 = eng.submit_bound_access("ra", b_a, memory_state=view, pattern=r_same_a)
    e2 = eng.submit_bound_access("rb", b_b, after=(e1,), memory_state=view, pattern=r_same_b)
    pw_dirty = _access_pattern("dirty_out", 0, 128, direction="write", live_out=False, private_workspace=True)
    pw_evict = _access_pattern("evictor", 0, 256, direction="write", live_out=False, private_workspace=True)
    e3 = eng.submit_bound_access("wd", _bind_pattern(pw_dirty, view, bus), after=(e2,), memory_state=view, pattern=pw_dirty)
    eng.submit_bound_access("we", _bind_pattern(pw_evict, view, bus), after=(e3,), memory_state=view, pattern=pw_evict)
    eng.advance()

    recs = view.directional_access_records(0)
    by_key = {(r.direction, r.allocation_id, r.tensor_version): r for r in recs}
    assert by_key[("read", "slot_tbl", 0)].ranges == ((0, 128),)
    assert by_key[("read", "slot_tbl", 0)].dram_sector_bytes == 256
    assert by_key[("write", "dirty_out", 0)].writeback is True
    assert by_key[("write", "dirty_out", 0)].ranges == ((0, 128),)
    assert measure_directional_hbm_union(recs) == {0: (128, 128)}


def test_resolve_gather_cold_bw_surface_interpolation_and_guards() -> None:
    """Shared primitives/loader.py accessor interpolates sealed P01 gather_v2_cold_surface cleanly."""
    for sku in (GEN3_KDA_SKU, GEN5_DT_SKU):
        table = load_primitives(sku)
        surface = table.cell("P01_datacopy").parameters["gather_v2_cold_surface"]
        assert resolve_gather_cold_bw(table, 128, scatter=True) == surface["128B"]["random_scatter_rw_bps"]
        assert resolve_gather_cold_bw(table, 1024, scatter=False) == surface["1024B"]["sequential_rw_bps"]
        assert resolve_gather_cold_bw(table, 64, scatter=True) == surface["128B"]["random_scatter_rw_bps"]
        assert resolve_gather_cold_bw(table, 8192, scatter=True) == surface["4096B"]["random_scatter_rw_bps"]

        b512 = float(surface["512B"]["random_scatter_rw_bps"])
        b1024 = float(surface["1024B"]["random_scatter_rw_bps"])
        b576 = float(surface["576B"]["random_scatter_rw_bps"])
        mid = resolve_gather_cold_bw(table, 768, scatter=True)
        assert mid is not None
        expected = b576 + (b1024 - b576) * ((math.log2(768.0) - math.log2(576.0)) / (math.log2(1024.0) - math.log2(576.0)))
        assert math.isclose(mid, expected, rel_tol=1e-12)
        assert min(b512, b576, b1024) <= mid <= max(b512, b576, b1024)

    assert resolve_gather_cold_bw(None, 256) is None
    for bad in (0, -32, True, float("nan"), float("inf")):
        with pytest.raises(ModelingError, match="gather_cold_bw_row_bytes_invalid"):
            resolve_gather_cold_bw(None, bad)


def test_bench_matrix_cold_coverage_default_pickler_and_alltoallv_locks() -> None:
    """Lock cold_coverage_verified default False, pickle/ForkingPickler roundtrip, and all_to_all_v -> alltoallv."""
    ck = CanonicalKernelKey(
        kind="collective",
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        abi_backend="hccl_mc2",
        upstream_abi="hcclAlltoAllV",
        bench_builder="all_to_all_v",
        canonical_shapes={"tokens": 256, "hidden": 1024},
        dtypes={"x": "bf16"},
        layouts={"x": "ND"},
        capture_mode="eager",
        strides={"x": (1024, 1)},
        storage_offsets={"x": 0},
        page_geometry={"block_size": 128},
        quant_meta={"scheme": "none"},
        op_attrs={"split_style": "skew_circulant"},
        ordered_rank_placement=(0, 1),
        link_tiers=("ub_direct",),
        split_sizes=(196608, 65536),
    )
    assert isinstance(ck.canonical_shapes, MappingProxyType)
    assert ck.canonical_collective_family() == "alltoallv"
    assert normalize_collective_family("all_to_all_v") == "alltoallv"
    assert normalize_collective_family("hcclAlltoAllV") == "alltoallv"
    assert normalize_collective_family("alltoallv") == "alltoallv"
    assert normalize_collective_family("all_to_all") == "alltoall"
    assert normalize_collective_family("hcclAlltoAll") == "alltoall"
    assert resolve_fabric_collective_abi("hcclAlltoAllV") == ("all_to_all_v", "hcclAlltoAllV")

    digest = ck.digest()
    cid = ck.case_id()
    raw_sha = "a" * 64
    base_case_map = {
        "acquisition_uid": "acq-001",
        "case_id": cid,
        "canonical_key_digest": digest,
        "boundary": "device_kernel",
        "split": "heldout",
        "status": "ok",
        "qualified": True,
        "timing_mode": "eager",
        "capture_mode": "eager",
        "clock_operator": "elapsed_span",
        "residency": "cold_hbm",
        "rank": 0,
        "participating_ranks": [0, 1],
        "timed_nodes": ["n0"],
        "p50_us": 42.5,
        "p99_us": 45.0,
        "samples_count": 24,
        "observed_clock_mhz": 1650.0,
        "capture_uri": "capture://lock/001",
        "raw_sha256": raw_sha,
        "actual_executed_shape": {"tokens": 256},
        "custom_provenance": {"flush_gib": 4},
    }
    rec_default = CampaignCaseRecord.from_mapping(base_case_map)
    assert rec_default.cold_coverage_verified is False
    rec_explicit = CampaignCaseRecord.from_mapping({**base_case_map, "cold_coverage_verified": True})
    assert rec_explicit.cold_coverage_verified is True
    obs_default = BenchObservationV2(
        sample_id="s-0", acquisition_uid="acq-001", case_id=cid, canonical_key_digest=digest,
        env_fingerprint_id="env-0", run_id="run-0", split="heldout", boundary="device_kernel",
        status="ok", qualified=True, timing_mode="eager", capture_mode="eager",
        clock_operator="elapsed_span", residency="cold_hbm", rank=0, source="lock",
    )
    assert obs_default.cold_coverage_verified is False

    nom = HardwareNominalSpec(
        sku=GEN5_DT_SKU, soc_arch="A5", aic_count=32, aiv_count=64,
        hbm_capacity_bytes=128 * 1024 * MIB, l2_capacity_bytes=128 * MIB,
        ub_capacity_bytes=256 * 1024, nominal_clock_mhz=1650.0,
        cube_peaks_flops_per_s={"bf16": 1e15, "fp8_e4m3": 2e15},
        vector_peak_ops_per_s=5e13, hbm_peak_bytes_per_s=4e12,
        raw_link_peaks_bytes_per_s={"d2d_intra_node": 56e9},
    )
    assert isinstance(nom.cube_peaks_flops_per_s, MappingProxyType)

    bundle = (ck, rec_default, rec_explicit, nom)
    for proto in (pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL):
        unpickled = pickle.loads(pickle.dumps(bundle, protocol=proto))
        assert unpickled == bundle
        assert isinstance(unpickled[0].canonical_shapes, MappingProxyType)
        assert isinstance(unpickled[1].actual_executed_shape, MappingProxyType)
        assert isinstance(unpickled[3].cube_peaks_flops_per_s, MappingProxyType)
