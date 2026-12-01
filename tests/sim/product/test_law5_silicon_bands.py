# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 unit tests for the Law 5 silicon three-band verifier and coverage audit.

[Role] Verify clock pre-normalization, volatility band classification (C > B > A),
  CV noise floor and micro-op tolerance thresholds, simultaneous regime gating,
  trend/cliff inversion detection with deadband, baseline regression ratcheting,
  arm/quant parsing, greedy set-cover, capture-floor diagnostics, deferred
  hardware fault accounting, and operator coverage zombie classification.
[Invariants] Strictly in-memory Tier 0 tests using synthetic fixtures and
  ``tmp_path``; zero subprocesses, multiprocessing, sockets, sleeps, or private
  host paths.
[Timeouts & Locks] In-memory only (<1s total); no locks or device contexts.
[Side-Effect Policy] Writes only inside pytest ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import os
from pathlib import Path
from typing import Any
import sys
from types import SimpleNamespace

import pytest

from _support.axes import DUAL_DIE_SKU, GEN3_SKU, GEN5_DT_SKU

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "sim"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_law5_silicon_bands as verifier  # noqa: E402
from mindie_agent.sim import compose_case, parse_case  # noqa: E402
from mindie_agent.sim.observations.campaign_reconcile import (  # noqa: E402
    CampaignIntegrityError,
    apply_sku_observed_clock,
    nominal_spec_for_sku,
)
from mindie_agent.sim.prediction.results import OpOccurrence, StepRequest  # noqa: E402
from mindie_agent.sim.prediction.spine import default_spine  # noqa: E402
from mindie_agent.sim.schema.bench_matrix import (  # noqa: E402
    CampaignCaseRecord,
    CanonicalKernelKey,
    ReverseIndexEntry,
)
from mindie_agent.sim.schema.parallel import ParallelSpec  # noqa: E402

pytestmark = pytest.mark.tier0


def _make_sample(
    *,
    case_id: str, sku: str = DUAL_DIE_SKU, soc_arch: str = "A3", level: str = "L1",
    kind: str = "operator", family: str = "gemm", bench_builder: str = "matmul",
    upstream_abi: str = "aclnnMatmul", capture_mode: str = "eager", p50_us: float = 100.0,
    pred_us: float = 101.0, l_star_us: float = 60.0, cv_pct: float = 0.5,
    band: str = verifier.BAND_A, primary_x: int = 1024, is_dense_gemm: bool = True,
    gemm_tiles: int | None = 128, fixed_slice_key: str = "slice0",
    kv_len: int | None = None, sequences: int | None = None,
    env_fingerprint_id: str = "", timing_mode: str = "stream_saturated",
) -> verifier.ScoredSample:
    raw_ape, eff_ape = verifier.effective_ape_pct(pred_us, p50_us, band)
    return verifier.ScoredSample(
        case_id=case_id, sku=sku, soc_arch=soc_arch, level=level, kind=kind, family=family,
        bench_builder=bench_builder, upstream_abi=upstream_abi, capture_mode=capture_mode,
        p50_us=p50_us, pred_us=pred_us, l_star_us=l_star_us, cv_pct=cv_pct,
        observed_clock_mhz=1650.0, raw_ape_pct=raw_ape, effective_ape_pct=eff_ape, band=band,
        primary_x=primary_x, is_dense_gemm=is_dense_gemm, gemm_tiles=gemm_tiles, work_bytes=0.0,
        fixed_slice_key=fixed_slice_key, kv_len=kv_len, sequences=sequences,
        suspected_capture_floor=verifier.is_suspected_capture_floor(
            soc_arch, capture_mode, p50_us, env_fingerprint_id=env_fingerprint_id,
        ),
        env_fingerprint_id=env_fingerprint_id, timing_mode=timing_mode,
    )


def _make_bound_case(
    *,
    sku: str = DUAL_DIE_SKU, soc_arch: str = "A3", level: str = "L1", kind: str = "operator",
    bench_builder: str = "rms_norm", upstream_abi: str = "torch_npu.npu_rms_norm",
    capture_mode: str = "eager", p50_us: float = 20.0, shape: dict[str, object] | None = None,
    world_size: int = 1, env_fingerprint_id: str = "env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd",
    timing_mode: str = "stream_saturated", timed_nodes: tuple[dict[str, object], ...] | None = None,
    edges: tuple[tuple[str, str], ...] | None = None, clock_operator: str = "elapsed_span",
    ordered_ranks: tuple[int, ...] | None = None, link_tiers: tuple[str, ...] | None = None,
    collective_algorithm: str | None = None, split_sizes: tuple[int, ...] | None = None,
    dtypes: dict[str, str] | None = None, quant_meta: dict[str, object] | None = None,
    cold_coverage_verified: bool = True, acquisition_uid: str = "acq-test",
    family: str = "", extra_fields: dict[str, object] | None = None,
    source_file: str = "", timer: str = "event", case_bench_builder: str | None = None,
    split: str = "heldout", traced_interval_verified: bool = True, cache_status: str | None = None,
) -> verifier.BoundCampaignCase:
    abi_backend = "hccl_mc2" if kind == "collective" else "cann_aclnn"
    ranks = tuple(ordered_ranks) if ordered_ranks is not None else tuple(range(max(1, world_size)))
    ck = CanonicalKernelKey(
        kind=kind, sku=sku, soc_arch=soc_arch, abi_backend=abi_backend,
        upstream_abi=upstream_abi, bench_builder=bench_builder,
        canonical_shapes=dict(shape or {}), dtypes=dict(dtypes or {"input": "bf16"}),
        layouts={"input": "ND"}, capture_mode=capture_mode,
        quant_meta=dict(quant_meta or {}),
        ordered_rank_placement=(ranks if len(ranks) > 1 else None),
        link_tiers=link_tiers,
        collective_algorithm=collective_algorithm,
        split_sizes=split_sizes,
        timed_nodes=timed_nodes, edges=edges,
    )
    node_names = tuple(str(n["node_id"]) for n in timed_nodes) if timed_nodes else ("n0",)
    case_rec = CampaignCaseRecord(
        acquisition_uid=acquisition_uid, case_id=ck.case_id(), canonical_key_digest=ck.digest(),
        boundary="device_kernel", split=split, status="ok", qualified=True,
        timing_mode=timing_mode, capture_mode=capture_mode, clock_operator=clock_operator,
        residency="cold_hbm", rank=ranks[0], participating_ranks=ranks, timed_nodes=node_names,
        p50_us=p50_us, p99_us=p50_us, p90_us=p50_us, cv_pct=1.0, samples_count=10,
        observed_clock_mhz=1650.0, capture_uri="capture://test/trace", raw_sha256="0" * 64,
        actual_executed_shape=dict(shape or {}), upstream_abi=upstream_abi,
        abi_backend=abi_backend, bench_builder=(case_bench_builder if case_bench_builder is not None else bench_builder),
        family=family, traced_interval_verified=traced_interval_verified,
        cold_coverage_verified=cold_coverage_verified,
        cache_status=cache_status,
        extra_fields=dict(extra_fields or {}),
    )
    return verifier.BoundCampaignCase(
        case=case_rec, canonical_key=ck, level=level,
        normalized_clock_mhz=1650.0, env_fingerprint_id=env_fingerprint_id,
        source_file=source_file, timer=timer,
    )


def test_clock_normalization_and_out_of_band_segregation() -> None:
    nom = nominal_spec_for_sku(DUAL_DIE_SKU)
    ok_nom, clk_nom, reason_nom = verifier.classify_record_clock(
        {"sku": DUAL_DIE_SKU, "observed_clock_mhz": 1650.0}, nom,
    )
    assert ok_nom is True
    assert clk_nom == pytest.approx(1650.0)
    assert reason_nom == "ok"

    ok_low, clk_low, reason_low = verifier.classify_record_clock(
        {"sku": DUAL_DIE_SKU, "observed_clock_mhz": 1200.0}, nom,
    )
    assert ok_low is False
    assert clk_low == pytest.approx(1200.0)
    assert "clock_thermally_throttled" in reason_low

    ok_high, clk_high, reason_high = verifier.classify_record_clock(
        {"sku": DUAL_DIE_SKU, "observed_clock_mhz": 2000.0}, nom,
    )
    assert ok_high is False
    assert clk_high == pytest.approx(2000.0)
    assert "clock_out_of_band" in reason_high

    base_case = compose_case(
        "qwen3-32b", hardware=DUAL_DIE_SKU, tp=1, dp=1, ep=1, layers=1,
        prompt_tokens=128, output_tokens=1, concurrency=1,
    )
    scaled_case = apply_sku_observed_clock(base_case, 1500.0)
    base_die = parse_case(base_case).machine.dies[0]
    scaled_die = parse_case(scaled_case).machine.dies[0]
    base_peaks, scaled_peaks = dict(base_die.compute_peaks), dict(scaled_die.compute_peaks)
    base_rates, scaled_rates = dict(base_die.rates), dict(scaled_die.rates)
    expected_ratio = 1500.0 / 1650.0
    assert scaled_peaks["fp16"] == pytest.approx(base_peaks["fp16"] * expected_ratio, rel=1e-6)
    assert scaled_rates["mte1"] == pytest.approx(base_rates["mte1"] * expected_ratio, rel=1e-6)
    assert scaled_rates["hbm"] == pytest.approx(base_rates["hbm"], rel=1e-9)


def test_band_classification_priority_a_b_c() -> None:
    nom = nominal_spec_for_sku(DUAL_DIE_SKU)
    aic = nom.aic_count
    l2_b = float(nom.l2_capacity_bytes)

    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="matmul", family="gemm",
        p50_us=120.0, primary_x=1024, aic_count=aic, l2_capacity_bytes=l2_b,
        acquisition_work_bytes=l2_b * 3.0, shape={"m": 1024, "n": 4096, "k": 4096},
    ) == verifier.BAND_A
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="rms_norm", family="rmsnorm",
        p50_us=65.0, primary_x=1024 * 4096, aic_count=aic, l2_capacity_bytes=l2_b,
        capture_mode="eager", suspected_capture_floor=False,
    ) == verifier.BAND_A
    # Band A streaming-vector floor guard: aclgraph / suspected capture floor stays Band B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="rms_norm", family="rmsnorm",
        p50_us=285.0, primary_x=128, aic_count=aic, l2_capacity_bytes=l2_b,
        capture_mode="aclgraph", suspected_capture_floor=True,
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="rms_norm", family="rmsnorm",
        p50_us=65.0, primary_x=1024 * 4096, aic_count=aic, l2_capacity_bytes=l2_b,
        capture_mode="aclgraph", suspected_capture_floor=False,
    ) == verifier.BAND_B

    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="matmul", family="gemm",
        p50_us=45.0, primary_x=128, aic_count=aic, l2_capacity_bytes=l2_b,
        acquisition_work_bytes=l2_b * 3.0, shape={"m": 128, "n": 256, "k": 4096},
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="matmul", family="gemm",
        p50_us=95.0, primary_x=1024, aic_count=aic, l2_capacity_bytes=l2_b,
        acquisition_work_bytes=l2_b * 1.0, shape={"m": 1024, "n": 4096, "k": 4096},
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="absorbed_mla", family="mla",
        p50_us=80.0, primary_x=4096, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="chunk_gated_delta_rule", family="linear_attention",
        p50_us=80.0, primary_x=4096, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="grouped_matmul", family="grouped_moe",
        p50_us=80.0, primary_x=512, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="quant_matmul", family="gemm",
        p50_us=90.0, primary_x=1024, aic_count=aic, l2_capacity_bytes=l2_b,
        upstream_abi="aclnnWeightQuantBatchMatmulW4A8",
        dtypes={"input": "int8", "weight": "int4"},
        shape={"m": 1024, "n": 4096, "k": 4096},
    ) == verifier.BAND_B
    assert verifier.classify_band(
        level="L2", kind="subgraph", bench_builder="rms_norm", family="subgraph:attention_block",
        p50_us=250.0, primary_x=1024, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_B

    assert verifier.classify_band(
        level="L1", kind="collective", bench_builder="all_reduce", family="allreduce",
        p50_us=200.0, primary_x=1048576, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_C
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="matmul_all_reduce", family="mc2",
        p50_us=250.0, primary_x=1024, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_C
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="absorbed_mla", family="mla",
        p50_us=15.0, primary_x=512, aic_count=aic, l2_capacity_bytes=l2_b,
    ) == verifier.BAND_C
    assert verifier.classify_band(
        level="L1", kind="operator", bench_builder="matmul", family="gemm",
        p50_us=140.0, primary_x=2049, aic_count=aic, l2_capacity_bytes=l2_b,
        acquisition_work_bytes=l2_b * 3.0, shape={"m": 2049, "n": 4096, "k": 4096},
    ) == verifier.BAND_C


def test_band_thresholds_cv_floor_and_micro_atol() -> None:
    cv_samples = [_make_sample(case_id=f"cv{i}", p50_us=100.0, pred_us=102.8, cv_pct=2.0, band=verifier.BAND_A) for i in range(5)]
    res_cv = verifier.evaluate_band_slice(cv_samples, verifier.BAND_A)
    assert res_cv["med_limit_pct"] == pytest.approx(3.0) and res_cv["p90_limit_pct"] == pytest.approx(4.0) and res_cv["passed"] is True
    hard_p90 = [_make_sample(case_id=f"hp{i}", p50_us=100.0, pred_us=(104.5 if i == 4 else 101.0), cv_pct=4.0, band=verifier.BAND_A) for i in range(5)]
    res_p90 = verifier.evaluate_band_slice(hard_p90, verifier.BAND_A)
    assert res_p90["p90_limit_pct"] == pytest.approx(4.0) and res_p90["passed"] is False
    raw_micro, eff_micro = verifier.effective_ape_pct(11.4, 10.0, verifier.BAND_C)
    assert raw_micro == pytest.approx(14.0) and eff_micro == pytest.approx(0.0)
    raw_over, eff_over = verifier.effective_ape_pct(13.5, 10.0, verifier.BAND_C)
    assert raw_over == pytest.approx(35.0) and eff_over == pytest.approx(20.0)
    assert verifier.BAND_P90_LIMITS == {verifier.BAND_A: 4.0, verifier.BAND_B: 9.0, verifier.BAND_C: 18.0}


def test_simultaneous_regime_gating_blocks_large_shape_masking() -> None:
    samples = [
        _make_sample(case_id="sm1", p50_us=30.0, pred_us=36.0, band=verifier.BAND_B, primary_x=64, gemm_tiles=4),
        _make_sample(case_id="sm2", p50_us=32.0, pred_us=38.4, band=verifier.BAND_B, primary_x=128, gemm_tiles=8),
        _make_sample(case_id="lg1", p50_us=200.0, pred_us=201.5, band=verifier.BAND_A, primary_x=2048, gemm_tiles=256),
        _make_sample(case_id="lg2", p50_us=400.0, pred_us=402.0, band=verifier.BAND_A, primary_x=4096, gemm_tiles=512),
    ]
    grp = verifier.evaluate_group_samples(samples, aic_count=20)
    assert grp["regimes"][verifier.REGIME_LARGE]["passed"] is True
    assert grp["regimes"][verifier.REGIME_SMALL]["passed"] is False and grp["passed"] is False


def test_trend_and_cliff_inversion_detector_with_noise_deadband() -> None:
    rev = verifier.detect_trend_and_cliff_inversions([
        _make_sample(case_id="t0", primary_x=256, p50_us=100.0, pred_us=100.0, cv_pct=1.0),
        _make_sample(case_id="t1", primary_x=512, p50_us=120.0, pred_us=90.0, cv_pct=1.0),
    ])
    assert rev["trend_inversions"] == 1 and rev["cliff_inversions"] == 0
    clf = verifier.detect_trend_and_cliff_inversions([
        _make_sample(case_id="c0", primary_x=2048, p50_us=200.0, pred_us=200.0, cv_pct=1.0, band=verifier.BAND_A),
        _make_sample(case_id="c1", primary_x=2049, p50_us=230.0, pred_us=200.0, cv_pct=1.0, band=verifier.BAND_C),
    ])
    assert clf["cliff_inversions"] == 1
    ntie = verifier.detect_trend_and_cliff_inversions([
        _make_sample(case_id="n0", primary_x=256, p50_us=100.0, pred_us=100.0, cv_pct=4.0),
        _make_sample(case_id="n1", primary_x=512, p50_us=104.0, pred_us=98.0, cv_pct=4.0),
    ])
    assert ntie["trend_inversions"] == 0 and ntie["noise_ties"] == 1


def test_ratchet_baseline_enforces_half_percent_regression_cap() -> None:
    assert verifier.SCHEMA_VERSION == "mindie-sim.law5-silicon-bands/2"
    gkey = f"gemm|aclnnMatmul|{DUAL_DIE_SKU}"
    def _doc(passed: bool, med: float, p90: float) -> dict[str, object]:
        pt = {"case_id": "p0", "regime": verifier.REGIME_LARGE, "effective_ape_pct": med, "pred_below_l_star": False, "l_star_above_obs": False, "passed": passed}
        return {"groups": {gkey: {
            "family": "gemm", "count": 1, "case_ids": ["p0"], "point_outcomes": {"p0": pt},
            "trend_inversions": 0, "cliff_inversions": 0,
            "regimes": {verifier.REGIME_LARGE: {"passed": passed, "med_ape_pct": med, "p90_ape_pct": p90}},
        }}}
    base = _doc(True, 1.0, 2.0)
    res_ok = verifier.compare_against_ratchet_baseline(_doc(True, 1.49, 2.49), base)
    assert res_ok["passed"] is True and res_ok["regression_count"] == 0 and res_ok["checked_points"] == 1
    res_reg = verifier.compare_against_ratchet_baseline(_doc(True, 1.51, 2.0), base)
    assert res_reg["passed"] is False and any(r["reason"] == "med_ape_regression" for r in res_reg["regressions"])
    res_flip = verifier.compare_against_ratchet_baseline(_doc(False, 1.1, 4.2), base)
    assert res_flip["passed"] is False and any(r["reason"] == "pass_to_fail_flip" for r in res_flip["regressions"])

    # Legacy aggregate-only baseline without point manifest MUST fail closed (never pass with checked_points=0)
    legacy_base = {"schema": "mindie-sim.law5-silicon-bands/1", "groups": {"activation|abi|sku": {
        "family": "activation", "count": 54, "passed": False, "regimes": {},
    }}}
    curr_act = {"schema": verifier.SCHEMA_VERSION, "case_ids": ["a0"], "point_outcomes": {"a0": {"passed": True}},
        "groups": {"activation|abi|sku": {"family": "activation", "count": 1, "case_ids": ["a0"], "point_outcomes": {"a0": {"passed": True, "effective_ape_pct": 0.5}}, "passed": True, "regimes": {}}}}
    incomp = verifier.compare_against_ratchet_baseline(curr_act, legacy_base, family_filter="activation")
    assert incomp["passed"] is False and incomp["checked_points"] == 0 and incomp["reason"] == verifier.REASON_INCOMPARABLE_BASELINE_SCHEMA

    # Per-point gate + baseline key-set equality + exact-unit physics invariant
    pts_base = [_make_sample(case_id=str(i), pred_us=100.0) for i in range(11)]
    pts_bad = pts_base[:-1] + [_make_sample(case_id="10", pred_us=200.0)]
    band_bad = verifier.evaluate_band_slice(pts_bad, verifier.BAND_A)
    assert band_bad["point_breach_count"] == 1 and band_bad["passed"] is False
    grp_base = {"groups": {"matmul": verifier.evaluate_group_samples(pts_base, aic_count=24)}}
    grp_bad = {"groups": {"matmul": verifier.evaluate_group_samples(pts_bad, aic_count=24)}}
    grp_drop = {"groups": {"matmul": verifier.evaluate_group_samples(pts_base[:-1], aic_count=24)}}
    assert grp_bad["groups"]["matmul"]["passed"] is False
    assert verifier.compare_against_ratchet_baseline(grp_bad, grp_base)["passed"] is False
    assert verifier.compare_against_ratchet_baseline(grp_drop, grp_base)["passed"] is False
    near = _make_sample(case_id="near", pred_us=100.0, l_star_us=100.0000005, p50_us=110.0)
    assert verifier.evaluate_physics_invariants([near])["passed"] is False


def test_arm_id_and_quant_tag_parser_roundtrip() -> None:
    assert not hasattr(verifier, "ParsedArm")
    assert not hasattr(verifier, "QualifiedRecord")
    assert not hasattr(verifier, "CellOpRef")
    assert ({f.name for f in dataclasses.fields(verifier.BoundCampaignCase)} & (
        {f.name for f in dataclasses.fields(CampaignCaseRecord)} | {f.name for f in dataclasses.fields(CanonicalKernelKey)}
    )) == set()
    assert ({f.name for f in dataclasses.fields(verifier.BoundReverseIndexRef)} & {f.name for f in dataclasses.fields(ReverseIndexEntry)}) == set()
    a_ltp = verifier.parse_arm("local_tp8_dp16_tp4_ep64")
    assert isinstance(a_ltp.parallel, ParallelSpec)
    assert ({f.name for f in dataclasses.fields(a_ltp)} & {f.name for f in dataclasses.fields(ParallelSpec)}) == set()
    assert (a_ltp.parallel.q_proj_tp, a_ltp.parallel.o_proj_tp, a_ltp.parallel.dcp_linear_tp, a_ltp.parallel.shared_expert_tp) == (8, 8, 8, 8)
    assert (a_ltp.parallel.dp, a_ltp.parallel.tp, a_ltp.parallel.ep, a_ltp.parallel.pp, a_ltp.sp) == (16, 4, 64, 1, False)
    a_his = verifier.parse_arm("hisparse_dp2_tp8_ep16")
    assert a_his.sparse_kv_offload is True and (a_his.parallel.dp, a_his.parallel.tp, a_his.parallel.ep) == (2, 8, 16)
    a_pp = verifier.parse_arm("pp2_dp8_tp8_ep64_sp")
    assert (a_pp.parallel.pp, a_pp.parallel.dp, a_pp.parallel.tp, a_pp.parallel.ep, a_pp.sp) == (2, 8, 8, 64, True)
    a_pcp = verifier.parse_arm("pcp2_dcp2_dp4_tp4_ep32")
    assert (a_pcp.parallel.pcp, a_pcp.parallel.dcp, a_pcp.parallel.dp, a_pcp.parallel.tp, a_pcp.parallel.ep) == (2, 2, 4, 4, 32)
    assert verifier.resolve_quant_tag("native") == (None, None) and verifier.resolve_quant_tag("bf16") == ("bf16", "bf16")
    assert verifier.resolve_quant_tag("w8a8", win_mla=False) == ("w8a8_dynamic", "c8")
    assert verifier.resolve_quant_tag("w8a8", win_mla=True) == ("w8a8_dynamic", None)
    assert verifier.resolve_quant_tag("w4a8_dyn", win_mla=False) == ("w4a8_dynamic", "c8")
    assert verifier.resolve_quant_tag("w4a8_dyn", win_mla=True) == ("w4a8_dynamic", None)
    assert verifier.resolve_quant_tag("mxfp8_fp8kv") == ("mxfp8", "fp8_e4m3")
    assert verifier.resolve_quant_tag("mxfp4_fp8kv") == ("mxfp8_mxfp4", "fp8_e4m3")


def test_greedy_set_cover_minimizes_cells_without_losing_cases() -> None:
    case_to_cells = {"c1": ["cell_a", "cell_b"], "c2": ["cell_a"], "c3": ["cell_a", "cell_c"], "c4": ["cell_b", "cell_c"]}
    cell_to_cases = {"cell_a": {"c1", "c2", "c3"}, "cell_b": {"c1", "c4"}, "cell_c": {"c3", "c4"}}
    selected, assignments, unmapped, unexecuted = verifier.greedy_set_cover(case_to_cells, cell_to_cases, ["c1", "c2", "c3", "c4", "fab_1", "fab_2"])
    assert selected == ["cell_a", "cell_b"] and unmapped == ["fab_1", "fab_2"] and unexecuted == []
    assert sorted(cid for cids in assignments.values() for cid in cids) == ["c1", "c2", "c3", "c4"]
    # Capped set-cover MUST return residual mapped-but-unexecuted IDs separately from unmapped fabric IDs
    cap_sel, cap_asgn, cap_unmap, cap_unexec = verifier.greedy_set_cover({"a": ["A"], "b": ["B"]}, {"A": {"a"}, "B": {"b"}}, {"a", "b"}, max_cells=1)
    assert cap_sel == ["A"] and cap_asgn == {"A": ["a"]} and cap_unmap == [] and cap_unexec == ["b"]
    pen_cost = verifier._cell_cover_cost({"recover_ssm": True, "mtp_tokens": 5, "base_arm_id": "tp1"})
    ok_cost = verifier._cell_cover_cost({"recover_ssm": False, "mtp_tokens": 0, "base_arm_id": "tp1"})
    assert pen_cost > ok_cost
    sel_w, _, _, _ = verifier.greedy_set_cover({"c1": ["cell_a", "cell_b"]}, {"cell_a": {"c1"}, "cell_b": {"c1"}}, ["c1"], cell_costs={"cell_a": pen_cost, "cell_b": ok_cost})
    assert sel_w == ["cell_b"]


def test_capture_floor_diagnostic_and_host_slice_stratification() -> None:
    eager_s = _make_sample(
        case_id="e1", sku=DUAL_DIE_SKU, soc_arch="A3", capture_mode="eager",
        p50_us=7.2, pred_us=7.5, l_star_us=4.0, band=verifier.BAND_C, is_dense_gemm=False, gemm_tiles=None,
    )
    clean_r = _make_bound_case(capture_mode="aclgraph", p50_us=10.5, shape={"tokens": 128, "width": 128}, env_fingerprint_id="env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd", timing_mode="stream_saturated")
    floor_r = _make_bound_case(capture_mode="aclgraph", p50_us=285.0, shape={"tokens": 64, "width": 128}, env_fingerprint_id="env-ascend910_9362-cann9.3.0-2938e1c41bf5ad58", timing_mode="stream_saturated")
    eag_tm_r = _make_bound_case(capture_mode="aclgraph", p50_us=10.5, shape={"tokens": 128, "width": 128}, env_fingerprint_id="env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd", timing_mode="eager")
    k_clean, k_floor, k_eag_tm = verifier.build_fixed_slice_key(clean_r), verifier.build_fixed_slice_key(floor_r), verifier.build_fixed_slice_key(eag_tm_r)
    assert k_clean != k_floor and k_clean != k_eag_tm and '"env":' in k_clean and '"tmode":' in k_clean

    clean_s = _make_sample(
        case_id="g0", sku=DUAL_DIE_SKU, soc_arch="A3", capture_mode="aclgraph", p50_us=15.0, pred_us=14.8,
        l_star_us=4.0, band=verifier.BAND_C, primary_x=128, is_dense_gemm=False, gemm_tiles=None,
        fixed_slice_key=k_clean, env_fingerprint_id=clean_r.env_fingerprint_id,
    )
    floor_s = _make_sample(
        case_id="g1", sku=DUAL_DIE_SKU, soc_arch="A3", capture_mode="aclgraph", p50_us=285.0, pred_us=8.0,
        l_star_us=4.0, band=verifier.BAND_B, primary_x=64, is_dense_gemm=False, gemm_tiles=None,
        fixed_slice_key=k_floor, env_fingerprint_id=floor_r.env_fingerprint_id,
    )
    assert floor_s.suspected_capture_floor is True and clean_s.suspected_capture_floor is False
    assert verifier.detect_trend_and_cliff_inversions([floor_s, clean_s])["trend_inversions"] == 0
    diag = verifier.compute_capture_floor_diagnostics([eager_s, clean_s, floor_s])
    assert diag["suspected_capture_floor_count"] == 1 and diag["all"]["count"] == 3
    assert diag["eager_only"]["count"] == 1 and diag["aclgraph_only"]["count"] == 2
    assert diag[verifier.A3_ACLGRAPH_COHORT_CLEAN]["count"] == 1
    assert diag[verifier.A3_ACLGRAPH_COHORT_FLOORED]["count"] == 1
    assert verifier.classify_a3_aclgraph_env_cohort("A3", "aclgraph", "env-a3-53cd526bf99e3ccd") == "unknown"
    assert verifier.classify_a3_aclgraph_env_cohort("A3", "aclgraph", "env-0123456789abcdef") == "unknown"


def test_deferred_hardware_fault_accounting_preserved(tmp_path: Path) -> None:
    a3_dir, a5_dir = tmp_path / "a3", tmp_path / "a5"
    a3_dir.mkdir()
    a5_dir.mkdir()
    (a3_dir / "a3_s1_physics_only_deferred.json").write_text(json.dumps({"sku": GEN3_SKU, "soc_arch": "A3", "total_deferred": 4931, "by_world_size": {"32": 3098, "64": 1833}}), encoding="utf-8")
    (a5_dir / "a5_s1_physics_only_deferred.json").write_text(json.dumps({"sku": GEN5_DT_SKU, "soc_arch": "A5", "total_deferred": 35349, "by_source": {"s1_physics_only": 30131, "world_08_local_tp": 5070}}), encoding="utf-8")
    (a5_dir / "a5_s1_nl1_ub_zaxis_down_deferred.json").write_text(json.dumps({
        "sku": GEN5_DT_SKU, "soc_arch": "A5", "status": "blocked_hw_fabric", "reason": "a5_standalone_ub_netlayer1_zaxis_down",
        "total_blocked": 2835, "by_kind": {"collective": 1098, "subgraph": 1737}, "by_world_size": {"w2": 838, "w4": 1997}, "case_ids": ["k2-fab-1", "k2-fab-2"],
    }), encoding="utf-8")
    summary = verifier.load_deferred_accounting(tmp_path, ("a3", "a5"))
    assert summary["physics_only_deferred_total"] == 4931 + 35349 and summary["blocked_hw_fabric_total"] == 2835
    hw_entry = next(f for f in summary["files"] if f["status"] == "blocked_hw_fabric")
    assert hw_entry["reason"] == "a5_standalone_ub_netlayer1_zaxis_down" and hw_entry["by_kind"] == {"collective": 1098, "subgraph": 1737}


def test_operator_coverage_full_graph_and_program_impl(tmp_path: Path) -> None:
    assert not hasattr(verifier, "_add_dynamic_implementation_edges")
    assert not hasattr(verifier, "_expand_transitive_hits")
    mods = [
        "mindie_agent/sim/prediction/operators/matrix/dense_gemm.py",
        "mindie_agent/sim/prediction/operators/sparse_indexer/arch22.py",
        "mindie_agent/sim/prediction/operators/sparse_indexer/arch35.py",
        "mindie_agent/sim/prediction/operators/mla/dead_orphan.py",
    ]
    cov = verifier.build_operator_coverage_table(mods, {mods[0], mods[1], mods[2]}, {mods[0]: 12}, {mods[1]: 5})
    assert (cov["total_modules"], cov["static_reachable_count"], cov["active_count"], cov["zombie_candidate_count"]) == (4, 3, 2, 2)
    by_mod = {row["module"]: row for row in cov["modules"]}
    assert by_mod[mods[1]]["silicon_hits"] == 5 and by_mod[mods[2]]["silicon_hits"] == 0
    assert by_mod[mods[2]]["static_reachable"] is True and by_mod[mods[2]]["observed_execution"] is False

    files = {
        "mindie_agent/sim/prediction/operators/diffusion/__init__.py": "D = 1\n",
    }
    for rel, txt in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    assert verifier._resolve_module_rel_path(tmp_path, 'mindie_agent.sim.prediction.operators.diffusion') == "mindie_agent/sim/prediction/operators/diffusion/__init__.py"
    row = SimpleNamespace(implementation="aclnnGroupedMatmulV4", op_spec=SimpleNamespace(metadata=(("program_execution", {"implementation": "ascendc_grouped_nd_bf16"}),)))
    assert verifier._extract_program_implementation(row) == "ascendc_grouped_nd_bf16"
    prep = SimpleNamespace(
        operators=(SimpleNamespace(op=SimpleNamespace(family="attention", recipe="fia", metadata=()), implementation="impl_x"),),
        graph=SimpleNamespace(executable=()),
        stack_lowering_plan=SimpleNamespace(recipe_bindings={"unused_key": "impl_unused"}),
    )
    hits: verifier.Counter[str] = verifier.Counter()
    diag_hits: verifier.Counter[str] = verifier.Counter()
    verifier._record_prepared_step_hits(
        prep,
        hits,
        {"impl_x": "mindie_agent/sim/prediction/operators/attention/fia_leaf.py", "impl_unused": "mindie_agent/sim/prediction/operators/sparse_indexer/arch35.py"},
        {},
        {},
        entered_modules=("mindie_agent/sim/prediction/operators/attention/fia_entered.py",),
        diagnostic_hits=diag_hits,
    )
    assert hits["mindie_agent/sim/prediction/operators/attention/fia_leaf.py"] == 0
    assert diag_hits["mindie_agent/sim/prediction/operators/attention/fia_leaf.py"] == 1
    assert hits["mindie_agent/sim/prediction/operators/attention/fia_entered.py"] == 1
    assert hits["mindie_agent/sim/prediction/operators/sparse_indexer/arch35.py"] == 0

    # Legal MoE probe plans exact (dp=4, tp=2, ep=8, layers=4) natively; illegal (dp=1, tp=2, ep=8) fails without (1,1) retry
    probes = verifier._build_catalog_lowering_probes(["deepseek-v3"], [DUAL_DIE_SKU])
    moe_probe = next(x for x in probes if x[3] == "w8a8_dynamic" and x[4] > 1)
    lowered = verifier._lower_single_catalog_probe(default_spine(), moe_probe)
    assert lowered is not None
    prep_moe, _ = lowered
    par = prep_moe.case.runtime.parallel
    assert (par.ep, par.tp, par.dp, prep_moe.case.model.layers) == (8, 2, 4, 4)
    bad_probe = ("deepseek-v3", DUAL_DIE_SKU, "decode", "w8a8_dynamic", 8, 2, 0, "full", 0, 1, 1, 2)
    assert verifier._lower_single_catalog_probe(default_spine(), bad_probe) is None
    bad_hits, bad_failed = verifier._worker_catalog_lowering_chunk(([bad_probe], {}, {}, {}, REPO_ROOT))
    assert not bad_hits and len(bad_failed) == 1 and "dp=1|tp=2|ep=8|pp=1|layers=2" in bad_failed[0]
    cov_fail = verifier.build_operator_coverage_table(mods[:1], {mods[0]}, {mods[0]: 1}, {}, failed_probes=bad_failed)
    assert cov_fail["passed"] is False and cov_fail["failed_probe_count"] == 1


def test_resolve_cell_step_params_block128_prefix_and_chunked_prefill() -> None:
    dec = verifier.resolve_cell_step_params({"phase": "decode", "seq_len": 2048, "concurrency": 512, "tokens": 4096, "prefix_ratio": 0.0})
    assert (dec.per_seq_tokens, dec.output_tokens, dec.step_context) == (8, 8, 2048)
    chunk = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 32768, "concurrency": 1, "tokens": 2048, "prefix_ratio": 0.0})
    assert (chunk.per_seq_tokens, chunk.step_context, chunk.per_seq_tokens + chunk.step_context) == (2048, 30720, 32768)
    pref = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 8192, "concurrency": 16, "tokens": 13104, "prefix_ratio": 0.9})
    assert (pref.per_seq_tokens, pref.total_tokens, pref.prefix_tokens, pref.step_context) == (896, 14336, 7296, 7296)
    pref32 = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 32768, "concurrency": 4, "tokens": 8192, "prefix_ratio": 0.9})
    assert (pref32.per_seq_tokens, pref32.step_context, pref32.per_seq_tokens + pref32.step_context) == (2048, 30720, 32768)


def test_benchmark_contract_mismatch_segregation_and_error_kind_accounting() -> None:
    dec_sp = verifier.resolve_cell_step_params({"phase": "decode", "seq_len": 2048, "concurrency": 16, "tokens": 16, "prefix_ratio": 0.0})
    pref_sp = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 2048, "concurrency": 1, "tokens": 2048, "prefix_ratio": 0.0})
    def _row(fam: str, impl: str, lsh: tuple[int, ...], meta: dict[str, object] | None = None) -> SimpleNamespace:
        return SimpleNamespace(family=fam, implementation=impl, op_spec=SimpleNamespace(local_shape=lsh, metadata=tuple((meta or {}).items())))

    checks = [
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="grouped_matmul", upstream_abi="cann_ops_transformer.ops.mega_moe", shape={"m": 256, "n": 5120, "k": 1}), _row("routing", "torch_npu.npu_moe_finalize_routing", (256, 5120)), dec_sp),
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="fused_recurrent_kda", upstream_abi="aclnnRecurrentKda", shape={"tokens": 2, "heads": 8}), _row("recurrent_scan", "fla_npu_stable::npu_chunk_kda_fwd", (2, 32, 128, 128)), pref_sp),
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="grouped_matmul", upstream_abi="cann_ops_transformer.ops.mega_moe", shape={"m": 4096, "n": 5120, "k": 1}, world_size=1), _row("grouped_moe", "cann_ops_transformer.ops.mega_moe", (4096, 5120, 2048), {"comm_group_size": 4}), dec_sp),
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="lightning_indexer", upstream_abi="aclnnLightningIndexerV2", shape={"sequences": 229376, "q_len": 1, "seq_len": 1}), _row("indexer", "aclnnLightningIndexerV2", (229376, 4, 128)), dec_sp),
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="lightning_indexer", upstream_abi="aclnnMsaIndexScore", shape={"sequences": 16, "q_len": 16420, "seq_len": 16420}), _row("indexer", "aclnnMsaIndexScore", (262720, 4, 128)), dec_sp),
        verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", shape={"m": 1, "n": 4096, "k": 1024}), _row("gemm", "aclnnQuantMatmulV5", (1, 6144, 1024)), dec_sp),
    ]
    reasons = [c[0] for c in checks if c is not None]
    assert reasons == [
        verifier.MISMATCH_ABI, verifier.MISMATCH_ABI, verifier.MISMATCH_DUMMY_K1_MEGA_MOE,
        verifier.MISMATCH_POOLED_INDEXER, verifier.MISMATCH_POOLED_INDEXER, verifier.MISMATCH_SHAPE,
    ]
    assert not hasattr(verifier, "MISMATCH_HEAD_COUNT")
    assert verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", shape={"tokens": 7168, "width": 128}), _row("rmsnorm", "torch_npu.npu_rms_norm", (7168, 64, 128)), pref_sp) is None
    assert verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="rotary_embedding", upstream_abi="torch_npu.npu_rotary_mul", shape={"tokens": 7168, "heads": 1, "width": 128}), _row("rotary", "torch_npu.npu_rotary_mul", (7168, 36, 128)), pref_sp) is None
    assert verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="recurrent_gated_delta_rule", upstream_abi="aclnnRecurrentGatedDeltaRule", shape={"tokens": 256, "heads": 8}), _row("recurrent_vector", "aclnnRecurrentGatedDeltaRule", (256, 32, 128, 128), {"heads": 32}), dec_sp) is None
    assert verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="lightning_indexer", upstream_abi="aclnnLightningIndexer", shape={"sequences": 1, "q_len": 2048, "seq_len": 2048}), _row("indexer", "aclnnLightningIndexer", (2048, 32, 128)), pref_sp) is None
    assert verifier.detect_benchmark_contract_mismatch(_make_bound_case(bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", shape={"tokens": 32768, "width": 10240}), _row("rmsnorm", "torch_npu.npu_rms_norm", (32768, 10240)), pref_sp) is None

    acct = verifier.summarize_benchmark_contract_mismatches([{"reason": r} for r in reasons])
    assert acct["total"] == 6 and acct["by_reason"][verifier.MISMATCH_ABI] == 2 and acct["by_reason"][verifier.MISMATCH_POOLED_INDEXER] == 2
    err_kinds = verifier.summarize_eval_errors_by_kind([
        "recover_ssm_topology_ineligible:cf-1:msg", "recover_ssm_topology_ineligible:cf-2:msg",
        "cell_timeout_exceeded:cf-3:120s", "unmatched_op_id:cf-4:select_hidden:k2-1", "cell_eval_error:cf-5:ValueError:bad",
    ])
    assert err_kinds == {"cell_eval_error:ValueError": 1, "cell_timeout_exceeded": 1, "recover_ssm_topology_ineligible": 2, "unmatched_op_id": 1}


def test_replay_l2_embed_logits_block_and_cell_l1_loader(tmp_path: Path) -> None:
    ops = [
        SimpleNamespace(op_id="embedding", family="embedding", layer=None, model_scope="target", submodule="embed", link_bytes=0.0, dur_us=1.0, l_star_lean_us=0.5, op_spec=None, occurrence=OpOccurrence(0, 0, 0, "embedding"), predecessors=()),
        SimpleNamespace(op_id="embedding_allreduce", family="allreduce", layer=None, model_scope="target", submodule="embed", link_bytes=4096.0, dur_us=30.0, l_star_lean_us=1.0, op_spec=None, occurrence=OpOccurrence(0, 0, 0, "embedding_allreduce"), predecessors=()),
        SimpleNamespace(op_id="sp_shard", family="pad", layer=None, model_scope="target", submodule="embed", link_bytes=0.0, dur_us=2.0, l_star_lean_us=0.2, op_spec=None, occurrence=OpOccurrence(0, 0, 0, "sp_shard"), predecessors=()),
        SimpleNamespace(op_id="logits", family="logits", layer=None, model_scope="target", submodule="logits", link_bytes=0.0, dur_us=10.0, l_star_lean_us=4.0, op_spec=None, occurrence=OpOccurrence(0, 0, 0, "logits"), predecessors=()),
        SimpleNamespace(op_id="logits_gather", family="allgather", layer=None, model_scope="target", submodule="logits", link_bytes=8192.0, dur_us=31.0, l_star_lean_us=1.5, op_spec=None, occurrence=OpOccurrence(0, 0, 0, "logits_gather"), predecessors=()),
    ]
    rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", level="L2", kind="subgraph", bench_builder="vocab_embedding", upstream_abi="subgraph", p50_us=12.0,
        timed_nodes=({"node_id": "n0", "builder": "vocab_embedding"}, {"node_id": "n1", "builder": "matmul"}), edges=(("n0", "n1"),))
    ref = verifier.BoundReverseIndexRef(ReverseIndexEntry("cf-emb", "decode", "target", 0, 0, 0, "subgraph:m__embed_logits_block", model_id="m", sku=GEN5_DT_SKU, phase="decode", seq_len=128, concurrency=1), rec.case.case_id, "L2", block_stage="embed_logits_block", motif="m__embed_logits_block")
    assert verifier._replay_l2_subgraph(rec, ref, verifier._index_ops_by_id(ops), ops, ()) == pytest.approx((11.0, 4.5))
    partial_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", level="L2", kind="subgraph", bench_builder="matmul", upstream_abi="subgraph", p50_us=12.0,
        timed_nodes=({"node_id": "gemm", "builder": "matmul"}, {"node_id": "norm", "builder": "rmsnorm"}), edges=(("gemm", "norm"),))
    assert verifier._replay_l2_subgraph(partial_rec, dataclasses.replace(ref, case_id=partial_rec.case.case_id), {"logits": [ops[3]]}, [ops[3]], ()) is None

    # Transitive Spine DAG causality: real causal chain qkv -> q_norm -> rope cannot drop dependency edge
    parsed_live = parse_case(compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, graph_capture_mode="none"))
    bundle_live = verifier._eval_case_bundle_fast(parsed_live, StepRequest(phase="decode", tokens=1, context=128, sequences=1))
    qkv_r, qn_r, rope_r = [next(r for r in bundle_live.operators if r.op_id == "s0.l0." + n) for n in ("qkv", "q_norm", "rope")]
    assert qkv_r.occurrence in qn_r.predecessors and qn_r.occurrence in rope_r.predecessors
    ns_direct = ({"node_id": "a", "op_id": qkv_r.op_id, "builder": "quant_matmul"}, {"node_id": "z", "op_id": qn_r.op_id, "builder": "rms_norm"})
    rec_drop = _make_bound_case(sku=DUAL_DIE_SKU, soc_arch="A3", level="L2", kind="subgraph", bench_builder="quant_matmul", upstream_abi="subgraph", p50_us=110.0, timed_nodes=ns_direct, edges=())
    ref_live = verifier.BoundReverseIndexRef(ReverseIndexEntry("c", "decode", "target", 0, 0, 0, "subgraph:attention_block", model_id="qwen3-32b", sku=DUAL_DIE_SKU, phase="decode", seq_len=128, concurrency=1), rec_drop.case.case_id, "L2", block_stage="attention_block")
    assert verifier._replay_l2_subgraph(rec_drop, ref_live, {}, bundle_live.operators, []) is None
    # Intervening untimed q_norm: qkv -> (q_norm) -> rope with edges=() MUST also reject; with ("a","z") replays serial sum
    ns_trans = ({"node_id": "a", "op_id": qkv_r.op_id, "builder": "quant_matmul"}, {"node_id": "z", "op_id": rope_r.op_id, "builder": "rotary_embedding"})
    rec_t_drop = _make_bound_case(sku=DUAL_DIE_SKU, soc_arch="A3", level="L2", kind="subgraph", bench_builder="quant_matmul", upstream_abi="subgraph", p50_us=110.0, timed_nodes=ns_trans, edges=())
    assert verifier._replay_l2_subgraph(rec_t_drop, dataclasses.replace(ref_live, case_id=rec_t_drop.case.case_id), {}, bundle_live.operators, []) is None
    rec_t_ok = _make_bound_case(sku=DUAL_DIE_SKU, soc_arch="A3", level="L2", kind="subgraph", bench_builder="quant_matmul", upstream_abi="subgraph", p50_us=110.0, timed_nodes=ns_trans, edges=(("a", "z"),))
    out_t = verifier._replay_l2_subgraph(rec_t_ok, dataclasses.replace(ref_live, case_id=rec_t_ok.case.case_id), {}, bundle_live.operators, [])
    assert out_t is not None and out_t[0] == pytest.approx(qkv_r.dur_us + rope_r.dur_us)

    # Reverse index preserves distinct (replica, rank) occurrence keys and resolves live rows by OpOccurrence
    cid = "k2-" + "1" * 16
    occ_entries = [ReverseIndexEntry("c", "decode", "target", 0, i, i, "proj") for i in (0, 1)]
    r_fd, w_fd = os.pipe()
    with os.fdopen(w_fd, "wb") as fh:
        fh.write(gzip.compress("\n".join(json.dumps(dict(e.to_dict(), case_id=cid, level="L1")) for e in occ_entries).encode()))
    with os.fdopen(r_fd, "rb") as fh:
        refs_by_c, _, l1_by_cell = verifier._load_single_reverse_index(("a3", Path(f"/dev/fd/{fh.fileno()}"), {cid}))
    assert len(refs_by_c[cid]) == 2 and len(l1_by_cell["c"]) == 2
    live_proj = [SimpleNamespace(op_id="proj", layer=0, model_scope="target", occurrence=OpOccurrence(i, 0, i, "proj")) for i in (0, 1)]
    assert verifier._resolve_l1_op_row(l1_by_cell["c"][1], verifier._index_ops_by_id(live_proj)) is live_proj[1]

    # Fused native V1 indexer lookup resolves stale *.index_scores ref to *.index_lightning
    idx_row = SimpleNamespace(op_id="s0.l3.index_lightning", family="indexer", layer=3, model_scope="target", implementation="aclnnLightningIndexer",
        occurrence=OpOccurrence(0, 0, 0, "s0.l3.index_lightning"),
        op_spec=SimpleNamespace(metadata=(("fused_members", ("index_scores", "index_topk")), ("native_kind", "aclnnLightningIndexer"))))
    idx_ref = verifier.BoundReverseIndexRef(ReverseIndexEntry("cf-idx", "decode", "target", 3, 0, 0, "s0.l3.index_scores", model_id="m", sku=GEN5_DT_SKU, phase="decode", seq_len=2048, concurrency=4), "k2-idx", "L1", block_stage="attention_block", bench_builder="lightning_indexer")
    assert verifier._resolve_l1_op_row(idx_ref, {"s0.l3.index_lightning": [idx_row]}) is idx_row
    rev_path = tmp_path / "reverse_index_a5.jsonl.gz"
    lines = [
        {"case_id": "k2-l1-a", "cell_id": "cf-emb", "op_id": "embedding", "level": "L1", "block_stage": "embed_logits_block", "native_layer": 0},
        {"case_id": "k2-l1-b", "cell_id": "cf-emb", "op_id": "logits", "level": "L1", "block_stage": "embed_logits_block", "native_layer": 0},
        {"case_id": "k2-l2-emb", "cell_id": "cf-emb", "op_id": "subgraph:m__embed_logits_block", "level": "L2", "block_stage": "embed_logits_block", "native_layer": 0},
        {"case_id": "k2-l1-other", "cell_id": "cf-other", "op_id": "embedding", "level": "L1", "block_stage": "embed_logits_block", "native_layer": 0},
    ]
    with gzip.open(rev_path, "wt", encoding="utf-8") as fh:
        for doc in lines:
            fh.write(json.dumps(doc, separators=(",", ":")) + "\n")
    l1_map = verifier.load_cell_l1_refs_for_cells(tmp_path, ("a5",), {"cf-emb"}, workers=1)
    assert [r.entry.op_id for r in l1_map["cf-emb"]] == ["embedding", "logits"] and "cf-other" not in l1_map
    chunks = verifier._partition_catalog_pairs([(f"m{i}", "a5") for i in range(7)], workers=3)
    assert [len(c) for c in chunks] == [3, 2, 2] and sorted(p for c in chunks for p in c) == [(f"m{i}", "a5") for i in range(7)]


def test_frozen_grid_invariance_and_acquisition_negative_gates(tmp_path: Path) -> None:
    import hashlib

    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    gemm_rec = _make_bound_case(
        bench_builder="matmul", upstream_abi="aclnnMatmul", p50_us=115.0,
        shape={"m": 1024, "n": 4096, "k": 4096},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
    )
    # Negative fixture (1): two candidates with different predicted HBM bytes get identical frozen band & limit
    frozen_a = verifier.freeze_evaluation_grid({gemm_rec.case.case_id: gemm_rec}, {DUAL_DIE_SKU: nom_a3})
    frozen_b = verifier.freeze_evaluation_grid({gemm_rec.case.case_id: gemm_rec}, {DUAL_DIE_SKU: nom_a3})
    fa, fb = frozen_a[gemm_rec.case.case_id], frozen_b[gemm_rec.case.case_id]
    cand_small_hbm = _make_sample(
        case_id=gemm_rec.case.case_id, p50_us=115.0, pred_us=115.5, l_star_us=60.0, band=fa.band,
    )
    cand_large_hbm = _make_sample(
        case_id=gemm_rec.case.case_id, p50_us=115.0, pred_us=116.0, l_star_us=60.0, band=fb.band,
    )
    cand_small_hbm.work_bytes = 1.0 * (1 << 20)
    cand_large_hbm.work_bytes = 512.0 * (1 << 20)
    assert (fa.band, fa.point_limit, fa.regime) == (fb.band, fb.point_limit, fb.regime)
    assert cand_small_hbm.band == cand_large_hbm.band == verifier.BAND_A
    # Also confirm an acquisition shape inside [0.5, 1.5] * L2 freezes to Band B identically regardless of candidate bytes
    gemm_l2_rec = _make_bound_case(
        bench_builder="matmul", upstream_abi="aclnnMatmul", p50_us=140.0,
        shape={"m": 2048, "n": 8192, "k": 4096},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
    )
    f_l2 = verifier.freeze_evaluation_grid({gemm_l2_rec.case.case_id: gemm_l2_rec}, {DUAL_DIE_SKU: nom_a3})[gemm_l2_rec.case.case_id]
    assert f_l2.band == verifier.BAND_B and f_l2.point_limit == pytest.approx(verifier.BAND_B_P90_PCT)

    # Negative fixture (2): missing acquisition fails closed
    with pytest.raises(CampaignIntegrityError, match="missing_acquisition"):
        verifier.freeze_evaluation_grid(
            {gemm_rec.case.case_id: gemm_rec},
            {DUAL_DIE_SKU: nom_a3},
            planned_case_ids=[gemm_rec.case.case_id, "k2-missing-acq"],
        )

    # Negative fixture (3): cache alias pointing to wrong source fails closed
    alias_rec = _make_bound_case(
        bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", p50_us=30.0,
        shape={"tokens": 256, "width": 4096}, acquisition_uid="acq-alias-1",
        cache_status="hit", extra_fields={"cache_alias_source_uid": "acq-wrong-src"},
    )
    wrong_sources = {
        "acq-wrong-src": {
            "case_id": "k2-different-case-id",
            "canonical_key_digest": "f" * 64,
            "raw_sha256": "1" * 64,
        },
    }
    with pytest.raises(CampaignIntegrityError, match="cache_alias_source_case_id_mismatch"):
        verifier.resolve_and_verify_cache_aliases([alias_rec], wrong_sources)

    # Negative fixture (4): duplicate case_id in store fails closed
    dup_dir = tmp_path / "dup_store" / "a3"
    dup_dir.mkdir(parents=True)
    rec_json = dict(gemm_rec.case.to_dict(), canonical_key=gemm_rec.canonical_key.to_canonical_dict())
    (dup_dir / "s0_l1_results.jsonl").write_text(
        json.dumps(rec_json) + "\n" + json.dumps(rec_json) + "\n", encoding="utf-8",
    )
    with pytest.raises(CampaignIntegrityError, match="duplicate_case_id"):
        verifier.load_campaign_records(tmp_path / "dup_store", ("a3",), {DUAL_DIE_SKU: nom_a3})

    # Negative fixture (5): mismatched builder fails closed (case vs key AND live row family)
    bad_builder_rec = _make_bound_case(
        bench_builder="rms_norm", case_bench_builder="matmul",
        upstream_abi="torch_npu.npu_rms_norm", shape={"tokens": 128, "width": 4096},
    )
    with pytest.raises(CampaignIntegrityError, match="mismatched_builder"):
        verifier.validate_acquisition_records({bad_builder_rec.case.case_id: bad_builder_rec})
    sp = verifier.resolve_cell_step_params({"phase": "decode", "seq_len": 128, "concurrency": 1, "tokens": 1, "prefix_ratio": 0.0})
    row_wrong_fam = SimpleNamespace(family="attention", implementation="aclnnFusedInferAttentionScore", op_spec=SimpleNamespace(local_shape=(1, 4096), metadata=()))
    bm_hit = verifier.detect_benchmark_contract_mismatch(gemm_rec, row_wrong_fam, sp)
    assert bm_hit is not None and bm_hit[0] == verifier.MISMATCH_BUILDER

    # Negative fixture (7): recursive predicted_* poison fails closed across dicts, lists, and supplemental msprof
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.assert_no_predicted_shortcut_keys({"outer": {"nested": [{"predicted_latency_us": 1.0}]}})
    poison_supp = tmp_path / "poison_msprof.jsonl"
    poison_supp.write_text(json.dumps({"case_id": gemm_rec.case.case_id, "meta": {"predicted_us": 5.0}}) + "\n", encoding="utf-8")
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.load_sealed_msprof_supplement(poison_supp, expected_sha256=hashlib.sha256(poison_supp.read_bytes()).hexdigest())

    # Negative fixture (8): single over-limit point fails band and group gate
    clean_9 = [_make_sample(case_id=f"ok-{i}", p50_us=100.0, pred_us=100.5, l_star_us=50.0, band=verifier.BAND_A) for i in range(9)]
    over_1 = _make_sample(case_id="over-9", p50_us=100.0, pred_us=105.0, l_star_us=50.0, band=verifier.BAND_A)
    band_out = verifier.evaluate_band_slice(clean_9 + [over_1], verifier.BAND_A)
    grp_out = verifier.evaluate_group_samples(clean_9 + [over_1], aic_count=nom_a3.aic_count)
    assert band_out["point_breach_count"] == 1 and band_out["passed"] is False and grp_out["passed"] is False


def test_communicator_permutation_allgather_and_alltoallv_split_decoding() -> None:
    from mindie_agent.sim.prediction.collectives.band_plan import api_bytes_from_link_volume

    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    # Exact AllGather (W-1)*B_in and AllToAll (W-1)/W*B_api wire/API byte contracts
    b_in = float(4 << 20)
    ag_wire = verifier.fabric_wire_bytes_from_api("allgather", 8, b_in)
    assert ag_wire == pytest.approx(7.0 * b_in)
    assert verifier.fabric_api_bytes_per_rank("allgather", 8, b_in) == pytest.approx(b_in)
    assert api_bytes_from_link_volume("allgather", 8, ag_wire) == pytest.approx(b_in)
    a2a_wire = verifier.fabric_wire_bytes_from_api("alltoall", 8, b_in)
    assert a2a_wire == pytest.approx(b_in * 7.0 / 8.0)

    # Negative fixture (6): permuted communicator (2, 0, 3, 1) vs (0, 1, 2, 3) preserves exact ordered ranks
    rec_ord = _make_bound_case(
        kind="collective", bench_builder="all_to_all", upstream_abi="HcclAlltoAll", p50_us=80.0,
        shape={"bytes": 1 << 20, "group_size": 4}, ordered_ranks=(0, 1, 2, 3),
        collective_algorithm="direct",
    )
    rec_perm = _make_bound_case(
        kind="collective", bench_builder="all_to_all", upstream_abi="HcclAlltoAll", p50_us=80.0,
        shape={"bytes": 1 << 20, "group_size": 4}, ordered_ranks=(2, 0, 3, 1),
        collective_algorithm="direct",
    )
    rows_pair, errs_pair = verifier.evaluate_fabric_collectives([rec_ord, rec_perm], {DUAL_DIE_SKU: nom_a3})
    assert errs_pair == [] and len(rows_pair) == 2
    assert rows_pair[0].p50_us == pytest.approx(80.0) and rows_pair[1].p50_us == pytest.approx(80.0)
    assert verifier.build_fixed_slice_key(rec_ord) != verifier.build_fixed_slice_key(rec_perm)

    # AllToAllV: ordered communicator split_sizes + dtype + split_style -> off-diagonal peer_traffic; missing splits fail closed
    a2av_ok = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV", p50_us=95.0,
        shape={"group_size": 4, "split_style": "skew_circulant", "dtype": "bf16"},
        dtypes={"input": "bf16"}, ordered_ranks=(2, 0, 3, 1),
        split_sizes=(64, 256, 512, 1024),
    )
    peer_d, local_b, offdiag, avg_w, max_s, _ = verifier.decode_alltoallv_peer_traffic(a2av_ok, (2, 0, 3, 1))
    assert peer_d["kind"] == "matrix" and all(offdiag[i][i] == 0 for i in range(4))
    assert local_b == (128, 128, 128, 128) and avg_w > 0.0 and max_s > 0.0
    a2av_rows, a2av_errs = verifier.evaluate_fabric_collectives([a2av_ok], {DUAL_DIE_SKU: nom_a3})
    assert a2av_errs == [] and len(a2av_rows) == 1 and a2av_rows[0].family == "alltoallv"
    assert a2av_rows[0].pred_us >= a2av_rows[0].l_star_us > 0.0

    a2av_missing_splits = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV", p50_us=95.0,
        shape={"bytes": 1 << 20, "group_size": 4}, ordered_ranks=(0, 1, 2, 3),
    )
    miss_rows, miss_errs = verifier.evaluate_fabric_collectives([a2av_missing_splits], {DUAL_DIE_SKU: nom_a3})
    assert miss_rows == [] and len(miss_errs) == 1 and "alltoallv_split_sizes_required" in miss_errs[0]


def test_l2_engine_contention_clock_operators_and_dense_gemm_shape_matching() -> None:
    # Negative fixture (10): 2 x 6 us exclusive engine = 12 us vs separate engines/streams = 6 us
    excl_nodes = [
        {"node_id": "n0", "dur_us": 6.0, "engine": "aic"},
        {"node_id": "n1", "dur_us": 6.0, "engine": "aic"},
    ]
    sep_nodes = [
        {"node_id": "n0", "dur_us": 6.0, "engine": "aic"},
        {"node_id": "n1", "dur_us": 6.0, "engine": "aiv"},
    ]
    excl_span, _ = verifier.replay_l2_engine_schedule(excl_nodes, (), clock_operator="elapsed_span")
    excl_union, _ = verifier.replay_l2_engine_schedule(excl_nodes, (), clock_operator="busy_union")
    sep_span, _ = verifier.replay_l2_engine_schedule(sep_nodes, (), clock_operator="elapsed_span")
    sep_union, _ = verifier.replay_l2_engine_schedule(sep_nodes, (), clock_operator="busy_union")
    assert excl_span == pytest.approx(12.0) and excl_union == pytest.approx(12.0)
    assert sep_span == pytest.approx(6.0) and sep_union == pytest.approx(6.0)

    # Disjoint gapped intervals distinguish elapsed_span (16 us) vs busy_union (12 us)
    gapped_nodes = [
        {"node_id": "g0", "dur_us": 6.0, "engine": "aic", "release_us": 0.0},
        {"node_id": "g1", "dur_us": 6.0, "engine": "aiv", "release_us": 10.0},
    ]
    assert verifier.replay_l2_engine_schedule(gapped_nodes, (), clock_operator="elapsed_span")[0] == pytest.approx(16.0)
    assert verifier.replay_l2_engine_schedule(gapped_nodes, (), clock_operator="busy_union")[0] == pytest.approx(12.0)

    # Real cold-entry Execution L2 graph replay on parsed case
    parsed_live = parse_case(compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, graph_capture_mode="none"))
    bundle_live = verifier._eval_case_bundle_fast(parsed_live, StepRequest(phase="decode", tokens=1, context=128, sequences=1))
    qkv_r = next(r for r in bundle_live.operators if r.op_id == "s0.l0.qkv")
    qn_r = next(r for r in bundle_live.operators if r.op_id == "s0.l0.q_norm")
    span_exec, _ = verifier.replay_l2_execution_graph(
        parsed_live, ["a", "b"], [("a", "b")], {"a": qkv_r.op_spec, "b": qn_r.op_spec}, clock_operator="elapsed_span",
    )
    assert span_exec > 0.0

    # Exact (m, n, k) dense GEMM check rejects M=2 against live (1, 10240, 5120)
    live_gemm = SimpleNamespace(
        op_id="s0.l0.qkv", family="qkv_projection", implementation="aclnnMatmul",
        op_spec=SimpleNamespace(local_shape=(1, 10240, 5120), metadata=()),
    )
    bad_m_node = {"node_id": "n0", "builder": "matmul", "shape": {"m": 2, "n": 10240, "k": 5120}}
    good_m_node = {"node_id": "n0", "builder": "matmul", "shape": {"m": 1, "n": 10240, "k": 5120}}
    assert verifier._l2_candidate_match_score(bad_m_node, live_gemm, "attention_block") is None
    assert verifier._l2_candidate_match_score(good_m_node, live_gemm, "attention_block") is not None

    # Speculative draft stage inference & canonical builder map compatibility
    draft_row = SimpleNamespace(op_id="draft.l0.qkv", model_scope="draft", submodule="attn", op_spec=None)
    assert verifier._infer_block_stage(draft_row) == "speculative_draft_block"
    assert "mhc" in verifier._l2_node_compatible_families("hc_pre", "attention_block")
    assert "pad" in verifier._l2_node_compatible_families("tensor_pad", "attention_block")
    assert "topk" in verifier._l2_node_compatible_families("indexer_topk", "attention_block")


def test_family_prefreeze_plan_accounting_and_required_coverage_conservation() -> None:
    assert not hasattr(verifier, "DISPOSITION_FILTERED_FAMILY")
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    rec_gemm = _make_bound_case(bench_builder="matmul", upstream_abi="aclnnMatmul", family="", shape={"m": 64, "n": 1024, "k": 1024})
    rec_norm = _make_bound_case(bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", family="", shape={"tokens": 64, "width": 1024})
    all_recs = {rec_gemm.case.case_id: rec_gemm, rec_norm.case.case_id: rec_norm}
    scoped = verifier.filter_records_by_family(all_recs, "gemm")
    assert list(scoped) == [rec_gemm.case.case_id]

    # Dropping a frozen planned target cannot escape via filtered_out_family
    s_gemm = _make_sample(case_id=rec_gemm.case.case_id, family="gemm")
    s_norm = _make_sample(case_id=rec_norm.case.case_id, family="rmsnorm")
    disps, acct = verifier._build_target_plan_accounting(
        [rec_gemm.case.case_id, rec_norm.case.case_id],
        [s_gemm, s_norm],
        [s_gemm],
        [],
        [],
        [],
        {"cell0": [rec_gemm.case.case_id, rec_norm.case.case_id]},
        family_filter="gemm",
    )
    assert acct["complete"] is False and disps[rec_norm.case.case_id] == verifier.DISPOSITION_MISSING

    # cold_coverage_verified == False earns 0 cold coverage; absent slices preserved explicitly
    rec_warm = _make_bound_case(
        bench_builder="matmul", upstream_abi="aclnnMatmul", shape={"m": 64, "n": 512, "k": 512},
        cold_coverage_verified=False,
    )
    warm_recs = {rec_warm.case.case_id: rec_warm, rec_norm.case.case_id: rec_norm}
    fgrid = verifier.freeze_evaluation_grid(warm_recs, {DUAL_DIE_SKU: nom_a3}, planned_case_ids=[rec_warm.case.case_id])
    s_warm = _make_sample(case_id=rec_warm.case.case_id, family="gemm")
    s_warm.cold_coverage_verified = False
    cov = verifier.compute_required_point_coverage(
        warm_recs, [rec_warm.case.case_id], fgrid, [s_warm], [], [], {},
    )
    assert cov["cold_verified_covered_count"] == 0 and cov["cold_unverified_count"] == 1
    assert cov["coverage_complete"] is False and cov["absent_qualified_slice_count"] == 1


def test_proven_builder_defects_floor_partition_skew_and_signed_cliff(tmp_path: Path) -> None:
    import hashlib

    nom_a5 = nominal_spec_for_sku(GEN5_DT_SKU)
    pref_sp = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 128, "concurrency": 1, "tokens": 128, "prefix_ratio": 0.0})
    dec_sp = verifier.resolve_cell_step_params({"phase": "decode", "seq_len": 128, "concurrency": 1, "tokens": 1, "prefix_ratio": 0.0})
    def _row(fam: str, impl: str, lsh: tuple[int, ...], oid: str = "op0") -> SimpleNamespace:
        return SimpleNamespace(op_id=oid, family=fam, implementation=impl, op_spec=SimpleNamespace(local_shape=lsh, metadata=()))

    defects = [
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(bench_builder="causal_conv1d_update", upstream_abi="aclnnCausalConv1d", shape={"tokens": 128, "batch": 128, "seq_len": 128}),
            step_params=pref_sp,
        ),
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="add_rms_norm_quant", upstream_abi="torch_npu.npu_add_rms_norm_quant", shape={"tokens": 64, "width": 4096}),
            row=_row("add_rmsnorm_quant", "npu_add_rms_norm_dynamic_quant", (64, 4096)),
        ),
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(bench_builder="vocab_embedding", upstream_abi="aten.embedding", shape={"tokens": 4096, "width": 1}),
            row=_row("embedding", "aten.embedding", (1, 4096)),
        ),
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(bench_builder="strided_gather", upstream_abi="_pack_sorted_candidates", shape={"tokens": 64, "width": 128}),
            row=_row("gather", "triton_pack_indices", (64, 128)),
        ),
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(bench_builder="mhc_stream_mix", upstream_abi="mhc_hc_final_collapse_mean_kernel", shape={"tokens": 64, "width": 1024}),
            row=_row("mhc", "mhc_stream_mix", (64, 4096)),
        ),
        verifier.detect_v2_profiler_builder_defect(
            _make_bound_case(bench_builder="grouped_matmul", upstream_abi="aclnnGroupedMatmulV4", shape={"m": 64, "n": 2048, "k": 1024}, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3"}, extra_fields={"allocated_dtype": "int8"}),
            row=_row("grouped_moe", "aclnnGroupedMatmulV4", (64, 2048, 1024)),
            step_params=dec_sp,
        ),
    ]
    assert [d[0] for d in defects if d is not None] == [
        verifier.MISMATCH_V2_CONV1D_UPDATE,
        verifier.MISMATCH_V2_STATIC_ADD_RMS_NORM_QUANT,
        verifier.MISMATCH_V2_VOCAB_EMBEDDING_FLATTENED,
        verifier.MISMATCH_V2_PACK_INDICES_STRIDED_GATHER,
        verifier.MISMATCH_V2_MHC_STREAM_MIX_WIDTH,
        verifier.MISMATCH_V2_GROUPED_MATMUL_INT8_FP8,
    ]

    # Candidate-independent 3-way floor partition on exact full fingerprint (rejecting prefixes)
    fp_floored = "env-ascend910_9362-cann9.3.0-2938e1c41bf5ad58"
    assert verifier.classify_m2_aclgraph_censoring("A3", "aclgraph", fp_floored, 310.0) == verifier.M2_DISPOSITION_FLOOR_DISQUALIFIED
    assert verifier.classify_m2_aclgraph_censoring("A3", "aclgraph", fp_floored, 330.0) == verifier.M2_DISPOSITION_FLOOR_AMBIGUOUS
    assert verifier.classify_m2_aclgraph_censoring("A3", "aclgraph", fp_floored, 351.0) == verifier.M2_DISPOSITION_SHELL_DIAGNOSTIC
    assert verifier.classify_a3_aclgraph_env_cohort("A3", "aclgraph", "2938e1c4") == verifier.A3_ACLGRAPH_COHORT_UNKNOWN

    # Unsynchronized s1_joint arrival_skew_inclusive + aligned iteration reduction BEFORE quantiles
    s1_rec = _make_bound_case(kind="collective", bench_builder="all_reduce", upstream_abi="HcclAllReduce", world_size=4, source_file="s1_joint_results.jsonl")
    assert verifier.is_s1_joint_arrival_skew_inclusive(s1_rec) is True
    assert verifier.has_linked_heldout_device_trace(s1_rec) is True
    reduced = verifier.reduce_aligned_iterations_before_quantiles({0: [10.0, 20.0, 30.0], 1: [30.0, 10.0, 20.0]})
    assert reduced["p50_us"] == pytest.approx(30.0)  # max per iter = [30, 20, 30] -> median 30 (NOT max of per-rank medians 20!)

    # Signed downward cliff rejects flat prediction across resolved downward cliff
    down_cliff = verifier.detect_trend_and_cliff_inversions([
        _make_sample(case_id="dc0", primary_x=2048, p50_us=230.0, pred_us=200.0, cv_pct=1.0, band=verifier.BAND_A),
        _make_sample(case_id="dc1", primary_x=2049, p50_us=200.0, pred_us=200.0, cv_pct=1.0, band=verifier.BAND_C),
    ])
    assert down_cliff["cliff_inversions"] == 1

    # Store v3 crosswalk + sealed supplemental msprof JSONL ingestion + SHA256 fail-closed
    v3_dir = tmp_path / "campaign_store_v3"
    v3_dir.mkdir()
    (v3_dir / "manifest.json").write_text(json.dumps({"store_version": "3", "crosswalk": {"k2-old": "k2-new"}}), encoding="utf-8")
    ver, cw = verifier.load_campaign_store_crosswalk(v3_dir)
    assert ver == verifier.STORE_SCHEMA_V3 and cw == {"k2-old": "k2-new"}

    base_a5 = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="matmul", upstream_abi="aclnnMatmul",
        capture_mode="aclgraph", p50_us=16.5, shape={"m": 256, "n": 4096, "k": 512},
        cold_coverage_verified=False,
    )
    supp_path = tmp_path / "a5_l1_zero_eager_sealed.jsonl"
    supp_row = {
        "case_id": base_a5.case.case_id,
        "msprof_eager_bare_p50_us": 8.578,
        "cold_coverage_verified": True,
        "cv_pct": 1.42,
        "sample_count": 15,
        "actual_executed_shape": {"m": 256, "n": 4096, "k": 512},
    }
    supp_path.write_text(json.dumps(supp_row) + "\n", encoding="utf-8")
    good_sha = hashlib.sha256(supp_path.read_bytes()).hexdigest()
    with pytest.raises(CampaignIntegrityError, match="supplemental_msprof_sha256_mismatch"):
        verifier.load_sealed_msprof_supplement(supp_path, expected_sha256="0" * 64)
    rows_s, meta_s = verifier.load_sealed_msprof_supplement(supp_path, expected_sha256=good_sha)
    recs_map = {base_a5.case.case_id: base_a5}
    app = verifier.apply_sealed_msprof_supplement(recs_map, rows_s, source_sha256=meta_s["sha256"])
    assert app["overlaid_count"] == 1 and app["cold_verified_count"] == 1
    assert recs_map[base_a5.case.case_id].timer == "msprof"
    assert recs_map[base_a5.case.case_id].case.p50_us == pytest.approx(8.578)
    assert recs_map[base_a5.case.case_id].case.cold_coverage_verified is True
    assert nom_a5.soc_arch == "A5"


def test_coverage_gate_rejects_unexecuted_selected_names_and_tracks_zero_def_witnesses() -> None:
    fn_mod = "mindie_agent/sim/prediction/operators/matrix/dense_gemm.py"
    zero_mod = "mindie_agent/sim/prediction/operators/hyper_connections/arch22.py"
    # Negative fixture (9): selected name pointing to unexecuted function-bearing module CANNOT be ACTIVE
    cov_bad = verifier.build_operator_coverage_table(
        [fn_mod, zero_mod],
        {fn_mod, zero_mod},
        {},
        {},
        diagnostic_selected_hits={fn_mod: 9},
        zero_def_modules={zero_mod},
        structural_data_witnesses={fn_mod: 5, zero_mod: 1},
    )
    by_m = {row["module"]: row for row in cov_bad["modules"]}
    assert by_m[fn_mod]["status"] == "STATIC_ONLY" and by_m[fn_mod]["observed_execution"] is False
    assert by_m[fn_mod]["diagnostic_selected_hits"] == 9 and by_m[zero_mod]["status"] == "ACTIVE"
    assert cov_bad["static_only_count"] == 1 and cov_bad["structural_data_witness_count"] == 1
    assert cov_bad["passed"] is False

    # Passing requires every static-reachable module entered (or zero-def witnessed) and 0 failed probes
    cov_ok = verifier.build_operator_coverage_table(
        [fn_mod, zero_mod],
        {fn_mod, zero_mod},
        {fn_mod: 3},
        {},
        zero_def_modules={zero_mod},
        structural_data_witnesses={zero_mod: 1},
    )
    assert cov_ok["passed"] is True and cov_ok["active_count"] == 2 and cov_ok["static_only_count"] == 0

    all_repo_mods = verifier._enumerate_operator_modules(REPO_ROOT)
    zero_defs = verifier._detect_zero_def_operator_modules(REPO_ROOT, all_repo_mods)
    assert len(all_repo_mods) == verifier.EXPECTED_OPERATOR_MODULE_COUNT
    assert len(zero_defs) == verifier.EXPECTED_ZERO_DEF_OPERATOR_LEAVES

    stage_b_combined: verifier.Counter[str] = verifier.Counter()
    stage_b_hits, stage_b_failed = verifier._collect_stage_b_runtime_hits(REPO_ROOT, stage_b_combined)
    assert stage_b_failed == []
    required_stage_b_families = (
        "mindie_agent/sim/prediction/operators/__init__.py",
        "mindie_agent/sim/prediction/operators/diffusion/lowering.py",
        "mindie_agent/sim/prediction/operators/diffusion/attention.py",
        "mindie_agent/sim/prediction/operators/diffusion/block_ops.py",
        "mindie_agent/sim/prediction/operators/collectives/hccl_aicpu.py",
        "mindie_agent/sim/prediction/operators/collectives/hccl_ccu_two_die.py",
        "mindie_agent/sim/prediction/operators/grouped_moe/arch22.py",
        "mindie_agent/sim/prediction/operators/grouped_moe/arch35.py",
        "mindie_agent/sim/prediction/operators/grouped_moe/family_grouped_gemm.py",
        "mindie_agent/sim/prediction/operators/grouped_moe/grouped_dequant.py",
        "mindie_agent/sim/prediction/operators/kda/kda_prepare_compact.py",
        "mindie_agent/sim/prediction/operators/kda/triton_kda.py",
        "mindie_agent/sim/prediction/operators/linear_attention/arch22.py",
        "mindie_agent/sim/prediction/operators/linear_attention/arch35.py",
        "mindie_agent/sim/prediction/operators/mla_prolog/arch22.py",
        "mindie_agent/sim/prediction/operators/mla_prolog/arch35.py",
        "mindie_agent/sim/prediction/operators/paged_mla/arch22.py",
        "mindie_agent/sim/prediction/operators/paged_mla/arch35.py",
        "mindie_agent/sim/prediction/operators/paged_mla/family_paged_mla_contract.py",
        "mindie_agent/sim/prediction/operators/sharedkv/sfa_native.py",
        "mindie_agent/sim/prediction/operators/sharedkv/sharedkv_attention.py",
        "mindie_agent/sim/prediction/operators/sparse_indexer/bf16_lightning.py",
        "mindie_agent/sim/prediction/operators/sparse_indexer/family_quant_indexer.py",
        "mindie_agent/sim/prediction/operators/mx_quant_matrix/mxfp4_source_refill.py",
        "mindie_agent/sim/prediction/operators/mx_quant_matrix/w4a8_down.py",
        "mindie_agent/sim/prediction/operators/causal_conv/conv_state_copy.py",
        "mindie_agent/sim/prediction/operators/causal_conv/family_causal_conv_state.py",
        "mindie_agent/sim/prediction/operators/hyper_connections/lowering.py",
        "mindie_agent/sim/prediction/operators/hyper_connections/native_fusion_hc_compact.py",
        "mindie_agent/sim/prediction/operators/matrix/matrix_output.py",
        "mindie_agent/sim/prediction/operators/matrix/matrix_wrappers.py",
        "mindie_agent/sim/prediction/operators/mc2/family_mc2_unfused.py",
        "mindie_agent/sim/prediction/operators/moe_routing/moe_init_mxfp8.py",
        "mindie_agent/sim/prediction/operators/vector/pointwise.py",
        "mindie_agent/sim/prediction/operators/vector/ring_update.py",
        "mindie_agent/sim/prediction/operators/vector/tensor_copy.py",
    )
    missing_stage_b = [m for m in required_stage_b_families if stage_b_hits.get(m, 0) <= 0]
    assert missing_stage_b == []


def test_wave_m_hotfix_msprof_overlay_mappingproxy_stratified_and_alltoallv(tmp_path: Path) -> None:
    """Lock WM-BUG-1, WM-BUG-2, WM-OBS-3, and WM-OBS-5 balanced alltoallv / cross-stage L2."""
    import hashlib
    from types import MappingProxyType

    nom_a5 = nominal_spec_for_sku(GEN5_DT_SKU)
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)

    # WM-BUG-2: frozen MappingProxyType quant_meta must serialize without TypeError
    frozen_qm = MappingProxyType({"weight_block": (1, 32), "precision_abi_signature": "sig-mxfp8"})
    assert verifier.is_low_bit_quant_matmul(
        "quant_matmul", "aclnnQuantMatmulV5", frozen_qm, MappingProxyType({"input": "fp8_e4m3"}),
    ) is True
    assert verifier.is_low_bit_quant_matmul(
        "matmul", "aclnnMatmul", MappingProxyType({}), MappingProxyType({"input": "bf16"}),
    ) is False

    # WM-BUG-1 + WM-OBS-3: sealed msprof recapture row WITH canonical_key + real kernel keys overlays
    # cleanly and is ALWAYS retained in --mode stratified even when max_points_per_slice=1
    base_a5 = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="matmul", upstream_abi="aclnnMatmul",
        capture_mode="aclgraph", p50_us=16.472, shape={"m": 256, "n": 4096, "k": 512},
        cold_coverage_verified=False,
    )
    sibling_a5 = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="matmul", upstream_abi="aclnnMatmul",
        capture_mode="eager", p50_us=12.0, shape={"m": 512, "n": 4096, "k": 512},
        cold_coverage_verified=True,
    )
    sealed_row = {
        "case_id": base_a5.case.case_id,
        "sku": GEN5_DT_SKU,
        "canonical_key": {"sku": GEN5_DT_SKU, "bench_builder": "matmul", "upstream_abi": "aclnnMatmul"},
        "msprof_eager_bare_kernel_p50_us": 8.578,
        "msprof_aclgraph_bare_kernel_p50_us": 9.329,
        "msprof_bare_kernel_p50_us": 8.578,
        "msprof_eager_bare": {"p50_us": 8.578, "p90_us": 8.839, "max_us": 9.655, "cv_pct": 3.6241, "sample_count": 15},
        "cold_coverage_verified": True,
        "actual_executed_shape": {"m": 256, "n": 4096, "k": 512},
    }
    supp_file = tmp_path / "a5_l1_zero_eager_sealed.jsonl"
    supp_file.write_text(json.dumps(sealed_row) + "\n", encoding="utf-8")
    sha = hashlib.sha256(supp_file.read_bytes()).hexdigest()
    rows_s, meta_s = verifier.load_sealed_msprof_supplement(supp_file, expected_sha256=sha)
    recs_map = {base_a5.case.case_id: base_a5, sibling_a5.case.case_id: sibling_a5}
    app = verifier.apply_sealed_msprof_supplement(recs_map, rows_s, source_file=supp_file.name, source_sha256=meta_s["sha256"])
    assert app["overlaid_count"] == 1 and app["added_count"] == 0 and app["cold_verified_count"] == 1
    overlaid_rec = recs_map[base_a5.case.case_id]
    assert overlaid_rec.timer == "msprof" and overlaid_rec.case.capture_mode == "eager"
    assert overlaid_rec.case.p50_us == pytest.approx(8.578)
    assert overlaid_rec.case.p90_us == pytest.approx(8.839)
    assert overlaid_rec.case.p99_us == pytest.approx(9.655)
    assert overlaid_rec.case.cold_coverage_verified is True
    # Stratified cap=1 still retains all overlaid sealed msprof points & freezes without crash
    chosen = verifier.select_stratified_case_ids(recs_map, max_points_per_slice=1)
    assert base_a5.case.case_id in chosen
    frozen = verifier.freeze_evaluation_grid(recs_map, {GEN5_DT_SKU: nom_a5}, planned_case_ids=sorted(chosen))
    assert base_a5.case.case_id in frozen and frozen[base_a5.case.case_id].cold_coverage_verified is True

    # WM-OBS-5: campaign_store_v2 symmetric balanced hcclAlltoAllV decodes cleanly while genuinely
    # underspecified alltoallv still fails closed
    balanced_a2av = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV", p50_us=42.0,
        shape={"bytes": 32768, "input_bytes": 32768, "output_bytes": 32768, "elements": 16384, "output_elements": 16384, "group_size": 8, "dtype": "bf16"},
        dtypes={"input": "bf16"}, ordered_ranks=(0, 1, 2, 3, 4, 5, 6, 7),
    )
    peer_d, local_b, offdiag, avg_w, max_s, a2_meta = verifier.decode_alltoallv_peer_traffic(
        balanced_a2av, (0, 1, 2, 3, 4, 5, 6, 7),
    )
    assert peer_d["kind"] == "matrix" and a2_meta["split_style"] == "uniform"
    assert local_b == (4096,) * 8 and avg_w > 0.0 and max_s > 0.0 and nom_a3.soc_arch == "A3"


def test_l1_executed_shape_alignment_c4_c2_c3a_and_m1_4() -> None:
    """Lock _evaluate_l1_cold_standalone actual_executed_shape binding (C4/C2/C3a) and M1-4."""
    from mindie_agent.sim.schema.operators import OpSpec

    def _op(fam: str, shape: tuple[int, ...], *, dt: str = "bf16", rec: str = "", m2: float = 0.0, m3: float = 0.0, vec: float = 0.0, meta: tuple[tuple[str, Any], ...] = ()) -> OpSpec:
        return OpSpec(
            op_id="s0.l0.op", family=fam, phase="decode", stage=0, layer=0, requests=(),
            semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
            hbm_bytes=m2 + m3, mte2_bytes=m2, mte3_bytes=m3, vector_ops=vec, dtype=dt, recipe=rec, metadata=meta,
        )

    # C4: tensor_fill write_only + state_gather/scatter 4D->2D + tensor_copy + engram_apply (gated_mul_add)
    fill_rec = _make_bound_case(bench_builder="tensor_fill", upstream_abi="Fill", shape={"tokens": 896, "width": 128, "dtype": "bf16"})
    al_fill = verifier._align_l1_op_spec_to_executed_shape(_op("tensor_fill", (896, 6, 128), m3=896 * 6 * 128 * 2.0), fill_rec)
    assert al_fill.local_shape == (896, 128) and al_fill.mte2_bytes == 0.0 and al_fill.mte3_bytes == pytest.approx(896 * 128 * 2.0)

    sg_rec = _make_bound_case(bench_builder="ssm_state_gather", upstream_abi="GatherV2", shape={"tokens": 1, "width": 128, "dtype": "fp32"})
    al_sg = verifier._align_l1_op_spec_to_executed_shape(_op("state_gather", (1, 24, 128, 128), dt="fp32", m2=1572864.0, m3=1572864.0), sg_rec)
    assert al_sg.local_shape == (1, 128) and al_sg.mte2_bytes == pytest.approx(512.0) and al_sg.hbm_bytes == pytest.approx(1024.0)
    sg4_rec = _make_bound_case(bench_builder="ssm_state_gather", upstream_abi="GatherV2", shape={"tokens": 1, "heads": 24, "head_dim": 128, "state_dim": 128, "v_head_dim": 128, "width": 128, "dtype": "fp32"})
    al_sg4 = verifier._align_l1_op_spec_to_executed_shape(_op("state_gather", (1, 24, 128, 128), dt="fp32", m2=1572864.0, m3=1572864.0), sg4_rec)
    assert al_sg4.local_shape == (1, 24, 128, 128) and al_sg4.mte2_bytes == pytest.approx(1572864.0)

    cp_rec = _make_bound_case(bench_builder="tensor_copy", upstream_abi="aclnnInplaceCopy", shape={"tokens": 1, "width": 2048, "dtype": "bf16"})
    al_cp = verifier._align_l1_op_spec_to_executed_shape(
        _op("copy", (1, 3, 2048), dt="fp32", m2=24576.0, m3=24576.0, meta=(("input_format", "fp32"), ("output_format", "fp32"))), cp_rec,
    )
    cp_meta = dict(al_cp.metadata)
    assert al_cp.local_shape == (1, 2048) and al_cp.mte2_bytes == pytest.approx(4096.0) and cp_meta["input_format"] == "bf16"

    eng_rec = _make_bound_case(bench_builder="gated_mul_add", upstream_abi="aclnnMul", shape={"tokens": 8192, "width": 5120, "dtype": "bf16"})
    al_eng = verifier._align_l1_op_spec_to_executed_shape(
        _op("engram_apply", (8192, 4, 5120), m2=8192 * 4 * 5120 * 4.0, m3=8192 * 4 * 5120 * 2.0, vec=float(8192 * 4 * 5120)), eng_rec,
    )
    assert al_eng.local_shape == (8192, 5120) and al_eng.vector_ops == pytest.approx(float(8192 * 5120))

    # C2: moe_init_routing V3/V2 + topk (indexer_topk TopKV2 + moe_gating_topk)
    rt_rec = _make_bound_case(bench_builder="moe_init_routing", upstream_abi="aclnnMoeInitRoutingV3", shape={"tokens": 9216, "width": 6, "e": 8, "top_k": 1, "dtype": "bf16"})
    al_rt = verifier._align_l1_op_spec_to_executed_shape(
        _op("routing", (64, 8), rec="route_pack", meta=(("hidden_size", 7168), ("expert_range", (0, 384)), ("expected_rows", 528.0))), rt_rec,
    )
    rt_meta = dict(al_rt.metadata)
    assert al_rt.local_shape == (9216, 1) and al_rt.recipe == "moe_init_routing_v3"
    assert rt_meta["cols"] == 6 and rt_meta["num_experts"] == 8 and "hidden_size" not in rt_meta and "expert_range" not in rt_meta and "expected_rows" not in rt_meta
    assert al_rt.mte2_bytes == pytest.approx(9216 * (6 * 2.0 + 4.0)) and al_rt.mte3_bytes == pytest.approx(9216 * (6 * 2.0 + 4.0))

    gt_rec = _make_bound_case(bench_builder="moe_gating_topk", upstream_abi="aclnnMoeGatingTopK", shape={"tokens": 32768, "e": 8, "top_k": 8, "dtype": "fp32"})
    al_gt = verifier._align_l1_op_spec_to_executed_shape(
        _op("topk", (64, 8), dt="bf16", rec="moe_gating_topk", meta=(("num_experts", 256), ("row_experts", 256), ("groups", 8), ("group_topk", 4), ("noaux_tc", True), ("input_format", "bf16"))), gt_rec,
    )
    gt_meta = dict(al_gt.metadata)
    assert al_gt.local_shape == (32768, 8) and gt_meta["num_experts"] == 8 and gt_meta["row_experts"] == 8 and gt_meta["input_format"] == "fp32"

    # C3a: scatter_index_cache (ScatterNdUpdate 1-plane) vs scatter_pa_kv_cache (2-plane)
    nd_rec = _make_bound_case(
        bench_builder="scatter_index_cache", upstream_abi="ScatterPaKvCache", shape={"tokens": 320, "width": 128, "dtype": "bf16"},
        extra_fields={"observed_kernels": [{"name": "aclnnScatterNdUpdate_kernel", "type": "ScatterNdUpdate"}]},
    )
    al_nd = verifier._align_l1_op_spec_to_executed_shape(_op("cache_store", (256, 256), rec="scatter_pa_kv_cache"), nd_rec)
    nd_meta = dict(al_nd.metadata)
    assert nd_meta["native_kind"] == "aclnnScatterNdUpdate" and nd_meta["kv_plane_count"] == 1 and len(nd_meta["kv_ports"]) == 1

    pa_rec = _make_bound_case(bench_builder="scatter_pa_kv_cache", upstream_abi="aclnnScatterPaKvCache", shape={"tokens": 1, "width": 256, "dtype": "bf16"})
    al_pa = verifier._align_l1_op_spec_to_executed_shape(_op("cache_store", (256, 256), rec="scatter_pa_kv_cache"), pa_rec)
    pa_meta = dict(al_pa.metadata)
    assert pa_meta["native_kind"] == "aclnnScatterPaKvCache" and pa_meta["kv_plane_count"] == 2 and len(pa_meta["kv_ports"]) == 2

    # M1-4: vector_pack_indices segregated unless triton_sort_verified=True
    m14_rec = _make_bound_case(bench_builder="vector_pack_indices", upstream_abi="_pack_sorted_candidates", shape={"tokens": 512, "width": 64})
    hit = verifier.detect_v2_profiler_builder_defect(m14_rec)
    assert hit is not None and hit[0] == verifier.MISMATCH_V2_PACK_INDICES_STRIDED_GATHER
    m14_ok = _make_bound_case(
        bench_builder="vector_pack_indices", upstream_abi="_pack_sorted_candidates", shape={"tokens": 512, "width": 64},
        extra_fields={"triton_sort_verified": True},
    )
    assert verifier.detect_v2_profiler_builder_defect(m14_ok) is None


def test_l1_recurrent_aliases_rank_group_and_per_ref_isolation() -> None:
    """Lock KDA/GDN op_id aliasing, TP rank_group matching, and per-ref error accounting."""
    row_scan0 = SimpleNamespace(
        op_id="s0.l0.recurrent_scan0", family="recurrent_scan", model_scope="target", layer=0,
        occurrence=OpOccurrence(replica=0, stage=0, rank=0, op_id="s0.l0.recurrent_scan0"),
        rank_group=(0, 1, 2, 3), op_spec=None,
    )
    row_local0 = SimpleNamespace(
        op_id="s0.l0.chunk_products0", family="recurrent_local", model_scope="target", layer=0,
        occurrence=OpOccurrence(replica=0, stage=0, rank=0, op_id="s0.l0.chunk_products0"),
        rank_group=(0, 1, 2, 3), op_spec=None,
    )
    ops_by_id = {"s0.l0.recurrent_scan0": [row_scan0], "s0.l0.chunk_products0": [row_local0]}

    def _ref(op_id: str, rank: int) -> verifier.BoundReverseIndexRef:
        entry = ReverseIndexEntry(
            cell_id="cf-kda", stage="attention_block", scope="target", native_layer=0,
            replica=0, rank=rank, op_id=op_id, phase="decode",
        )
        return verifier.BoundReverseIndexRef(
            entry=entry, case_id="k2-kda", level="L1", block_stage="attention_block",
            motif="kda", native_layer_explicit=True,
        )

    # Alias resolves both unsuffixed .recurrent_scan and higher-index .recurrent_scan2 on non-zero rank=2
    assert verifier._resolve_l1_op_row(_ref("s0.l0.recurrent_scan", 2), ops_by_id) is row_scan0
    assert verifier._resolve_l1_op_row(_ref("s0.l0.recurrent_scan2", 3), ops_by_id) is row_scan0
    assert verifier._resolve_l1_op_row(_ref("s0.l0.recurrent_local", 1), ops_by_id) is row_local0
    assert verifier._resolve_l1_op_row(_ref("s0.l0.recurrent_scan", 4), ops_by_id) is None
    assert verifier._resolve_live_row_ranks(row_scan0, _ref("s0.l0.recurrent_scan", 2), None, is_collective=False) == (2,)

    # Per-ref error kind normalization and non-expanding case attribution vs cell-level timeout
    assert verifier.normalize_eval_error_kind("ref_eval_error:cf-1:k2-a:ModelingError:bad") == "cell_eval_error:ModelingError"
    errored = verifier._extract_errored_case_ids(
        ["ref_eval_error:cf-1:k2-a:ModelingError:bad", "cell_timeout_exceeded:cf-2:240s"],
        {"k2-a", "k2-b", "k2-c"},
        {"cf-1": ["k2-a", "k2-b"], "cf-2": ["k2-c"]},
    )
    assert errored == {"k2-a", "k2-c"}


def test_l2_standalone_path_a_replay_and_causal_conflict_rejection() -> None:
    """Lock Path A standalone L2 op/collective replay (pred >= L*) and strict causal conflict rejection."""
    raw = compose_case(model="deepseek-v3.2", hardware=GEN5_DT_SKU, tp=4, dp=1, pp=1, ep=4, layers=4)
    _, eval_parsed = verifier._lower_case_ops_for_replicas(
        parse_case(raw), StepRequest(phase="decode", tokens=1, context=128, sequences=4, scope="model"), needed_replicas={0},
    )
    entry = ReverseIndexEntry(
        cell_id="cf-l2", stage="attention_block", scope="target", native_layer=0,
        replica=0, rank=0, op_id="subgraph:attention_block", phase="decode",
    )
    ref = verifier.BoundReverseIndexRef(
        entry=entry, case_id="k2-l2", level="L2", block_stage="attention_block",
        motif="mla_moe__attention_block__joint", native_layer_explicit=True,
    )
    nodes = [
        {"node_id": "n0", "builder": "layer_norm", "kind": "operator", "upstream_abi": "aclnnLayerNorm", "shape": {"tokens": 64, "width": 2048, "dtype": "bf16"}},
        {"node_id": "n1", "builder": "strided_gather", "kind": "operator", "upstream_abi": "IndexSelect", "shape": {"tokens": 64, "width": 128, "dtype": "bf16"}},
        {"node_id": "n2", "builder": "causal_conv1d_update", "kind": "operator", "upstream_abi": "aclnnCausalConv1d", "shape": {"tokens": 64, "width": 2048, "dtype": "bf16"}},
        {"node_id": "n3", "builder": "attn_res_prefix", "kind": "operator", "upstream_abi": "aclnnAttnResFwd", "shape": {"tokens": 64, "width": 2048, "dtype": "bf16"}},
        {"node_id": "n4", "builder": "reduce_scatter", "kind": "collective", "upstream_abi": "HcclReduceScatter", "shape": {"bytes": 262144, "dtype": "bf16"}},
        {"node_id": "n5", "builder": "all_to_all", "kind": "collective", "upstream_abi": "HcclAlltoAll", "shape": {"bytes": 262144, "dtype": "bf16"}},
        {"node_id": "n6", "builder": "all_to_all_v", "kind": "collective", "upstream_abi": "HcclAlltoAll", "shape": {"bytes": 262144, "dtype": "bf16"}},
    ]
    node_ops = {
        nd["node_id"]: verifier._build_standalone_l2_op_spec(nd, nid=nd["node_id"], parsed=eval_parsed, ref=ref, eff_ranks_t=(0, 1, 2, 3))
        for nd in nodes
    }
    assert all(op is not None for op in node_ops.values())
    nids = [nd["node_id"] for nd in nodes]
    edges = [(nids[i], nids[i + 1]) for i in range(len(nids) - 1)]
    pred_us, _ = verifier.replay_l2_execution_graph(eval_parsed, nids, edges, node_ops, replica=0)
    lstar_map = verifier._compute_batch_l_star_us(eval_parsed, [(nid, node_ops[nid]) for nid in nids], replica=0)
    assert pred_us >= sum(lstar_map.values()) - 1e-6 and min(lstar_map.values()) > 0.0

    # Reversed Spine causality must report causal_conflict=True (and never silently accept)
    occ_a = OpOccurrence(0, 0, 0, "s0.l0.a")
    occ_b = OpOccurrence(0, 0, 0, "s0.l0.b")
    r0 = SimpleNamespace(op_id="s0.l0.a", family="rmsnorm", implementation="aclnnRmsNorm", model_scope="target", layer=0, occurrence=occ_a, predecessors=(occ_b,))
    r1 = SimpleNamespace(op_id="s0.l0.b", family="gemm", implementation="aclnnMatmul", model_scope="target", layer=0, occurrence=occ_b, predecessors=())
    matched, conflict = verifier._resolve_unique_l2_assignment_with_status(
        ["n0", "n1"],
        [{"node_id": "n0", "builder": "rms_norm", "kind": "operator"}, {"node_id": "n1", "builder": "matmul", "kind": "operator"}],
        {"n0": {"n1"}, "n1": set()},
        [r0, r1],
        verifier._compute_spine_transitive_closure([r0, r1]),
        "attention_block",
    )
    assert matched is None and conflict is True


def test_m3b_arrival_skew_inclusive_slice_partition_and_non_skew_gate() -> None:
    """Lock M3b arrival_skew_inclusive slice isolation, diagnostics conservation, and non-skew pass flag."""
    skew_rec = _make_bound_case(
        kind="collective", bench_builder="all_reduce", upstream_abi="HcclAllreduce", p50_us=90.0,
        shape={"bytes": 65536, "group_size": 4}, ordered_ranks=(0, 1, 2, 3),
        source_file="s1_joint_results.jsonl",
    )
    sync_rec = _make_bound_case(
        kind="collective", bench_builder="all_reduce", upstream_abi="HcclAllreduce", p50_us=45.0,
        shape={"bytes": 65536, "group_size": 4}, ordered_ranks=(0, 1, 2, 3),
        source_file="s1_joint_results.jsonl", extra_fields={"barrier_synchronized": True},
    )
    assert verifier.is_s1_joint_arrival_skew_inclusive(skew_rec) is True
    assert verifier.is_s1_joint_arrival_skew_inclusive(sync_rec) is False
    assert verifier.build_fixed_slice_key(skew_rec) != verifier.build_fixed_slice_key(sync_rec)

    s_sync = dataclasses.replace(
        _make_sample(
            case_id="k2-sync", family="allreduce", upstream_abi="HcclAllreduce", p50_us=50.0, pred_us=50.5,
            l_star_us=40.0, band="A", primary_x=65536, timing_mode="eager",
        ),
        arrival_skew_inclusive=False,
    )
    s_skew = dataclasses.replace(
        _make_sample(
            case_id="k2-skew", family="allreduce", upstream_abi="HcclAllreduce", p50_us=250.0, pred_us=50.5,
            l_star_us=40.0, band="A", primary_x=65536, timing_mode="stream_saturated",
        ),
        arrival_skew_inclusive=True,
    )
    grp = verifier.evaluate_group_samples([s_sync, s_skew], aic_count=24)
    assert grp["passed"] is False and grp["non_skew_only_passed"] is True
    assert grp["point_outcomes"]["k2-skew"]["arrival_skew_inclusive"] is True
    assert grp["point_outcomes"]["k2-sync"]["timing_mode"] == "eager"
    tpart = grp["capture_floor_diagnostics"]["timing_mode_partition"]
    assert tpart["arrival_skew_inclusive_count"] == 1
    assert tpart["arrival_skew_inclusive"]["count"] == 1 and tpart["non_skew_synchronized"]["count"] == 1
    assert grp["capture_floor_diagnostics"]["all"]["count"] == 2


def test_v3_verifier_closures_fabric_ranks_op_aliases_l2_and_l1_shape_align() -> None:
    """Lock v3 verifier closures: P2P/unmapped standalone, PP rank binding, op aliases, L1/L2 shape alignment."""
    from types import SimpleNamespace
    from mindie_agent.sim.observations.campaign_reconcile import nominal_spec_for_sku
    from mindie_agent.sim.prediction.results import OpOccurrence
    from mindie_agent.sim.schema.operators import OpSpec

    # 1. P2P send/recv supported in evaluate_fabric_collectives; bogus collective still fails closed.
    nom_a5 = {"Ascend950DT_9582": nominal_spec_for_sku("Ascend950DT_9582")}
    p2p_rec = _make_bound_case(
        sku="Ascend950DT_9582", soc_arch="A5", kind="collective", bench_builder="p2p_send_recv",
        upstream_abi="hcclSendRecv", p50_us=12.0, shape={"bytes": 4096, "group_size": 2, "dtype": "bf16"},
        ordered_ranks=(0, 1), link_tiers=("d2d_intra_node",), collective_algorithm="ring",
        source_file="s1_joint_results.jsonl",
    )
    bogus_rec = _make_bound_case(
        sku="Ascend950DT_9582", soc_arch="A5", kind="collective", bench_builder="bogus_unknown_coll",
        upstream_abi="BogusColl", p50_us=10.0, shape={"bytes": 4096, "group_size": 2},
        ordered_ranks=(0, 1), source_file="s1_joint_results.jsonl",
    )
    fab_s, fab_e = verifier.evaluate_fabric_collectives([p2p_rec, bogus_rec], nom_a5)
    assert len(fab_s) == 1 and fab_s[0].case_id == p2p_rec.case.case_id and fab_s[0].pred_us >= fab_s[0].l_star_us > 0.0
    assert any(err.startswith(f"unknown_fabric_builder:{bogus_rec.case.case_id}:bogus_unknown_coll") for err in fab_e)

    # 2. Unmapped standalone L1 operator (absorbed_mla) evaluates live cleanly.
    unmapped_mla = _make_bound_case(
        sku="Ascend950DT_9582", soc_arch="A5", kind="operator", bench_builder="absorbed_mla",
        upstream_abi="aclnnFusedInferAttentionScore", p50_us=90.0,
        shape={"tokens": 36, "sequences": 36, "kv_len": 513, "heads": 32, "kv_heads": 1, "head_dim": 512, "latent": 512, "rope": 64},
    )
    st_s, st_e = verifier.evaluate_standalone_unmapped_cases([unmapped_mla], nom_a5)
    assert not st_e and len(st_s) == 1 and st_s[0].pred_us >= st_s[0].l_star_us > 0.0

    # 3. Single-device PP-stage rank binding resolves to observed local rank (0,) instead of (8,).
    pp_row = SimpleNamespace(
        op_id="s1.l3.rope", family="rotary", layer=3, model_scope="target", link_bytes=0.0,
        occurrence=OpOccurrence(replica=0, stage=1, rank=8, op_id="s1.l3.rope"),
        rank_group=(8, 9, 10, 11, 12, 13, 14, 15), op_spec=None,
    )
    pp_ref = verifier.BoundReverseIndexRef(
        entry=verifier.ReverseIndexEntry(cell_id="c1", stage="s0_local", scope="target", native_layer=3, replica=0, rank=None, op_id="s1.l3.rope"),
        case_id="k2-pp", level="L1",
    )
    assert verifier._resolve_live_row_ranks(pp_row, pp_ref, None, is_collective=False, requested_ranks=(0,)) == (0,)

    # 4. index_topk -> fused index_lightning & select_hidden PP-stage alias + standalone topk separation.
    fused_spec = OpSpec(
        op_id="s0.l3.index_lightning", family="indexer", phase="decode", stage=0, layer=3, requests=(),
        semantic_shape=(64, 32, 128), local_shape=(64, 32, 128), padded_shape=(64, 32, 128), launch_shape=(64, 32, 128),
        flops=1e9, hbm_bytes=1e6, mte2_bytes=9e5, mte3_bytes=1e5, vector_ops=1e5, dtype="bf16",
        recipe="sparse_indexer", metadata=(("fused_members", ("index_scores", "index_topk")), ("native_kind", "aclnnLightningIndexer")),
    )
    fused_row = SimpleNamespace(
        op_id="s0.l3.index_lightning", family="indexer", layer=3, model_scope="target", link_bytes=0.0,
        implementation="aclnnLightningIndexer", occurrence=OpOccurrence(replica=0, stage=0, rank=0, op_id="s0.l3.index_lightning"),
        rank_group=(0,), op_spec=fused_spec,
    )
    sel_row = SimpleNamespace(
        op_id="select_hidden", family="tensor_select", layer=None, model_scope="target", link_bytes=0.0,
        implementation="IndexSelect", occurrence=OpOccurrence(replica=0, stage=1, rank=8, op_id="select_hidden"),
        rank_group=(8, 9, 10, 11, 12, 13, 14, 15), op_spec=None,
    )
    ops_idx = {"s0.l3.index_lightning": [fused_row], "select_hidden": [sel_row]}
    ref_topk = verifier.BoundReverseIndexRef(
        entry=verifier.ReverseIndexEntry(cell_id="c1", stage="s0_local", scope="target", native_layer=3, replica=0, rank=0, op_id="s0.l3.index_topk"),
        case_id="k2-topk", level="L1",
    )
    ref_sel = verifier.BoundReverseIndexRef(
        entry=verifier.ReverseIndexEntry(cell_id="c1", stage="s0_local", scope="target", native_layer=0, replica=0, rank=0, op_id="select_hidden"),
        case_id="k2-sel", level="L1",
    )
    assert verifier._resolve_l1_op_row(ref_topk, ops_idx) is fused_row
    assert verifier._resolve_l1_op_row(ref_sel, ops_idx) is sel_row
    topk_rec = _make_bound_case(
        bench_builder="indexer_topk", upstream_abi="TopKV2",
        shape={"tokens": 32, "width": 2048, "top_k": 8},
    )
    aligned_topk = verifier._align_l1_op_spec_to_executed_shape(fused_spec, topk_rec)
    assert aligned_topk.family == "topk" and aligned_topk.recipe == "index_topk" and aligned_topk.local_shape == (32, 8)

    # 5. SolveTril, CausalConv1dUpdate, and attn_res_prefix shape alignment + bc7ecc2 arrival skew sync.
    tril_spec = OpSpec(
        op_id="s0.l0.triangular_solve0", family="triangular_solve", phase="prefill", stage=0, layer=0, requests=(),
        semantic_shape=(128, 24, 64, 64), local_shape=(128, 24, 64, 64), padded_shape=(128, 24, 64, 64), launch_shape=(128, 24, 64, 64),
        flops=5e8, hbm_bytes=8e8, mte2_bytes=4e8, mte3_bytes=4e8, vector_ops=3e9, dtype="bf16", recipe="triangular_solve0",
    )
    tril_rec = _make_bound_case(
        bench_builder="kda_triangular_solve", upstream_abi="SolveTril",
        shape={"tokens": 14, "heads": 8, "head_dim": 64, "width": 64},
    )
    aligned_tril = verifier._align_l1_op_spec_to_executed_shape(tril_spec, tril_rec)
    assert aligned_tril.local_shape == (1, 8, 64, 64) and aligned_tril.hbm_bytes < tril_spec.hbm_bytes / 100.0

    ar_spec = OpSpec(
        op_id="s0.l0.attn_res", family="attn_res_prefix", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(1, 7168), local_shape=(1, 7168), padded_shape=(1, 7168), launch_shape=(1, 7168),
        hbm_bytes=1e4, mte2_bytes=5e3, mte3_bytes=5e3, vector_ops=1e4, dtype="bf16", recipe="attn_res_fwd",
        metadata=(("valid_blocks", 2),),
    )
    ar_rec = _make_bound_case(
        bench_builder="attn_res_prefix", upstream_abi="aclnnAttnResFwd",
        shape={"tokens": 128, "width": 7168, "num_valid_blocks": 8, "blocks": 8},
    )
    aligned_ar = verifier._align_l1_op_spec_to_executed_shape(ar_spec, ar_rec)
    assert dict(aligned_ar.metadata)["valid_blocks"] == 8 and aligned_ar.local_shape == (128, 7168)

    bc_sync = _make_bound_case(
        kind="collective", bench_builder="all_reduce", upstream_abi="HcclAllreduce", p50_us=45.0,
        shape={"bytes": 65536, "group_size": 4}, ordered_ranks=(0, 1, 2, 3),
        source_file="s1_joint_results.jsonl", extra_fields={"profiler_commit": "bc7ecc2abcd"},
    )
    assert verifier.is_s1_joint_arrival_skew_inclusive(bc_sync) is False


def test_v3_verifier_p2_shell_gate_ub_mesh_mc2_grouped_aligners_and_composites() -> None:
    """Lock Bug #1 shell gating, #124 A5 UB/MC2, #121 grouped_matmul guard, #122/#127 aligners, #3/#4b & polish-b."""
    from mindie_agent.sim.schema.operators import OpSpec

    # 1. Bug #1: bare-eligible group gate + shell-envelope consistency + coverage_complete with verified shell & v2 defects.
    a5_fp = next(iter(verifier.A5_SINGLE_ENV_FINGERPRINTS))
    s_bare = _make_sample(case_id="k2-bare", p50_us=100.0, pred_us=101.0, l_star_us=60.0, band=verifier.BAND_A)
    s_shell_ok = dataclasses.replace(_make_sample(case_id="k2-shok", sku=GEN5_DT_SKU, soc_arch="A5", capture_mode="aclgraph", p50_us=16.0, pred_us=4.0, l_star_us=2.0, band=verifier.BAND_C, env_fingerprint_id=a5_fp), m2_disposition=verifier.M2_DISPOSITION_SHELL_DIAGNOSTIC)
    s_shell_bad = dataclasses.replace(s_shell_ok, case_id="k2-shbad", pred_us=50.0)
    assert verifier.evaluate_group_samples([s_bare, s_shell_ok], aic_count=24)["passed"] is True and verifier.evaluate_group_samples([s_bare, s_shell_bad], aic_count=24)["passed"] is False
    nom_a5 = nominal_spec_for_sku(GEN5_DT_SKU)
    rec_b = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="matmul", upstream_abi="aclnnMatmul", p50_us=100.0, shape={"m": 64, "n": 512, "k": 512})
    rec_s = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="rms_norm", upstream_abi="aclnnRmsNorm", capture_mode="aclgraph", p50_us=16.0, shape={"tokens": 16, "width": 512}, env_fingerprint_id=a5_fp)
    rec_c = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="causal_conv1d_fn", upstream_abi="aclnnCausalConv1d", p50_us=5.38, shape={"conv_tokens": 3584, "conv_width": 10240, "dtype": "bf16"})
    recs_cov = {r.case.case_id: r for r in (rec_b, rec_s, rec_c)}
    fgrid = verifier.freeze_evaluation_grid(recs_cov, {GEN5_DT_SKU: nom_a5}, planned_case_ids=list(recs_cov))
    cov_ok = verifier.compute_required_point_coverage(recs_cov, list(recs_cov), fgrid, [dataclasses.replace(s_bare, case_id=rec_b.case.case_id, cold_coverage_verified=True), dataclasses.replace(s_shell_ok, case_id=rec_s.case.case_id, cold_coverage_verified=True)], [{"case_id": rec_c.case.case_id, "reason": verifier.MISMATCH_V2_CAUSAL_CONV_SUBTENSOR}], [], {})
    assert cov_ok["coverage_complete"] is True and cov_ok["verified_shell_diagnostic_count"] == 1 and cov_ok["historical_v2_defect_mismatch_count"] == 1 and verifier.detect_v2_profiler_builder_defect(rec_c)[0] == verifier.MISMATCH_V2_CAUSAL_CONV_SUBTENSOR

    # 2. Bug #124: A5 placeholder "ring" -> native mesh (L*<=obs) & MC2 arch35 fullmesh per-pair L* <= pred.
    rs_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", kind="collective", bench_builder="reduce_scatter", upstream_abi="hcclReduceScatter", p50_us=38.20, shape={"bytes": 4194304, "group_size": 4, "dtype": "bf16"}, ordered_ranks=(0, 1, 2, 3), link_tiers=("d2d_intra_node",), collective_algorithm="ring", extra_fields={"route": "intra_node_ub_w4"})
    fab_s, fab_e = verifier.evaluate_fabric_collectives([rs_rec], {GEN5_DT_SKU: nom_a5})
    assert not fab_e and fab_s[0].implementation in {"mesh", "ub_mesh"} and fab_s[0].l_star_us <= 38.20 <= fab_s[0].pred_us + 10.0
    parsed_a5 = parse_case(compose_case("deepseek-v3.2", hardware=GEN5_DT_SKU, tp=4, dp=1, ep=4, pp=1, layers=4))
    mc2_spec = OpSpec(op_id="s0.l3.mc2_dispatch", family="mc2_dispatch", phase="decode", stage=0, layer=3, requests=(), semantic_shape=(480, 7168), local_shape=(480, 7168), padded_shape=(480, 7168), launch_shape=(480, 7168), link_bytes=44236800.0, dtype="bf16", recipe="arch35_fullmesh_resource_phase", metadata=(("comm_group_size", 4), ("mc2_phase", {"kind": "dispatch", "ep": 4, "experts": 64, "source_tokens": 480, "width": 7168, "top_k": 8, "source_assignments": 3840, "received_assignments": 3840, "dtype": "bf16", "payload_dtype": "bf16", "dispatch_quant": "none"})))
    mc2_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="mc2_dispatch_v3", upstream_abi="aclnnMoeDistributeDispatchV3", p50_us=188.12, shape={"actual_executed_shape": [507, 4096], "actual_top_k": 4, "actual_bytes": 16613376, "group_size": 4, "e": 16, "tokens": 507, "width": 4096, "top_k": 4, "dtype": "bf16"}, ordered_ranks=(0, 1, 2, 3))
    p_mc2, ls_mc2, _, _ = verifier._evaluate_l1_cold_standalone(parsed_a5, SimpleNamespace(op_spec=mc2_spec, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), ordered_ranks=(0, 1, 2, 3), rec=mc2_rec)
    assert p_mc2 >= ls_mc2 > 0.0 and ls_mc2 <= 188.12

    # 3. Bug #121: grouped_matmul e=48 never matches e=1 dense shared_expert; matches e=48 grouped_moe.
    sh_row = SimpleNamespace(op_id="s0.l3.shared.gate_up", family="gemm", implementation="aclnnQuantMatmulV5", op_spec=SimpleNamespace(local_shape=(64, 2048, 4096), metadata=(("matrix_groups", 1),)))
    moe_row = SimpleNamespace(op_id="s0.l3.experts.gate_up", family="grouped_moe", implementation="aclnnQuantMatmulV5", op_spec=SimpleNamespace(local_shape=(64, 2048, 4096), metadata=(("matrix_groups", 48),)))
    gm_node = {"node_id": "g0", "builder": "grouped_matmul", "upstream_abi": "aclnnQuantMatmulV5", "shape": {"e": 48, "m": 64, "n": 2048, "k": 4096}}
    assert verifier._l2_candidate_match_score(gm_node, sh_row, "moe_ffn_block") is None and verifier._l2_candidate_match_score(gm_node, moe_row, "moe_ffn_block") is not None

    # 4. Bug #122/#127 aligners + #3/#4b composite & shape rebind + polish-b rotary/grouped_moe/quant_matmul aligners.
    kv_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="kv_compress_epilog", upstream_abi="aclnnKvCompressEpilog", p50_us=67.27, shape={"tokens": 32768, "width": 512, "dtype": "bf16"})
    al_kv = verifier._align_l1_op_spec_to_executed_shape(OpSpec(op_id="kv", family="kv_compress_epilog", phase="decode", stage=0, layer=0, requests=(), semantic_shape=(0, 576), local_shape=(0, 576), padded_shape=(0, 576), launch_shape=(0, 576), dtype="bf16", recipe="kv_store", metadata=(("kv_epilog_work", {"quantizing": False}),)), kv_rec)
    assert al_kv.local_shape == (32768, 512) and dict(al_kv.metadata)["kv_epilog_work"]["quantizing"] is True and al_kv.hbm_bytes > 0.0
    li_spec = OpSpec(op_id="li", family="indexer", phase="prefill", stage=0, layer=0, requests=(), semantic_shape=(64, 32, 128), local_shape=(64, 32, 128), padded_shape=(64, 32, 128), launch_shape=(64, 32, 128), dtype="int32", recipe="quant_lightning_indexer", metadata=(("quant_indexer_arch35_work", {"query_rows": 64, "keys": 8192, "block_size": 128, "wave_rows": 24}),))
    al_li = verifier._align_l1_op_spec_to_executed_shape(li_spec, _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="lightning_indexer", upstream_abi="aclnnQuantLightningIndexerV2", shape={"sequences": 1, "q_len": 1024, "seq_len": 2048, "heads": 32, "head_dim": 128, "top_k": 2048}))
    assert dict(al_li.metadata)["quant_indexer_arch35_work"]["keys"] == 2048 and al_li.local_shape == (1024, 32, 128) and al_li.dtype == "bf16"
    cm_spec = OpSpec(op_id="cm", family="topk", phase="decode", stage=0, layer=0, requests=(), semantic_shape=(8, 2048), local_shape=(8, 2048), padded_shape=(8, 2048), launch_shape=(8, 2048), mte2_bytes=65536.0, mte3_bytes=32768.0, hbm_bytes=98304.0, vector_ops=16384.0, dtype="fp32", recipe="candidate_merge", metadata=(("candidate_merge_work", {"tile_rows": 8}),))
    al_cm = verifier._align_l1_op_spec_to_executed_shape(cm_spec, _make_bound_case(bench_builder="indexer_topk", upstream_abi="_merge_owner_prefix", shape={"tokens": 16, "width": 1, "top_k": 1}))
    assert al_cm.recipe == "candidate_merge" and dict(al_cm.metadata)["candidate_merge_work"]["tile_rows"] == 16 and al_cm.mte2_bytes == pytest.approx(131072.0)
    ifa_spec = OpSpec(op_id="ifa", family="attention", phase="decode", stage=0, layer=0, requests=(), semantic_shape=(4, 32, 256), local_shape=(4, 32, 256), padded_shape=(4, 32, 256), launch_shape=(4, 32, 256), mte2_bytes=1e6, mte3_bytes=1e4, hbm_bytes=1.01e6, dtype="bf16", metadata=(("kv_dtype", "fp8_e4m3"),))
    al_ifa = verifier._align_l1_op_spec_to_executed_shape(ifa_spec, _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="incre_flash_attention", upstream_abi="aclnnFusedInferAttentionScore", dtypes={"input": "bf16", "cache": "bf16"}, shape={"tokens": 4, "kv_len": 32770}))
    assert dict(al_ifa.metadata)["kv_dtype"] == "bf16" and al_ifa.mte2_bytes == pytest.approx(2e6)
    parsed_a3 = parse_case(compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, tp=1, layers=1))
    base_v = OpSpec(op_id="v0", family="rotary", phase="prefill", stage=0, layer=0, requests=(), semantic_shape=(128, 64), local_shape=(128, 64), padded_shape=(128, 64), launch_shape=(128, 64), dtype="bf16")
    p_rot, ls_rot, _, _ = verifier._evaluate_l1_cold_standalone(parsed_a3, SimpleNamespace(op_spec=base_v, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), rec=_make_bound_case(bench_builder="rotary_embedding", upstream_abi="Add", p50_us=176.79, shape={"tokens": 14909440, "width": 1, "dtype": "bf16"}))
    p_vmg, ls_vmg, _, _ = verifier._evaluate_l1_cold_standalone(parsed_a3, SimpleNamespace(op_spec=base_v, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), rec=_make_bound_case(bench_builder="vector_mul_gate", upstream_abi="Add", p50_us=25.0, shape={"tokens": 12288, "width": 128, "dtype": "bf16"}))
    p_sw, ls_sw, _, _ = verifier._evaluate_l1_cold_standalone(parsed_a5, SimpleNamespace(op_spec=base_v, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), rec=_make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="swiglu", upstream_abi="ClipByValue", p50_us=24.36, shape={"tokens": 3476, "width": 1536, "dtype": "bf16"}))
    assert p_rot >= ls_rot > 100.0 and ls_rot <= 176.79 and abs(p_rot - 176.79) / 176.79 < 0.10 and p_vmg >= ls_vmg > 0.0 and ls_vmg <= 25.0 and p_sw >= ls_sw > 0.0 and ls_sw <= 24.36
    assert verifier._can_rebind_shape_only_l1(_make_bound_case(bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", shape={"m": 8, "n": 4096, "k": 1024}), sh_row) is True
    v41_rot = OpSpec(op_id="s0.l0.kv_rotary", family="rotary", phase="prefill", stage=0, layer=0, requests=(), semantic_shape=(32768, 1, 512), local_shape=(32768, 1, 512), padded_shape=(32768, 1, 512), launch_shape=(32768, 1, 512), hbm_bytes=25165824.0, mte2_bytes=20971520.0, mte3_bytes=4194304.0, dtype="bf16", recipe="kv_rotary", metadata=(("native_tensor_view", {"coefficient_dtype": "fp32", "partial_slice": (448, 512)}), ("partial_rotary_work", {"rotated_elements": 32768 * 64})))
    rot_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="rotary_embedding", upstream_abi="torch_npu.npu_rotary_mul", p50_us=64.79, dtypes={"input": "bf16", "output": "bf16"}, shape={"tokens": 32768, "heads": 1, "head_dim": 512, "width": 512, "dtype": "bf16"})
    al_rot = verifier._align_l1_op_spec_to_executed_shape(v41_rot, rot_rec)
    parsed_v41 = dataclasses.replace(parsed_a5, runtime=dataclasses.replace(parsed_a5.runtime, kernels={**parsed_a5.runtime.kernels, "lowerings": {**parsed_a5.runtime.kernels.get("lowerings", {}), "v41_rotary": {"implementation": "v41_partial_rotary"}}}))
    p_rm, ls_rm, _, _ = verifier._evaluate_l1_cold_standalone(parsed_v41, SimpleNamespace(op_spec=v41_rot, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), rec=rot_rec)
    assert dict(al_rot.metadata)["rotary_dim"] == 512 and dict(al_rot.metadata)["coefficient_dtype"] == "bf16" and al_rot.hbm_bytes == pytest.approx(134217728.0) and p_rm >= ls_rm > 30.0 and ls_rm <= 64.79 and abs(p_rm - 64.79) / 64.79 < 0.12
    go_spec = OpSpec(op_id="s0.l0.grouped_output_b", family="gemm", phase="decode", stage=0, layer=0, requests=(), semantic_shape=(1, 1024, 4096), local_shape=(1, 1024, 4096), padded_shape=(1, 1024, 4096), launch_shape=(1, 1024, 4096), dtype="fp8_e4m3", recipe="grouped_output_b", metadata=(("matrix_groups", 1), ("requested_abi", "aclnnQuantMatmulV5")))
    gm_rec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="grouped_matmul", upstream_abi="aclnnQuantMatmulV5", p50_us=435.06, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0", "act_scale": "fp8_e8m0", "output": "bf16"}, shape={"e": 32, "m": 2048, "k": 8192, "n": 4096, "dtype": "fp8_e4m3"})
    assert verifier.detect_benchmark_contract_mismatch(gm_rec, SimpleNamespace(op_id="s0.l0.grouped_output_b", family="gemm", recipe="grouped_output_b", implementation="aclnnQuantMatmulV5", op_spec=go_spec), verifier.resolve_cell_step_params({"phase": "decode"})) is None
    assert verifier.detect_benchmark_contract_mismatch(gm_rec, sh_row, verifier.resolve_cell_step_params({"phase": "decode"}))[0] == verifier.MISMATCH_BUILDER
    al_gm = verifier._align_l1_op_spec_to_executed_shape(go_spec, gm_rec)
    p_gm, ls_gm, _, _ = verifier._evaluate_l1_cold_standalone(parsed_a5, SimpleNamespace(op_spec=go_spec, dur_us=0.0, l_star_lean_us=0.0, occurrence=None), rec=gm_rec)
    assert al_gm.family == "grouped_moe" and al_gm.recipe == "grouped_moe" and dict(al_gm.metadata)["group_rows"] == (64,) * 32 and p_gm >= ls_gm > 0.0 and ls_gm <= 435.06 and abs(p_gm - 435.06) / 435.06 < 0.10
    qm_spec = OpSpec(op_id="s0.l0.output", family="gemm", phase="decode", stage=0, layer=0, requests=(), semantic_shape=(1, 6144, 1024), local_shape=(1, 6144, 1024), padded_shape=(1, 6144, 1024), launch_shape=(1, 6144, 1024), dtype="fp8_e4m3", metadata=(("weight_dtype", "fp8_e4m3"), ("weight_scale_format", "fp8_e8m0")))
    qm_tqp = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", p50_us=148.53, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0", "output": "bf16"}, shape={"m": 1, "n": 6144, "k": 1024, "dtype": "fp8_e4m3"}, extra_fields={"kernel_breakdown": [{"name": "TransQuantParamV2"}]})
    qm_exec = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", p50_us=4.65, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0", "output": "bf16"}, shape={"m": 1, "n": 6144, "k": 1024, "dtype": "fp8_e4m3"}, extra_fields={"executed_weight_scale_dtype": "fp32"})
    qm_ok = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", p50_us=4.65, dtypes={"input": "fp8_e4m3", "weight": "mxfp4", "weight_scale": "fp8_e8m0", "output": "bf16"}, shape={"m": 1, "n": 6144, "k": 1024, "dtype": "mxfp4"})
    qm_v = _make_bound_case(sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5", p50_us=148.53, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0", "output": "bf16"}, shape={"m": 1, "n": 6144, "k": 1024, "dtype": "fp8_e4m3"}, extra_fields={"mxfp8_scale_e8m0_verified": True})
    assert dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, qm_tqp).metadata)["weight_scale_format"] == "fp32" and dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, qm_exec).metadata)["weight_scale_format"] == "fp32"
    assert dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, qm_ok).metadata)["weight_scale_format"] == "fp8_e8m0" and dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, qm_v).metadata)["weight_scale_format"] == "fp8_e8m0"
