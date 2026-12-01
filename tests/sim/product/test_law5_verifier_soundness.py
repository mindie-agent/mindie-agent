# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 soundness tests for the Law 5 silicon verifier.

[Role] Lock held-out outcome independence in quant-matmul weight-scale resolution,
  physical lower/upper bounds on ACLGraph shell consistency, per-invocation
  operator module tracing without cross-case cache or global event restarts,
  full multi-resource ``L*`` accounting alongside transport bounds, frozen-grid
  sole ownership of regimes and ``alltoallv`` ``primary_x``/API bytes,
  parent-side hard ``SIGKILL`` worker watchdog recovery and strided shard order,
  atomic GEMM operand/scale ABI rebinding, grouped-GEMM histogram and active-bank
  conservation, per-tensor rotary broadcast accounting, singleton-rank standalone
  execution evidence binding, unmapped native MC2 CLI routing, and deterministic
  parallel byte-chunked campaign store ingestion.
[Invariants] Strictly deterministic Tier 0 tests using synthetic fixtures and
  ``tmp_path``; zero private host paths, zero network calls, zero ``time.sleep``.
[Timeouts & Locks] Fast bounded checks (<3s total); no external locks or device
  contexts.
[Side-Effect Policy] Writes only inside pytest ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import signal
import sys
import time
from typing import Any

import pytest

from _support.axes import DUAL_DIE_SKU, GEN5_DT_SKU

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "sim"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_law5_silicon_bands as verifier  # noqa: E402
from mindie_agent.sim import compose_case, parse_case  # noqa: E402
from mindie_agent.sim.observations.campaign_reconcile import nominal_spec_for_sku  # noqa: E402
from mindie_agent.sim.schema.bench_matrix import (  # noqa: E402
    CampaignCaseRecord,
    CanonicalKernelKey,
)
from mindie_agent.sim.schema.operators import OpSpec  # noqa: E402

pytestmark = pytest.mark.tier0


def _make_sample(
    *,
    case_id: str,
    sku: str = DUAL_DIE_SKU,
    soc_arch: str = "A3",
    level: str = "L1",
    kind: str = "operator",
    family: str = "gemm",
    bench_builder: str = "matmul",
    upstream_abi: str = "aclnnMatmul",
    capture_mode: str = "eager",
    p50_us: float = 100.0,
    pred_us: float = 101.0,
    l_star_us: float = 60.0,
    cv_pct: float = 0.5,
    band: str = verifier.BAND_A,
    primary_x: int = 1024,
    is_dense_gemm: bool = True,
    gemm_tiles: int | None = 128,
    regime: str = "",
    regime_frozen: bool = False,
    env_fingerprint_id: str = "",
    m2_disposition: str = verifier.M2_DISPOSITION_BARE_ELIGIBLE,
    cold_coverage_verified: bool = True,
    empty_control_p50_us: float | None = None,
    empty_control_band_us: float | None = None,
) -> verifier.ScoredSample:
    raw_ape, eff_ape = verifier.effective_ape_pct(pred_us, p50_us, band)
    return verifier.ScoredSample(
        case_id=case_id,
        sku=sku,
        soc_arch=soc_arch,
        level=level,
        kind=kind,
        family=family,
        bench_builder=bench_builder,
        upstream_abi=upstream_abi,
        capture_mode=capture_mode,
        p50_us=p50_us,
        pred_us=pred_us,
        l_star_us=l_star_us,
        cv_pct=cv_pct,
        observed_clock_mhz=1650.0,
        raw_ape_pct=raw_ape,
        effective_ape_pct=eff_ape,
        band=band,
        primary_x=primary_x,
        is_dense_gemm=is_dense_gemm,
        gemm_tiles=gemm_tiles,
        work_bytes=0.0,
        regime=regime,
        regime_frozen=regime_frozen,
        fixed_slice_key="slice0",
        env_fingerprint_id=env_fingerprint_id,
        timing_mode="stream_saturated",
        cold_coverage_verified=cold_coverage_verified,
        m2_disposition=m2_disposition,
        empty_control_p50_us=empty_control_p50_us,
        empty_control_band_us=empty_control_band_us,
    )


def _make_bound_case(
    *,
    sku: str = DUAL_DIE_SKU,
    soc_arch: str = "A3",
    level: str = "L1",
    kind: str = "operator",
    bench_builder: str = "rms_norm",
    upstream_abi: str = "torch_npu.npu_rms_norm",
    capture_mode: str = "eager",
    p50_us: float = 20.0,
    shape: dict[str, object] | None = None,
    dtypes: dict[str, str] | None = None,
    quant_meta: dict[str, object] | None = None,
    ordered_ranks: tuple[int, ...] | None = None,
    link_tiers: tuple[str, ...] | None = None,
    collective_algorithm: str | None = None,
    split_sizes: tuple[int, ...] | None = None,
    env_fingerprint_id: str = "env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd",
    extra_fields: dict[str, object] | None = None,
) -> verifier.BoundCampaignCase:
    abi_backend = "hccl_mc2" if kind == "collective" else "cann_aclnn"
    ranks = tuple(ordered_ranks) if ordered_ranks is not None else (0,)
    ck = CanonicalKernelKey(
        kind=kind,
        sku=sku,
        soc_arch=soc_arch,
        abi_backend=abi_backend,
        upstream_abi=upstream_abi,
        bench_builder=bench_builder,
        canonical_shapes=dict(shape or {}),
        dtypes=dict(dtypes or {"input": "bf16"}),
        layouts={"input": "ND"},
        capture_mode=capture_mode,
        quant_meta=dict(quant_meta or {}),
        ordered_rank_placement=(ranks if len(ranks) > 1 else None),
        link_tiers=link_tiers,
        collective_algorithm=collective_algorithm,
        split_sizes=split_sizes,
    )
    case_rec = CampaignCaseRecord(
        acquisition_uid="acq-soundness",
        case_id=ck.case_id(),
        canonical_key_digest=ck.digest(),
        boundary="device_kernel",
        split="heldout",
        status="ok",
        qualified=True,
        timing_mode="stream_saturated",
        capture_mode=capture_mode,
        clock_operator="elapsed_span",
        residency="cold_hbm",
        rank=ranks[0],
        participating_ranks=ranks,
        timed_nodes=("n0",),
        p50_us=p50_us,
        p99_us=p50_us,
        p90_us=p50_us,
        cv_pct=1.0,
        samples_count=10,
        observed_clock_mhz=1650.0,
        capture_uri="capture://test/trace",
        raw_sha256="0" * 64,
        actual_executed_shape=dict(shape or {}),
        upstream_abi=upstream_abi,
        abi_backend=abi_backend,
        bench_builder=bench_builder,
        traced_interval_verified=True,
        cold_coverage_verified=True,
        extra_fields=dict(extra_fields or {}),
    )
    return verifier.BoundCampaignCase(
        case=case_rec,
        canonical_key=ck,
        level=level,
        normalized_clock_mhz=1650.0,
        env_fingerprint_id=env_fingerprint_id,
        timer="event",
    )


def _watchdog_stub_worker(payload: str) -> str:
    if payload == "hang_ignore_sigalrm":
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
        if hasattr(signal, "pause"):
            while True:
                signal.pause()
        while True:
            pass
    if payload == "raise_err":
        raise ValueError("synthetic_worker_fault")
    return f"ok:{payload}"


def _strided_shard_stub(
    payload: tuple[list[verifier.BoundCampaignCase], dict[str, Any], Any],
) -> tuple[list[verifier.ScoredSample], list[str]]:
    chunk, _nom, _fg = payload
    out_s: list[verifier.ScoredSample] = []
    out_e: list[str] = []
    for rec in chunk:
        if rec.canonical_key.bench_builder == "bogus_shard_op":
            out_e.append(f"unknown_fabric_builder:{rec.case.case_id}:bogus_shard_op")
        else:
            out_s.append(
                _make_sample(
                    case_id=rec.case.case_id,
                    primary_x=int(rec.canonical_key.canonical_shapes.get("bytes", 1)),
                )
            )
    return out_s, out_e


def _hanging_shard_stub(
    payload: tuple[list[verifier.BoundCampaignCase], dict[str, Any], Any],
) -> tuple[list[verifier.ScoredSample], list[str]]:
    chunk, _nom, _fg = payload
    if any(rec.canonical_key.bench_builder == "hang_shard_op" for rec in chunk):
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
        if hasattr(signal, "pause"):
            while True:
                signal.pause()
        while True:
            pass
    return [
        _make_sample(
            case_id=rec.case.case_id,
            primary_x=int(rec.canonical_key.canonical_shapes.get("bytes", 1)),
        )
        for rec in chunk
    ], []


def test_quant_matmul_scale_format_rejects_heldout_p50_leakage() -> None:
    """Lock zero held-out p50 leakage in A5 quant_matmul scale resolution and explicit ambiguous-scale mismatch."""
    qm_spec = OpSpec(
        op_id="s0.l0.output",
        family="gemm",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(1, 6144, 1024),
        local_shape=(1, 6144, 1024),
        padded_shape=(1, 6144, 1024),
        launch_shape=(1, 6144, 1024),
        dtype="fp8_e4m3",
        metadata=(("weight_dtype", "fp8_e4m3"), ("weight_scale_format", "fp8_e8m0")),
    )
    base_dtypes = {
        "input": "fp8_e4m3",
        "weight": "fp8_e4m3",
        "weight_scale": "fp8_e8m0",
        "output": "bf16",
    }
    base_shape = {"m": 1, "n": 6144, "k": 1024, "dtype": "fp8_e4m3"}
    # Vary ONLY held-out p50_us across the old 141.498 us threshold -> bound spec & defect MUST be identical.
    rec_lo = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=12.0, dtypes=base_dtypes, shape=base_shape,
    )
    rec_hi = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=250.0, dtypes=base_dtypes, shape=base_shape,
    )
    spec_lo = verifier._align_l1_op_spec_to_executed_shape(qm_spec, rec_lo)
    spec_hi = verifier._align_l1_op_spec_to_executed_shape(qm_spec, rec_hi)
    assert spec_lo == spec_hi
    assert dict(spec_hi.metadata)["weight_scale_format"] == "fp8_e8m0"

    defect_lo = verifier.detect_v2_profiler_builder_defect(rec_lo)
    defect_hi = verifier.detect_v2_profiler_builder_defect(rec_hi)
    assert defect_lo is not None and defect_hi is not None
    assert defect_lo[0] == verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE
    assert defect_hi[0] == verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE
    assert verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE in verifier.HISTORICAL_V2_DEFECT_MISMATCH_REASONS
    assert verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE in verifier.BENCHMARK_MISMATCH_REASONS
    msum = verifier.summarize_benchmark_contract_mismatches([
        {"case_id": rec_hi.case.case_id, "reason": verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE},
    ])
    assert msum["by_reason"][verifier.MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE] == 1

    # Explicit metadata provenance resolves cleanly with zero defect regardless of p50_us.
    rec_tqp = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=5.0, dtypes=base_dtypes, shape=base_shape,
        extra_fields={"kernel_breakdown": [{"name": "TransQuantParamV2"}]},
    )
    rec_exec = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=5.0, dtypes=base_dtypes, shape=base_shape,
        extra_fields={"executed_weight_scale_dtype": "fp32"},
    )
    rec_verified = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=250.0, dtypes=base_dtypes, shape=base_shape,
        extra_fields={"mxfp8_scale_e8m0_verified": True},
    )
    rec_a3 = _make_bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5", p50_us=250.0, dtypes=base_dtypes, shape=base_shape,
    )
    assert verifier.detect_v2_profiler_builder_defect(rec_tqp) is None
    assert verifier.detect_v2_profiler_builder_defect(rec_exec) is None
    assert verifier.detect_v2_profiler_builder_defect(rec_verified) is None
    assert verifier.detect_v2_profiler_builder_defect(rec_a3) is None
    assert dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, rec_tqp).metadata)["weight_scale_format"] == "fp32"
    assert dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, rec_exec).metadata)["weight_scale_format"] == "fp32"
    assert dict(verifier._align_l1_op_spec_to_executed_shape(qm_spec, rec_verified).metadata)["weight_scale_format"] == "fp8_e8m0"

    # Rebinding an FP32 TensorPrecisionABI to executed fp8_e8m0 must update weight_scale_bytes to 1.
    from mindie_agent.sim.schema.operators import TensorPrecisionABI

    fp32_abi = TensorPrecisionABI(
        "fp8", "fp8_e4m3", weight_dtype="fp8_e4m3", weight_scale_dtype="fp32", weight_scale_bytes=4,
    )
    qm_with_abi = dataclasses.replace(qm_spec, precision_abi=fp32_abi, local_shape=(1, 256, 128), semantic_shape=(1, 256, 128), padded_shape=(1, 256, 128), launch_shape=(1, 256, 128))
    rec_e8m0 = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", bench_builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5",
        shape={"m": 1, "n": 256, "k": 128}, dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0"},
        extra_fields={"executed_weight_scale_dtype": "fp8_e8m0"},
    )
    rebound_abi = verifier._align_l1_op_spec_to_executed_shape(qm_with_abi, rec_e8m0).precision_abi
    assert rebound_abi is not None
    assert (rebound_abi.weight_scale_dtype, rebound_abi.weight_scale_bytes) == ("fp8_e8m0", 1)
    assert rebound_abi.linear_method == "mx_fp8"


def test_aclgraph_shell_consistency_enforces_lower_and_upper_physical_bounds() -> None:
    """Lock physical shell bounds: bare pred <= obs + tol, matched control required, and obs <= pred + ctrl + noise."""
    a5_fp = next(iter(verifier.A5_SINGLE_ENV_FINGERPRINTS))
    a3_fp = next(iter(verifier.A3_CLEAN_ACLGRAPH_ENV_FINGERPRINTS))
    shell_ok = _make_sample(
        case_id="sh-ok", sku=GEN5_DT_SKU, soc_arch="A5", capture_mode="aclgraph",
        p50_us=16.0, pred_us=4.0, l_star_us=2.0, cv_pct=0.5, band=verifier.BAND_C,
        env_fingerprint_id=a5_fp, m2_disposition=verifier.M2_DISPOSITION_SHELL_DIAGNOSTIC,
    )
    shell_a3_ok = _make_sample(
        case_id="sh-a3", sku=DUAL_DIE_SKU, soc_arch="A3", capture_mode="aclgraph",
        p50_us=10.5, pred_us=3.0, l_star_us=1.5, cv_pct=0.5, band=verifier.BAND_C,
        env_fingerprint_id=a3_fp, m2_disposition=verifier.M2_DISPOSITION_SHELL_DIAGNOSTIC,
    )
    # Bare prediction exceeding measured replay + noise MUST fail (obs=32, pred=48).
    shell_over_pred = dataclasses.replace(shell_ok, case_id="sh-over", p50_us=32.0, pred_us=48.0, l_star_us=10.0)
    # Measured replay vastly exceeding pred + empty_graph_ctrl + noise MUST fail (obs=1000, pred=4).
    shell_under_pred = dataclasses.replace(shell_ok, case_id="sh-under", p50_us=1000.0, pred_us=4.0, l_star_us=2.0)
    # Unknown/unmatched env fingerprint MUST fail closed (no heuristic arch fallback).
    shell_unknown_fp = dataclasses.replace(shell_ok, case_id="sh-unk", env_fingerprint_id="env-unknown-950")
    shell_empty_fp = dataclasses.replace(shell_ok, case_id="sh-empty", env_fingerprint_id="")
    shell_pred_lt_lstar = dataclasses.replace(shell_ok, case_id="sh-lt", pred_us=1.5, l_star_us=2.0)

    assert verifier._is_aclgraph_shell_consistent(shell_ok) is True
    assert verifier._is_aclgraph_shell_consistent(shell_a3_ok) is True
    assert verifier._is_aclgraph_shell_consistent(shell_over_pred) is False
    assert verifier._is_aclgraph_shell_consistent(shell_under_pred) is False
    assert verifier._is_aclgraph_shell_consistent(shell_unknown_fp) is False
    assert verifier._is_aclgraph_shell_consistent(shell_empty_fp) is False
    assert verifier._is_aclgraph_shell_consistent(shell_pred_lt_lstar) is False

    bare = _make_sample(case_id="bare-0", sku=GEN5_DT_SKU, soc_arch="A5", p50_us=100.0, pred_us=101.0, l_star_us=60.0)
    assert verifier.evaluate_group_samples([bare, shell_ok], aic_count=24)["passed"] is True
    for bad_shell in (shell_over_pred, shell_under_pred, shell_unknown_fp):
        assert verifier.evaluate_group_samples([bare, bad_shell], aic_count=24)["passed"] is False
        rec_sh = _make_bound_case(
            sku=GEN5_DT_SKU, soc_arch="A5", capture_mode="aclgraph",
            p50_us=bad_shell.p50_us, shape={"tokens": 16, "width": 512},
            env_fingerprint_id=bad_shell.env_fingerprint_id,
        )
        nom_a5 = nominal_spec_for_sku(GEN5_DT_SKU)
        recs = {rec_sh.case.case_id: rec_sh}
        fgrid = verifier.freeze_evaluation_grid(recs, {GEN5_DT_SKU: nom_a5}, planned_case_ids=[rec_sh.case.case_id])
        cov = verifier.compute_required_point_coverage(
            recs,
            [rec_sh.case.case_id],
            fgrid,
            [dataclasses.replace(bad_shell, case_id=rec_sh.case.case_id)],
            [],
            [],
            {},
        )
        assert cov["verified_shell_diagnostic_count"] == 0 and cov["coverage_complete"] is False

    # Matched empty_controls_by_env frozen at grid time must persist into shell scoring & coverage.
    fp_ctrl = "env-matched-custom-control"
    rec_ctrl = _make_bound_case(
        sku=GEN5_DT_SKU, soc_arch="A5", capture_mode="aclgraph",
        p50_us=35.0, env_fingerprint_id=fp_ctrl, shape={"tokens": 1, "width": 64},
    )
    cid_ctrl = rec_ctrl.case.case_id
    fgrid_ctrl = verifier.freeze_evaluation_grid(
        {cid_ctrl: rec_ctrl}, {}, empty_controls_by_env={fp_ctrl: (20.0, 1.0)},
    )
    fspec_ctrl = fgrid_ctrl[cid_ctrl]
    assert fspec_ctrl.m2_disposition == verifier.M2_DISPOSITION_SHELL_DIAGNOSTIC
    assert fspec_ctrl.empty_control_p50_us == 20.0 and fspec_ctrl.empty_control_band_us == 1.0
    s_ctrl = _make_sample(
        case_id=cid_ctrl, sku=GEN5_DT_SKU, soc_arch="A5", capture_mode="aclgraph",
        p50_us=35.0, pred_us=15.0, l_star_us=2.0, cv_pct=0.0, env_fingerprint_id=fp_ctrl,
        m2_disposition=fspec_ctrl.m2_disposition,
        empty_control_p50_us=fspec_ctrl.empty_control_p50_us,
        empty_control_band_us=fspec_ctrl.empty_control_band_us,
    )
    assert verifier._is_aclgraph_shell_consistent(s_ctrl) is True
    assert verifier._is_aclgraph_shell_consistent(dataclasses.replace(s_ctrl, p50_us=36.5)) is False
    assert verifier.evaluate_group_samples([s_ctrl], aic_count=32)["passed"] is True
    s_ctrl_plain = dataclasses.replace(s_ctrl, empty_control_p50_us=None, empty_control_band_us=None)
    cov_ctrl = verifier.compute_required_point_coverage(
        {cid_ctrl: rec_ctrl}, [cid_ctrl], fgrid_ctrl, [s_ctrl_plain], [], [], {},
    )
    assert cov_ctrl["verified_shell_diagnostic_count"] == 1 and cov_ctrl["coverage_complete"] is True


def test_per_invocation_operator_module_tracing_without_cross_case_cache_or_restart(tmp_path: Path) -> None:
    """Lock exact per-invocation module tracing with zero cross-case cache and zero global restart_events."""
    assert not hasattr(verifier, "_ENTERED_MODULE_TRACE_CACHE")
    assert not hasattr(verifier, "_call_with_cached_module_trace")

    root = tmp_path.resolve()
    mod_a = root / "mindie_agent" / "sim" / "prediction" / "operators" / "fam_a" / "mod_a.py"
    mod_b = root / "mindie_agent" / "sim" / "prediction" / "operators" / "fam_b" / "mod_b.py"
    mod_a.parent.mkdir(parents=True, exist_ok=True)
    mod_b.parent.mkdir(parents=True, exist_ok=True)
    src_a = "def run_a():\n    return 'a'\n"
    src_b = "def run_b():\n    return 'b'\n"
    mod_a.write_text(src_a, encoding="utf-8")
    mod_b.write_text(src_b, encoding="utf-8")
    ns_a: dict[str, Any] = {}
    ns_b: dict[str, Any] = {}
    exec(compile(src_a, str(mod_a), "exec"), ns_a)
    exec(compile(src_b, str(mod_b), "exec"), ns_b)
    fn_a = ns_a["run_a"]
    fn_b = ns_b["run_b"]

    res_a1, mods_a1 = verifier._trace_entered_operator_modules(root, fn_a)
    res_b1, mods_b1 = verifier._trace_entered_operator_modules(root, fn_b)
    res_a2, mods_a2 = verifier._trace_entered_operator_modules(root, fn_a)
    res_plain, mods_plain = verifier._trace_entered_operator_modules(root, lambda: "plain")
    assert res_a1 == "a" and mods_a1 == ("mindie_agent/sim/prediction/operators/fam_a/mod_a.py",)
    assert res_b1 == "b" and mods_b1 == ("mindie_agent/sim/prediction/operators/fam_b/mod_b.py",)
    assert res_a2 == "a" and mods_a2 == ("mindie_agent/sim/prediction/operators/fam_a/mod_a.py",)
    assert res_plain == "plain" and mods_plain == ()

    mon = getattr(sys, "monitoring", None)
    if mon is not None:
        other_id = next(
            (tid for tid in (3, 4, mon.OPTIMIZER_ID) if tid != mon.PROFILER_ID and mon.get_tool(tid) is None),
            None,
        )
        assert other_id is not None
        seen_probe = [0]

        def _probe() -> int:
            return 42

        def _other_cb(code: Any, _offset: int) -> Any:
            if code is _probe.__code__:
                seen_probe[0] += 1
                return mon.DISABLE
            return None

        mon.use_tool_id(other_id, "test_other_monitor")
        try:
            mon.register_callback(other_id, mon.events.PY_START, _other_cb)
            mon.set_events(other_id, mon.events.PY_START)
            assert _probe() == 42 and seen_probe[0] == 1
            assert _probe() == 42 and seen_probe[0] == 1
            _res_m, mods_m = verifier._trace_entered_operator_modules(root, fn_a)
            assert mods_m == ("mindie_agent/sim/prediction/operators/fam_a/mod_a.py",)
            # Must NOT call restart_events(), so other_id's DISABLE state on _probe remains intact.
            assert _probe() == 42 and seen_probe[0] == 1
        finally:
            mon.set_events(other_id, 0)
            mon.register_callback(other_id, mon.events.PY_START, None)
            mon.free_tool_id(other_id)

        if mon.get_tool(mon.PROFILER_ID) is None:
            mon.use_tool_id(mon.PROFILER_ID, "test_occupied_profiler")
            try:
                _res_fb, mods_fb = verifier._trace_entered_operator_modules(root, fn_b)
                assert mods_fb == ("mindie_agent/sim/prediction/operators/fam_b/mod_b.py",)
            finally:
                mon.free_tool_id(mon.PROFILER_ID)

    # Identical bytecode in distinct operator files must never collide in the filename cache.
    from types import FunctionType

    dup_paths = [f"mindie_agent/sim/prediction/operators/{fam}/op.py" for fam in ("dup_a", "dup_b")]
    dup_fns = [
        FunctionType(compile("lambda: 7", str(root / rel), "eval").co_consts[0], {})
        for rel in dup_paths
    ]
    assert dup_fns[0].__code__ == dup_fns[1].__code__
    assert dup_fns[0].__code__.co_filename != dup_fns[1].__code__.co_filename
    assert [verifier._trace_entered_operator_modules(root, fn)[1] for fn in dup_fns] == [(p,) for p in dup_paths]
    # Executing module-level code in dup_a must neither be credited nor poison function entries.
    mod_code = compile("x = 1", str(root / dup_paths[0]), "exec")
    assert verifier._trace_entered_operator_modules(root, lambda: exec(mod_code, {}))[1] == ()
    assert verifier._trace_entered_operator_modules(root, dup_fns[0])[1] == (dup_paths[0],)


def test_multi_resource_l_star_preserves_compute_and_hbm_with_transport_bound() -> None:
    """Lock full multi-resource L* = max(cube, vector, hbm_r, hbm_w, transport, h2d, d2h) without early return."""
    parsed = parse_case(compose_case("qwen3-32b", hardware=GEN5_DT_SKU, tp=4, dp=1, ep=1, pp=1, layers=1))
    mix_spec = OpSpec(
        op_id="s0.l0.mc2_mix",
        family="mc2",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(1024, 4096, 4096),
        local_shape=(1024, 4096, 4096),
        padded_shape=(1024, 4096, 4096),
        launch_shape=(1024, 4096, 4096),
        flops=2.0 * 1024 * 4096 * 4096,
        hbm_bytes=64e6,
        mte2_bytes=48e6,
        mte3_bytes=16e6,
        link_bytes=1024.0,
        dtype="bf16",
    )
    compute_svc = {"cube": 2.0 * 1024 * 4096 * 4096, "hbm_read_bytes": 48e6, "hbm_write_bytes": 16e6}
    l_star_compute_only = verifier._compute_op_row_l_star_us(
        parsed, mix_spec, {"declared_service": compute_svc}, replica=0,
    )
    l_star_with_small_transport = verifier._compute_op_row_l_star_us(
        parsed, mix_spec, {"transport_bound_ms": 0.001, "declared_service": compute_svc}, replica=0,
    )
    assert l_star_compute_only > 1.0
    assert l_star_with_small_transport == pytest.approx(l_star_compute_only)

    l_star_hbm = verifier._compute_op_row_l_star_us(
        parsed,
        mix_spec,
        {"transport_bound_ms": 0.001, "declared_service": {"hbm_read_bytes": 128e6, "hbm_write_bytes": 64e6}},
        replica=0,
    )
    assert l_star_hbm > 10.0

    from fractions import Fraction
    from mindie_agent.sim.schema.step import inward_floor_ns

    l_star_transport_dom = verifier._compute_op_row_l_star_us(
        parsed,
        mix_spec,
        {"transport_bound_ms": 0.5, "declared_service": {"cube": 1e6, "hbm_read_bytes": 1024.0}},
        replica=0,
    )
    assert l_star_transport_dom == pytest.approx(float(inward_floor_ns(Fraction(500_000))) / 1000.0)

    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    ar_rec = _make_bound_case(
        kind="collective", bench_builder="all_reduce", upstream_abi="HcclAllreduce", p50_us=80.0,
        shape={"bytes": 1 << 20, "group_size": 4, "dtype": "bf16"}, ordered_ranks=(0, 1, 2, 3),
        collective_algorithm="ring",
    )
    fab_s, fab_e = verifier.evaluate_fabric_collectives([ar_rec], {DUAL_DIE_SKU: nom_a3})
    assert fab_e == [] and len(fab_s) == 1
    assert fab_s[0].pred_us >= fab_s[0].l_star_us > 0.0

    # Canonical physical host_solo/host_rc demand keys must match legacy h2d/d2h L* bounds.
    from mindie_agent.sim.prediction.collectives.ports import host_transfer_demand

    xfer_bytes = 1 << 20
    for direction in ("h2d", "d2h"):
        svc = host_transfer_demand(parsed.machine, parsed.machine.dies[0], direction, xfer_bytes)
        assert any(k.startswith(f"host_solo:{direction}") for k in svc)
        host_spec = OpSpec(
            "s0.l0.host_xfer", "engram_rh2d", "decode", 0, 0, (),
            (xfer_bytes,), (xfer_bytes,), (xfer_bytes,), (xfer_bytes,),
            dtype="bf16", metadata=(("resource_work", svc),),
        )
        phys_us = verifier._compute_op_row_l_star_us(parsed, host_spec, {"declared_service": svc})
        legacy_us = verifier._compute_op_row_l_star_us(parsed, host_spec, {"declared_service": {direction: xfer_bytes}})
        assert phys_us == pytest.approx(legacy_us) and phys_us > 0.0
    multi_svc = host_transfer_demand(parsed.machine, parsed.machine.dies[0], "h2d", xfer_bytes, dies=parsed.machine.dies)
    multi_us = verifier._compute_op_row_l_star_us(parsed, mix_spec, {"declared_service": multi_svc})
    single_us = verifier._compute_op_row_l_star_us(parsed, mix_spec, {"declared_service": {"h2d": xfer_bytes}})
    assert multi_us >= single_us > 0.0


def test_frozen_grid_sole_publisher_of_regimes_and_alltoallv_primary_x() -> None:
    """Lock immutable frozen regimes across dropped targets and exact alltoallv API bytes / primary_x."""
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    r0 = _make_bound_case(bench_builder="rms_norm", p50_us=10.0, shape={"tokens": 10, "width": 1})
    r1 = _make_bound_case(bench_builder="rms_norm", p50_us=20.0, shape={"tokens": 20, "width": 1})
    r2 = _make_bound_case(bench_builder="rms_norm", p50_us=30.0, shape={"tokens": 30, "width": 1})
    recs = {r.case.case_id: r for r in (r0, r1, r2)}
    fgrid = verifier.freeze_evaluation_grid(recs, {DUAL_DIE_SKU: nom_a3}, planned_case_ids=list(recs))
    assert fgrid[r0.case.case_id].regime == verifier.REGIME_SMALL
    assert fgrid[r1.case.case_id].regime == verifier.REGIME_KNEE
    assert fgrid[r2.case.case_id].regime == verifier.REGIME_LARGE

    # Dropping r2 during evaluation MUST NOT mutate r1's frozen M-Knee regime into Large.
    s0 = _make_sample(
        case_id=r0.case.case_id, family="rmsnorm", bench_builder="rms_norm",
        p50_us=10.0, pred_us=10.0, l_star_us=5.0, band=verifier.BAND_C,
        primary_x=fgrid[r0.case.case_id].primary_x, is_dense_gemm=False, gemm_tiles=None,
        regime=fgrid[r0.case.case_id].regime, regime_frozen=True,
    )
    s1 = _make_sample(
        case_id=r1.case.case_id, family="rmsnorm", bench_builder="rms_norm",
        p50_us=20.0, pred_us=20.0, l_star_us=10.0, band=verifier.BAND_C,
        primary_x=fgrid[r1.case.case_id].primary_x, is_dense_gemm=False, gemm_tiles=None,
        regime=fgrid[r1.case.case_id].regime, regime_frozen=True,
    )
    grp = verifier.evaluate_group_samples([s0, s1], aic_count=nom_a3.aic_count)
    assert s0.regime == verifier.REGIME_SMALL and s1.regime == verifier.REGIME_KNEE
    assert verifier.REGIME_KNEE in grp["regimes"] and verifier.REGIME_LARGE not in grp["regimes"]
    verifier.assign_regimes([s0, s1], nom_a3.aic_count)
    assert s1.regime == verifier.REGIME_KNEE

    # Explicit populated regimes without regime_frozen=True are also preserved (no scoring-time overwrite).
    u0 = _make_sample(
        case_id="u0", primary_x=10, is_dense_gemm=False, gemm_tiles=None,
        regime=verifier.REGIME_SMALL, regime_frozen=False,
    )
    u1 = _make_sample(
        case_id="u1", primary_x=20, is_dense_gemm=False, gemm_tiles=None,
        regime=verifier.REGIME_KNEE, regime_frozen=False,
    )
    verifier.evaluate_group_samples([u0, u1], aic_count=24)
    assert u1.regime == verifier.REGIME_KNEE

    # alltoallv decode returns total per-rank API bytes while keeping off-diagonal wire bytes distinct.
    bal_a2av = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV", p50_us=42.0,
        shape={
            "bytes": 32768, "input_bytes": 32768, "output_bytes": 32768,
            "elements": 16384, "output_elements": 16384, "group_size": 8, "dtype": "bf16",
        },
        dtypes={"input": "bf16"}, ordered_ranks=(0, 1, 2, 3, 4, 5, 6, 7),
    )
    peer_d, local_b, offdiag, avg_wire, api_bytes, _meta = verifier.decode_alltoallv_peer_traffic(
        bal_a2av, (0, 1, 2, 3, 4, 5, 6, 7),
    )
    assert peer_d["kind"] == "matrix" and all(offdiag[i][i] == 0 for i in range(8))
    assert local_b == (4096,) * 8
    assert api_bytes == pytest.approx(32768.0)
    assert avg_wire == pytest.approx(28672.0)

    # evaluate_fabric_collectives preserves fspec.primary_x and fspec.regime verbatim.
    skew_a2av = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV", p50_us=95.0,
        shape={"bytes": 4096, "group_size": 4, "split_style": "skew_circulant", "dtype": "bf16"},
        dtypes={"input": "bf16"}, ordered_ranks=(0, 1, 2, 3), split_sizes=(64, 256, 512, 1024),
    )
    fgrid_fab = verifier.freeze_evaluation_grid(
        {skew_a2av.case.case_id: skew_a2av}, {DUAL_DIE_SKU: nom_a3}, planned_case_ids=[skew_a2av.case.case_id],
    )
    fab_s, fab_e = verifier.evaluate_fabric_collectives(
        [skew_a2av], {DUAL_DIE_SKU: nom_a3}, frozen_grid=fgrid_fab,
    )
    assert fab_e == [] and len(fab_s) == 1
    assert fab_s[0].primary_x == fgrid_fab[skew_a2av.case.case_id].primary_x == 4096
    assert fab_s[0].regime == fgrid_fab[skew_a2av.case.case_id].regime
    assert fab_s[0].regime_frozen is True

    # Split-only all_to_all_v without scalar bytes freezes primary_x from decoded API bytes.
    split_only_sm = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV",
        ordered_ranks=(0, 1), split_sizes=(64, 64),
        shape={"group_size": 2, "dtype": "bf16", "split_style": "uniform"},
    )
    split_only_lg = _make_bound_case(
        kind="collective", bench_builder="all_to_all_v", upstream_abi="hcclAlltoAllV",
        ordered_ranks=(0, 1), split_sizes=(128, 128),
        shape={"group_size": 2, "dtype": "bf16", "split_style": "uniform"},
    )
    split_recs = {r.case.case_id: r for r in (split_only_sm, split_only_lg)}
    fgrid_split = verifier.freeze_evaluation_grid(split_recs, {})
    assert verifier.decode_alltoallv_peer_traffic(split_only_sm, (0, 1))[4] == 256.0
    assert fgrid_split[split_only_sm.case.case_id].primary_x == 256
    assert fgrid_split[split_only_lg.case.case_id].primary_x == 512


def test_hard_sigkill_worker_watchdog_terminates_stuck_worker_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock parent-side hard SIGKILL watchdog on SIGALRM-ignoring workers and strided shard order."""
    t0 = time.monotonic()
    indexed_tasks = [
        (0, "a"),
        (1, "hang_ignore_sigalrm"),
        (2, "b"),
        (3, "raise_err"),
        (4, "c"),
    ]
    results = verifier._run_tasks_with_hard_watchdog(
        _watchdog_stub_worker,
        indexed_tasks,
        workers=2,
        task_timeout_s=0.3,
        timeout_error_factory=lambda idx, payload, t: f"killed:{idx}:{payload}:{t}",
        worker_error_factory=lambda idx, payload, exc: f"err:{idx}:{payload}:{exc}",
        grace_s=0.1,
        poll_s=0.05,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    assert results[0] == "ok:a"
    assert results[1] == "killed:1:hang_ignore_sigalrm:0.3"
    assert results[2] == "ok:b"
    assert results[3].startswith("err:3:raise_err:ValueError:synthetic_worker_fault")
    assert results[4] == "ok:c"

    # Strided shard dispatch reassembles samples and errors in exact original record order.
    recs_5 = [
        _make_bound_case(
            kind="collective",
            bench_builder=("bogus_shard_op" if idx in {1, 4} else "all_reduce"),
            upstream_abi="HcclAllreduce",
            shape={"bytes": 4096 * (idx + 1), "group_size": 2},
            ordered_ranks=(0, 1),
        )
        for idx in range(5)
    ]
    samples, errs = verifier._dispatch_record_shards(
        _strided_shard_stub, recs_5, {}, None, workers=2, cell_timeout_s=10,
    )
    assert [s.case_id for s in samples] == [recs_5[0].case.case_id, recs_5[2].case.case_id, recs_5[3].case.case_id]
    assert len(errs) == 2
    assert recs_5[1].case.case_id in errs[0] and recs_5[4].case.case_id in errs[1]

    # Killed strided shard records explicit case-id errors for 100% ledger conservation.
    monkeypatch.setattr(verifier, "_HARD_WATCHDOG_GRACE_S", 0.1)
    monkeypatch.setattr(verifier, "_HARD_WATCHDOG_POLL_S", 0.05)
    recs_hang = [
        _make_bound_case(
            kind="collective",
            bench_builder=("hang_shard_op" if idx == 0 else "all_reduce"),
            upstream_abi="HcclAllreduce",
            shape={"bytes": 8192 * (idx + 1), "group_size": 2},
            ordered_ranks=(0, 1),
        )
        for idx in range(4)
    ]
    hang_s, hang_e = verifier._dispatch_record_shards(
        _hanging_shard_stub, recs_hang, {}, None, workers=2, cell_timeout_s=0.3,
    )
    # Strided shard 0 owns indices (0, 2); shard 1 owns indices (1, 3).
    assert [s.case_id for s in hang_s] == [recs_hang[1].case.case_id, recs_hang[3].case.case_id]
    assert len(hang_e) == 2
    assert hang_e[0].startswith(f"shard_watchdog_killed:{recs_hang[0].case.case_id}:")
    assert hang_e[1].startswith(f"shard_watchdog_killed:{recs_hang[2].case.case_id}:")


def test_gemm_rebind_syncs_operand_ports_precision_abi_and_scale_width() -> None:
    """Lock atomic GEMM operand/scale rebinding, derived scale widths, and conversion prologue parity."""
    from mindie_agent.sim.prediction.evaluation import EvaluationContext
    from mindie_agent.sim.prediction.execution.runner import Execution
    from mindie_agent.sim.prediction.network.cost import CostLedger
    from mindie_agent.sim.prediction.operators.mx_quant_matrix.family_mx_matrix import (
        needs_trans_quant_param_v2,
    )
    from mindie_agent.sim.schema.operators import TensorPrecisionABI

    # 1. Equal-shape BF16 template -> W8A8/FP32 must rebind dtype, weight_dtype, precision_abi, bytes, and trigger prologue.
    bf16_tpl = OpSpec(
        op_id="probe_gemm",
        family="gemm",
        phase="prefill",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(1, 64, 64),
        local_shape=(1, 64, 64),
        padded_shape=(1, 64, 64),
        launch_shape=(1, 64, 64),
        dtype="bf16",
        metadata=(("weight_dtype", "bf16"),),
    )
    w8_rec_eq = _make_bound_case(
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5",
        shape={"m": 1, "n": 64, "k": 64},
        dtypes={"input": "int8", "weight": "int8", "weight_scale": "fp32", "output": "bf16"},
    )
    bound_eq = verifier._align_l1_op_spec_to_executed_shape(bf16_tpl, w8_rec_eq)
    meta_eq = dict(bound_eq.metadata)
    assert bound_eq.dtype == "int8"
    assert meta_eq["weight_dtype"] == "int8" and meta_eq["weight_format"] == "int8"
    assert meta_eq["input_format"] == "int8" and meta_eq["activation_format"] == "int8"
    assert meta_eq["output_dtype"] == "bf16" and meta_eq["weight_scale_format"] == "fp32"
    assert bound_eq.precision_abi is not None
    assert bound_eq.precision_abi.input_dtype == "int8"
    assert bound_eq.precision_abi.weight_dtype == "int8"
    assert bound_eq.precision_abi.weight_scale_dtype == "fp32"
    assert bound_eq.precision_abi.weight_scale_bytes == 4
    assert bound_eq.mte2_bytes == pytest.approx(float(1 * 64 + 64 * 64))
    assert bound_eq.mte3_bytes == pytest.approx(float(1 * 64 * 2))
    assert needs_trans_quant_param_v2(bound_eq) is True

    # Lower rebound W8A8/FP32 on A5 -> emits exactly one TransQuantParamV2 conversion stage.
    parsed_gen5 = parse_case(compose_case("qwen3-32b", hardware=GEN5_DT_SKU, tp=1, layers=1))
    ctx_gen5 = EvaluationContext.create(parsed_gen5)
    exe_gen5 = Execution(
        parsed_gen5, ctx_gen5.cost, recipes=ctx_gen5.bindings.recipes,
        bindings=ctx_gen5.bindings, ledger=CostLedger(), isolated_replica=0, evaluation=ctx_gen5,
    )
    def _collect_stage_names(prog: Any) -> list[str]:
        names: list[str] = []
        while hasattr(prog, "body") and getattr(prog, "body") is not None:
            prog = prog.body
        for st in getattr(prog, "stages", ()) or ():
            names.append(str(getattr(st, "name", "")))
            sub = getattr(st, "program", None)
            if sub is not None:
                names.extend(_collect_stage_names(sub))
        return names

    prep_op, prep_rec = exe_gen5.prepare(bound_eq, 0)
    prog_w8 = exe_gen5.lower_program(exe_gen5._context(prep_op, 0, "local", recipe=prep_rec), prep_rec)
    tqp_stages = [nm for nm in _collect_stage_names(prog_w8) if nm == "trans_quant_param_v2"]
    assert len(tqp_stages) == 1

    # 2. Changed-shape BF16 template -> W8A8/FP32 also updates all ports and bytes cleanly.
    w8_rec_chg = _make_bound_case(
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        bench_builder="quant_matmul",
        upstream_abi="aclnnQuantMatmulV5",
        shape={"m": 4, "n": 128, "k": 64},
        dtypes={"input": "int8", "weight": "int8", "weight_scale": "fp32", "output": "bf16"},
    )
    bound_chg = verifier._align_l1_op_spec_to_executed_shape(bf16_tpl, w8_rec_chg)
    assert bound_chg.local_shape == (4, 128, 64) and bound_chg.dtype == "int8"
    assert dict(bound_chg.metadata)["weight_dtype"] == "int8"
    assert bound_chg.precision_abi is not None and bound_chg.precision_abi.weight_scale_bytes == 4
    assert needs_trans_quant_param_v2(bound_chg) is True

    # 3. Switching FP32 precision_abi -> E8M0 derives 1-byte scale width and emits zero conversions (equal & changed shape).
    fp32_pabi = TensorPrecisionABI(
        linear_method="fp8",
        input_dtype="fp8_e4m3",
        weight_dtype="fp8_e4m3",
        output_dtype="bf16",
        compute_dtype="fp8_e4m3",
        weight_scale_dtype="fp32",
        weight_scale_bytes=4,
    )
    fp8_tpl = OpSpec(
        op_id="probe_fp8",
        family="gemm",
        phase="decode",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(1, 64, 64),
        local_shape=(1, 64, 64),
        padded_shape=(1, 64, 64),
        launch_shape=(1, 64, 64),
        dtype="fp8_e4m3",
        precision_abi=fp32_pabi,
        metadata=(("weight_dtype", "fp8_e4m3"), ("weight_scale_format", "fp32"), ("weight_scale_bytes", 4)),
    )
    for target_shape in ({"m": 1, "n": 64, "k": 64}, {"m": 2, "n": 128, "k": 64}):
        e8m0_rec = _make_bound_case(
            sku=GEN5_DT_SKU,
            soc_arch="A5",
            bench_builder="quant_matmul",
            upstream_abi="aclnnQuantMatmulV5",
            shape=target_shape,
            dtypes={"input": "fp8_e4m3", "weight": "fp8_e4m3", "weight_scale": "fp8_e8m0", "output": "bf16"},
            extra_fields={"mxfp8_scale_e8m0_verified": True},
        )
        bound_e8 = verifier._align_l1_op_spec_to_executed_shape(fp8_tpl, e8m0_rec)
        assert bound_e8.precision_abi is not None
        assert bound_e8.precision_abi.weight_scale_dtype == "fp8_e8m0"
        assert bound_e8.precision_abi.weight_scale_bytes == 1
        assert dict(bound_e8.metadata)["weight_scale_bytes"] == 1
        assert needs_trans_quant_param_v2(bound_e8) is False
        prep_e8, rec_e8 = exe_gen5.prepare(bound_e8, 0)
        prog_e8 = exe_gen5.lower_program(exe_gen5._context(prep_e8, 0, "local", recipe=rec_e8), rec_e8)
        assert "trans_quant_param_v2" not in _collect_stage_names(prog_e8)


def test_grouped_matmul_rebind_and_standalone_preserve_histogram_and_active_banks() -> None:
    """Lock explicit counts/cumulative histograms, active-bank billing, and removal of 8-expert default."""
    gm_tpl = OpSpec(
        op_id="probe_gm",
        family="grouped_moe",
        phase="prefill",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(5, 16, 16),
        local_shape=(5, 16, 16),
        padded_shape=(5, 16, 16),
        launch_shape=(5, 16, 16),
        dtype="bf16",
    )
    rec_counts = _make_bound_case(
        bench_builder="grouped_matmul",
        upstream_abi="aclnnGroupedMatmulV5",
        shape={"m": 5, "n": 16, "k": 16, "e": 3},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
        extra_fields={"group_list": (5, 0, 0), "group_list_type": 1},
    )
    rec_ends = _make_bound_case(
        bench_builder="grouped_matmul",
        upstream_abi="aclnnGroupedMatmulV5",
        shape={"m": 5, "n": 16, "k": 16, "e": 3},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
        extra_fields={"group_list": (5, 5, 5), "group_list_type": 0},
    )
    bound_counts = verifier._align_l1_op_spec_to_executed_shape(gm_tpl, rec_counts)
    bound_ends = verifier._align_l1_op_spec_to_executed_shape(gm_tpl, rec_ends)
    expected_mte2_one_bank = float(5 * 16 * 2 + 1 * 16 * 16 * 2)
    assert dict(bound_counts.metadata)["group_rows"] == (5, 0, 0)
    assert dict(bound_ends.metadata)["group_rows"] == (5, 0, 0)
    assert bound_counts.mte2_bytes == pytest.approx(expected_mte2_one_bank)
    assert bound_ends.mte2_bytes == pytest.approx(expected_mte2_one_bank)
    assert bound_counts == bound_ends

    # Default balanced rule applies ONLY when no explicit list was recorded; bills active banks only.
    rec_bal_5_3 = _make_bound_case(
        bench_builder="grouped_matmul",
        upstream_abi="aclnnGroupedMatmulV5",
        shape={"m": 5, "n": 16, "k": 16, "e": 3},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
    )
    rec_bal_2_3 = _make_bound_case(
        bench_builder="grouped_matmul",
        upstream_abi="aclnnGroupedMatmulV5",
        shape={"m": 2, "n": 16, "k": 16, "e": 3},
        dtypes={"input": "bf16", "weight": "bf16", "output": "bf16"},
    )
    b_5_3 = verifier._align_l1_op_spec_to_executed_shape(gm_tpl, rec_bal_5_3)
    b_2_3 = verifier._align_l1_op_spec_to_executed_shape(gm_tpl, rec_bal_2_3)
    assert dict(b_5_3.metadata)["group_rows"] == (2, 2, 1)
    assert b_5_3.mte2_bytes == pytest.approx(float(5 * 16 * 2 + 3 * 16 * 16 * 2))
    assert dict(b_2_3.metadata)["group_rows"] == (1, 1, 0)
    assert b_2_3.mte2_bytes == pytest.approx(float(2 * 16 * 2 + 2 * 16 * 16 * 2))

    # Standalone builder uses the exact same histogram & active-bank billing and has no 8-expert default.
    assert not hasattr(verifier, "_L2_DEFAULT_EXPERTS")
    parsed_one = verifier._build_standalone_parsed_for_ranks(DUAL_DIE_SKU, 1650.0, (0,))
    dummy_ref = verifier.BoundReverseIndexRef(
        entry=verifier.ReverseIndexEntry(
            cell_id="standalone", stage="s0_local", scope="target", native_layer=0,
            replica=0, rank=0, op_id="standalone.gm", sku=DUAL_DIE_SKU, phase="prefill",
        ),
        case_id="gm-standalone",
        level="L1",
    )
    st_counts = verifier._build_standalone_l2_op_spec(
        {
            "builder": "grouped_matmul", "kind": "operator", "upstream_abi": "aclnnGroupedMatmulV5",
            "shape": {"m": 5, "n": 16, "k": 16, "e": 3},
            "dtypes": {"input": "bf16", "weight": "bf16", "output": "bf16"},
            "extra_fields": {"group_list": (5, 0, 0), "group_list_type": 1},
        },
        nid="st_c", parsed=parsed_one, ref=dummy_ref, eff_ranks_t=(),
    )
    st_ends = verifier._build_standalone_l2_op_spec(
        {
            "builder": "grouped_matmul", "kind": "operator", "upstream_abi": "aclnnGroupedMatmulV5",
            "shape": {"m": 5, "n": 16, "k": 16, "e": 3},
            "dtypes": {"input": "bf16", "weight": "bf16", "output": "bf16"},
            "extra_fields": {"group_list": (5, 5, 5), "group_list_type": 0},
        },
        nid="st_e", parsed=parsed_one, ref=dummy_ref, eff_ranks_t=(),
    )
    st_no_e = verifier._build_standalone_l2_op_spec(
        {
            "builder": "grouped_matmul", "kind": "operator", "upstream_abi": "aclnnGroupedMatmulV5",
            "shape": {"m": 5, "n": 16, "k": 16},
            "dtypes": {"input": "bf16", "weight": "bf16", "output": "bf16"},
        },
        nid="st_noe", parsed=parsed_one, ref=dummy_ref, eff_ranks_t=(),
    )
    assert st_counts is not None and st_ends is not None and st_no_e is not None
    assert dict(st_counts.metadata)["group_rows"] == (5, 0, 0)
    assert dict(st_ends.metadata)["group_rows"] == (5, 0, 0)
    assert st_counts.mte2_bytes == pytest.approx(expected_mte2_one_bank)
    assert st_ends.mte2_bytes == pytest.approx(expected_mte2_one_bank)
    assert dict(st_no_e.metadata)["group_rows"] == (5,)
    assert dict(st_no_e.metadata)["num_experts"] == 1
    assert st_no_e.mte2_bytes == pytest.approx(expected_mte2_one_bank)


def test_rotary_rebind_and_standalone_derive_per_tensor_broadcast_traffic() -> None:
    """Lock per-tensor rotary broadcast traffic without equal-element shortcuts or whole-op byte ratios."""
    rot_tpl = OpSpec(
        op_id="probe_rot",
        family="rotary",
        phase="prefill",
        stage=0,
        layer=0,
        requests=(),
        semantic_shape=(256, 1, 64),
        local_shape=(256, 1, 64),
        padded_shape=(256, 1, 64),
        launch_shape=(256, 1, 64),
        dtype="bf16",
        hbm_bytes=131072.0,
        mte2_bytes=98304.0,
        mte3_bytes=32768.0,
    )
    rot_rec = _make_bound_case(
        bench_builder="rotary_embedding",
        upstream_abi="torch_npu.npu_rotary_mul",
        shape={"tokens": 128, "heads": 2, "head_dim": 64, "width": 128, "dtype": "bf16"},
        dtypes={"input": "bf16", "output": "bf16"},
    )
    bound = verifier._align_l1_op_spec_to_executed_shape(rot_tpl, rot_rec)
    assert bound is not rot_tpl
    assert bound.local_shape == (128, 2, 64)
    assert bound.mte2_bytes == pytest.approx(65536.0)
    assert bound.mte3_bytes == pytest.approx(32768.0)
    assert bound.hbm_bytes == pytest.approx(98304.0)

    # Varying rotary_dim and coefficient dtype independently updates each tensor's exact traffic.
    rot_partial_fp32 = _make_bound_case(
        bench_builder="rotary_embedding",
        upstream_abi="torch_npu.npu_rotary_mul",
        shape={"tokens": 128, "heads": 2, "head_dim": 64, "rotary_dim": 32, "width": 128, "dtype": "bf16"},
        dtypes={"input": "bf16", "output": "fp16", "cos": "fp32", "sin": "fp32"},
    )
    bound_part = verifier._align_l1_op_spec_to_executed_shape(rot_tpl, rot_partial_fp32)
    exp_in = float(128 * 2 * 32 * 2)
    exp_out = float(128 * 2 * 32 * 2)
    exp_coeff = float(2 * 128 * 32 * 4)
    assert dict(bound_part.metadata)["rotary_dim"] == 32
    assert dict(bound_part.metadata)["coefficient_dtype"] == "fp32"
    assert bound_part.mte2_bytes == pytest.approx(exp_in + exp_coeff)
    assert bound_part.mte3_bytes == pytest.approx(exp_out)
    assert bound_part.hbm_bytes == pytest.approx(exp_in + exp_out + exp_coeff)

    # Standalone rotary replay constructs the exact same 4-tensor broadcast OpSpec and executes cleanly.
    parsed_one = verifier._build_standalone_parsed_for_ranks(DUAL_DIE_SKU, 1650.0, (0,))
    dummy_ref = verifier.BoundReverseIndexRef(
        entry=verifier.ReverseIndexEntry(
            cell_id="standalone", stage="s0_local", scope="target", native_layer=0,
            replica=0, rank=0, op_id="standalone.rot", sku=DUAL_DIE_SKU, phase="prefill",
        ),
        case_id="rot-standalone",
        level="L1",
    )
    st_rot = verifier._build_standalone_l2_op_spec(
        {
            "builder": "rotary_embedding", "kind": "operator", "upstream_abi": "torch_npu.npu_rotary_mul",
            "shape": {"tokens": 128, "heads": 2, "head_dim": 64, "width": 128, "dtype": "bf16"},
            "dtypes": {"input": "bf16", "output": "bf16"},
        },
        nid="st_rot", parsed=parsed_one, ref=dummy_ref, eff_ranks_t=(),
    )
    assert st_rot is not None and st_rot.local_shape == (128, 2, 64)
    assert st_rot.mte2_bytes == pytest.approx(65536.0) and st_rot.mte3_bytes == pytest.approx(32768.0)
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    st_s, st_e = verifier.evaluate_standalone_unmapped_cases([rot_rec], {DUAL_DIE_SKU: nom_a3})
    assert st_e == [] and len(st_s) == 1 and st_s[0].pred_us >= st_s[0].l_star_us > 0.0


def test_standalone_singleton_rank_placement_executes_and_binds_actual_die(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock singleton rank sizing with ep=1, per-die L1/L2 replay, and actual-die reference binding."""
    p_r0 = verifier._build_standalone_parsed_for_ranks(DUAL_DIE_SKU, 1650.0, (0,))
    p_r3 = verifier._build_standalone_parsed_for_ranks(DUAL_DIE_SKU, 1650.0, (3,))
    assert len(p_r0.machine.dies) == 1 and p_r0.runtime.parallel.ep == 1
    assert len(p_r3.machine.dies) >= 4 and p_r3.runtime.parallel.ep == 1
    assert verifier._resolve_standalone_replica_for_rank(p_r0, 0) == (0, (0,))
    assert verifier._resolve_standalone_replica_for_rank(p_r3, 3) == (3, (3,))

    bound_ranks: list[tuple[str, tuple[int, ...]]] = []
    orig_bind = verifier.bind_case_prediction_reference

    def _spy_bind(case_rec: Any, **kwargs: Any) -> Any:
        bound_ranks.append((case_rec.case_id, tuple(kwargs["participating_ranks"])))
        return orig_bind(case_rec, **kwargs)

    monkeypatch.setattr(verifier, "bind_case_prediction_reference", _spy_bind)
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)

    # Standalone L1 on (0,) and (3,).
    l1_r0 = _make_bound_case(
        bench_builder="tensor_copy", upstream_abi="aclnnInplaceCopy",
        ordered_ranks=(0,), shape={"tokens": 128, "width": 64}, p50_us=10.0,
    )
    l1_r3 = _make_bound_case(
        bench_builder="tensor_copy", upstream_abi="aclnnInplaceCopy",
        ordered_ranks=(3,), shape={"tokens": 128, "width": 64}, p50_us=10.0,
    )
    s_l1, e_l1 = verifier.evaluate_standalone_unmapped_cases([l1_r0, l1_r3], {DUAL_DIE_SKU: nom_a3})
    assert e_l1 == [] and len(s_l1) == 2
    assert (l1_r0.case.case_id, (0,)) in bound_ranks
    assert (l1_r3.case.case_id, (3,)) in bound_ranks

    # Standalone L2 on (0,) and (3,).
    l2_nodes = (
        {
            "node_id": "n0", "builder": "rms_norm", "kind": "operator",
            "upstream_abi": "torch_npu.npu_rms_norm",
            "shape": {"tokens": 64, "width": 128, "dtype": "bf16"},
            "dtypes": {"input": "bf16"},
        },
        {
            "node_id": "n1", "builder": "tensor_copy", "kind": "operator",
            "upstream_abi": "aclnnInplaceCopy",
            "shape": {"tokens": 64, "width": 128, "dtype": "bf16"},
            "dtypes": {"input": "bf16"},
        },
    )

    def _make_l2_singleton(rank_val: int) -> verifier.BoundCampaignCase:
        ck = CanonicalKernelKey(
            kind="subgraph", sku=DUAL_DIE_SKU, soc_arch="A3", abi_backend="cann_aclnn",
            upstream_abi="l2_chain", bench_builder="l2_chain",
            canonical_shapes={"tokens": 64, "width": 128}, dtypes={"input": "bf16"},
            layouts={"input": "ND"}, capture_mode="eager",
            timed_nodes=l2_nodes, edges=(("n0", "n1"),),
        )
        cr = CampaignCaseRecord(
            acquisition_uid=f"acq-l2-r{rank_val}", case_id=ck.case_id(),
            canonical_key_digest=ck.digest(), boundary="device_kernel", split="heldout",
            status="ok", qualified=True, timing_mode="stream_saturated", capture_mode="eager",
            clock_operator="elapsed_span", residency="cold_hbm",
            rank=rank_val, participating_ranks=(rank_val,), timed_nodes=("n0", "n1"),
            p50_us=25.0, p99_us=25.0, p90_us=25.0, cv_pct=1.0, samples_count=10,
            observed_clock_mhz=1650.0, capture_uri="capture://test/l2", raw_sha256="0" * 64,
            actual_executed_shape={"tokens": 64, "width": 128},
            upstream_abi="l2_chain", abi_backend="cann_aclnn", bench_builder="l2_chain",
            traced_interval_verified=True, cold_coverage_verified=True,
        )
        return verifier.BoundCampaignCase(
            case=cr, canonical_key=ck, level="L2", normalized_clock_mhz=1650.0,
            env_fingerprint_id="env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd", timer="event",
        )

    l2_r0 = _make_l2_singleton(0)
    l2_r3 = _make_l2_singleton(3)
    s_l2, e_l2 = verifier.evaluate_standalone_unmapped_cases([l2_r0, l2_r3], {DUAL_DIE_SKU: nom_a3})
    assert e_l2 == [] and len(s_l2) == 2
    assert (l2_r0.case.case_id, (0,)) in bound_ranks
    assert (l2_r3.case.case_id, (3,)) in bound_ranks

    # Execution evidence from a rank-0 row never claims rank 3.
    op_dummy = OpSpec(
        op_id="cp", family="tensor_copy", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(16, 16), local_shape=(16, 16), padded_shape=(16, 16), launch_shape=(16, 16),
    )
    exec_rep, exec_ranks = verifier._extract_executed_ranks_from_op_row(
        p_r3, op_dummy, {"serviced": {"memory@r0:s0": 1024.0}}, fallback_replica=3,
    )
    assert exec_rep == 0 and exec_ranks == (0,)


def test_unmapped_mc2_routes_to_native_lowering_and_matches_mapped_receipt(tmp_path: Path) -> None:
    """Lock CLI routing of unmapped MC2 dispatch to governed native lowering across 1 and 2 workers."""
    import json
    from types import SimpleNamespace

    mc2_shape = {
        "actual_executed_shape": [507, 4096],
        "actual_top_k": 4,
        "actual_bytes": 16613376,
        "group_size": 4,
        "e": 16,
        "tokens": 507,
        "width": 4096,
        "top_k": 4,
        "dtype": "bf16",
    }
    mc2_rec = _make_bound_case(
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        bench_builder="mc2_dispatch_v3",
        upstream_abi="aclnnMoeDistributeDispatchV3",
        p50_us=188.12,
        shape=mc2_shape,
        ordered_ranks=(0, 1, 2, 3),
        env_fingerprint_id=next(iter(verifier.A5_SINGLE_ENV_FINGERPRINTS)),
    )
    ar_rec = _make_bound_case(
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        kind="collective",
        bench_builder="all_reduce",
        upstream_abi="HcclAllreduce",
        p50_us=40.0,
        shape={"bytes": 65536, "group_size": 4, "dtype": "bf16"},
        ordered_ranks=(0, 1, 2, 3),
    )
    bogus_coll = _make_bound_case(
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        kind="collective",
        bench_builder="bogus_unknown_coll",
        upstream_abi="HcclBogus",
        p50_us=40.0,
        shape={"bytes": 65536, "group_size": 4, "dtype": "bf16"},
        ordered_ranks=(0, 1, 2, 3),
    )
    fab_recs, st_recs = verifier._partition_unmapped_records([mc2_rec, ar_rec, bogus_coll])
    assert [r.case.case_id for r in fab_recs] == [ar_rec.case.case_id, bogus_coll.case.case_id]
    assert [r.case.case_id for r in st_recs] == [mc2_rec.case.case_id]

    # Mapped reference from deepseek-v3.2 ep=4 carrier.
    nom_gen5 = nominal_spec_for_sku(GEN5_DT_SKU)
    raw_ref = compose_case("deepseek-v3.2", hardware=GEN5_DT_SKU, tp=4, dp=1, ep=4, pp=1, layers=4)
    parsed_ref = parse_case(verifier.apply_sku_observed_clock(raw_ref, nom_gen5.nominal_clock_mhz))
    mc2_tpl = OpSpec(
        op_id="s0.l3.mc2_dispatch",
        family="mc2_dispatch",
        phase="decode",
        stage=0,
        layer=3,
        requests=(),
        semantic_shape=(480, 7168),
        local_shape=(480, 7168),
        padded_shape=(480, 7168),
        launch_shape=(480, 7168),
        link_bytes=44236800.0,
        dtype="bf16",
        recipe=verifier._MC2_FULLMESH_RECIPE,
        metadata=(("comm_group_size", 4), ("mc2_phase", {
            "kind": "dispatch", "ep": 4, "experts": 64, "source_tokens": 480, "width": 7168,
            "top_k": 8, "source_assignments": 3840, "received_assignments": 3840,
            "dtype": "bf16", "payload_dtype": "bf16", "dispatch_quant": "none",
        })),
    )
    ref_pred, ref_lstar, _, ref_ranks = verifier._evaluate_l1_cold_standalone(
        parsed_ref,
        SimpleNamespace(op_spec=mc2_tpl, dur_us=0.0, l_star_lean_us=0.0, occurrence=None),
        ordered_ranks=(0, 1, 2, 3),
        rec=mc2_rec,
    )
    assert ref_ranks == (0, 1, 2, 3)

    # Full CLI replay with ZERO reverse-index match under 1 and 2 workers emits matching scored row.
    store_dir = tmp_path / "store"
    (store_dir / "a5").mkdir(parents=True)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    deliv_dir = tmp_path / "deliv"
    deliv_dir.mkdir()
    ck = mc2_rec.canonical_key
    row_doc = {
        "acquisition_uid": "acq-mc2-cli",
        "case_id": mc2_rec.case.case_id,
        "canonical_key_digest": ck.digest(),
        "canonical_key": ck.to_canonical_dict(),
        "sku": GEN5_DT_SKU,
        "soc_arch": "A5",
        "level": "L1",
        "boundary": "device_kernel",
        "split": "heldout",
        "status": "ok",
        "qualified": True,
        "timing_mode": "stream_saturated",
        "capture_mode": "eager",
        "clock_operator": "elapsed_span",
        "residency": "cold_hbm",
        "rank": 0,
        "participating_ranks": [0, 1, 2, 3],
        "timed_nodes": ["n0"],
        "p50_us": 188.12,
        "p90_us": 188.12,
        "p99_us": 188.12,
        "cv_pct": 1.0,
        "samples_count": 10,
        "observed_clock_mhz": nom_gen5.nominal_clock_mhz,
        "capture_uri": "capture://test/mc2",
        "raw_sha256": "0" * 64,
        "actual_executed_shape": mc2_shape,
        "upstream_abi": "aclnnMoeDistributeDispatchV3",
        "abi_backend": "cann_aclnn",
        "bench_builder": "mc2_dispatch_v3",
        "traced_interval_verified": True,
        "cold_coverage_verified": True,
        "env_fingerprint_id": mc2_rec.env_fingerprint_id,
        "timer": "event",
    }
    (store_dir / "a5" / "s0_l1_results.jsonl").write_text(json.dumps(row_doc) + "\n", encoding="utf-8")

    st_mc2_s, st_mc2_e = verifier.evaluate_standalone_unmapped_cases([mc2_rec], {GEN5_DT_SKU: nom_gen5})
    assert st_mc2_e == [] and len(st_mc2_s) == 1
    assert st_mc2_s[0].recipe == verifier._MC2_FULLMESH_RECIPE
    assert st_mc2_s[0].pred_us == pytest.approx(ref_pred, rel=1e-6)
    assert st_mc2_s[0].l_star_us == pytest.approx(ref_lstar, rel=1e-6)

    outputs: list[dict[str, Any]] = []
    for n_workers in (1, 2):
        out_json = tmp_path / f"out_w{n_workers}.json"
        rc = verifier.main([
            "--store-dir", str(store_dir),
            "--gold-dir", str(gold_dir),
            "--deliverables-dir", str(deliv_dir),
            "--sku", "a5",
            "--mode", "full",
            "--workers", str(n_workers),
            "--skip-coverage",
            "--write-baseline", str(out_json),
        ])
        assert rc == 0
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        outputs.append(doc)
        assert doc["metadata"]["eval_error_count"] == 0
        assert doc["metadata"]["scored_samples"] == 1
        assert doc["dispositions"][mc2_rec.case.case_id] == verifier.DISPOSITION_SCORED
        pt = doc["point_outcomes"][mc2_rec.case.case_id]
        assert pt["pred_us"] == pytest.approx(ref_pred, rel=1e-6)
        assert pt["l_star_us"] == pytest.approx(ref_lstar, rel=1e-6)
    assert outputs[0]["point_outcomes"] == outputs[1]["point_outcomes"]


def test_load_campaign_records_parallel_chunking_matches_sequential_deterministically(tmp_path: Path) -> None:
    """Lock deterministic byte-chunked parallel JSONL ingestion, ordering, and conservation tallies."""
    import json

    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    store_dir = tmp_path / "campaign_store"
    (store_dir / "a3").mkdir(parents=True)

    def _row(idx: int, *, status: str = "ok", qualified: bool = True, clock_mhz: float | None = None,
             case_id_override: str | None = None, note: str = "") -> str:
        ck = CanonicalKernelKey(
            kind="operator", sku=DUAL_DIE_SKU, soc_arch="A3", abi_backend="cann_aclnn",
            upstream_abi="torch_npu.npu_rms_norm", bench_builder="rms_norm",
            canonical_shapes={"tokens": 16 + idx, "width": 64}, dtypes={"input": "bf16"},
            layouts={"input": "ND"}, capture_mode="eager",
        )
        cid = ck.case_id() if case_id_override is None else case_id_override
        return json.dumps({
            "acquisition_uid": f"acq-{idx}",
            "case_id": cid,
            "canonical_key_digest": ck.digest(),
            "canonical_key": ck.to_canonical_dict(),
            "sku": DUAL_DIE_SKU,
            "soc_arch": "A3",
            "level": "L1",
            "boundary": "device_kernel",
            "split": "heldout",
            "status": status,
            "qualified": qualified,
            "timing_mode": "stream_saturated",
            "capture_mode": "eager",
            "clock_operator": "elapsed_span",
            "residency": "cold_hbm",
            "rank": 0,
            "participating_ranks": [0],
            "timed_nodes": ["n0"],
            "p50_us": 10.0 + float(idx),
            "p90_us": 10.0 + float(idx),
            "p99_us": 10.0 + float(idx),
            "cv_pct": 1.0,
            "samples_count": 10,
            "observed_clock_mhz": nom_a3.nominal_clock_mhz if clock_mhz is None else clock_mhz,
            "capture_uri": "capture://test/chunk",
            "raw_sha256": "0" * 64,
            "actual_executed_shape": {"tokens": 16 + idx, "width": 64},
            "upstream_abi": "torch_npu.npu_rms_norm",
            "abi_backend": "cann_aclnn",
            "bench_builder": "rms_norm",
            "traced_interval_verified": True,
            "cold_coverage_verified": True,
            "note": note,
        })

    lines = [
        _row(0, note="utf8-边界-测试"),
        "",
        _row(1, status="error", qualified=False),
        _row(2, status="ok", qualified=False),
        _row(3, clock_mhz=100.0),
        _row(4, case_id_override=""),
        _row(5, note="long-line-" + ("x" * 1500)),
        *(_row(i) for i in range(6, 20)),
    ]
    jsonl_path = store_dir / "a3" / "s0_l1_results.jsonl"
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chunks = verifier._plan_jsonl_byte_chunks(jsonl_path, chunk_bytes=512)
    assert len(chunks) > 4
    assert chunks[0][0] == 0 and chunks[-1][1] == jsonl_path.stat().st_size
    assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1))

    q_seq, acc_seq = verifier.load_campaign_records(
        store_dir, ("a3",), {DUAL_DIE_SKU: nom_a3}, workers=1, chunk_bytes=512,
    )
    q_par, acc_par = verifier.load_campaign_records(
        store_dir, ("a3",), {DUAL_DIE_SKU: nom_a3}, workers=4, chunk_bytes=512,
    )
    assert list(q_seq.keys()) == list(q_par.keys())
    assert q_seq == q_par
    assert acc_seq == acc_par
    assert acc_par["raw_store_conservation"]["conserved"] is True
    assert acc_par["total_live_records"] == 20
    assert acc_par["qualified_clock_valid_count"] == 16
    assert acc_par["unqualified_ok_count"] == 1
    assert acc_par["env_disqualified_clock_count"] == 1
    assert acc_par["missing_case_id_count"] == 1
    assert acc_par["by_status"] == {"error": 1, "ok": 19}


def test_bench_matrix_trusted_pickle_roundtrip_immutability_and_forbidden_keys() -> None:
    """Lock fast trusted-state pickle roundtrips, deep MappingProxyType immutability, and strict untrusted validation."""
    import copy
    import pickle
    from types import MappingProxyType
    from mindie_agent.sim.schema.common import ModelingError

    ck = CanonicalKernelKey(
        kind="subgraph", sku=GEN5_DT_SKU, soc_arch="A5", abi_backend="cann_aclnn",
        upstream_abi="aclnnMatmul", bench_builder="matmul",
        canonical_shapes={"m": 16, "nested": {"empty": {}, "nil": None, "seq": (1, {"k": 2})}},
        dtypes={"input": "bf16"}, layouts={"input": "ND"}, capture_mode="eager",
        strides={"input": (16, 1)}, storage_offsets={"input": 0},
        page_geometry={}, quant_meta={"scheme": "mx_fp8"}, op_attrs={},
        stream_dependencies=(("s0", {"dep": 1}),),
        timed_nodes=({"node_id": "n0", "meta": {"empty": {}}},),
        edges=(("n0", "n1", {"kind": "data"}),),
    )
    ck_none_pg = dataclasses.replace(ck, page_geometry=None)
    nom = nominal_spec_for_sku(GEN5_DT_SKU)
    case_map = {
        "acquisition_uid": "acq-pkl", "case_id": ck.case_id(), "canonical_key_digest": ck.digest(),
        "boundary": "device_kernel", "split": "heldout", "status": "ok", "qualified": True,
        "timing_mode": "stream_saturated", "capture_mode": "eager", "clock_operator": "elapsed_span",
        "residency": "cold_hbm", "rank": 0, "participating_ranks": [0], "timed_nodes": ["n0"],
        "p50_us": 12.5, "p99_us": 13.0, "samples_count": 10, "observed_clock_mhz": nom.nominal_clock_mhz,
        "capture_uri": "capture://test/pkl", "raw_sha256": "a" * 64,
        "actual_executed_shape": {"m": 16, "sub": {"empty": {}}},
        "kernel_breakdown": [{"name": "MatMulV3"}],
    }
    rec = CampaignCaseRecord.from_mapping(case_map)
    bound = verifier.BoundCampaignCase(rec, ck, "L2", nom.nominal_clock_mhz, "env-0", "s0.jsonl", "event")
    bundle = (ck, ck_none_pg, rec, nom, bound)
    for restored in (
        pickle.loads(pickle.dumps(bundle, protocol=pickle.DEFAULT_PROTOCOL)),
        pickle.loads(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)),
        copy.deepcopy(bundle),
    ):
        assert restored == bundle
        r_ck, r_ck_none, r_rec, r_nom, r_bound = restored
        assert isinstance(r_ck.canonical_shapes, MappingProxyType)
        assert isinstance(r_ck.canonical_shapes["nested"], MappingProxyType)
        assert isinstance(r_ck.canonical_shapes["nested"]["empty"], MappingProxyType)
        assert r_ck.canonical_shapes["nested"]["nil"] is None
        assert isinstance(r_ck.canonical_shapes["nested"]["seq"][1], MappingProxyType)
        assert isinstance(r_ck.page_geometry, MappingProxyType) and len(r_ck.page_geometry) == 0
        assert r_ck_none.page_geometry is None
        assert isinstance(r_ck.timed_nodes[0], MappingProxyType)
        assert isinstance(r_rec.actual_executed_shape["sub"]["empty"], MappingProxyType)
        assert isinstance(r_rec.extra_fields["kernel_breakdown"][0], MappingProxyType)
        assert isinstance(r_nom.cube_peaks_flops_per_s, MappingProxyType)
        assert r_bound.canonical_key.digest() == ck.digest()
        with pytest.raises(TypeError):
            r_ck.canonical_shapes["nested"]["x"] = 1  # type: ignore[index]
        with pytest.raises(dataclasses.FrozenInstanceError):
            r_rec.p50_us = 99.0  # type: ignore[misc]

    # Untrusted from_mapping paths still reject forbidden keys & invalid declared dtypes fail loudly.
    with pytest.raises(ModelingError, match="forbidden_prediction_key"):
        CampaignCaseRecord.from_mapping({**case_map, "predicted_us": 1.0})
    with pytest.raises(ModelingError, match="canonical_key_forbidden_field"):
        CanonicalKernelKey.from_mapping({**ck.to_canonical_dict(), "predicted_ms": 1.0})
    with pytest.raises(ModelingError):
        verifier._dtype_byte_width("bogus_dtype_xyz")


def test_head_count_mismatch_never_quarantines_and_hard_fails_l_star_gt_p50() -> None:
    """Head-count discrepancy must never be quarantined; L* > P50 hard-fails physics."""
    from types import SimpleNamespace
    pref_sp = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 2048, "concurrency": 1, "tokens": 2048, "prefix_ratio": 0.0})
    rec = _make_bound_case(bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", shape={"tokens": 7168, "heads": 1, "width": 128}, p50_us=10.0)
    row = SimpleNamespace(family="rmsnorm", implementation="torch_npu.npu_rms_norm", op_spec=SimpleNamespace(local_shape=(7168, 64, 128), metadata=()))
    assert not hasattr(verifier, "MISMATCH_HEAD_COUNT")
    assert "head_count_mismatch" not in verifier.BENCHMARK_MISMATCH_REASONS
    assert verifier.detect_benchmark_contract_mismatch(rec, row, pref_sp) is None
    phys = verifier.evaluate_physics_invariants([_make_sample(case_id=rec.case.case_id, family="rmsnorm", bench_builder="rms_norm", upstream_abi="torch_npu.npu_rms_norm", p50_us=10.0, pred_us=42.0, l_star_us=35.0)])
    assert phys["passed"] is False and phys["l_star_above_obs_count"] == 1
