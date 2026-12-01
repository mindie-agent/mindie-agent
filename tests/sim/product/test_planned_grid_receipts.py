# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 invariants for planned-grid receipts, dual-track bounds, and silicon band gating.

[Role] Lock fail-closed yardstick semantics across ``verify_law5_silicon_bands.py``,
  ``run_monotonic_scoreboard.py``, and ``mindie_sim/backends/abi_registry.py``:
  empty-slice rejection, upper-tail P90 outlier gating, ``predicted_*`` shortcut
  rejection, fail-closed unknown fabric builders and wire-volume conversion,
  unclamped ``pred < l*`` and exact-matched ``l* > obs`` physics flags, transparent
  segregation of attention/MLA benchmark contract mismatches (including full
  length tuples and ``q=1`` prefill preservation), canonical dual-track bound
  chains with fusion breakthrough acceptance, >=1,376 planned-grid receipt
  sealing, and named SKU cache capacity constant.
[Invariants] Strictly pure in-memory Tier 0 tests; zero subprocesses, sockets,
  sleeps, hardcoded SKU literals, or host pollution.
[Timeouts & Locks] In-memory only (<1s total); no locks or device contexts.
[Side-Effect Policy] Writes only inside pytest ``tmp_path`` when testing store loaders.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from _support.axes import DUAL_DIE_SKU, GEN5_DT_SKU

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
_HAS_SCOREBOARD = (SCRIPTS_DIR / "run_monotonic_scoreboard.py").is_file()
_HAS_LAW5_VERIFIER = (SCRIPTS_DIR / "verify_law5_silicon_bands.py").is_file()
if (_HAS_SCOREBOARD or _HAS_LAW5_VERIFIER) and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

if _HAS_SCOREBOARD:
    import run_monotonic_scoreboard as scoreboard  # noqa: E402
else:
    scoreboard = None  # type: ignore[assignment]
if _HAS_LAW5_VERIFIER:
    import verify_law5_silicon_bands as verifier  # noqa: E402
else:
    verifier = None  # type: ignore[assignment]

_SKIP_NO_VERIFIER = pytest.mark.skipif(
    not _HAS_LAW5_VERIFIER,
    reason="unported standalone sim script: scripts/verify_law5_silicon_bands.py",
)
_SKIP_NO_SCOREBOARD = pytest.mark.skipif(
    not _HAS_SCOREBOARD,
    reason="unported standalone sim script: scripts/run_monotonic_scoreboard.py",
)
from mindie_agent.sim.backends import abi_registry  # noqa: E402
from mindie_agent.sim.export import operator_matrix  # noqa: E402
from mindie_agent.sim.observations import campaign_reconcile  # noqa: E402
from mindie_agent.sim.observations.campaign_reconcile import (  # noqa: E402
    CampaignIntegrityError,
    CasePredictionReference,
    _check_case_clock_and_lstar_binding,
    bind_case_prediction_reference,
    nominal_spec_for_sku,
    resolve_cache_alias_source,
    verify_campaign_integrity,
    verify_plan_and_occurrence_conservation,
)
from mindie_agent.sim.prediction.collectives.band_plan import api_bytes_from_link_volume  # noqa: E402
from mindie_agent.sim.prediction.execution.operator_replay import _decode_alltoallv_splits  # noqa: E402
from mindie_agent.sim.schema.bench_matrix import (  # noqa: E402
    BenchEnvFingerprint,
    BenchPlanCaseV2,
    BenchPlanV2,
    CampaignCaseRecord,
    CampaignManifest,
    CanonicalKernelKey,
    ParallelArmSpec,
    compute_campaign_sha256,
    compute_case_raw_sha256,
)
from mindie_agent.sim.schema.common import ModelingError  # noqa: E402
from mindie_agent.sim.schema.operators import TensorPrecisionABI  # noqa: E402
from mindie_agent.sim.schema.scenario import (  # noqa: E402
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
)

pytestmark = pytest.mark.tier0


def _sample(
    *,
    case_id: str,
    p50_us: float = 100.0,
    pred_us: float = 100.0,
    l_star_us: float = 50.0,
    band: str | None = None,
    capture_mode: str = "eager",
    primary_x: int = 1024,
) -> verifier.ScoredSample:
    band = verifier.BAND_C if band is None else band
    raw_ape, eff_ape = verifier.effective_ape_pct(pred_us, p50_us, band)
    return verifier.ScoredSample(
        case_id=case_id,
        sku=DUAL_DIE_SKU,
        soc_arch="A3",
        level="L1",
        kind="operator",
        family="gemm",
        bench_builder="matmul",
        upstream_abi="aclnnMatmul",
        capture_mode=capture_mode,
        p50_us=p50_us,
        pred_us=pred_us,
        l_star_us=l_star_us,
        cv_pct=0.5,
        observed_clock_mhz=1650.0,
        raw_ape_pct=raw_ape,
        effective_ape_pct=eff_ape,
        band=band,
        primary_x=primary_x,
        is_dense_gemm=True,
        gemm_tiles=64,
        work_bytes=0.0,
        fixed_slice_key="s0",
    )


def _bound_case(
    *,
    sku: str = GEN5_DT_SKU,
    soc_arch: str = "A5",
    kind: str = "operator",
    bench_builder: str = "fusion_attention",
    upstream_abi: str = "aclnnFlashAttentionVarLenScoreV2",
    capture_mode: str = "eager",
    shape: dict[str, object] | None = None,
    dtypes: dict[str, object] | None = None,
    op_attrs: dict[str, object] | None = None,
    world_size: int = 1,
    ordered_ranks: tuple[int, ...] | None = None,
    link_tiers: tuple[str, ...] | None = ("d2d_intra_node",),
    collective_algorithm: str | None = None,
    clock_operator: str = "elapsed_span",
    p50_us: float = 100.0,
    timed_node_names: tuple[str, ...] = ("n0",),
) -> verifier.BoundCampaignCase:
    abi_backend = "hccl_mc2" if kind == "collective" else "cann_aclnn"
    ranks = ordered_ranks if ordered_ranks is not None else tuple(range(max(1, world_size)))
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
        op_attrs=dict(op_attrs or {}),
        ordered_rank_placement=(ranks if (kind == "collective" or world_size > 1) else None),
        link_tiers=link_tiers,
        collective_algorithm=collective_algorithm,
    )
    case_rec = CampaignCaseRecord(
        acquisition_uid="acq-grid",
        case_id=ck.case_id(),
        canonical_key_digest=ck.digest(),
        boundary="device_kernel",
        split="heldout",
        status="ok",
        qualified=True,
        timing_mode="stream_saturated",
        capture_mode=capture_mode,
        clock_operator=clock_operator,
        residency="cold_hbm",
        rank=ranks[0],
        participating_ranks=ranks,
        timed_nodes=timed_node_names,
        p50_us=p50_us,
        p90_us=p50_us,
        p99_us=p50_us,
        cv_pct=0.5,
        samples_count=10,
        observed_clock_mhz=1650.0,
        capture_uri="capture://test/trace",
        raw_sha256="0" * 64,
        actual_executed_shape=dict(shape or {}),
        upstream_abi=upstream_abi,
        abi_backend=abi_backend,
        bench_builder=bench_builder,
        traced_interval_verified=True,
    )
    return verifier._build_qualified_record(
        dict(case_rec.to_dict(), canonical_key=ck.to_canonical_dict()),
        1650.0,
    )


def _op_row(
    *,
    family: str = "attention",
    impl: str = "aclnnFlashAttentionVarLenScoreV2",
    local_shape: tuple[int, ...] = (1, 8192, 16, 128),
    phase: str = "prefill",
    dtype: str = "bf16",
    meta: dict[str, object] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        family=family,
        implementation=impl,
        op_spec=SimpleNamespace(
            local_shape=local_shape,
            phase=phase,
            dtype=dtype,
            metadata=tuple((meta or {}).items()),
        ),
    )


@_SKIP_NO_VERIFIER
def test_empty_band_slice_and_empty_group_fail_closed() -> None:
    for band in verifier.BAND_ORDER:
        res = verifier.evaluate_band_slice([], band)
        assert res["count"] == 0
        assert res["passed"] is False
        assert res["physics_invariants_passed"] is False
    empty_grp = verifier.evaluate_group_samples([], aic_count=20)
    assert empty_grp["count"] == 0
    assert empty_grp["passed"] is False


@_SKIP_NO_VERIFIER
def test_nearest_rank_p90_upper_tail_catches_one_of_ten_outlier() -> None:
    outlier_vals = [0.0] * 9 + [100.0]
    assert verifier.nearest_rank_p90(outlier_vals) == pytest.approx(100.0)
    samples = [
        _sample(case_id=f"ok{i}", p50_us=100.0, pred_us=100.0, l_star_us=40.0, band=verifier.BAND_C)
        for i in range(9)
    ] + [
        _sample(case_id="bad9", p50_us=100.0, pred_us=200.0, l_star_us=40.0, band=verifier.BAND_C),
    ]
    res = verifier.evaluate_band_slice(samples, verifier.BAND_C)
    assert res["p90_ape_pct"] == pytest.approx(100.0)
    assert res["passed"] is False


@_SKIP_NO_VERIFIER
def test_physics_invariants_flag_pred_below_lstar_and_matched_lstar_above_obs() -> None:
    below = _sample(case_id="lt", p50_us=100.0, pred_us=99.0, l_star_us=100.0, band=verifier.BAND_A)
    above = _sample(case_id="gt", p50_us=100.0, pred_us=102.0, l_star_us=101.0, band=verifier.BAND_A)
    clean = _sample(case_id="ok", p50_us=100.0, pred_us=101.0, l_star_us=90.0, band=verifier.BAND_A)

    res_lt = verifier.evaluate_band_slice([below], verifier.BAND_A)
    assert res_lt["pred_below_l_star_count"] == 1
    assert res_lt["physics_invariants_passed"] is False
    assert res_lt["passed"] is False

    res_gt = verifier.evaluate_band_slice([above], verifier.BAND_A)
    assert res_gt["l_star_above_obs_count"] == 1
    assert res_gt["physics_invariants_passed"] is False
    assert res_gt["passed"] is False

    res_ok = verifier.evaluate_band_slice([clean], verifier.BAND_A)
    assert res_ok["physics_invariants_passed"] is True
    assert res_ok["passed"] is True


@_SKIP_NO_VERIFIER
def test_predicted_shortcut_keys_and_store_loader_rejected(tmp_path: Path) -> None:
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.assert_no_predicted_shortcut_keys({"case_id": "k2-1", "predicted_us": 12.3})
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.assert_no_predicted_shortcut_keys({"nested": [{"sim_us": 45.6}]})
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.assert_no_predicted_shortcut_keys(["case_id", "p50_us", "predicted_ms"])

    sku_dir = tmp_path / "a3"
    sku_dir.mkdir()
    poison = {
        "case_id": "k2-poison",
        "sku": DUAL_DIE_SKU,
        "status": "ok",
        "qualified": True,
        "p50_us": 10.0,
        "observed_clock_mhz": 1650.0,
        "predicted_us": 10.0,
    }
    (sku_dir / "s0_l1_results.jsonl").write_text(json.dumps(poison) + "\n", encoding="utf-8")
    with pytest.raises(CampaignIntegrityError, match="forbidden_prediction_shortcut_key"):
        verifier.load_campaign_records(tmp_path, ("a3",), {DUAL_DIE_SKU: nominal_spec_for_sku(DUAL_DIE_SKU)})


@_SKIP_NO_VERIFIER
def test_unknown_fabric_builder_rejected_and_wire_bytes_invert_cleanly() -> None:
    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    unknown_rec = _bound_case(
        sku=DUAL_DIE_SKU,
        soc_arch="A3",
        kind="collective",
        bench_builder="mystery_collective",
        upstream_abi="hcclMystery",
        shape={"bytes": 128 << 20, "group_size": 8},
        world_size=8,
    )
    samples, errs = verifier.evaluate_fabric_collectives([unknown_rec], {DUAL_DIE_SKU: nom_a3})
    assert samples == [] and len(errs) == 1
    assert errs[0].startswith(f"unknown_fabric_builder:{unknown_rec.case.case_id}:mystery_collective")

    payload_128m = float(128 << 20)
    ar_wire = verifier.fabric_wire_bytes_from_api("allreduce", 8, payload_128m)
    assert ar_wire == pytest.approx(payload_128m * 7.0 / 4.0)
    assert api_bytes_from_link_volume("allreduce", 8, ar_wire) == pytest.approx(payload_128m)
    rs_wire = verifier.fabric_wire_bytes_from_api("reduce_scatter", 8, payload_128m)
    assert rs_wire == pytest.approx(payload_128m * 7.0 / 8.0)
    assert api_bytes_from_link_volume("reduce_scatter", 8, rs_wire) == pytest.approx(payload_128m)
    ag_wire = verifier.fabric_wire_bytes_from_api("allgather", 8, payload_128m)
    assert ag_wire == pytest.approx(payload_128m * 7.0)
    assert api_bytes_from_link_volume("allgather", 8, ag_wire) == pytest.approx(payload_128m)

    # Distinct requested algorithms produce distinct evaluated receipts and physical l* <= pred
    ring_rec = _bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", kind="collective", bench_builder="all_reduce",
        upstream_abi="HcclAllReduce", p50_us=50.0, shape={"bytes": 1 << 20, "group_size": 4},
        world_size=4, link_tiers=("d2d_intra_node",), collective_algorithm="ring",
    )
    tree_rec = _bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", kind="collective", bench_builder="all_reduce",
        upstream_abi="HcclAllReduce", p50_us=50.0, shape={"bytes": 1 << 20, "group_size": 4},
        world_size=4, link_tiers=("d2d_intra_node",), collective_algorithm="tree",
    )
    fab_rows, fab_errs = verifier.evaluate_fabric_collectives([ring_rec, tree_rec], {DUAL_DIE_SKU: nom_a3})
    assert fab_errs == [] and len(fab_rows) == 2
    assert fab_rows[0].implementation == "ring" and fab_rows[1].implementation == "tree"
    assert fab_rows[0].pred_us != fab_rows[1].pred_us and fab_rows[0].l_star_us != fab_rows[1].l_star_us
    assert all(row.pred_us >= row.l_star_us > 0.0 for row in fab_rows)

    # Explicit cross-node physical communicator (0, 64) evaluates cross_node bound >= 41.943040 us
    xnode_rec = _bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", kind="collective", bench_builder="all_reduce",
        upstream_abi="hcclAllReduce", p50_us=100.0, shape={"bytes": 1 << 20, "group_size": 2},
        ordered_ranks=(0, 64), link_tiers=("d2d_inter_node",), collective_algorithm="ring",
        timed_node_names=("ar",),
    )
    x_rows, x_errs = verifier.evaluate_fabric_collectives([xnode_rec], {DUAL_DIE_SKU: nom_a3})
    assert x_errs == [] and len(x_rows) == 1
    assert x_rows[0].pred_us == pytest.approx(71.045123, rel=1e-4)
    assert x_rows[0].l_star_us == pytest.approx(41.943040, rel=1e-4)
    assert x_rows[0].pred_us >= x_rows[0].l_star_us

    # Mismatched link_tiers and clock_operator fail closed on fabric evaluation
    bad_tier = _bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", kind="collective", bench_builder="all_reduce",
        upstream_abi="hcclAllReduce", p50_us=100.0, shape={"bytes": 1 << 20, "group_size": 2},
        ordered_ranks=(0, 64), link_tiers=("d2d_intra_package",), collective_algorithm="ring",
    )
    bt_rows, bt_errs = verifier.evaluate_fabric_collectives([bad_tier], {DUAL_DIE_SKU: nom_a3})
    assert bt_rows == [] and len(bt_errs) == 1 and "fabric_link_tier_mismatch" in bt_errs[0]
    bad_clk = _bound_case(
        sku=DUAL_DIE_SKU, soc_arch="A3", kind="collective", bench_builder="all_reduce",
        upstream_abi="hcclAllReduce", p50_us=100.0, shape={"bytes": 1 << 20, "group_size": 2},
        ordered_ranks=(0, 64), link_tiers=("d2d_inter_node",), collective_algorithm="ring",
        clock_operator="busy_union",
    )
    bc_rows, bc_errs = verifier.evaluate_fabric_collectives([bad_clk], {DUAL_DIE_SKU: nom_a3})
    assert bc_rows == [] and len(bc_errs) == 1 and "l_star_binding_clock_operator_mismatch" in bc_errs[0]


@_SKIP_NO_VERIFIER
def test_record_graph_capture_never_defaults_absent_mode_or_eager_to_full() -> None:
    eager_rec = _bound_case(capture_mode="eager")
    assert verifier._resolve_record_graph_capture({}, eager_rec) == "none"
    assert verifier._resolve_record_graph_capture({"graph_mode": "full"}, eager_rec) == "none"
    acl_rec = _bound_case(capture_mode="aclgraph")
    assert verifier._resolve_record_graph_capture({}, acl_rec) == "full"
    assert verifier._resolve_record_graph_capture({"graph_mode": "piecewise"}, acl_rec) == "piecewise"
    assert verifier._resolve_record_graph_capture({}, {"capture_mode": ""}) is None


@_SKIP_NO_VERIFIER
def test_attention_mla_benchmark_contract_mismatches_and_q1_prefill() -> None:
    pref_sp = verifier.resolve_cell_step_params({
        "phase": "prefill", "seq_len": 8192, "concurrency": 1, "tokens": 8192, "prefix_ratio": 0.0,
    })
    dec_sp = verifier.resolve_cell_step_params({
        "phase": "decode", "seq_len": 8192, "concurrency": 1, "tokens": 1, "prefix_ratio": 0.0,
    })

    gbsa_hit = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="fusion_attention", upstream_abi="aclnnBlockSparseAttention", shape={"q_len": 640, "kv_len": 640}),
        _op_row(meta={"native_kind": "aclnnGenericBlockSparseAttention"}),
        pref_sp,
    )
    assert gbsa_hit is not None and gbsa_hit[0] == verifier.MISMATCH_ABI

    sparse_mla = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="absorbed_mla", upstream_abi="aclnnAbsorbedMla", shape={"kv_len": 4224}),
        _op_row(family="mla", meta={"indexed_attention_geometry": {"topk": 512, "window": 128, "compression_ratio": 2, "cache_dtype": "bf16"}}),
        dec_sp,
    )
    assert sparse_mla is not None and sparse_mla[0] == verifier.MISMATCH_SPARSE_VS_DENSE_MLA
    fp8_mla = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="absorbed_mla", upstream_abi="aclnnAbsorbedMla", shape={"kv_len": 8193}, dtypes={"kv_cache": "bf16"}),
        _op_row(family="mla", meta={"indexed_attention_geometry": {"topk": 0, "window": 0, "compression_ratio": 1, "cache_dtype": "fp8_e4m3"}}),
        dec_sp,
    )
    assert fp8_mla is not None and fp8_mla[0] == verifier.MISMATCH_KV_DTYPE

    swap_hit = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="paged_mla", upstream_abi="aclnnPagedMla", shape={"heads": 1, "kv_len": 2, "sequences": 1}),
        _op_row(family="paged_mla", phase="decode", meta={"paged_mla_geometry": {"heads": 2, "contexts": (131072,), "kv_lengths": (131073,), "active_sequence_count": 1}}),
        dec_sp,
    )
    assert swap_hit is not None and swap_hit[0] == verifier.MISMATCH_SHAPE
    ragged_hit = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="paged_mla", upstream_abi="aclnnPagedMla", shape={"heads": 2, "kv_lengths": [8192, 8192], "sequences": 2}),
        _op_row(family="paged_mla", phase="decode", meta={"paged_mla_geometry": {"heads": 2, "contexts": (512, 8192), "kv_lengths": (512, 8192), "active_sequence_count": 2}}),
        dec_sp,
    )
    assert ragged_hit is not None and ragged_hit[0] == verifier.MISMATCH_SHAPE

    noncausal_hit = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="fused_infer_attention", upstream_abi="aclnnFusedInferAttentionScoreV2", shape={"q_len": 2048, "kv_len": 2048}, op_attrs={"sparse_mode": None}),
        _op_row(phase="prefill", local_shape=(2048, 2048, 16, 128), meta={"attention_tensor_view": {"causal": True, "query_dtype": "bf16", "cache_dtype": "bf16"}}),
        pref_sp,
    )
    assert noncausal_hit is not None and noncausal_hit[0] == verifier.MISMATCH_CAUSAL_MASK

    dcp_hit = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="fused_infer_attention", upstream_abi="aclnnFusedInferAttentionScoreV2", shape={"q_len": 2048, "kv_len": 131072}, world_size=1),
        _op_row(phase="prefill", local_shape=(2048, 64512, 16, 128), meta={"cp_per_rank_pairs": (1000, 1000)}),
        pref_sp,
    )
    assert dcp_hit is not None and dcp_hit[0] == verifier.MISMATCH_DCP_SHARDING

    q1_pref_sp = verifier.resolve_cell_step_params({
        "phase": "prefill", "seq_len": 8192, "concurrency": 1, "tokens": 1, "prefix_ratio": 0.0,
    })
    q1_prefill_ok = verifier.detect_benchmark_contract_mismatch(
        _bound_case(bench_builder="fusion_attention", upstream_abi="aclnnFlashAttentionVarLenScoreV2", shape={"q_len": 1, "kv_len": 8192}, op_attrs={"is_prefill": 1}),
        _op_row(phase="prefill", local_shape=(1, 8192, 16, 128), meta={"attention_tensor_view": {"causal": True, "query_dtype": "bf16", "cache_dtype": "bf16"}}),
        q1_pref_sp,
    )
    assert q1_prefill_ok is None

    hist_sp = verifier.resolve_cell_step_params({"phase": "prefill", "seq_len": 72, "concurrency": 1, "tokens": 8})
    hist_row = _op_row(phase="prefill", local_shape=(8, 72, 8, 128), meta={"request_shapes": ((8, 64),)})
    assert verifier._detect_dense_fia_prefill_mismatch(
        _bound_case(bench_builder="fusion_attention", shape={"q_lengths": [8], "actual_seq_lengths_kv": [64]}, op_attrs={"causal": True}),
        hist_row.op_spec, (8, 72, 8, 128), dict(hist_row.op_spec.metadata), hist_sp,
    ) is not None
    assert verifier._detect_dense_fia_prefill_mismatch(
        _bound_case(bench_builder="fusion_attention", shape={"q_lengths": [8], "actual_seq_lengths_kv": [72]}, op_attrs={"causal": True}),
        hist_row.op_spec, (8, 72, 8, 128), dict(hist_row.op_spec.metadata), hist_sp,
    ) is None


@_SKIP_NO_VERIFIER
def test_canonical_measurement_binding_and_target_plan_accounting() -> None:
    ck = CanonicalKernelKey("operator", DUAL_DIE_SKU, "A3", "cann_aclnn", "aclnnRmsNorm", "rms_norm", {"width": 128}, {"x": "bf16"}, {"x": "ND"}, "eager")
    base_case = CampaignCaseRecord(
        "run", ck.case_id(), ck.digest(), "device_kernel", "heldout", "ok", True,
        "stream_saturated", "eager", "elapsed_span", "cold_hbm", 0, (0,), ("n0",),
        10.0, 10.0, 10, 1650.0, "capture://test/trace", "0" * 64, traced_interval_verified=True,
    )
    busy_case = replace(base_case, clock_operator="busy_union")
    ing_elapsed = verifier._build_qualified_record(dict(base_case.to_dict(), canonical_key=ck.to_canonical_dict()), 1650.0)
    ing_busy = verifier._build_qualified_record(dict(busy_case.to_dict(), canonical_key=ck.to_canonical_dict()), 1650.0)
    assert ing_elapsed != ing_busy and ing_elapsed.case.clock_operator == "elapsed_span" and ing_busy.case.clock_operator == "busy_union"
    ref = CasePredictionReference(base_case.case_id, 10.0, 5.0, base_case.timed_nodes, base_case.participating_ranks, base_case.clock_operator, 1650.0)
    with pytest.raises(CampaignIntegrityError, match="l_star_binding_clock_operator_mismatch"):
        _check_case_clock_and_lstar_binding(busy_case, ref, ck.sku, nominal_spec_for_sku(ck.sku))
    bound_ref = bind_case_prediction_reference(
        base_case, pred_us=10.0, l_star_us=5.0, timed_nodes=("n0",),
        participating_ranks=(0,), clock_operator="elapsed_span", normalized_clock_mhz=1650.0, sku=ck.sku,
    )
    assert bound_ref == ref

    s_a = _sample(case_id="a")
    disps, acct = verifier._build_target_plan_accounting(["a", "b", "c"], [s_a], [s_a], [{"case_id": "c"}], [], ["b"], {"A": ["a"]})
    assert disps == {"a": verifier.DISPOSITION_SCORED, "b": verifier.DISPOSITION_UNEXECUTED_CAP, "c": verifier.DISPOSITION_MISMATCH}
    assert acct["complete"] is False and acct["unexecuted_count"] == 1 and acct["mismatched_count"] == 1
    disps_ok, acct_ok = verifier._build_target_plan_accounting(["a"], [s_a], [s_a], [], [], [], {"A": ["a"]})
    assert disps_ok == {"a": verifier.DISPOSITION_SCORED} and acct_ok["complete"] is True


@_SKIP_NO_SCOREBOARD
def test_dual_track_bound_chains_accept_breakthrough_and_seal_grid_receipts() -> None:
    witness = DualTrackBoundSummary(
        120, 20, 90, 35, 110, 40,
        attributions=(EngineeringAttributionRecord("r0", "tune", 80),),
    )
    assert witness.fusion_breakthrough_ns == 50
    ok = scoreboard.verify_dual_track_bound_chains(witness)
    assert ok["valid"] is True
    assert ok["shipping_chain_valid"] is True
    assert ok["fused_chain_valid"] is True
    assert ok["fusion_breakthrough_ns"] == 50

    audit = scoreboard.audit_dual_track_bound_contract()
    assert audit["passed"] is True
    assert audit["breakthrough_ns"] == 50

    bad_ship = scoreboard.verify_dual_track_bound_chains({
        "t_sim_ns": 120, "l_global_ns": 20, "l_cur_ship_ns": 115,
        "l_cur_fused_ns": 35, "u_cur_ns": 110, "u_fused_ns": 40,
    })
    assert bad_ship["valid"] is False and bad_ship["shipping_chain_valid"] is False

    bad_fused = scoreboard.verify_dual_track_bound_chains({
        "t_sim_ns": 120, "l_global_ns": 20, "l_cur_ship_ns": 90,
        "l_cur_fused_ns": 45, "u_cur_ns": 110, "u_fused_ns": 40,
    })
    assert bad_fused["valid"] is False and bad_fused["fused_chain_valid"] is False

    status_only_rows = [
        {"name": f"test_universe_admission_all_models_on_sku[sku_{i}]", "status": "PASS", "reason": ""}
        for i in range(16)
    ]
    fake_seal = scoreboard.seal_planned_grid_receipts(status_only_rows, unique_models=43, total_skus=16)
    assert fake_seal["sealed_receipts"] == 0
    assert fake_seal["complete"] is False

    models = [f"model_{m}" for m in range(43)]
    skus = [f"sku_{s}" for s in range(16)]
    observed = [
        {"model_id": m, "sku": s, "phase": p, "graph_id": f"g-{m}-{s}-{p}", "span_ms": 1.25}
        for s in skus
        for m in models
        for p in ("prefill", "decode")
    ]
    seal = scoreboard.seal_planned_grid_receipts(
        observed, unique_models=43, total_skus=16, planned_models=models, planned_skus=skus,
    )
    assert seal["sealed_receipts"] == 1376
    assert seal["meets_floor"] is True
    assert seal["complete"] is True
    assert len(str(seal["receipt_seal_sha256"])) == 64

    missing_one = scoreboard.seal_planned_grid_receipts(
        observed[:-1], unique_models=43, total_skus=16, planned_models=models, planned_skus=skus,
    )
    assert missing_one["sealed_receipts"] == 1375
    assert missing_one["missing_receipt_count"] == 1
    assert missing_one["complete"] is False

    under_floor = scoreboard.seal_planned_grid_receipts(
        [r for r in observed if r["sku"] in set(skus[:8])],
        unique_models=43, total_skus=8, planned_models=models, planned_skus=skus[:8],
    )
    assert under_floor["sealed_receipts"] == 688
    assert under_floor["meets_floor"] is False
    assert under_floor["complete"] is False


def test_abi_registry_cache_maxsize_named_constant() -> None:
    assert hasattr(abi_registry, "_ARCH_SKU_CACHE_MAXSIZE")
    assert isinstance(abi_registry._ARCH_SKU_CACHE_MAXSIZE, int)
    assert abi_registry._ARCH_SKU_CACHE_MAXSIZE == 8
    assert abi_registry.equivalent_skus_for_arch.cache_parameters()["maxsize"] == abi_registry._ARCH_SKU_CACHE_MAXSIZE


def _minimal_export_row(
    *,
    op_id: str = "op0",
    family: str = "attention",
    recipe: str = "flash_attention",
    shape: tuple[int, ...] = (1, 128),
    link_bytes: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        op_id=op_id,
        layer=0,
        family=family,
        recipe=recipe,
        dtype="bf16",
        shape=shape,
        link_bytes=link_bytes,
        comm_domain_tag="",
        occurrence=None,
    )


def test_operator_matrix_plan_compiler_b1_to_b5_and_m1_3_locks() -> None:
    arm = ParallelArmSpec(arm_id="tp1", dp=1, tp=1, ep=1, pp=1, dcp=1, pcp=1, num_devices=1)
    model_stub = SimpleNamespace(
        hidden_size=5120,
        vocab_size=152064,
        num_experts=1,
        mla=None,
        layer_plans=(SimpleNamespace(num_heads=32, num_kv_heads=8, head_dim=128, attention="gqa", index_n_heads=0, index_head_dim=0, index_topk=0),),
    )

    # B1: Decode / inference FIA & GBSA never route to training fusion_attention
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention", "", ("bf16",), {"is_prefill": 0},
    ) == ("fused_infer_attention", "aclnnFusedInferAttentionScore")
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention", "torch_npu.npu_fusion_attention", ("bf16",), {}, phase="decode",
    ) == ("fused_infer_attention", "aclnnFusedInferAttentionScore")
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention", "aclnnFusedInferAttentionScore", ("bf16",), {"is_prefill": 1},
    ) == ("fused_infer_attention", "aclnnFusedInferAttentionScore")
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention", "aclnnBlockSparseAttention", ("bf16",), {"is_prefill": 1},
    ) == ("block_sparse_attention_c8", "aclnnBlockSparseAttention")
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention_prefill", "aclnnFlashAttentionVarLenScoreV2", ("bf16",), {"is_prefill": 1},
    ) == ("fusion_attention", "aclnnFlashAttentionVarLenScoreV2")

    # B2: lightning_indexer emits structured geometry (never inflated batch*kv_len in tokens)
    idx_meta = {
        "quant_indexer_work": {
            "sequence_partition": ((1, 131071), (1, 131071)),
            "heads": 64,
            "kv_heads": 1,
            "head_dim": 128,
            "index_topk": 2048,
            "key_block_size": 2528,
        },
    }
    idx_op = _minimal_export_row(
        op_id="idx0", family="indexer", recipe="quant_lightning_indexer", shape=(14_680_064, 128),
    )
    idx_shape = operator_matrix._op_shape_dict(
        idx_op, "lightning_indexer",
        seq_len=131072, concurrency=2, parallel=arm, phase="decode",
        q_len_step=1, meta_dict=idx_meta, model_spec=model_stub, group_ranks=(), kv_block_size=2528,
    )
    assert idx_shape == {
        "batch": 2,
        "q_len": 1,
        "kv_len": 131072,
        "heads": 64,
        "kv_heads": 1,
        "head_dim": 128,
        "index_topk": 2048,
        "kv_kernel_block_size": operator_matrix.QUANT_LIGHTNING_INDEXER_MAX_KV_KERNEL_BLOCK_SIZE,
    }
    assert "tokens" not in idx_shape

    # B3: paged_mla_geometry, indexed_attention_geometry, attention_tensor_view avoid heads/kv_len swap
    misleading_dims = (4, 16384, 2, 512)
    mla_op = _minimal_export_row(op_id="mla0", shape=misleading_dims)
    sh_paged = operator_matrix._op_shape_dict(
        mla_op, "absorbed_mla",
        seq_len=16384, concurrency=4, parallel=arm, phase="decode", q_len_step=1,
        meta_dict={"paged_mla_geometry": {"logical_heads": 128, "kv_lengths": (8192, 8192, 8192, 8192), "latent_width": 512}},
        model_spec=model_stub, group_ranks=(),
    )
    assert sh_paged["heads"] == 128 and sh_paged["kv_heads"] == 1 and sh_paged["kv_len"] == 8192 and sh_paged["head_dim"] == 512

    sh_indexed = operator_matrix._op_shape_dict(
        mla_op, "absorbed_mla",
        seq_len=16384, concurrency=2, parallel=arm, phase="decode", q_len_step=1,
        meta_dict={"indexed_attention_geometry": {"heads": 64, "sequences": ((1, 4095), (1, 4095)), "latent": 512}},
        model_spec=model_stub, group_ranks=(),
    )
    assert sh_indexed["heads"] == 64 and sh_indexed["kv_heads"] == 1 and sh_indexed["kv_len"] == 4096 and sh_indexed["head_dim"] == 512

    sh_tv = operator_matrix._op_shape_dict(
        mla_op, "fused_infer_attention",
        seq_len=16384, concurrency=2, parallel=arm, phase="decode", q_len_step=1,
        meta_dict={"attention_tensor_view": {"query_shape": (2, 32, 128), "key_shape": (4096, 8, 128), "kv_lengths": (4096, 4096)}},
        model_spec=model_stub, group_ranks=(),
    )
    assert sh_tv["heads"] == 32 and sh_tv["kv_heads"] == 8 and sh_tv["kv_len"] == 4096 and sh_tv["head_dim"] == 128

    # B4: MLA decode (head_dim==512 & kv_heads==1 or MLA geometry) routes to absorbed_mla with RoPE ports
    assert operator_matrix.resolve_builder_strict(
        "attention", "fused_infer_attention", "aclnnFusedInferAttentionScore", ("bf16",),
        {"is_prefill": 0, "head_dim": 512, "kv_heads": 1},
    ) == ("absorbed_mla", "aclnnFusedInferAttentionScoreV4")
    assert operator_matrix.resolve_builder_strict(
        "attention", "flash_attention", "", ("bf16",),
        {"paged_mla_geometry": {"heads": 16, "kv_lengths": (4096,)}},
    ) == ("absorbed_mla", "aclnnFusedInferAttentionScoreV4")
    ck_mla = operator_matrix.build_canonical_kernel_key(
        mla_op, sku=DUAL_DIE_SKU, soc_arch="A3", builder="absorbed_mla",
        upstream_abi="aclnnFusedInferAttentionScoreV4", abi_backend="cann_aclnn",
        phase="decode", seq_len=8192, concurrency=4, capture_mode="aclgraph",
        parallel=arm, kv_block_size=128, shape_dict=sh_paged, cube_dtype="bf16",
        link_tier="d2d_intra_node",
    )
    assert "query_rope" in ck_mla.dtypes and "key_rope" in ck_mla.dtypes
    in_sh, _, _, _, _, _ = operator_matrix._resolve_op_port_abi(mla_op, "absorbed_mla", sh_paged, ck_mla, None)
    assert ",64" in in_sh

    # B5: Separate & clamp kv_kernel_block_size while keeping allocator block size intact
    ck_fia_over = operator_matrix.build_canonical_kernel_key(
        mla_op, sku=DUAL_DIE_SKU, soc_arch="A3", builder="fused_infer_attention",
        upstream_abi="aclnnFusedInferAttentionScore", abi_backend="cann_aclnn",
        phase="decode", seq_len=8192, concurrency=2, capture_mode="aclgraph",
        parallel=arm, kv_block_size=1424, shape_dict=sh_tv, cube_dtype="bf16",
        link_tier="d2d_intra_node",
    )
    assert ck_fia_over.kv_allocator_block_size == 1424
    assert ck_fia_over.kv_kernel_block_size == operator_matrix.FIA_MAX_KV_KERNEL_BLOCK_SIZE == 512

    ck_idx_over = operator_matrix.build_canonical_kernel_key(
        idx_op, sku=GEN5_DT_SKU, soc_arch="A5", builder="lightning_indexer",
        upstream_abi="aclnnQuantLightningIndexerV2", abi_backend="cann_aclnn",
        phase="decode", seq_len=131072, concurrency=2, capture_mode="aclgraph",
        parallel=arm, kv_block_size=2528, shape_dict=idx_shape, cube_dtype="int8",
        link_tier="d2d_intra_node",
    )
    assert ck_idx_over.kv_allocator_block_size == 2528
    assert ck_idx_over.kv_kernel_block_size == operator_matrix.QUANT_LIGHTNING_INDEXER_MAX_KV_KERNEL_BLOCK_SIZE == 1024
    idx_in_sh, _, _, idx_out_sh, _, _ = operator_matrix._resolve_op_port_abi(
        idx_op, "lightning_indexer", idx_shape, ck_idx_over, None,
    )
    assert "2,64,128" in idx_in_sh and "2,1,2048" in idx_out_sh

    # M1-3: vocab_embedding preserves 2D (tokens, width) + vocab_size (never flattens to tokens*hidden, 1)
    emb_op = _minimal_export_row(op_id="embedding", family="embedding", recipe="embedding", shape=(16 * 5120,))
    emb_shape = operator_matrix._op_shape_dict(
        emb_op, "vocab_embedding",
        seq_len=16, concurrency=1, parallel=arm, phase="prefill",
        q_len_step=16, meta_dict={}, model_spec=model_stub, group_ranks=(),
    )
    assert emb_shape == {"tokens": 16, "width": 5120, "vocab_size": 152064}
    ck_emb = operator_matrix.build_canonical_kernel_key(
        emb_op, sku=DUAL_DIE_SKU, soc_arch="A3", builder="vocab_embedding",
        upstream_abi="aclnnEmbedding", abi_backend="cann_aclnn",
        phase="prefill", seq_len=16, concurrency=1, capture_mode="eager",
        parallel=arm, kv_block_size=128, shape_dict=emb_shape, cube_dtype="bf16",
        link_tier="d2d_intra_node",
    )
    emb_in_sh, emb_in_dt, _, emb_out_sh, _, _ = operator_matrix._resolve_op_port_abi(
        emb_op, "vocab_embedding", emb_shape, ck_emb, None,
    )
    assert emb_in_sh == "16;152064,5120" and emb_in_dt == "INT64;BF16" and emb_out_sh == "16,5120"


def test_operator_matrix_canonical_family_map_gemm_abi_and_physical_participants() -> None:
    fmap = operator_matrix.BUILDER_TO_CANONICAL_FAMILY_MAP
    assert operator_matrix.BUILDERS.issubset(fmap.keys())
    assert all(isinstance(v, tuple) and len(v) >= 1 for v in fmap.values())
    assert "mhc" in fmap["hc_pre"]
    assert {"gate_projection", "output_projection"} <= set(fmap["matmul"])
    assert "pad" in fmap["tensor_pad"]
    assert "gather" in fmap["strided_gather"]
    assert "swiglu" in fmap["swiglu_oai"]
    assert "add_rmsnorm_quant" in fmap["add_rms_norm_quant"]
    assert "rms_norm_gated" in fmap["rms_norm_gated"]
    assert "grouped_gemm" in fmap["grouped_matmul"]
    assert "topk" in fmap["indexer_topk"]
    assert "kv_cache_write" in fmap["scatter_pa_kv_cache"]
    assert fmap["all_to_all_v"][0] == "alltoallv"

    # Dense & grouped MX ABI + scale shapes + effective K
    assert operator_matrix.resolve_builder_strict(
        "gate_projection", "linear", "", ("mxfp8",), {"activation_quant_mode": "dynamic_mx32"},
    ) == ("quant_matmul", "aclnnQuantMatmulV5")
    assert operator_matrix.resolve_builder_strict(
        "grouped_gemm", "grouped_matmul", "", ("mxfp4",), {"weight_block": (1, 32)},
    ) == ("grouped_matmul", "aclnnGroupedMatmulV4")

    arm = ParallelArmSpec(arm_id="ep8", dp=1, tp=1, ep=8, pp=1, dcp=1, pcp=1, num_devices=8)
    model_stub = SimpleNamespace(hidden_size=4096, vocab_size=32000, num_experts=64, mla=None, layer_plans=())
    mx_abi = TensorPrecisionABI(
        linear_method="mx_fp4",
        input_dtype="fp8_e4m3",
        weight_dtype="mxfp4",
        output_dtype="bf16",
        compute_dtype="mxfp4",
        weight_layout="FRACTAL_NZ",
        weight_block=(1, 32),
        weight_scale_dtype="fp8_e8m0",
        act_group_size=32,
        act_scale_dtype="fp8_e8m0",
        activation_quant_mode="dynamic_mx32",
    )
    gmm_op = _minimal_export_row(op_id="gmm0", family="grouped_gemm", recipe="grouped_matmul", shape=(32, 4096, 1024))
    gmm_shape = operator_matrix._op_shape_dict(
        gmm_op, "grouped_matmul",
        seq_len=128, concurrency=1, parallel=arm, phase="decode", q_len_step=32,
        meta_dict={"packed_k": True, "local_experts": 8}, model_spec=model_stub,
        group_ranks=(), precision_abi=mx_abi,
    )
    assert gmm_shape == {"m": 32, "n": 4096, "k": 2048, "e": 8}
    ck_gmm = operator_matrix.build_canonical_kernel_key(
        gmm_op, sku=GEN5_DT_SKU, soc_arch="A5", builder="grouped_matmul",
        upstream_abi="aclnnGroupedMatmulV4", abi_backend="cann_aclnn",
        phase="decode", seq_len=128, concurrency=1, capture_mode="aclgraph",
        parallel=arm, kv_block_size=128, shape_dict=gmm_shape, cube_dtype="mxfp4",
        link_tier="d2d_intra_node", precision_abi=mx_abi,
    )
    assert ck_gmm.quant_meta["effective_k"] == 2048
    assert tuple(ck_gmm.quant_meta["weight_scale_shape"]) == (8, 64, 4096)
    assert tuple(ck_gmm.quant_meta["act_scale_shape"]) == (32, 64)

    # Collectives: zero default "ring" and zero synthetic range(gsize) fallback
    coll_op = _minimal_export_row(op_id="ar0", family="allreduce", recipe="allreduce", shape=(1024,), link_bytes=4096.0)
    with pytest.raises(operator_matrix.BenchTopologyError, match="collective_participants_unresolved"):
        operator_matrix._resolve_collective_participants(coll_op, {}, arm)
    with pytest.raises(operator_matrix.BenchTopologyError, match="collective_participants_missing"):
        operator_matrix.build_canonical_kernel_key(
            coll_op, sku=DUAL_DIE_SKU, soc_arch="A3", builder="all_reduce",
            upstream_abi="hcclAllReduce", abi_backend="hccl_mc2",
            phase="decode", seq_len=128, concurrency=1, capture_mode="eager",
            parallel=arm, kv_block_size=128, shape_dict={"bytes": 4096, "group_size": 4},
            cube_dtype="bf16", link_tier="d2d_intra_node", group_ranks=None,
        )
    ck_coll = operator_matrix.build_canonical_kernel_key(
        coll_op, sku=DUAL_DIE_SKU, soc_arch="A3", builder="all_reduce",
        upstream_abi="hcclAllReduce", abi_backend="hccl_mc2",
        phase="decode", seq_len=128, concurrency=1, capture_mode="eager",
        parallel=arm, kv_block_size=128, shape_dict={"bytes": 4096, "group_size": 4},
        cube_dtype="bf16", link_tier="d2d_intra_node", group_ranks=(2, 0, 3, 1),
    )
    assert ck_coll.ordered_rank_placement == (2, 0, 3, 1)
    assert ck_coll.collective_algorithm is None


@_SKIP_NO_VERIFIER
@pytest.mark.tier1
def test_forking_pickler_and_workers_2_vs_1_equality(tmp_path: Path) -> None:
    from multiprocessing.reduction import ForkingPickler

    nom_a3 = nominal_spec_for_sku(DUAL_DIE_SKU)
    nom_a5 = nominal_spec_for_sku(GEN5_DT_SKU)
    ck = CanonicalKernelKey(
        kind="operator", sku=DUAL_DIE_SKU, soc_arch="A3", abi_backend="cann_aclnn",
        upstream_abi="aclnnMatmul", bench_builder="matmul",
        canonical_shapes={"m": 16, "n": 4096, "k": 4096},
        dtypes={"input": "bf16", "output": "bf16"}, layouts={"input": "ND", "output": "ND"},
        capture_mode="eager", quant_meta={"weight_block": [1, 32]}, op_attrs={"phase": "decode"},
    )
    raw_rec = {
        "acquisition_uid": "acq-fp-1",
        "case_id": ck.case_id(),
        "canonical_key_digest": ck.digest(),
        "boundary": "device_kernel",
        "split": "heldout",
        "status": "ok",
        "qualified": True,
        "timing_mode": "stream_saturated",
        "capture_mode": "eager",
        "clock_operator": "elapsed_span",
        "residency": "cold_hbm",
        "rank": 0,
        "participating_ranks": [0],
        "timed_nodes": ["n0"],
        "p50_us": 25.0,
        "p90_us": 26.0,
        "p99_us": 27.0,
        "samples_count": 10,
        "observed_clock_mhz": nom_a3.nominal_clock_mhz,
        "capture_uri": "capture://test/fp",
        "actual_executed_shape": {"m": 16, "n": 4096, "k": 4096},
        "upstream_abi": "aclnnMatmul",
        "abi_backend": "cann_aclnn",
        "bench_builder": "matmul",
        "traced_interval_verified": True,
    }
    raw_rec["raw_sha256"] = compute_case_raw_sha256(raw_rec)
    case_rec = CampaignCaseRecord.from_mapping(raw_rec)

    assert ForkingPickler.loads(ForkingPickler.dumps(ck)) == ck
    assert ForkingPickler.loads(ForkingPickler.dumps(case_rec)) == case_rec
    assert ForkingPickler.loads(ForkingPickler.dumps(nom_a3)) == nom_a3

    for sku_tag, sku_name, soc, nom in (
        ("a3", DUAL_DIE_SKU, "A3", nom_a3),
        ("a5", GEN5_DT_SKU, "A5", nom_a5),
    ):
        ck_s = replace(ck, sku=sku_name, soc_arch=soc)
        doc = {
            **raw_rec,
            "acquisition_uid": f"acq-{sku_tag}",
            "case_id": ck_s.case_id(),
            "canonical_key_digest": ck_s.digest(),
            "observed_clock_mhz": nom.nominal_clock_mhz,
            "sku": sku_name,
            "canonical_key": ck_s.to_canonical_dict(),
        }
        doc["raw_sha256"] = compute_case_raw_sha256(doc)
        sku_dir = tmp_path / sku_tag
        sku_dir.mkdir()
        (sku_dir / "s0_l1_results.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")

    nom_map = {DUAL_DIE_SKU: nom_a3, GEN5_DT_SKU: nom_a5}
    res_w1 = verifier.load_campaign_records(tmp_path, ("a3", "a5"), nom_map, workers=1)
    res_w2 = verifier.load_campaign_records(tmp_path, ("a3", "a5"), nom_map, workers=2)
    assert len(res_w1[0]) == 2
    assert res_w2 == res_w1


def test_alltoallv_split_sizes_off_diagonal_peer_bytes_and_fail_closed() -> None:
    assert operator_matrix.resolve_fabric_collective_abi("all_to_all_v") == ("all_to_all_v", "hcclAlltoAllV")
    ck_v = CanonicalKernelKey(
        kind="collective", sku=DUAL_DIE_SKU, soc_arch="A3", abi_backend="hccl_mc2",
        upstream_abi="hcclAlltoAllV", bench_builder="all_to_all_v",
        canonical_shapes={"bytes": 4096, "group_size": 4},
        dtypes={"input": "bf16"}, layouts={"input": "ND"}, capture_mode="eager",
        ordered_rank_placement=(2, 0, 3, 1), link_tiers=("d2d_intra_node",),
        split_sizes=(10, 20, 30, 40),
    )
    assert ck_v.canonical_collective_family() == "alltoallv"

    op_stub = SimpleNamespace(dtype="bf16", op_id="a2av0")
    asymmetric_matrix = [
        [10, 20, 30, 40],
        [5, 15, 25, 35],
        [4, 8, 12, 16],
        [1, 2, 3, 4],
    ]
    peer_dict, local_copy, offdiag = _decode_alltoallv_splits(
        op_stub,
        {"split_sizes": asymmetric_matrix, "split_style": "matrix", "dtype": "bf16"},
        comm_size=4,
    )
    assert local_copy == (20, 30, 24, 8)
    assert peer_dict["kind"] == "matrix"
    assert offdiag == (
        (0, 40, 60, 80),
        (10, 0, 50, 70),
        (8, 16, 0, 32),
        (2, 4, 6, 0),
    )
    assert all(offdiag[i][i] == 0 for i in range(4))

    with pytest.raises(ModelingError, match="alltoallv_split_sizes_required"):
        _decode_alltoallv_splits(op_stub, {"dtype": "bf16"}, comm_size=4)


def test_campaign_reconcile_cache_alias_wrong_source_and_store_v3() -> None:
    assert not hasattr(campaign_reconcile, "replay_step_dag_us")

    ck_a = CanonicalKernelKey(
        kind="operator", sku=DUAL_DIE_SKU, soc_arch="A3", abi_backend="cann_aclnn",
        upstream_abi="aclnnRmsNorm", bench_builder="rms_norm",
        canonical_shapes={"tokens": 16, "width": 4096},
        dtypes={"input": "bf16", "output": "bf16"}, layouts={"input": "ND", "output": "ND"},
        capture_mode="eager",
    )
    ck_b = replace(ck_a, canonical_shapes={"tokens": 32, "width": 4096})

    def _sealed_case(
        *,
        acq_uid: str,
        ck: CanonicalKernelKey,
        cache_status: str = "measured",
        measured_in_run_id: str = "run-src-1",
        extra_fields: dict[str, object] | None = None,
    ) -> dict[str, object]:
        doc: dict[str, object] = {
            "acquisition_uid": acq_uid,
            "case_id": ck.case_id(),
            "canonical_key_digest": ck.digest(),
            "boundary": "device_kernel",
            "split": "heldout",
            "status": "ok",
            "qualified": True,
            "timing_mode": "stream_saturated",
            "capture_mode": "eager",
            "clock_operator": "elapsed_span",
            "residency": "cold_hbm",
            "rank": 0,
            "participating_ranks": [0],
            "timed_nodes": ["n0"],
            "p50_us": 12.5,
            "p99_us": 13.5,
            "samples_count": 10,
            "observed_clock_mhz": 1650.0,
            "capture_uri": "capture://test/alias",
            "cache_status": cache_status,
            "measured_in_run_id": measured_in_run_id,
            "run_shard": "shards/run-src-1.jsonl",
            "traced_interval_verified": True,
        }
        if extra_fields:
            doc.update(extra_fields)
        doc["raw_sha256"] = compute_case_raw_sha256(doc)
        return doc

    src_a_dict = _sealed_case(acq_uid="acq-src-a", ck=ck_a)
    src_b_dict = _sealed_case(acq_uid="acq-src-b", ck=ck_b)
    src_a = CampaignCaseRecord.from_mapping(src_a_dict)

    # Valid cache alias resolves cleanly to sealed source
    good_alias_dict = dict(src_a_dict, cache_status="hit")
    good_alias = CampaignCaseRecord.from_mapping(good_alias_dict)
    assert resolve_cache_alias_source(good_alias, {"acq-src-a": src_a}) == src_a

    # Alias pointing to wrong source (different case_id / digest) fails closed
    wrong_src_alias = CampaignCaseRecord.from_mapping({
        **good_alias_dict,
        "source_acquisition_uid": "acq-src-b",
    })
    with pytest.raises(CampaignIntegrityError, match="cache_alias_wrong_source_case_id"):
        resolve_cache_alias_source(wrong_src_alias, {"acq-src-b": src_b_dict})

    # Alias with missing source acquisition fails closed
    with pytest.raises(CampaignIntegrityError, match="cache_alias_unresolved_source"):
        resolve_cache_alias_source(good_alias, {})

    # Alias chaining to another cache hit fails closed
    with pytest.raises(CampaignIntegrityError, match="cache_alias_chained_hit_forbidden"):
        resolve_cache_alias_source(good_alias, {"acq-src-a": good_alias})

    # Plan conservation rejects cache alias pointing to wrong source and accepts sealed v3 store
    plan_case = BenchPlanCaseV2(
        acquisition_uid="acq-plan-a",
        case_id=ck_a.case_id(),
        canonical_key_digest=ck_a.digest(),
        canonical_key=ck_a,
        kind="operator",
        level="L1",
        boundary="device_kernel",
        split="heldout",
        phase="decode",
        stage="s0_l1",
        capture_mode="eager",
    )
    plan = BenchPlanV2(
        plan_id="plan-alias-test",
        sku=DUAL_DIE_SKU,
        soc_arch="A3",
        cases=(plan_case,),
        reverse_index={},
    ).with_computed_seal()

    vfp = BenchEnvFingerprint(
        sku=DUAL_DIE_SKU,
        soc_arch="A3",
        hw_geometry={"dies_per_node": 16},
        driver_version="25.0",
        cann_version="8.2.RC1",
        cann_innerversion="V100R001C22",
        cann_packages={"ops": "8.2"},
        torch_version="2.6.0",
        torch_npu_version="2.6.0",
        va_commit="abc1234",
        triton_version="3.2.0",
        custom_op_libs={},
        profiler_version="1.0",
        timing_protocol_id="msprof_v1",
    )
    v3_campaign_doc: dict[str, object] = {
        "schema": "mindie-bench-campaign/3",
        "store_version": "campaign_store_v3",
        "campaign_id": "camp-v3-alias",
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "env_fingerprint_id": vfp.env_fingerprint_id,
        "version_fingerprint": vfp.to_dict(),
        "clock_operator": "elapsed_span",
        "observations_jsonl": "obs.jsonl",
        "observations_sha256": "2" * 64,
        "cases": [good_alias_dict],
        "blocked_cases": [],
        "worker_diagnostics": [],
    }
    v3_campaign_doc["campaign_sha256"] = compute_campaign_sha256(v3_campaign_doc)
    v3_manifest = verify_campaign_integrity(v3_campaign_doc, verify_case_raw_sha256=True)
    cons_ok = verify_plan_and_occurrence_conservation(
        v3_manifest, plan, source_acquisitions={"acq-src-a": src_a_dict},
    )
    assert cons_ok["verified_cache_aliases"] == 1

    bad_manifest = CampaignManifest(
        campaign_id=v3_manifest.campaign_id,
        plan_id=plan.plan_id,
        plan_sha256=plan.plan_sha256,
        env_fingerprint_id=v3_manifest.env_fingerprint_id,
        version_fingerprint=vfp,
        clock_operator="elapsed_span",
        observations_jsonl="obs.jsonl",
        observations_sha256="2" * 64,
        cases=(wrong_src_alias,),
        blocked_cases=(),
        worker_diagnostics=(),
        campaign_sha256="3" * 64,
    )
    with pytest.raises(CampaignIntegrityError, match="cache_alias_wrong_source_case_id"):
        verify_plan_and_occurrence_conservation(
            bad_manifest, plan, source_acquisitions={"acq-src-b": src_b_dict},
        )
