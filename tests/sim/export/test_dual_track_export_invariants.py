# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AG018-pure dual-track bounds and 4-gap attribution export invariants.

[Role] Verify read-only projection of ``DualTrackBoundSummary`` and one-way
  ``EngineeringAttributionRecord`` sums across ``ExportBundle``,
  ``public_view``, ``agent_brief`` (< 8 KB budget & Markdown digest), and
  ``Summary`` OOXML worksheet (Block 5 strictly below Block 4 with zero
  row shift in cross-sheet KPI coordinates ``14..27``), plus AST ``AG018``
  import purity on governed L5b export modules.
[Invariants] Zero clamping on signed ``gap_sim_vs_obs_ns``, zero bound
  recomputation in ``mindie_sim/export/**``, zero SKU literals outside
  ``tests/_support/axes.py``, and bit-identical output when dual-track
  bounds are absent.
[Timeouts & Locks] Deterministic CPU-only evaluation; no locks, network, or
  NPU device contexts.
[Side-Effect Policy] Writes temporary test artifacts only under pytest
  ``tmp_path``.
"""
from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _helpers import evaluate_clean_step
from _support.axes import GEN5_DT_SKU
from mindie_agent.sim import reporting
from mindie_agent.sim.export import export_comparison_xlsx
from mindie_agent.sim.export.agent_brief import (
    AGENT_BRIEF_MAX_BYTES,
    build_agent_brief,
    export_agent_brief,
    format_executive_digest_markdown,
)
from mindie_agent.sim.export.comparison import build_macro_module_breakdown
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.public_view import (
    PUBLIC_ATTRIBUTION_CATEGORY_ORDER,
    project_agent_brief_mapping,
    project_dual_track_bounds,
)
from mindie_agent.sim.export.surface_validation import (
    TamperedSurfaceProjectionError,
    validate_export_bundle,
)
from mindie_agent.sim.export.xlsx_exporter import prepare_comparison_xlsx
from mindie_agent.sim.export.xlsx_summary import (
    SHEET_SUMMARY,
    SUM_B5_CAT_COL,
    SUM_B5_NS_COL,
    SUM_KPI_AMORTIZED_ROW,
    SUM_KPI_NTOK_ROW,
    SUM_KPI_STEP_ROW,
    SUM_KPI_WALL_ROW,
    SUMMARY_COLS,
    populate_summary_sheet,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import DTypeCode, ObservedClockSpec
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay, load_primitives
from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import KernelObservationRow, ReconciliationSummary
from mindie_agent.sim.schema.scenario_contracts import (
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
)

pytestmark = pytest.mark.tier1

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORT_GOVERNED_FILES: tuple[Path, ...] = (
    REPO_ROOT / "mindie_agent" / "sim" / "schema" / "report.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "bundle.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "public_view.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "agent_brief.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "xlsx_summary.py",
)
FORBIDDEN_EXPORT_PREFIXES: tuple[str, ...] = (
    'mindie_agent.sim.prediction.spine',
    'mindie_agent.sim.stacks',
    'mindie_agent.sim.modeling',
    'mindie_agent.sim.sweep',
    'mindie_agent.sim.api',
    'mindie_agent.sim.reporting',
)

TEST_LAYER_COUNT = 2
TEST_TP_SHARD = 2
TEST_PROMPT_TOKENS = 256
TEST_OUTPUT_TOKENS = 64
TEST_OBSERVED_CLOCK_MHZ = 7_000.0
TEST_HBM_RATE_MULTIPLIER = 8

SYN_T_SIM_NS = 10_000_000
SYN_L_GLOBAL_NS = 5_000_000
SYN_L_CUR_SHIP_NS = 7_500_000
SYN_L_CUR_FUSED_NS = 5_600_000
SYN_U_CUR_NS = 8_400_000
SYN_U_FUSED_NS = 6_400_000
SYN_T_OBS_LOWER_NS = 9_250_000
SYN_EXPECTED_NEG_OBS_GAP_NS = SYN_T_OBS_LOWER_NS - SYN_T_SIM_NS
SYN_EXPECTED_BREAKTHROUGH_NS = SYN_L_CUR_SHIP_NS - SYN_U_FUSED_NS
SYN_VERBOSE_RECORD_COUNT = 24
SYN_PER_RECORD_GAIN_NS = 150_000
SYN_LONG_DETAIL_REPEAT = 40
KPI_ANCHOR_ROWS: tuple[int, ...] = (
    SUM_KPI_STEP_ROW,
    SUM_KPI_AMORTIZED_ROW,
    SUM_KPI_NTOK_ROW,
)
BLOCK5_REQUIRED_LABELS: tuple[str, ...] = (
    "bound_scope",
    "T_sim",
    "L_global",
    "L_cur(ship)",
    "L_cur(fused)",
    "U_cur",
    "U_fused",
    "Gap 1: T_sim - L_global (gap_global_ns)",
    "Gap 2: T_sim - L_cur(ship) (gap_cur_op_ns)",
    "Gap 3: T_sim - U_fused (gap_witness_fused_ns)",
    "Gap 4: T_obs - T_sim (gap_sim_vs_obs_ns)",
    "Fusion Breakthrough (fusion_breakthrough_ns)",
    "Attribution: tune",
    "Attribution: framework_integration",
    "Attribution: extend_abi",
    "Attribution: new_op",
    "Attribution: unresolved",
    "Attribution Total (Conserved = T_sim - U_fused)",
)


def _evaluate_compact_step(
    *,
    include_modeling: bool = False,
    search_modeling: bool = False,
    include_dual_track_bounds: bool = False,
):
    return evaluate_clean_step(
        "qwen3-32b",
        GEN5_DT_SKU,
        layers=TEST_LAYER_COUNT,
        tp=TEST_TP_SHARD,
        dp=1,
        ep=1,
        pp=1,
        num_devices=TEST_TP_SHARD,
        quant="bf16",
        prompt_tokens=TEST_PROMPT_TOKENS,
        output_tokens=TEST_OUTPUT_TOKENS,
        concurrency=1,
        enrich=True,
        include_modeling=include_modeling,
        search_modeling=search_modeling,
        include_dual_track_bounds=include_dual_track_bounds,
    )


def _summary_rows_by_label(ws: Worksheet) -> dict[str, tuple[int, Any, Any]]:
    by_label: dict[str, tuple[int, Any, Any]] = {}
    for (row, col), rec in ws._cells.items():
        if col != 1 or not isinstance(rec.value, str):
            continue
        ns_rec = ws._cells.get((row, SUM_B5_NS_COL))
        cat_rec = ws._cells.get((row, SUM_B5_CAT_COL))
        by_label[rec.value] = (
            row,
            None if ns_rec is None else ns_rec.value,
            None if cat_rec is None else cat_rec.value,
        )
    return by_label


def _assert_dual_track_matches_summary(
    projected: dict[str, Any], expected: DualTrackBoundSummary,
) -> None:
    assert projected["bound_scope"] == expected.bound_scope
    assert projected["t_sim_ns"] == expected.t_sim_ns
    assert projected["l_global_ns"] == expected.l_global_ns
    assert projected["l_cur_ship_ns"] == expected.l_cur_ship_ns
    assert projected["l_cur_fused_ns"] == expected.l_cur_fused_ns
    assert projected["u_cur_ns"] == expected.u_cur_ns
    assert projected["u_fused_ns"] == expected.u_fused_ns
    observed = expected.t_obs_ns
    assert projected["t_obs_ns"] == (observed.value if observed.status == "present" else None)
    assert projected["gap_global_ns"] == expected.gap_global_ns
    assert projected["gap_cur_op_ns"] == expected.gap_cur_op_ns
    assert projected["gap_witness_fused_ns"] == expected.gap_witness_fused_ns
    gap = expected.gap_sim_vs_obs_ns
    assert projected["gap_sim_vs_obs_ns"] == (gap.value if gap.status == "present" else None)
    assert projected["fusion_breakthrough_ns"] == expected.fusion_breakthrough_ns
    expected_totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
    for rec in expected.attributions:
        expected_totals[rec.category] += rec.attributed_gain_ns
    assert projected["attribution_totals_ns"] == expected_totals
    if expected.attributions:
        assert sum(projected["attribution_totals_ns"].values()) == expected.gap_witness_fused_ns


def test_modeling_reuses_calibrated_origin() -> None:
    res = _evaluate_compact_step(include_modeling=True)
    evaluated = res.evaluated_origin
    primitive_table = load_primitives(GEN5_DT_SKU)
    hardware = evaluated.hardware_env
    overlay = hardware.rate_overlay.value
    assert isinstance(overlay, CalibratedRateOverlay)
    assert overlay.compute_peaks

    clock_hw = resolve_hardware_env(
        replace(
            res.case.machine,
            dies=tuple(
                replace(d, observed_aicore_freq_mhz=Slot.of(TEST_OBSERVED_CLOCK_MHZ))
                for d in res.case.machine.dies
            ),
        )
    )
    assert clock_hw.observed_clock.present
    assert isinstance(clock_hw.observed_clock.value, ObservedClockSpec)
    assert clock_hw.observed_clock.value.observed_clock_mhz == TEST_OBSERVED_CLOCK_MHZ

    expected = res.modeling_report.value
    assert expected.t_sim_ns == evaluated.summary.step_span_ns
    assert expected.physical_plan_sha256 == evaluated.physical_plan_sha256
    assert expected.primitive_table_sha256 == primitive_table.envelope_sha256
    assert 0 < expected.bounds.l_hw_global_ns <= expected.bounds.l_arch_practical_ns <= expected.t_sim_ns

    faster_overlay = replace(
        overlay,
        hbm_read_bytes_per_s=Slot.of(overlay.hbm_read_bytes_per_s.value * TEST_HBM_RATE_MULTIPLIER),
        hbm_write_bytes_per_s=Slot.of(overlay.hbm_write_bytes_per_s.value * TEST_HBM_RATE_MULTIPLIER),
        hbm_rw_alpha=Slot.of(0.0),
    )
    faster_hardware = replace(hardware, rate_overlay=Slot.of(faster_overlay))
    faster_receipt = replace(evaluated, hardware_env=faster_hardware)
    assert faster_receipt.receipt_sha256 != evaluated.receipt_sha256
    with pytest.raises(TamperedSurfaceProjectionError):
        validate_export_bundle(replace(res.bundle, evaluated_origins=(faster_receipt,)))


def test_dual_track_propagation_across_bundle_brief_digest_and_summary(tmp_path: Path) -> None:
    """Carry a sealed bounds summary through the read-only surfaces."""
    plain = _evaluate_compact_step()
    bundle_plain = plain.bundle
    with_dt = _evaluate_compact_step(search_modeling=True, include_dual_track_bounds=True)
    bundle_via_report = with_dt.bundle
    model = bundle_via_report.modeling_report.value
    assert model.origin_receipt_sha256 == bundle_via_report.origin_receipt_sha256
    assert model.physical_plan_sha256 == bundle_via_report.graph_id
    for key in ("physical_plan_sha256", "origin_receipt_sha256"):
        foreign = replace(model, **{key: "0" * 64})
        with pytest.raises(ModelingError, match="modeling_.*_mismatch"):
            build_agent_brief(replace(bundle_via_report, modeling_report=Slot.of(foreign)))
    expected = bundle_via_report.dual_track_bounds.value
    assert isinstance(expected, DualTrackBoundSummary)
    assert not bundle_plain.modeling_report.present
    assert not bundle_plain.dual_track_bounds.present
    assert expected.t_sim_ns == bundle_plain.kpi_receipt.value.step_span_ns
    assert bundle_via_report.dual_track_bounds.value == expected

    brief_plain = build_agent_brief(bundle_plain)
    assert "dual_track_bounds" not in brief_plain
    digest_plain = format_executive_digest_markdown(brief_plain)
    assert "Dual-Track Bounds" not in digest_plain

    brief = build_agent_brief(bundle_via_report)
    brief_bytes = (json.dumps(brief, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    assert len(brief_bytes) < AGENT_BRIEF_MAX_BYTES
    assert project_agent_brief_mapping(brief) == brief
    assert "dual_track_bounds" in brief
    _assert_dual_track_matches_summary(brief["dual_track_bounds"], expected)

    digest = format_executive_digest_markdown(brief)
    assert "Dual-Track Bounds" in digest
    assert expected.bound_scope in digest
    assert "Attribution (`T_sim - U_fused`)" in digest

    ws_plain = Worksheet(SHEET_SUMMARY)
    ws_dt = Worksheet(SHEET_SUMMARY)
    populate_summary_sheet(ws_plain, bundle_plain, macro_rows=build_macro_module_breakdown(bundle_plain))
    populate_summary_sheet(ws_dt, bundle_via_report, macro_rows=build_macro_module_breakdown(bundle_via_report))
    ws_plain.validate_max_column(SUMMARY_COLS)
    ws_dt.validate_max_column(SUMMARY_COLS)

    for row in KPI_ANCHOR_ROWS:
        rec_plain = ws_plain._cells[(row, 2)]
        rec_dt = ws_dt._cells[(row, 2)]
        assert rec_plain.value == rec_dt.value
        assert rec_plain.formula == rec_dt.formula

    plain_labels = _summary_rows_by_label(ws_plain)
    dt_labels = _summary_rows_by_label(ws_dt)
    assert "Gap 1: T_sim - L_global (gap_global_ns)" not in plain_labels
    for label in BLOCK5_REQUIRED_LABELS:
        assert label in dt_labels
        assert dt_labels[label][0] > SUM_KPI_WALL_ROW

    assert dt_labels["bound_scope"][2] == expected.bound_scope
    assert dt_labels["T_sim"][1] == expected.t_sim_ns
    assert dt_labels["L_global"][1] == expected.l_global_ns
    assert dt_labels["L_cur(ship)"][1] == expected.l_cur_ship_ns
    assert dt_labels["L_cur(fused)"][1] == expected.l_cur_fused_ns
    assert dt_labels["U_cur"][1] == expected.u_cur_ns
    assert dt_labels["U_fused"][1] == expected.u_fused_ns
    assert dt_labels["Gap 1: T_sim - L_global (gap_global_ns)"][1] == expected.gap_global_ns
    assert dt_labels["Gap 2: T_sim - L_cur(ship) (gap_cur_op_ns)"][1] == expected.gap_cur_op_ns
    assert dt_labels["Gap 3: T_sim - U_fused (gap_witness_fused_ns)"][1] == expected.gap_witness_fused_ns
    assert dt_labels["Fusion Breakthrough (fusion_breakthrough_ns)"][1] == expected.fusion_breakthrough_ns

    xlsx_path = tmp_path / "dual_track_summary.xlsx"
    brief_path = tmp_path / "agent_brief.json"
    xlsx_proj = prepare_comparison_xlsx(
        bundle_via_report,
        artifact_names={"comparison_xlsx": xlsx_path.name, "agent_brief_json": brief_path.name},
    )
    summary_receipt = export_comparison_xlsx(
        xlsx_proj,
        xlsx_path,
        agent_brief_path=brief_path,
    )
    assert xlsx_path.exists() and brief_path.exists()
    assert summary_receipt.sheets[0] == SHEET_SUMMARY
    assert len(brief_path.read_bytes()) < AGENT_BRIEF_MAX_BYTES


def test_signed_obs_gap_allowlist_and_compaction_preserve_invariants(tmp_path: Path) -> None:
    """Preserve signed ``gap_sim_vs_obs_ns < 0``, attribution conservation, and < 8 KB compaction."""
    categories = PUBLIC_ATTRIBUTION_CATEGORY_ORDER
    attrs = tuple(
        EngineeringAttributionRecord(
            region_id=f"region_{idx:02d}_fusion_witness",
            category=categories[idx % len(categories)],
            attributed_gain_ns=SYN_PER_RECORD_GAIN_NS,
            abi_query_key=f"abi_key_{idx:02d}_arch35_fp16",
            detail=("verbose_attribution_detail_" * SYN_LONG_DETAIL_REPEAT) + str(idx),
        )
        for idx in range(SYN_VERBOSE_RECORD_COUNT)
    )
    dt = DualTrackBoundSummary(
        t_sim_ns=SYN_T_SIM_NS,
        l_global_ns=SYN_L_GLOBAL_NS,
        l_cur_ship_ns=SYN_L_CUR_SHIP_NS,
        l_cur_fused_ns=SYN_L_CUR_FUSED_NS,
        u_cur_ns=SYN_U_CUR_NS,
        u_fused_ns=SYN_U_FUSED_NS,
        t_obs_ns=Metric.unobserved() if SYN_T_OBS_LOWER_NS is None else Metric.present(SYN_T_OBS_LOWER_NS),
        bound_scope="global_pre_lowering",
        attributions=attrs,
    )
    assert dt.gap_sim_vs_obs_ns.value == SYN_EXPECTED_NEG_OBS_GAP_NS
    assert dt.gap_sim_vs_obs_ns.value < 0
    assert dt.fusion_breakthrough_ns == SYN_EXPECTED_BREAKTHROUGH_NS
    assert dt.fusion_breakthrough_ns > 0

    projected = project_dual_track_bounds(dt)
    assert projected is not None
    _assert_dual_track_matches_summary(projected, dt)
    assert len(projected["attributions"]) < len(attrs)
    assert sum(projected["attribution_totals_ns"].values()) == dt.gap_witness_fused_ns

    polluted_mapping = dict(projected)
    polluted_mapping["audit"] = {"canary": "leak"}
    polluted_mapping["feature_track"] = "internal_secret"
    cleaned = project_dual_track_bounds(polluted_mapping)
    assert cleaned == projected
    assert "audit" not in cleaned and "feature_track" not in cleaned

    res = _evaluate_compact_step()
    bundle = replace(res.bundle, dual_track_bounds=Slot.of(dt))
    assert bundle.dual_track_bounds.value == dt

    # Stress-test compaction with an oversized mapping carrying full verbose attributions.
    base_brief = build_agent_brief(bundle)
    oversized_brief = dict(base_brief)
    oversized_dt = dict(base_brief["dual_track_bounds"])
    oversized_dt["attributions"] = [
        {
            "region_id": rec.region_id,
            "category": rec.category,
            "attributed_gain_ns": rec.attributed_gain_ns,
            "abi_query_key": rec.abi_query_key,
            "detail": rec.detail,
        }
        for rec in attrs
    ]
    oversized_brief["dual_track_bounds"] = oversized_dt
    brief_out = tmp_path / "compacted_agent_brief.json"
    export_agent_brief(oversized_brief, brief_out)
    compacted_raw = brief_out.read_bytes()
    assert len(compacted_raw) < AGENT_BRIEF_MAX_BYTES
    compacted = json.loads(compacted_raw.decode("utf-8"))
    assert compacted["kpis"] == base_brief["kpis"]
    assert "dual_track_bounds" in compacted
    _assert_dual_track_matches_summary(compacted["dual_track_bounds"], dt)

    digest = format_executive_digest_markdown(compacted)
    assert "Dual-Track Bounds" in digest
    for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER:
        assert f"{cat}=" in digest

    ws = Worksheet(SHEET_SUMMARY)
    populate_summary_sheet(ws, bundle, macro_rows=build_macro_module_breakdown(bundle))
    labels = _summary_rows_by_label(ws)
    assert labels["T_obs"][1] == SYN_T_OBS_LOWER_NS
    assert labels["Gap 4: T_obs - T_sim (gap_sim_vs_obs_ns)"][1] == SYN_EXPECTED_NEG_OBS_GAP_NS
    assert labels["Fusion Breakthrough (fusion_breakthrough_ns)"][1] == SYN_EXPECTED_BREAKTHROUGH_NS
    expected_totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
    for rec in attrs:
        expected_totals[rec.category] += rec.attributed_gain_ns
    for cat, val in expected_totals.items():
        assert labels[f"Attribution: {cat}"][1] == val
    assert labels["Attribution Total (Conserved = T_sim - U_fused)"][1] == dt.gap_witness_fused_ns
    assert replace(dt, t_obs_ns=Metric.unobserved()).gap_sim_vs_obs_ns.status == "unobserved"


def test_export_modules_ag018_ast_purity() -> None:
    """Enforce L5b read-only AST firewall across all governed dual-track export modules."""
    for path in EXPORT_GOVERNED_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in FORBIDDEN_EXPORT_PREFIXES:
                        assert alias.name != prefix and not alias.name.startswith(prefix + "."), (
                            f"{path.name}: forbidden import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for prefix in FORBIDDEN_EXPORT_PREFIXES:
                    assert mod != prefix and not mod.startswith(prefix + "."), (
                        f"{path.name}: forbidden import-from {mod}"
                    )


OBS_STREAM_DURATION_US = 10.0
OBS_EXPLICIT_STEP_WALL_NS = 10_000
OBS_SIM_WALL_NS = 12_000
OBS_LOWER_BOUND_NS = 6_000
OBS_FUSED_BOUND_NS = 9_000
OBS_EXPECTED_NEG_GAP_NS = OBS_EXPLICIT_STEP_WALL_NS - OBS_SIM_WALL_NS


def test_observations_kernel_duration_sum_never_fabricates_t_obs_ns(tmp_path: Path) -> None:
    """Overlapped-stream or unmatched kernel rows MUST NOT manufacture ``t_obs_ns`` or flip Gap 4's sign."""
    res = _evaluate_compact_step()
    conserved_attr = (
        EngineeringAttributionRecord(
            region_id="r_obs_check",
            category="tune",
            attributed_gain_ns=OBS_SIM_WALL_NS - OBS_FUSED_BOUND_NS,
        ),
    )
    dt_unobserved = DualTrackBoundSummary(
        t_sim_ns=OBS_SIM_WALL_NS,
        l_global_ns=OBS_LOWER_BOUND_NS,
        l_cur_ship_ns=OBS_LOWER_BOUND_NS,
        l_cur_fused_ns=OBS_LOWER_BOUND_NS,
        u_cur_ns=OBS_SIM_WALL_NS,
        u_fused_ns=OBS_FUSED_BOUND_NS,
        t_obs_ns=Metric.unobserved(),
        attributions=conserved_attr,
    )

    overlap_csv = tmp_path / "overlapped_streams.csv"
    overlap_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        f"MatMulV2_0,MatMulV2,AI_CORE,0.0,{OBS_STREAM_DURATION_US},0,1\n"
        f"hcom_allReduce_0,HcomAllReduce,HCCL,0.0,{OBS_STREAM_DURATION_US},1,2\n",
        encoding="utf-8",
    )
    unmatched_csv = tmp_path / "unmatched_only.csv"
    unmatched_csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        f"UnrelatedCustomKernel_0,CustomOp,AI_VECTOR_CORE,0.0,{OBS_STREAM_DURATION_US},0,1\n",
        encoding="utf-8",
    )

    runtime = require_reconciliation_runtime()
    for obs_csv in (overlap_csv, unmatched_csv):
        capture = reporting.read_export_observation(obs_csv)
        source_rows = runtime.read_kernel_details(capture.path)
        unmatched = tuple(
            KernelObservationRow(
                index=idx,
                name=row.name,
                op_type=row.kernel_type,
                core=row.core_type,
                start_us=row.start_ns / 1000.0,
                duration_us=row.duration_us,
                stream_id=str(row.stream_id),
                task_id=str(row.task_id),
            )
            for idx, row in enumerate(source_rows)
        )
        recon = ReconciliationSummary(
            obs_csv.name,
            len(res.bundle.operators),
            0,
            len(unmatched),
            0,
            unmatched,
            0.0,
            0.0,
            sum(row.duration_us for row in unmatched),
            Metric.unobserved(),
            Metric.unobserved(),
            0,
            Metric.unobserved(),
        )
        resolved = reporting.resolve_dual_track_bounds(dual_track_bounds=dt_unobserved)
        assert resolved is not None
        bundle_direct = reporting.bind_export_observation(
            replace(
                res.bundle,
                reconciliation=Slot.of(recon),
                dual_track_bounds=Slot.of(resolved),
            ),
            capture,
        )
        assert bundle_direct.reconciliation.present
        assert bundle_direct.dual_track_bounds.present
        assert bundle_direct.dual_track_bounds.value.t_obs_ns.status == "unobserved"
        assert bundle_direct.dual_track_bounds.value.gap_sim_vs_obs_ns.status == "unobserved"
        payload = reporting.build_dual_track_bounds_payload(resolved)
        assert payload is not None
        assert payload["t_obs_ns"] is None
        assert payload["gap_sim_vs_obs_ns"] is None

    explicit_dt = reporting.resolve_dual_track_bounds(
        dual_track_bounds=dt_unobserved,
        t_obs_ns=OBS_EXPLICIT_STEP_WALL_NS,
    )
    assert explicit_dt is not None
    bundle_explicit = replace(res.bundle, dual_track_bounds=Slot.of(explicit_dt))
    explicit = bundle_explicit.dual_track_bounds.value
    assert explicit.t_obs_ns.status == explicit.gap_sim_vs_obs_ns.status == "present"
    assert explicit.t_obs_ns.value == OBS_EXPLICIT_STEP_WALL_NS
    assert explicit.gap_sim_vs_obs_ns.value == OBS_EXPECTED_NEG_GAP_NS
    assert explicit.gap_sim_vs_obs_ns.value < 0
    brief = build_agent_brief(bundle_explicit)
    brief_bytes = (json.dumps(brief, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    assert len(brief_bytes) < AGENT_BRIEF_MAX_BYTES


def test_operator_matrix_preserves_3d4d_shapes_and_fp32_state_dtype() -> None:
    """3D/4D ops MUST preserve heads/head_dim/state_dim and stateful recurrent ops MUST emit ``dtypes['state']=='fp32'``."""
    from types import SimpleNamespace

    from mindie_agent.sim.catalog.implementation_evidence import operator_contract_wire
    from mindie_agent.sim.export import matrix_projection as om
    from mindie_agent.sim.ir.bindings import parse_dtype_code
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import (
        EMPTY_OP_QUANT_CONTRACT,
        OpPortContract,
        OpQuantContract,
    )
    from mindie_agent.sim.ir.op_enums import KernelFamily
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.prediction.results import OpOccurrence
    from mindie_agent.sim.schema.bench_matrix import ParallelArmSpec

    def _row(
        shape: tuple[int, ...],
        *,
        family: KernelFamily,
        recipe: str = "",
        dtype: str = "bf16",
        quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    ) -> SimpleNamespace:
        dtype_code = parse_dtype_code(dtype)
        tensor = TensorSpec("x", shape, dtype_code, 2)
        node = LogicalOpNode(
            op_id=f"l0.{recipe or family}",
            semantic_kind=family,
            layer_idx=0,
            role="decode",
            logical_inputs=(tensor,),
            logical_outputs=(tensor,),
            data_deps=(),
            control_deps=(),
            quant_role=family,
            ports=OpPortContract(output_shape=Slot.of(shape)),
            quant=quant,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(implementation=Slot.of(recipe) if recipe else EMPTY_SLOT),
            ),
        )
        return SimpleNamespace(
            shape=shape,
            family=family,
            recipe=recipe,
            dtype=dtype,
            layer=0,
            link_bytes=0.0,
            occurrence=OpOccurrence(0, 0, Slot.of(0), f"l0.{recipe or family}"),
            logical_op=Slot.of(node),
            physical_kernel=EMPTY_SLOT,
        )

    par = ParallelArmSpec.create(arm_id="arm0", tp=1, dp=1, pp=1, ep=1, num_devices=Slot.of(1))
    model_stub = SimpleNamespace(layer_plans=(), num_experts=1)

    gdn_row = _row((16, 32, 128, 128), family="recurrent_vector", recipe="ascend_recurrent_gdn_fp32_state")
    gdn_sh = om._op_shape_dict(
        gdn_row,
        "recurrent_gated_delta_rule",
        seq_len=2048,
        concurrency=16,
        parallel=par,
        phase="decode",
        q_len_step=1,
        meta_dict={
            **operator_contract_wire(gdn_row.logical_op.value),
            "heads": 32,
            "key_heads": 16,
            "head_dim_k": 128,
            "head_dim_v": 128,
        },
        model_spec=model_stub,
        group_ranks=(0,),
    )
    assert gdn_sh["tokens"] == 16 and gdn_sh["heads"] == 32 and gdn_sh["head_dim"] == 128 and gdn_sh["v_head_dim"] == 128 and gdn_sh["state_dim"] == 128 and gdn_sh["key_heads"] == 16
    gdn_v1 = om._v1_shape_dims("recurrent_vector", "recurrent_gated_delta_rule", {"local_shape": [16, 32, 128, 128], "recipe": "ascend_recurrent_gdn_fp32_state"}, {"heads": 32, "key_heads": 16, "head_dim_k": 128, "head_dim_v": 128}, {}, batch=16)
    assert gdn_v1 == gdn_sh

    kda_row = _row((4, 16, 128, 128), family="recurrent_scan", recipe="chunk_kda_fwd")
    kda_sh = om._op_shape_dict(kda_row, "chunk_kda_fwd", seq_len=4096, concurrency=1, parallel=par, phase="prefill", q_len_step=4, meta_dict={"heads": 16, "chunk_size": 64}, model_spec=model_stub, group_ranks=(0,))
    assert kda_sh["heads"] == 16 and kda_sh["head_dim"] == 128 and kda_sh["state_dim"] == 128 and kda_sh["chunk_size"] == 64

    o_row = _row((2, 2048, 32, 128), family="gdn_output", recipe="chunk_gdn_fwd_o")
    o_sh = om._op_shape_dict(o_row, "chunk_gdn_fwd_o", seq_len=2048, concurrency=2, parallel=par, phase="prefill", q_len_step=2048, meta_dict={"heads": 32, "head_dim_k": 128}, model_spec=model_stub, group_ranks=(0,))
    assert o_sh["batch"] == 2 and o_sh["tokens"] == 2048 and o_sh["heads"] == 32 and o_sh["v_head_dim"] == 128

    tril_sh = om._structured_nd_shape_dict((32, 16, 64, 64), "kda_triangular_solve")
    assert tril_sh["chunks"] == 32 and tril_sh["heads"] == 16 and tril_sh["chunk_size"] == 64

    rms_sh = om._structured_nd_shape_dict((7168, 64, 128), "rms_norm")
    assert rms_sh == {"tokens": 7168, "heads": 64, "head_dim": 128, "width": 128}
    rope_sh = om._structured_nd_shape_dict((7168, 36, 128), "rotary_embedding", meta_dict={"rotary_dim": 64})
    assert rope_sh == {"tokens": 7168, "heads": 36, "head_dim": 128, "width": 128, "rotary_dim": 64}
    dcp_sh = om._structured_nd_shape_dict((128, 32, 128), "dcp_lse_attention_merge")
    assert dcp_sh == {"tokens": 128, "heads": 32, "head_dim": 128, "width": 128}
    ssm_sh = om._structured_nd_shape_dict((16, 32, 128, 128), "ssm_state_gather", recipe="gather_recurrent_state")
    assert ssm_sh == {"tokens": 16, "heads": 32, "head_dim": 128, "v_head_dim": 128, "state_dim": 128, "width": 128}
    unperm_sh = om._structured_nd_shape_dict((512, 8, 7168), "moe_token_unpermute")
    assert unperm_sh == {"tokens": 512, "top_k": 8, "width": 7168}
    l2_sh = om._structured_nd_shape_dict((1, 2048, 16, 128), "l2_norm")
    assert l2_sh == {"batch": 1, "tokens": 2048, "heads": 16, "head_dim": 128, "width": 128}

    ck_gdn = om.build_canonical_kernel_key(
        gdn_row,
        sku=GEN5_DT_SKU,
        soc_arch="A5",
        builder="recurrent_gated_delta_rule",
        upstream_abi="aclnnRecurrentGatedDeltaRule",
        abi_backend="cann_aclnn",
        phase="decode",
        seq_len=2048,
        concurrency=16,
        capture_mode="eager",
        parallel=par,
        kv_block_size=128,
        shape_dict=gdn_sh,
        cube_dtype="bf16",
        link_tier="intra_die",
    )
    assert ck_gdn.dtypes["input"] == "bf16" and ck_gdn.dtypes["output"] == "bf16"
    assert ck_gdn.dtypes["state"] == "fp32" and ck_gdn.layouts["state"] == "ND"
    in_s, in_dt, in_fm, out_s, out_dt, out_fm = om._resolve_op_port_abi(gdn_row, "recurrent_gated_delta_rule", gdn_sh, ck_gdn, None)
    assert in_dt == "BF16;FP32" and out_dt == "BF16;FP32" and "16,32,128,128" in in_s and "16,32,128,128" in out_s and in_fm == "ND;ND" and out_fm == "ND;ND"

    fp32_cast = _row(
        (128, 4096), family="cast", recipe="situ_cast_fp32", dtype="fp32",
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP32)),
    )
    ck_cast = om.build_canonical_kernel_key(
        fp32_cast, sku=GEN5_DT_SKU, soc_arch="A5", builder="dtype_cast", upstream_abi="aclnnCast", abi_backend="cann_aclnn",
        phase="decode", seq_len=128, concurrency=1, capture_mode="eager", parallel=par, kv_block_size=128,
        shape_dict={"tokens": 128, "width": 4096}, cube_dtype="bf16", link_tier="intra_die",
    )
    assert ck_cast.dtypes["input"] == "bf16" and ck_cast.dtypes["output"] == "fp32"
    fp32_vec = _row((128, 2048), family="elementwise", recipe="situ_gate_div", dtype="fp32")
    ck_vec = om.build_canonical_kernel_key(
        fp32_vec, sku=GEN5_DT_SKU, soc_arch="A5", builder="vector_mul_gate", upstream_abi="aclnnDivs", abi_backend="cann_aclnn",
        phase="decode", seq_len=128, concurrency=1, capture_mode="eager", parallel=par, kv_block_size=128,
        shape_dict={"tokens": 128, "width": 2048}, cube_dtype="bf16", link_tier="intra_die",
    )
    assert ck_vec.dtypes["input"] == "fp32" and ck_vec.dtypes["output"] == "fp32"


def test_slice_never_maps_to_aclnn_clamp_and_situ_eager_recipes_resolve_cleanly() -> None:
    """Lock ``Slice != aclnnClamp`` across export/results/kernel_catalog and all 9 ``situ_*`` eager recipes."""
    from mindie_agent.sim.export import matrix_projection as om
    from mindie_agent.sim.prediction import results as pred_results

    for fam, rec, imp, meta in (
        ("tensor_copy", "situ_gate_slice", "Slice", {"native_kind": "Slice", "aclnn_symbol": "aclnnInplaceCopy", "tensor_copy_kind": "strided_slice"}),
        ("tensor_copy", "situ_sig_slice", "aclnnClamp", {"native_kind": "Slice", "tensor_copy_kind": "strided_slice"}),
        ("tensor_copy", "situ_up_slice", "ClipByValueV2", {"native_kind": "Slice"}),
        ("slice", "strided_slice", "aclnnClamp", {}),
        ("tensor_copy", "situ_gate_slice", "Slice", {"aclnn_symbol": "Slice"}),
    ):
        builder, abi = om.resolve_builder_strict(
            family=fam, recipe=rec, impl=imp, dtypes=("fp32",), meta=meta,
        )
        assert builder == "tensor_copy"
        assert abi == "aclnnInplaceCopy"
        assert "clamp" not in abi.lower() and "clipbyvalue" not in abi.lower()

    for arch in ("A2", "A3", "A5"):
        assert pred_results._ground_symbol_in_abi_registry("Slice", arch, backend_stack="aclnn") is None
        pad_hit = pred_results._ground_symbol_in_abi_registry("PadV3", arch, backend_stack="aclnn")
        assert pad_hit is not None and pad_hit[0] == "MemSet"
        gdn_hit = pred_results._ground_symbol_in_abi_registry("ChunkFwdH", arch, backend_stack="aclnn")
        assert gdn_hit is not None and "ChunkGatedDeltaRule" in gdn_hit[0]

    expected_situ = {
        "situ_gate_div": ("vector_mul_gate", "aclnnDivs"),
        "situ_up_div": ("vector_mul_gate", "aclnnDivs"),
        "situ_gate_tanh": ("situ_activation", "aclnnTanh"),
        "situ_up_tanh": ("situ_activation", "aclnnTanh"),
        "situ_gate_scale": ("vector_mul_gate", "aclnnMuls"),
        "situ_up_scale": ("vector_mul_gate", "aclnnMuls"),
        "situ_gate_sigmoid": ("sigmoid", "aclnnSigmoid"),
        "situ_gate_mul": ("vector_mul_gate", "aclnnMul"),
        "situ_prod_mul": ("vector_mul_gate", "aclnnMul"),
    }
    for rec, (exp_builder, exp_abi) in expected_situ.items():
        b_def, a_def = om.resolve_builder_strict(family="elementwise", recipe=rec, impl="", dtypes=("fp32",), meta={})
        assert (b_def, a_def) == (exp_builder, exp_abi)
        b_exp, a_exp = om.resolve_builder_strict(
            family="elementwise", recipe=rec, impl=exp_abi, dtypes=("fp32",), meta={"aclnn_symbol": exp_abi},
        )
        assert (b_exp, a_exp) == (exp_builder, exp_abi)
        assert "elementwise" in om.BUILDER_TO_CANONICAL_FAMILY_MAP[exp_builder]

    for cast_rec in ("situ_cast_fp32", "situ_cast_out"):
        b_c, a_c = om.resolve_builder_strict(
            family="cast", recipe=cast_rec, impl="Cast", dtypes=("fp32",), meta={"aclnn_symbol": "aclnnCast"},
        )
        assert (b_c, a_c) == ("dtype_cast", "aclnnCast")


def test_export_catalog_and_matrix_projection_consume_pure_ssa_and_physical_kernels() -> None:
    """Verify ``kernel_catalog`` & ``matrix_projection`` accept pure ``LogicalOpNode`` / ``PhysicalKernelOp``."""
    from mindie_agent.sim.export import kernel_catalog as kc
    from mindie_agent.sim.export import matrix_projection as mp
    from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MatrixKernelSpec
    from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

    res = evaluate_clean_step(
        "qwen3-30b-a3b",
        GEN5_DT_SKU,
        layers=1,
        dp=1,
        tp=2,
        ep=2,
        num_devices=2,
        quant="fp8",
        prompt_tokens=128,
        output_tokens=16,
        concurrency=2,
        enrich=False,
    )
    case = res.case
    logical_nodes = res.compiled.verified_program.graph.nodes_by_rank[0][1]
    rank0_kernels = dict(res.physical_plan.kernels_by_rank)[0]

    matrix_kernel: PhysicalKernelOp = next(k for k in rank0_kernels if isinstance(k.spec, MatrixKernelSpec))
    attn_kernel: PhysicalKernelOp = next(k for k in rank0_kernels if isinstance(k.spec, AttentionKernelSpec))
    comm_kernel: PhysicalKernelOp = next(
        k for k in rank0_kernels if k.semantics.present and isinstance(k.semantics.value, CollectiveSemantics)
    )
    assert isinstance(matrix_kernel.spec, MatrixKernelSpec)
    assert isinstance(attn_kernel.spec, AttentionKernelSpec)
    assert comm_kernel.semantics.present and isinstance(comm_kernel.semantics.value, CollectiveSemantics)
    m_spec = matrix_kernel.spec
    a_spec = attn_kernel.spec
    c_sem = comm_kernel.semantics.value
    matrix_node = next(n for n in logical_nodes if n.op_id == matrix_kernel.occurrence_key[-1])

    m_wire = kc.export_op_contract_wire(matrix_kernel)
    assert m_wire["aclnn_symbol"] == matrix_kernel.abi_binding.aclnn_symbol
    assert m_wire["input_format"] == m_spec.dtype_a.value
    assert m_wire["weight_format"] == m_spec.dtype_b.value
    assert m_wire["output_format"] == m_spec.output_dtype.value

    a_wire = kc.export_op_contract_wire(attn_kernel)
    assert a_wire["head_dim"] == a_spec.head_dim
    assert a_wire["kv_heads"] == a_spec.num_kv_heads

    c_wire = kc.export_op_contract_wire(comm_kernel)
    assert c_wire["comm_axis"] == c_sem.comm_domain

    node_wire = kc.export_op_contract_wire(matrix_node)
    assert isinstance(node_wire, Mapping)

    disp_dtype = kc.resolve_operator_display_dtype(
        matrix_node.op_id, matrix_node, matrix_node.semantic_kind, "", "bf16", case,
        op_spec_by_key={(0, matrix_node.op_id): matrix_kernel}, replica=0,
    )
    assert disp_dtype
    desc = kc.resolve_ascend_kernel_identity(
        matrix_kernel.occurrence_key[-1], matrix_kernel, matrix_kernel.family, "",
        (m_spec.m, m_spec.n, m_spec.k),
        m_spec.dtype_a.value, case, None, (),
    )
    assert desc.ascend_kernel == matrix_kernel.abi_binding.aclnn_symbol
    assert desc.abi_entry_id == matrix_kernel.abi_binding.abi_id
    assert desc.is_shipping_abi == (
        matrix_kernel.abi_binding.abi_available
        and matrix_kernel.abi_binding.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
    )

    assert mp._op_link_scope(comm_kernel) == c_sem.comm_domain
    meta_out: dict[str, Any] = {}
    mp._overlay_op_quant_meta(matrix_kernel, meta_out)
    assert meta_out["weight_dtype"] == m_spec.dtype_b.value
    node_meta_out: dict[str, Any] = {}
    mp._overlay_op_quant_meta(matrix_node, node_meta_out)
    assert node_meta_out["weight_dtype"] == m_spec.dtype_b.value

    for dead_proto in ("_HasArchFamily", "_HasDevices", "_HasDraft", "_HasHeads", "_HasKvHeads", "_HasKvLoraRank", "_HasValueHeadDim"):
        assert not hasattr(kc, dead_proto)
    for dead_mp in ("LADDER_KV_FAMILIES", "build_v1_node_fields", "collapse_device_kernel_groups", "slot_plan_for", "explicit_ledger"):
        assert not hasattr(mp, dead_mp)

    assert mp.__file__ is not None and kc.__file__ is not None
    mp_src = Path(mp.__file__).resolve().read_text(encoding="utf-8")
    mp_tree = ast.parse(mp_src)
    mp_forbidden = (
        "mindie_agent.sim.prediction",
        "mindie_agent.sim.hub.spine",
        "mindie_agent.sim.hub.evaluator",
        "mindie_agent.sim.hub.lowering",
        "mindie_agent.sim.modeling",
    )
    bad_mp_imports = [
        node.module for node in ast.walk(mp_tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(mp_forbidden)
    ]
    bad_mp_getattrs = [
        node.lineno for node in ast.walk(mp_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
    ]
    assert bad_mp_imports == []
    assert bad_mp_getattrs == []
    kc_lines = Path(kc.__file__).resolve().read_text(encoding="utf-8").splitlines()
    bad_kc_recipes = [
        node.lineno for node in ast.walk(ast.parse("\n".join(kc_lines)))
        if isinstance(node, ast.Attribute) and node.attr == "recipe"
        and "TEMP_B4_BRIDGE" not in "\n".join(kc_lines[max(0, node.lineno - 4):node.lineno])
        and "op.recipe" not in kc_lines[node.lineno - 1]
    ]
    assert bad_kc_recipes == []
