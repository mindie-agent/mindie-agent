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
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _support.axes import GEN5_DT_SKU
from mindie_agent.sim import api, reporting
from mindie_agent.sim.export.agent_brief import (
    AGENT_BRIEF_MAX_BYTES,
    build_agent_brief,
    export_agent_brief,
    format_executive_digest_markdown,
)
from mindie_agent.sim.export.bundle import project_bundle
from mindie_agent.sim.export.comparison import build_macro_module_breakdown
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.public_view import (
    PUBLIC_ATTRIBUTION_CATEGORY_ORDER,
    project_agent_brief_mapping,
    project_dual_track_bounds,
)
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
from mindie_agent.sim.prediction.origin_receipt import finalize_evaluation
from mindie_agent.sim.prediction.results import StepRequest
from mindie_agent.sim.reporting import export_comparison_xlsx
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord

pytestmark = pytest.mark.tier1

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORT_GOVERNED_FILES: tuple[Path, ...] = (
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "models.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "bundle.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "public_view.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "agent_brief.py",
    REPO_ROOT / "mindie_agent" / "sim" / "export" / "xlsx_summary.py",
)
FORBIDDEN_EXPORT_PREFIXES: tuple[str, ...] = (
    'mindie_agent.sim.prediction.spine',
    'mindie_agent.sim.stacks',
    'mindie_agent.sim.rewrite',
    'mindie_agent.sim.optimization',
    'mindie_agent.sim.sweep',
    'mindie_agent.sim.api',
    'mindie_agent.sim.reporting',
)

TEST_LAYER_COUNT = 2
TEST_TP_SHARD = 2
TEST_PROMPT_TOKENS = 256
TEST_OUTPUT_TOKENS = 64
TEST_LADDER_TRIALS = 2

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
KPI_ANCHOR_COLS: tuple[int, ...] = (2, 3)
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


def _compose_compact_case() -> tuple[Any, StepRequest]:
    case = api.compose_case(
        "qwen3-32b",
        GEN5_DT_SKU,
        options={
            "layers": TEST_LAYER_COUNT,
            "tp": TEST_TP_SHARD,
            "dp": 1,
            "ep": 1,
            "pp": 1,
            "num_devices": TEST_TP_SHARD,
            "quant": "bf16",
            "prompt_tokens": TEST_PROMPT_TOKENS,
            "output_tokens": TEST_OUTPUT_TOKENS,
            "concurrency": 1,
        },
    )
    req = StepRequest(phase="decode", tokens=1, context=TEST_PROMPT_TOKENS)
    return case, req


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
    assert projected["t_obs_ns"] == expected.t_obs_ns
    assert projected["gap_global_ns"] == expected.gap_global_ns
    assert projected["gap_cur_op_ns"] == expected.gap_cur_op_ns
    assert projected["gap_witness_fused_ns"] == expected.gap_witness_fused_ns
    assert projected["gap_sim_vs_obs_ns"] == expected.gap_sim_vs_obs_ns
    assert projected["fusion_breakthrough_ns"] == expected.fusion_breakthrough_ns
    expected_totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
    for rec in expected.attributions:
        expected_totals[rec.category] += rec.attributed_gain_ns
    assert projected["attribution_totals_ns"] == expected_totals
    if expected.attributions:
        assert sum(projected["attribution_totals_ns"].values()) == expected.gap_witness_fused_ns


def _project_evaluation(*args, **kwargs):
    return project_bundle(finalize_evaluation(*args, **kwargs))


def test_dual_track_propagation_across_bundle_brief_digest_and_summary(tmp_path: Path) -> None:
    """Propagate ``FiveLevelReport.dual_track_bounds`` through all L5b read-only export surfaces."""
    case, req = _compose_compact_case()
    rep = api.optimize_ladder(case, req, max_trials=TEST_LADDER_TRIALS)
    expected = rep.dual_track_bounds
    assert isinstance(expected, DualTrackBoundSummary)
    assert expected.bound_scope == "global_pre_lowering"

    bundle_plain = reporting.build_export_bundle(case, request=req)
    bundle_via_flag = reporting.build_export_bundle(
        case,
        request=req,
        include_dual_track_bounds=True,
        target_max_trials=TEST_LADDER_TRIALS,
    )
    bundle_via_report = reporting.build_export_bundle(
        case,
        request=req,
        five_level_report=rep,
    )
    assert bundle_plain.dual_track_bounds is None
    assert isinstance(bundle_via_flag.dual_track_bounds, DualTrackBoundSummary)
    assert bundle_via_flag.dual_track_bounds == expected
    assert bundle_via_report.dual_track_bounds == expected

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
        for col in KPI_ANCHOR_COLS:
            rec_plain = ws_plain._cells.get((row, col))
            rec_dt = ws_dt._cells.get((row, col))
            assert rec_plain is not None and rec_dt is not None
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
    summary_receipt = export_comparison_xlsx(
        bundle_via_report,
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
        t_obs_ns=SYN_T_OBS_LOWER_NS,
        bound_scope="global_pre_lowering",
        attributions=attrs,
    )
    assert dt.gap_sim_vs_obs_ns == SYN_EXPECTED_NEG_OBS_GAP_NS
    assert dt.gap_sim_vs_obs_ns < 0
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

    case, req = _compose_compact_case()
    step_eval = api.evaluate_step(case, req)
    with pytest.raises(ModelingError, match="export_bundle_dual_track_bounds_invalid"):
        _project_evaluation(case, request=req, step_eval=step_eval, dual_track_bounds={"bad": 1})  # type: ignore[arg-type]

    bundle = _project_evaluation(case, request=req, step_eval=step_eval, dual_track_bounds=dt)
    assert bundle.dual_track_bounds == dt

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
    assert "kpis_before_vs_after" in compacted
    assert "dual_track_bounds" in compacted
    _assert_dual_track_matches_summary(compacted["dual_track_bounds"], dt)

    digest = format_executive_digest_markdown(compacted)
    assert "Δ_sim_vs_obs=-" in digest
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
    assert replace(dt, t_obs_ns=None).gap_sim_vs_obs_ns is None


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
    case, req = _compose_compact_case()
    step_eval = api.evaluate_step(case, req)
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
        t_obs_ns=None,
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

    for obs_csv in (overlap_csv, unmatched_csv):
        bundle_direct = _project_evaluation(
            case,
            request=req,
            step_eval=step_eval,
            dual_track_bounds=dt_unobserved,
            observations_path=obs_csv,
        )
        assert bundle_direct.reconciliation is not None
        assert bundle_direct.dual_track_bounds is not None
        assert bundle_direct.dual_track_bounds.t_obs_ns is None
        assert bundle_direct.dual_track_bounds.gap_sim_vs_obs_ns is None

        bundle_reported = reporting.build_export_bundle(
            case,
            request=req,
            step_eval=step_eval,
            dual_track_bounds=dt_unobserved,
            observations_path=obs_csv,
        )
        assert bundle_reported.dual_track_bounds is not None
        assert bundle_reported.dual_track_bounds.t_obs_ns is None
        assert bundle_reported.dual_track_bounds.gap_sim_vs_obs_ns is None

    bundle_explicit = reporting.build_export_bundle(
        case,
        request=req,
        step_eval=step_eval,
        dual_track_bounds=dt_unobserved,
        observations_path=overlap_csv,
        t_obs_ns=OBS_EXPLICIT_STEP_WALL_NS,
    )
    assert bundle_explicit.dual_track_bounds is not None
    assert bundle_explicit.dual_track_bounds.t_obs_ns == OBS_EXPLICIT_STEP_WALL_NS
    assert bundle_explicit.dual_track_bounds.gap_sim_vs_obs_ns == OBS_EXPECTED_NEG_GAP_NS
    assert bundle_explicit.dual_track_bounds.gap_sim_vs_obs_ns < 0
    brief = build_agent_brief(bundle_explicit)
    brief_bytes = (json.dumps(brief, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    assert len(brief_bytes) < AGENT_BRIEF_MAX_BYTES


def test_operator_matrix_preserves_3d4d_shapes_and_fp32_state_dtype() -> None:
    """3D/4D ops MUST preserve heads/head_dim/state_dim and stateful recurrent ops MUST emit ``dtypes['state']=='fp32'``."""
    from types import SimpleNamespace

    from mindie_agent.sim.prediction import matrix_origin as om
    from mindie_agent.sim.prediction.results import OpOccurrence
    from mindie_agent.sim.schema.bench_matrix import ParallelArmSpec

    def _row(
        shape: tuple[int, ...],
        *,
        family: str,
        recipe: str = "",
        dtype: str = "bf16",
        meta: dict[str, Any] | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            shape=shape,
            family=family,
            recipe=recipe,
            dtype=dtype,
            layer=0,
            link_bytes=0.0,
            occurrence=OpOccurrence(0, 0, 0, f"l0.{recipe or family}"),
            op_spec=SimpleNamespace(metadata=tuple((meta or {}).items())),
        )

    par = ParallelArmSpec(arm_id="arm0", tp=1, dp=1, pp=1, ep=1, num_devices=1)
    model_stub = SimpleNamespace(layer_plans=(), num_experts=1)

    gdn_row = _row((16, 32, 128, 128), family="recurrent_vector", recipe="ascend_recurrent_gdn_fp32_state", meta={"heads": 32, "key_heads": 16, "head_dim_k": 128, "head_dim_v": 128})
    gdn_sh = om._op_shape_dict(gdn_row, "recurrent_gated_delta_rule", seq_len=2048, concurrency=16, parallel=par, phase="decode", q_len_step=1, meta_dict=dict(gdn_row.op_spec.metadata), model_spec=model_stub, group_ranks=(0,))
    assert gdn_sh["tokens"] == 16 and gdn_sh["heads"] == 32 and gdn_sh["head_dim"] == 128 and gdn_sh["v_head_dim"] == 128 and gdn_sh["state_dim"] == 128 and gdn_sh["key_heads"] == 16
    gdn_v1 = om._v1_shape_dims("recurrent_vector", "recurrent_gated_delta_rule", {"local_shape": [16, 32, 128, 128], "recipe": "ascend_recurrent_gdn_fp32_state"}, {"heads": 32, "key_heads": 16, "head_dim_k": 128, "head_dim_v": 128}, {}, batch=16)
    assert gdn_v1 == gdn_sh

    kda_row = _row((4, 16, 128, 128), family="recurrent_scan", recipe="chunk_kda_fwd", meta={"heads": 16, "chunk_size": 64})
    kda_sh = om._op_shape_dict(kda_row, "chunk_kda_fwd", seq_len=4096, concurrency=1, parallel=par, phase="prefill", q_len_step=4, meta_dict={"heads": 16, "chunk_size": 64}, model_spec=model_stub, group_ranks=(0,))
    assert kda_sh["heads"] == 16 and kda_sh["head_dim"] == 128 and kda_sh["state_dim"] == 128 and kda_sh["chunk_size"] == 64

    o_row = _row((2, 2048, 32, 128), family="gdn_output", recipe="chunk_gdn_fwd_o", meta={"heads": 32, "head_dim_k": 128})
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

    fp32_cast = _row((128, 4096), family="cast", recipe="situ_cast_fp32", dtype="fp32", meta={"input_format": "bf16", "output_format": "fp32"})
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
    from mindie_agent.sim.export import kernel_catalog
    from mindie_agent.sim.prediction import matrix_origin as om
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
        entry, _ = kernel_catalog._lookup_probed_abi_entry_with_status("Slice", arch, "shipping")
        assert entry is None
        pad_hit = pred_results._ground_symbol_in_abi_registry("PadV3", arch, backend_stack="aclnn")
        assert pad_hit is not None and pad_hit[0] == "aclnnConstantPadNd"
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
