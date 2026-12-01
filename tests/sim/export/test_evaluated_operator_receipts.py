# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for evaluated operator receipts, fabric curves, and export ABIs.

[Role] Verify that ``mindie_sim.reporting`` owns live ``LoweredCollective`` +
  ``Engine`` fabric curve evaluation (zero ring assumption, zero ``max(theo, pred)``
  clamp), that ``mindie_sim.export`` remains strictly ``AG018``-pure and projects
  evaluated ``OperatorSequenceRow``/``StepEvaluation`` directed transport bounds
  without 5-column cross-rank summing or scalar recertification, that PCP GDN
  hupdate and INT8 vs MX dynamic norm quant ABIs export cleanly, and that 4-sheet
  ``.xlsx`` and matrix exports preserve receipt parity.
[Invariants]
  * ``mindie_sim/export/**`` never imports ``spine``, ``stacks``, ``rewrite``,
    ``optimization``, ``sweep``, ``api``, or ``reporting`` (``AG018``).
  * Every fabric curve point satisfies ``predicted_us >= nominal_theo_us > 0``
    directly from live ``Engine`` execution without clamping.
  * Multi-replica evaluated transport bounds project verbatim without cross-rank
    resource summation or scalar bandwidth recertification.
[Timeouts & Locks] Pure deterministic CPU-only Tier 0 tests; no locks or device
  contexts.
[Side-Effect Policy] Writes temporary workbooks and matrix bundles strictly
  under pytest ``tmp_path``.
"""
from __future__ import annotations

import ast
import csv
import json
import zipfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from _support.axes import DUAL_DIE_SKU, GEN5_DT_SKU
from mindie_agent.sim import api, reporting
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.export import matrix_projection as operator_matrix
from mindie_agent.sim.export import matrix_writer
from mindie_agent.sim.export.bundle import project_bundle
from mindie_agent.sim.export.xlsx_exporter import (
    SHEET_BREAKDOWN,
    SHEET_MEMORY,
    SHEET_PENDING_KERNELS,
    SHEET_SUMMARY,
)
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.operators.linear_attention.common import (
    PCP_GDN_HUPDATE_ABIS,
    PCP_GDN_HUPDATE_RECIPE,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public import origin as origin_receipt
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec, ReshardAction
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    OperatorSequenceRow,
    OpOccurrence,
    StepEvaluation,
    StepRequest,
    inward_floor_ns,
)


def _project_evaluation(*args: Any, **kwargs: Any):
    return project_bundle(origin_receipt.finalize_evaluation(*args, **kwargs))


pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "mindie_agent" / "sim"
EXPORT_PURE_FILES: tuple[Path, ...] = (
    SIM_SRC_ROOT / "export" / "models.py",
    SIM_SRC_ROOT / "export" / "bundle.py",
    SIM_SRC_ROOT / "export" / "matrix_writer.py",
)
FORBIDDEN_EXPORT_PREFIXES: tuple[str, ...] = (
    'mindie_agent.sim.prediction.spine', 'mindie_agent.sim.stacks', 'mindie_agent.sim.rewrite',
    'mindie_agent.sim.optimization', 'mindie_agent.sim.sweep', 'mindie_agent.sim.api', 'mindie_agent.sim.reporting',
)
FOUR_VISIBLE_SHEETS: tuple[str, ...] = (
    SHEET_SUMMARY, SHEET_BREAKDOWN, SHEET_MEMORY, SHEET_PENDING_KERNELS,
)

SMALL_FABRIC_PAYLOAD_BYTES = 4096
SMALL_FOUR_PARTICIPANTS = 4
RING_SMALL_ALLREDUCE_WIRE_BYTES = 6144
ONE_SHOT_MESH_ALLREDUCE_WIRE_BYTES = 12288
MEASURED_SAMPLE_P50_US = 14.25
MEASURED_SAMPLE_P99_US = 16.75
US_PER_MS = 1000.0
BOUND_TOL_US = 1e-4

EVAL_TRANSPORT_BOUND_MS = 0.25
EVAL_TRANSPORT_BOUND_NS = 250_000
EVAL_OP_END_MS = 0.40
EVAL_STEP_SPAN_MS = 0.50
TINY_SCALAR_LINK_BYTES = 1024.0
SYN_COMPACT_LAYERS = 1
SYN_COMPACT_TP = 2
SYN_PROMPT_TOKENS = 64
SYN_OUTPUT_TOKENS = 16
SYN_MX_WIDTH = 256
SYN_MX_ROWS = 32
SYN_MX_GROUPS = 8
SYN_MX_SCALE_BYTES = SYN_MX_ROWS * SYN_MX_GROUPS
FLOOR_BOUND_OP_DUR_US = 1.685552
FLOOR_BOUND_OP_DUR_MS = FLOOR_BOUND_OP_DUR_US / US_PER_MS
FLOOR_BOUND_EXPECTED_DUR_NS = 1686
FLOOR_BOUND_PHASE_OFFSETS_US: tuple[float, ...] = (1.071997, 1.350885, 2.000100, 2.000600)
FLOOR_BOUND_LAYER_COUNT = 2
FLOOR_BOUND_STEP_SLACK_US = 1.0
SYNC_CAPTURE_MTP_PROPOSAL_TOKENS = 3
SYNC_CAPTURE_BATCH_THREE = 3
SYNC_CAPTURE_CONTEXT = 128
SYNC_CAPTURE_MAX_SEQS = 4
SYNC_CAPTURE_REL_TOL = 1e-6
CAPTURE_STALE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8)
CAPTURE_FULL_BUCKETS: tuple[int, ...] = (4, 8)
CAPTURE_PIECEWISE_BUCKETS: tuple[int, ...] = (16, 32)
CAPTURE_OVERFLOW_TOKENS = 12
CAPTURE_HYBRID_FULL_BUCKETS: tuple[int, ...] = (1, 4)
CAPTURE_HYBRID_PIECEWISE_BUCKETS: tuple[int, ...] = (8, 16)
CAPTURE_HYBRID_MID_TOKENS = 5


def _nominal_specs_for(*skus: str) -> dict[str, HardwareNominalSpec]:
    profs = ascend_profiles()
    return {sku: HardwareNominalSpec.from_ascend_profile(sku, profs[sku]) for sku in skus}


def _compact_case(sku: str = GEN5_DT_SKU) -> tuple[Any, StepRequest]:
    raw = api.compose_case(
        "qwen3-32b", sku,
        options={
            "layers": SYN_COMPACT_LAYERS, "tp": SYN_COMPACT_TP, "dp": 1, "ep": 1, "pp": 1,
            "num_devices": SYN_COMPACT_TP, "quant": "bf16",
            "prompt_tokens": SYN_PROMPT_TOKENS, "output_tokens": SYN_OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    return raw, StepRequest(phase="decode", tokens=1, context=SYN_PROMPT_TOKENS)


def test_fabric_curves_in_reporting_use_live_lowered_collective_without_ring_clamp() -> None:
    """Fabric curves evaluate in ``reporting.py`` via live ``LoweredCollective`` with zero ring clamp."""
    assert hasattr(reporting, "build_fabric_operator_curve_rows")
    assert not hasattr(operator_matrix, "build_fabric_operator_curve_rows")
    assert not hasattr(operator_matrix, "RING_ALLREDUCE_PHASES")

    specs = _nominal_specs_for(DUAL_DIE_SKU, GEN5_DT_SKU)
    points = reporting.build_fabric_operator_curve_rows(specs)
    assert len(points) > 0
    for pt in points:
        assert pt.nominal_theo_us > 0.0 and pt.predicted_us > 0.0
        assert pt.predicted_us + BOUND_TOL_US >= pt.nominal_theo_us

    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        ar_small = [
            pt for pt in points
            if pt.sku == sku and pt.op_type == "all_reduce" and pt.route == "intra_node_hccs"
            and pt.participants == SMALL_FOUR_PARTICIPANTS and pt.payload_bytes == SMALL_FABRIC_PAYLOAD_BYTES
        ]
        assert len(ar_small) == 1
        pt = ar_small[0]
        assert pt.algo_wire_bytes == ONE_SHOT_MESH_ALLREDUCE_WIRE_BYTES
        assert pt.algo_wire_bytes != RING_SMALL_ALLREDUCE_WIRE_BYTES

        machine, _ = operator_matrix._hardware_machine_direct(sku)
        topo = Topology(machine, ParallelSpec(tp=len(machine.dies)))
        raw_fab = next(
            c for c in operator_matrix.build_fabric_cases(operator_matrix.build_hardware_view(sku))
            if c["recipe"] == "all_reduce" and c["route"] == "intra_node_hccs"
            and int(c["fabric_bytes"]) == SMALL_FABRIC_PAYLOAD_BYTES
        )
        lowered = lower_collective(
            "allreduce", tuple(int(r) for r in raw_fab["group_ranks"]), topo,
            float(SMALL_FABRIC_PAYLOAD_BYTES), dtype="fp32",
        )
        resolved = occurrence_transport_bound_ms(lowered.directed_obligations())
        assert resolved is not None
        assert pt.nominal_theo_us == pytest.approx(resolved[0] * US_PER_MS, rel=1e-5, abs=BOUND_TOL_US)

    target = points[0]
    with_meas = reporting.build_fabric_operator_curve_rows(
        {target.sku: specs[target.sku]},
        measured_by_case_id={target.case_id: (MEASURED_SAMPLE_P50_US, MEASURED_SAMPLE_P99_US)},
    )
    matched = next(pt for pt in with_meas if pt.case_id == target.case_id)
    assert matched.predicted_us == target.predicted_us and matched.nominal_theo_us == target.nominal_theo_us
    assert (matched.measured_p50_us, matched.measured_p99_us) == (MEASURED_SAMPLE_P50_US, MEASURED_SAMPLE_P99_US)

    rep_tree = ast.parse((SIM_SRC_ROOT / "reporting.py").read_text(encoding="utf-8"))
    fn_node = next(
        n for n in rep_tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_fabric_operator_curve_rows"
    )
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pred_us" for t in node.targets):
            assert not (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "max"
            )


def test_bundle_projects_evaluated_transport_bounds_without_cross_rank_summing() -> None:
    """Export bundle projects R2 occurrence transport bounds without cross-rank summing or scalar recert."""
    assert not hasattr(origin_receipt, "_certify_step_lower_bound")

    raw_case, step_req = _compact_case(GEN5_DT_SKU)
    parsed = parse_case(raw_case)
    shared_obs = FrozenJsonMapping({
        "collective": "reduce_scatter", "group_axis": "tp", "group_size": SYN_COMPACT_TP,
        "resources": {
            "link:d2d:r0->r1": {
                "wire_bytes": 1_000_000.0, "capacity_bytes_per_ms": 4_000_000.0,
                "service_ms": EVAL_TRANSPORT_BOUND_MS,
            }
        },
        "max_resource_service_ms": EVAL_TRANSPORT_BOUND_MS,
    })
    reshard = ReshardAction(
        kind="reduce_scatter", axis="tp", group_width=SYN_COMPACT_TP,
        directional_bytes_per_rank=int(TINY_SCALAR_LINK_BYTES),
        irreducible=True, reason="tp_linear_reduce",
        op_id="s0.l0.linear_reduce", group_ranks=(0, 1),
    )

    rows: list[OperatorSequenceRow] = []
    step_obs: dict[str, Any] = {}
    for rep in (0, 1):
        occ = OpOccurrence(replica=rep, stage=0, op_id="s0.l0.linear_reduce", rank=rep)
        spec = OpSpec(
            op_id="s0.l0.linear_reduce", family="reduce_scatter", recipe="reduce_scatter",
            stage=0, layer=0, requests=("r0",), phase="decode", dtype="bf16",
            local_shape=(1, SYN_MX_WIDTH), semantic_shape=(1, SYN_MX_WIDTH),
            padded_shape=(1, SYN_MX_WIDTH), launch_shape=(1, SYN_MX_WIDTH),
            link_bytes=TINY_SCALAR_LINK_BYTES,
        )
        rows.append(OperatorSequenceRow(
            occurrence=occ, ordinal=rep, family="reduce_scatter", implementation="hcclReduceScatter",
            predecessors=(), stream="comm", shape=(1, SYN_MX_WIDTH), dtype="bf16", work=(),
            ready_ms=0.0, start_ms=0.0, end_ms=EVAL_OP_END_MS, recipe="reduce_scatter",
            op_spec=spec, transport_obligations=shared_obs, reshard_action=reshard,
            transport_bound_ms=EVAL_TRANSPORT_BOUND_MS,
        ))
        step_obs[f"r{rep}:s0.l0.linear_reduce"] = shared_obs

    step_eval = StepEvaluation(
        graph_id="test_eval_transport_projection", request=step_req, tier="operator",
        span_ms=EVAL_STEP_SPAN_MS, operators=tuple(rows), pipelines=(),
        effective_case=parsed, transport_obligations=FrozenJsonMapping(step_obs),
    )
    bundle = _project_evaluation(parsed, request=step_req, step_eval=step_eval)

    expected_ns = inward_floor_ns(Fraction(EVAL_TRANSPORT_BOUND_MS) * NS_PER_MS)
    expected_us = float(expected_ns) / US_PER_MS
    assert 0 < expected_ns <= EVAL_TRANSPORT_BOUND_NS
    assert len(bundle.operators) == 2
    for op_row in bundle.operators:
        assert op_row.l_star_ns == expected_ns
        assert op_row.l_star_lean_us == pytest.approx(expected_us, abs=BOUND_TOL_US)
        assert op_row.dominant_bound == "link_bound" and op_row.comm_domain_tag != ""
    assert bundle.step_l_star_ns == expected_ns
    assert bundle.step_l_star_ns < 2 * expected_ns
    assert bundle.step_l_star_lean_us == pytest.approx(expected_us, abs=BOUND_TOL_US)
    assert bundle.step_certificate_valid is True
    assert bundle.step_span_ns == int(round(EVAL_STEP_SPAN_MS * NS_PER_MS))


def test_export_modules_enforce_ag018_firewall_and_zero_legacy_recert() -> None:
    """Enforce strict AG018 import firewall across all governed export modules."""
    for path in EXPORT_PURE_FILES:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in FORBIDDEN_EXPORT_PREFIXES:
                        assert alias.name != prefix and not alias.name.startswith(prefix + ".")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for prefix in FORBIDDEN_EXPORT_PREFIXES:
                    assert mod != prefix and not mod.startswith(prefix + ".")
        if path.name == "bundle.py":
            assert "_certify_step_lower_bound" not in src
        if path.name in {"operator_matrix.py", "matrix_writer.py"}:
            assert "build_fabric_operator_curve_rows" not in src


def test_pcp_hupdate_export_abi_active_and_idle_lock() -> None:
    """Unified PCP GDN hupdate exports cleanly to hupdate builder & blockdim64 Triton kernel ABI."""
    expected_builder = "chunk_gated_delta_rule_fwd_hupdate"
    expected_abi = "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64"
    assert expected_builder in operator_matrix.BUILDERS

    cases = (
        ("recurrent_scan", PCP_GDN_HUPDATE_RECIPE, "", ("fp32",), {"abi": expected_builder}),
        ("tensor_fill", PCP_GDN_HUPDATE_RECIPE, "aclnnInplaceZero", ("fp32",), {"idle_pcp_hupdate": True}),
        ("tensor_fill", PCP_GDN_HUPDATE_RECIPE, "Fill", ("fp32",), {}),
        ("gdn_prefill", expected_builder, "", ("bf16",), {}),
        ("recurrent_scan", expected_abi, expected_abi, ("fp32",), {}),
    )
    for fam, rec, imp, dtypes, meta in cases:
        builder, upstream_abi = operator_matrix.resolve_builder_strict(fam, rec, imp, dtypes, meta)
        assert (builder, upstream_abi) == (expected_builder, expected_abi)
        assert operator_matrix.resolve_abi_backend(builder, upstream_abi) == "triton"
    assert {PCP_GDN_HUPDATE_RECIPE, expected_builder, expected_abi}.issubset(PCP_GDN_HUPDATE_ABIS)


def test_dynamic_norm_quant_separates_int8_dqv2_from_mx_quant() -> None:
    """INT8 dynamic norm quant maps to DQV2 while MX quant strictly maps to DynamicMxQuant."""
    int8_meta = {"output_format": "int8", "activation_scale_format": "fp32", "activation_group_size": SYN_MX_WIDTH}
    mx_meta = {
        "output_format": "fp8_e4m3", "activation_scale_format": "fp8_e8m0",
        "activation_group_size": SYN_MX_ROWS, "activation_scale_bytes": SYN_MX_SCALE_BYTES,
    }
    assert operator_matrix.resolve_builder_strict(
        "add_rmsnorm_quant", "add_rmsnorm_quantize", "AddRmsNormDynamicQuant", ("bf16",), int8_meta,
    ) == ("add_rms_norm_quant", "aclnnAddRmsNormDynamicQuantV2")
    assert operator_matrix.resolve_builder_strict(
        "rmsnorm_quant", "rmsnorm_quantize", "RmsNormDynamicQuant", ("bf16",), int8_meta,
    ) == ("rms_norm_quant", "aclnnRmsNormDynamicQuant")

    for stale_imp in ("", "AddRmsNormDynamicQuant", "aclnnAddRmsNormDynamicQuantV2", "AddRmsNormDynamicMxQuant"):
        builder, abi = operator_matrix.resolve_builder_strict(
            "add_rmsnorm_quant", "add_rmsnorm_quantize", stale_imp, ("bf16", "fp8_e4m3"), mx_meta,
        )
        assert (builder, abi) == ("add_rms_norm_quant", "aclnnAddRmsNormDynamicMxQuant")
        assert abi != "aclnnAddRmsNormDynamicQuantV2"

    assert operator_matrix.resolve_builder_strict(
        "rmsnorm_quant", "rmsnorm_quantize", "RmsNormDynamicQuant", ("bf16", "fp8_e4m3"), mx_meta,
    ) == ("rms_norm_quant", "aclnnRmsNormDynamicMxQuant")
    assert operator_matrix.resolve_builder_strict(
        "add_rmsnorm_quant", "add_rmsnorm_quantize", "", ("bf16", "mxfp8"), {},
    ) == ("add_rms_norm_quant", "aclnnAddRmsNormDynamicMxQuant")


def test_four_sheet_xlsx_and_matrix_writer_project_evaluated_receipts(tmp_path: Path) -> None:
    """4-sheet comparison XLSX and matrix_writer purely project evaluated receipts & fabric points."""
    raw_case, step_req = _compact_case(GEN5_DT_SKU)
    bundle = reporting.build_export_bundle(raw_case, request=step_req)
    assert bundle.step_certificate_valid is True and bundle.step_l_star_ns <= bundle.step_span_ns

    xlsx_path = tmp_path / "evaluated_receipt_4sheet.xlsx"
    xlsx_receipt = reporting.export_comparison_xlsx(bundle, xlsx_path)
    assert xlsx_path.exists() and tuple(xlsx_receipt.sheets) == FOUR_VISIBLE_SHEETS
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
        assert 'state="hidden"' not in wb_xml
        for sheet_name in FOUR_VISIBLE_SHEETS:
            assert sheet_name in wb_xml

    arm = ParallelArmSpec(arm_id="tp2", dp=1, tp=SYN_COMPACT_TP, ep=1, pp=1, num_devices=SYN_COMPACT_TP)
    spec = MatrixSpec(
        models=("qwen3-32b",), skus=(GEN5_DT_SKU,), phases=("decode",),
        seq_min=SYN_PROMPT_TOKENS, seq_max=SYN_PROMPT_TOKENS, anchor_ladder=(SYN_PROMPT_TOKENS,),
        concurrencies=(1,), parallel_arms=(arm,), stages=("before",), auto_physical_cliffs=False,
    )
    manifest = reporting.build_operator_matrix(spec, layers=SYN_COMPACT_LAYERS)
    assert len(manifest.rows) > 0 and len(manifest.step_summaries) == 1
    assert manifest.step_summaries[0].l_star_step_us <= manifest.step_summaries[0].sim_step_us

    pure_receipt = matrix_writer.export_operator_matrix(matrix_writer.prepare_operator_matrix(manifest), tmp_path / "matrix_pure")
    assert pure_receipt.fabric_curve_point_count == 0

    full_receipt = reporting.export_operator_matrix(manifest, tmp_path / "matrix_full", include_fabric=True)
    assert full_receipt.fabric_curve_point_count > 0
    curves_csv = Path(full_receipt.operator_curves_csv_path)
    assert curves_csv.exists() and Path(full_receipt.operator_curves_xlsx_path).exists()
    with curves_csv.open("r", encoding="utf-8", newline="") as fh:
        fab_rows = [r for r in csv.DictReader(fh) if r["Phase"] == "Fabric"]
    assert len(fab_rows) == full_receipt.fabric_curve_point_count
    for row in fab_rows:
        theo = float(row["Theoretical Roofline(us)"])
        pred = float(row["Predicted Task Duration(us)"])
        assert theo > 0.0 and pred + BOUND_TOL_US >= theo


def test_bundle_floor_bound_duration_is_invariant_to_sub_ns_start_phase() -> None:
    """Floor-bound op ``dur_us``/``dur_ns`` never jitter by 1ns across shifted sub-ns start phases."""
    raw_case = api.compose_case(
        "qwen3-32b",
        GEN5_DT_SKU,
        options={
            "layers": FLOOR_BOUND_LAYER_COUNT, "tp": 1, "dp": 1, "ep": 1, "pp": 1, "num_devices": 1,
            "quant": "bf16", "prompt_tokens": SYN_PROMPT_TOKENS,
            "output_tokens": SYN_OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    parsed = parse_case(raw_case)
    step_req = StepRequest(phase="decode", tokens=1, context=SYN_PROMPT_TOKENS)
    expected_folded_ns = int(round(FLOOR_BOUND_OP_DUR_US * float(FLOOR_BOUND_LAYER_COUNT) * US_PER_MS))

    for offset_us in FLOOR_BOUND_PHASE_OFFSETS_US:
        rows: list[OperatorSequenceRow] = []
        cursor_ms = offset_us / US_PER_MS
        for layer_idx in range(FLOOR_BOUND_LAYER_COUNT):
            op_id = f"s0.l{layer_idx}.norm_quant"
            occ = OpOccurrence(replica=0, stage=0, op_id=op_id, rank=0)
            spec = OpSpec(
                op_id=op_id, family="add_rmsnorm_quant", recipe="add_rmsnorm_quantize",
                stage=0, layer=layer_idx, requests=("r0",), phase="decode", dtype="bf16",
                local_shape=(1, SYN_MX_WIDTH), semantic_shape=(1, SYN_MX_WIDTH),
                padded_shape=(1, SYN_MX_WIDTH), launch_shape=(1, SYN_MX_WIDTH),
            )
            start_ms = cursor_ms
            end_ms = start_ms + FLOOR_BOUND_OP_DUR_MS
            cursor_ms = end_ms
            rows.append(OperatorSequenceRow(
                occurrence=occ, ordinal=layer_idx, family="add_rmsnorm_quant",
                implementation="aclnnAddRmsNormDynamicQuantV2",
                predecessors=(), stream="main", shape=(1, SYN_MX_WIDTH), dtype="bf16", work=(),
                ready_ms=start_ms, start_ms=start_ms, end_ms=end_ms,
                recipe="add_rmsnorm_quantize", op_spec=spec,
            ))
        span_ms = cursor_ms + FLOOR_BOUND_STEP_SLACK_US / US_PER_MS
        step_eval = StepEvaluation(
            graph_id="test_floor_bound_phase_invariance", request=step_req, tier="operator",
            span_ms=span_ms, operators=tuple(rows), pipelines=(), effective_case=parsed,
        )
        b_unfolded = _project_evaluation(
            parsed, request=step_req, step_eval=step_eval, fold_archetypes=False,
        )
        b_folded = _project_evaluation(
            parsed, request=step_req, step_eval=step_eval, fold_archetypes=True,
        )
        assert len(b_unfolded.operators) == FLOOR_BOUND_LAYER_COUNT
        for op_row in b_unfolded.operators:
            assert op_row.dur_us == pytest.approx(FLOOR_BOUND_OP_DUR_US, rel=0.0, abs=1e-9)
            assert op_row.dur_ns == FLOOR_BOUND_EXPECTED_DUR_NS
        assert len(b_folded.operators) == 1
        folded_op = b_folded.operators[0]
        assert folded_op.dur_us == pytest.approx(FLOOR_BOUND_OP_DUR_US, rel=0.0, abs=1e-9)
        assert folded_op.dur_ns == expected_folded_ns
        for bnd in (b_unfolded, b_folded):
            assert sum(r.exposed_ns for r in bnd.operators) + bnd.idle_or_wait_ns == bnd.step_span_ns


def test_composed_case_syncs_capture_bucket_rule_for_sla_solver_parity() -> None:
    """Composed cases project stack ``capture_bucket_rule`` so ``solve_sla_sizing`` matches ``evaluate_step``."""
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.prediction.network.sla import solve_sla_sizing

    case = api.compose_case(
        "kimi-k3",
        GEN5_DT_SKU,
        options={
            "layers": FLOOR_BOUND_LAYER_COUNT, "tp": 1, "ep": 1, "dp": 1, "pp": 1, "num_devices": 1,
            "mtp_proposal_tokens": SYNC_CAPTURE_MTP_PROPOSAL_TOKENS, "recover_ssm": True,
            "prompt_tokens": SYNC_CAPTURE_CONTEXT, "output_tokens": SYN_OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    q_tok = 1 + SYNC_CAPTURE_MTP_PROPOSAL_TOKENS
    step_req = StepRequest(
        phase="decode", tokens=q_tok, context=SYNC_CAPTURE_CONTEXT,
        sequences=SYNC_CAPTURE_BATCH_THREE, scope="body",
    )
    _sc, _qp, lp = resolve_step_contracts(case, step_req)
    cap_rule = lp.scheduling.capture_bucket_rule
    assert cap_rule is not None and case.runtime.graph_capture_keys == cap_rule.full_keys

    ev_b3 = api.evaluate_step(case, step_req)
    ev_b4 = api.evaluate_step(case, replace(step_req, sequences=SYNC_CAPTURE_MAX_SEQS))
    assert ev_b4.span_ms > ev_b3.span_ms
    solved = solve_sla_sizing(
        case,
        sla_ms=(ev_b3.span_ms + ev_b4.span_ms) / 2,
        context=SYNC_CAPTURE_CONTEXT,
        max_sequences_per_dp=SYNC_CAPTURE_MAX_SEQS,
        phase="decode",
        scope="body",
        output_budget=SYN_OUTPUT_TOKENS,
        sensitivity="baseline",
    )
    scen = solved["scenarios"][0]
    expected_tps = (
        float(int(solved["dp"]) * SYNC_CAPTURE_BATCH_THREE) * float(solved["emitted_tokens_per_seq"])
    ) / (float(ev_b3.span_ms) / US_PER_MS)
    assert int(scen["b_feasible"]) == SYNC_CAPTURE_BATCH_THREE
    assert float(scen["step_ms_feasible"]) == pytest.approx(float(ev_b3.span_ms), rel=SYNC_CAPTURE_REL_TOL)
    assert float(scen["tps_feasible"]) == pytest.approx(expected_tps, rel=SYNC_CAPTURE_REL_TOL)


def test_capture_rule_unconditional_projection_clears_removed_buckets_and_aliases() -> None:
    """Explicit empty capture sizes clear prior keys, ``graph_buckets``, and ``compilation_config``."""
    from mindie_agent.sim import compose_case
    from mindie_agent.sim.compose.runtime import (
        resolve_step_contracts,
        sync_case_lowerings_from_plan,
    )
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.prediction.spine import _build_injected_base
    from mindie_agent.sim.schema.step import LoweringRequest
    from mindie_agent.sim.schema.workload import RequestView
    from mindie_agent.sim.stacks.vllm_ascend.speculative import build_capture_bucket_rule

    raw = compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, graph_capture_mode="full")
    raw["runtime"]["graph_capture_keys"] = list(CAPTURE_STALE_BUCKETS)
    raw["runtime"]["graph_buckets"] = list(CAPTURE_STALE_BUCKETS)
    raw["runtime"]["compilation_config"]["cudagraph_capture_sizes"] = list(CAPTURE_STALE_BUCKETS)
    sc, qp, plan = resolve_step_contracts(raw, phase="decode")
    empty_rule = build_capture_bucket_rule(cudagraph_mode="FULL_DECODE_ONLY", explicit_capture_sizes=())
    empty_plan = replace(plan, scheduling=replace(plan.scheduling, capture_bucket_rule=empty_rule))
    sync_case_lowerings_from_plan(raw, empty_plan)

    views = (RequestView("r", q_len=1, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    expected = empty_rule.select_bucket(phase="decode", active_tokens=1)
    assert expected == (None, "none")
    parsed = parse_case(json.loads(json.dumps(raw)))
    assert (parsed.runtime.graph_capture_keys, parsed.runtime.piecewise_capture_keys, parsed.runtime.graph_buckets) == ((), (), ())
    assert GraphPolicy().select(views, parsed.runtime) == expected

    dirty_rt = replace(
        parsed.runtime, graph_buckets=CAPTURE_STALE_BUCKETS,
        graph_capture_keys=CAPTURE_STALE_BUCKETS, piecewise_capture_keys=CAPTURE_PIECEWISE_BUCKETS,
    )
    sc_empty = replace(sc, lowering_plan=empty_plan)
    req = LoweringRequest(
        step=StepRequest(phase="decode", tokens=1, context=SYNC_CAPTURE_CONTEXT),
        scenario_contract=sc_empty, runtime_quant_plan=qp, stack_lowering_plan=empty_plan,
    )
    base = _build_injected_base(
        replace(parsed, runtime=dirty_rt), req,
        scenario_contract=sc_empty, runtime_quant_plan=qp, stack_lowering_plan=empty_plan,
    )
    assert (base.case.runtime.graph_capture_keys, base.case.runtime.piecewise_capture_keys, base.case.runtime.graph_buckets) == ((), (), ())
    assert GraphPolicy().select(views, base.case.runtime) == expected
    assert GraphPolicy().select(views, parse_case(base.case.to_dict()).runtime) == expected


def test_capture_rule_mode_switches_round_trip_without_metadata_conflicts() -> None:
    """Switching capture modes and stacks keeps ``compilation_config`` and metadata conflict-free."""
    from mindie_agent.sim import compose_case
    from mindie_agent.sim.compose.runtime import (
        finalize_compilation_spine,
        resolve_step_contracts,
        sync_case_lowerings_from_plan,
    )
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.schema.stack import CaptureBucketRule
    from mindie_agent.sim.schema.workload import RequestView

    raw = compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, graph_capture_mode="piecewise")
    _sc, _qp, base_plan = resolve_step_contracts(raw, phase="decode")
    v_one = (RequestView("r", q_len=1, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_over = (RequestView("r", q_len=CAPTURE_OVERFLOW_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_mid = (RequestView("r", q_len=CAPTURE_HYBRID_MID_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_pre = (RequestView("r", q_len=CAPTURE_HYBRID_MID_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=False, phase="prefill"),)

    transitions: tuple[tuple[CaptureBucketRule, tuple[tuple[tuple[RequestView, ...], str, int], ...]], ...] = (
        (CaptureBucketRule(mode="full_decode_only", full_keys=CAPTURE_FULL_BUCKETS),
         ((v_one, "decode", 1), (v_over, "decode", CAPTURE_OVERFLOW_TOKENS))),
        (CaptureBucketRule(mode="none"), ((v_one, "decode", 1),)),
        (CaptureBucketRule(mode="piecewise", piecewise_keys=CAPTURE_PIECEWISE_BUCKETS), ((v_one, "decode", 1),)),
        (CaptureBucketRule(mode="full_and_piecewise", full_keys=CAPTURE_HYBRID_FULL_BUCKETS, piecewise_keys=CAPTURE_HYBRID_PIECEWISE_BUCKETS),
         ((v_one, "decode", 1), (v_mid, "decode", CAPTURE_HYBRID_MID_TOKENS), (v_pre, "prefill", CAPTURE_HYBRID_MID_TOKENS))),
    )
    for rule, probes in transitions:
        plan = replace(base_plan, scheduling=replace(base_plan.scheduling, capture_bucket_rule=rule))
        sync_case_lowerings_from_plan(raw, plan)
        reloaded = parse_case(json.loads(json.dumps(raw)))
        proj = rule.project_runtime_capture()
        assert (reloaded.runtime.graph_capture_mode, reloaded.runtime.captured_execution_mode) == (
            proj["graph_capture_mode"], proj["captured_execution_mode"],
        )
        assert (reloaded.runtime.graph_capture_keys, reloaded.runtime.piecewise_capture_keys, reloaded.runtime.graph_buckets) == (
            proj["graph_capture_keys"], proj["piecewise_capture_keys"], (),
        )
        for views, phase, toks in probes:
            assert GraphPolicy().select(views, reloaded.runtime) == rule.select_bucket(phase=phase, active_tokens=toks)

    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        assert parse_case(compose_case("hunyuan-video-dit", hardware=sku, layers=1, tp=1, graph_capture_mode="full")).runtime.captured_execution_mode == "FULL"
    assert parse_case(
        compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, runtime_stack="ideal-target", graph_capture_mode="full")
    ).runtime.captured_execution_mode == "FULL_AND_PIECEWISE"
    eager_raw = compose_case("qwen3-32b", hardware=DUAL_DIE_SKU, layers=1, tp=1, graph_capture_mode="none")
    eager_raw["runtime"]["graph_capture_mode"] = "full"
    finalize_compilation_spine(eager_raw["runtime"], raw_eager=False)
    assert parse_case(eager_raw).runtime.captured_execution_mode == "FULL_DECODE_ONLY"
    finalize_compilation_spine(eager_raw["runtime"], raw_eager=True)
    assert parse_case(eager_raw).runtime.captured_execution_mode == "NONE"


HOST_H2D_TEST_PAYLOAD_BYTES = 4 * 1024 * 1024
HOST_H2D_FOUR_DIES = 4
HOST_FALLBACK_EFF_GBPS = 40.0
HOST_FALLBACK_PEAK_GBPS = 64.0
HOST_FALLBACK_RC_GBPS = 160.0
HOST_EXPLICIT_DEV_GBPS = 30.0
HBM_SECTOR_LINE_BYTES = 128
HBM_DISJOINT_END_BYTES = 256
HBM_MTE_COPY_BYTES = 1024.0
HBM_EXPLICIT_WRITE_BYTES = 896.0
KV_SCATTER_PAYLOAD_BYTES = 16 * 1024 * 1024
BYTES_PER_GB_FLOAT = 1_000_000_000.0
NS_PER_SECOND_INT = 1_000_000_000
ENGRAM_LOOKUP_COUNT = 256.0
ENGRAM_WIDTH = 128


def test_offload_policy_separates_service_rate_provenance_from_physical_die_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offload policy publishes L0 P20 calibrated service rate separately from 64 GB/s physical ceiling."""
    from mindie_agent.sim.prediction.offload import policy as offload_policy_mod
    from mindie_agent.sim.prediction.offload.policy import resolve_sku_host_dma_rates
    from mindie_agent.sim.primitives.loader import load_primitives

    profs = ascend_profiles()
    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        pt = load_primitives(sku)
        p20 = pt.cell("P20_host_dma_sync")
        expected_svc = float(p20.band("host_h2d_bytes_per_s").p50)
        expected_phys = float(p20.band("host_h2d_bytes_per_s").certified_upper_capacity)
        expected_rc = float(p20.band("host_rc_h2d_bytes_per_s").certified_upper_capacity)

        # Raw profile dict (before compose bind) AND composed parsed Case must both preserve provenance.
        raw_rates = resolve_sku_host_dma_rates({"sku": sku, **profs[sku]})
        composed = parse_case(api.compose_case(
            "qwen3-32b", sku,
            options={"layers": 1, "tp": 1, "dp": 1, "ep": 1, "pp": 1, "num_devices": 1},
        ))
        bound_rates = resolve_sku_host_dma_rates(composed.machine)
        for rates in (raw_rates, bound_rates):
            assert rates["h2d_bps"] == pytest.approx(expected_svc, rel=1e-6)
            assert rates["h2d_service_bps"] == pytest.approx(expected_svc, rel=1e-6)
            assert rates["h2d_source"] == "l0_p20_calibrated"
            assert rates["h2d_service_source"] == "l0_p20_calibrated"
            assert rates["h2d_physical_ceiling_bps"] == pytest.approx(expected_phys, rel=1e-6)
            assert rates["h2d_physical_ceiling_source"] == "l0_p20_certified_upper"
            assert rates["h2d_physical_ceiling_bps"] > rates["h2d_service_bps"]
            assert rates["h2d_rc_physical_ceiling_bps"] == pytest.approx(expected_rc, rel=1e-6)
            assert rates["h2d_rc_physical_ceiling_source"] == "l0_p20_rc_certified_upper"

    # Registered SKU channel fallback when P20 calibration is absent keeps effective BW vs physical peak distinct.
    with monkeypatch.context() as mp:
        mp.setattr(offload_policy_mod, "_cached_p20_metrics", lambda _sku: {})
        sku_ch = profs[DUAL_DIE_SKU]["transfer_channels"]["h2d"]
        sku_fb = resolve_sku_host_dma_rates({"sku": DUAL_DIE_SKU, **profs[DUAL_DIE_SKU]})
        assert sku_fb["h2d_source"] == "sku_transfer_channel"
        assert sku_fb["h2d_service_bps"] == pytest.approx(float(sku_ch["effective_uni_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)
        assert sku_fb["h2d_physical_ceiling_bps"] == pytest.approx(float(sku_ch["uni_peak_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)
        assert sku_fb["h2d_physical_ceiling_source"] == "sku_transfer_channel_peak"
        assert sku_fb["h2d_rc_physical_ceiling_bps"] == pytest.approx(float(sku_ch["node_peak_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)

    # Custom transfer-channel machine keeps explicit effective BW distinct from physical uni_peak_bw_gbps.
    custom_machine = {
        "sku": "synthetic-uncalibrated-host",
        "device": {"rates": {}},
        "transfer_channels": {
            "h2d": {
                "uni_peak_bw_gbps": HOST_FALLBACK_PEAK_GBPS,
                "effective_uni_bw_gbps": HOST_FALLBACK_EFF_GBPS,
                "node_peak_bw_gbps": HOST_FALLBACK_RC_GBPS,
            },
        },
    }
    fb = resolve_sku_host_dma_rates(custom_machine)
    assert fb["h2d_source"] == "explicit_transfer_channel"
    assert fb["h2d_service_bps"] == pytest.approx(HOST_FALLBACK_EFF_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)
    assert fb["h2d_physical_ceiling_bps"] == pytest.approx(HOST_FALLBACK_PEAK_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)
    assert fb["h2d_physical_ceiling_source"] == "explicit_transfer_channel_peak"
    assert fb["h2d_rc_physical_ceiling_bps"] == pytest.approx(HOST_FALLBACK_RC_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)

    # Explicit lower device rate overrides service rate only; physical die ceiling stays intact.
    override_machine = {
        **custom_machine,
        "device": {"rates": {"h2d": HOST_EXPLICIT_DEV_GBPS * BYTES_PER_GB_FLOAT}},
    }
    ov = resolve_sku_host_dma_rates(override_machine)
    assert ov["h2d_source"] == "explicit_device"
    assert ov["h2d_service_bps"] == pytest.approx(HOST_EXPLICIT_DEV_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)
    assert ov["h2d_physical_ceiling_bps"] == pytest.approx(HOST_FALLBACK_PEAK_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)


def test_host_staging_same_root_vs_different_root_h2d_cuts_in_bundle_and_dual_cert() -> None:
    """HostStaging H2D sums across shared root complex before maxing with per-die 64 GB/s physical cuts."""
    from types import SimpleNamespace

    from mindie_agent.sim.export import models as export_models_mod
    from mindie_agent.sim.prediction.offload.policy import resolve_sku_host_dma_rates
    from mindie_agent.sim.primitives.loader import load_primitives
    from mindie_agent.sim.rewrite import dual_cert as dc

    assert not hasattr(export_models_mod, "CERT_RESOURCE_COUNT")

    raw_case = api.compose_case(
        "qwen3-32b", DUAL_DIE_SKU,
        options={
            "layers": 1, "tp": HOST_H2D_FOUR_DIES, "dp": 1, "ep": 1, "pp": 1,
            "num_devices": HOST_H2D_FOUR_DIES, "quant": "bf16",
            "prompt_tokens": SYN_PROMPT_TOKENS, "output_tokens": SYN_OUTPUT_TOKENS, "concurrency": 1,
        },
    )
    base_case = parse_case(raw_case)
    pt = load_primitives(DUAL_DIE_SKU)
    host_rates = resolve_sku_host_dma_rates(base_case.machine)
    phys_die_bps = float(host_rates["h2d_physical_ceiling_bps"])
    phys_rc_bps = float(host_rates["h2d_rc_physical_ceiling_bps"])
    svc_die_bps = float(host_rates["h2d_service_bps"])

    same_dies = tuple(replace(d, node=0, root_complex_id="rc0") for d in base_case.machine.dies)
    diff_dies = tuple(
        replace(d, node=0, root_complex_id=("rc0" if idx < 2 else "rc1"))
        for idx, d in enumerate(base_case.machine.dies)
    )
    case_same = replace(base_case, machine=replace(base_case.machine, dies=same_dies))
    case_diff = replace(base_case, machine=replace(base_case.machine, dies=diff_dies))

    step_req = StepRequest(phase="decode", tokens=1, context=SYN_PROMPT_TOKENS)
    expected_solo_ns = inward_floor_ns(Fraction(HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(phys_die_bps))
    expected_same_rc_ns = inward_floor_ns(
        Fraction(HOST_H2D_FOUR_DIES * HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(phys_rc_bps)
    )
    assert expected_same_rc_ns > expected_solo_ns

    def _build_h2d_bundle_and_certs(case_obj, *, host_origin_required: bool):
        op_rows: list[OperatorSequenceRow] = []
        ops_list: list[OpSpec] = []
        # Conservative wall time >= shared RC cut and solo service cut.
        op_dur_ms = max(
            HOST_H2D_TEST_PAYLOAD_BYTES / svc_die_bps,
            (HOST_H2D_FOUR_DIES * HOST_H2D_TEST_PAYLOAD_BYTES) / phys_rc_bps,
        ) * US_PER_MS
        for rank_idx in range(HOST_H2D_FOUR_DIES):
            op_id = f"s0.l0.engram_host_d{rank_idx}"
            occ = OpOccurrence(replica=0, stage=0, op_id=op_id, rank=rank_idx)
            meta = (
                ("resource_work", {
                    "host_memory": float(HOST_H2D_TEST_PAYLOAD_BYTES),
                    "host_vector": ENGRAM_LOOKUP_COUNT,
                    "h2d": float(HOST_H2D_TEST_PAYLOAD_BYTES),
                }),
                ("die", rank_idx),
                ("host_origin_required", host_origin_required),
            )
            spec = OpSpec(
                op_id=op_id, family="engram_rh2d", recipe="engram_cpu_decode_pinned_staging_h2d",
                stage=0, layer=0, requests=("r0",), phase="decode", dtype="bf16",
                local_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
                semantic_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
                padded_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
                launch_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
                metadata=meta,
            )
            ops_list.append(spec)
            op_rows.append(OperatorSequenceRow(
                occurrence=occ, ordinal=rank_idx, family="engram_rh2d",
                implementation="aclrtMemcpyAsync", predecessors=(), stream="aux",
                shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH), dtype="bf16", work=(),
                ready_ms=0.0, start_ms=0.0, end_ms=op_dur_ms,
                recipe="engram_cpu_decode_pinned_staging_h2d", op_spec=spec,
            ))
        step_eval = StepEvaluation(
            graph_id="test_host_staging_rc", request=step_req, tier="operator",
            span_ms=op_dur_ms, operators=tuple(op_rows), pipelines=(), effective_case=case_obj,
        )
        bnd = _project_evaluation(
            case_obj, request=step_req, step_eval=step_eval, fold_archetypes=False,
        )
        scen = SimpleNamespace(
            case=case_obj, machine=case_obj.machine,
            atomic_ops=(SimpleNamespace(replica=0, ops=tuple(ops_list)),),
            semantic_regions=(),
        )
        c_prog, c_dag, _ = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt)
        l_cur = dc.solve_dual_lower_bound(c_prog, c_dag)[0].l_star_lean_ns
        if host_origin_required:
            g_prog, g_dag, _ = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt)
            l_glob = dc.solve_dual_lower_bound(g_prog, g_dag, bound_scope="global_pre_lowering")[0].l_star_lean_ns
        else:
            l_glob = 0
        return bnd, l_cur, l_glob

    b_same, lcur_same, lglob_same = _build_h2d_bundle_and_certs(case_same, host_origin_required=True)
    b_diff, lcur_diff, lglob_diff = _build_h2d_bundle_and_certs(case_diff, host_origin_required=True)

    for op_row in b_same.operators:
        assert op_row.h2d_bytes == pytest.approx(float(HOST_H2D_TEST_PAYLOAD_BYTES))
        assert op_row.l_star_ns == expected_solo_ns
        assert op_row.dominant_bound == "host_h2d_bound"
        assert op_row.h2d_rate_source == "l0_p20_calibrated"
        assert op_row.h2d_physical_ceiling_gbps == pytest.approx(phys_die_bps / BYTES_PER_GB_FLOAT, rel=1e-6)
        assert op_row.h2d_service_bw_gbps == pytest.approx(svc_die_bps / BYTES_PER_GB_FLOAT, rel=1e-6)

    assert b_same.step_l_star_ns == expected_same_rc_ns
    assert "host_rc_h2d" in b_same.step_tight_resources
    assert b_diff.step_l_star_ns == expected_solo_ns
    assert b_diff.step_l_star_ns < b_same.step_l_star_ns
    assert "h2d" in b_diff.step_tight_resources and "host_rc_h2d" not in b_diff.step_tight_resources

    assert lcur_same == expected_same_rc_ns
    assert lglob_same == expected_same_rc_ns
    assert lcur_diff == expected_solo_ns
    assert lglob_diff == expected_solo_ns
    assert lglob_same > lglob_diff


def test_directional_hbm_interval_union_and_zero_mte_proration_in_export_and_dual_cert() -> None:
    """Directional HBM interval-union distinguishes 2x same 128B (128B) vs 2x disjoint 128B (256B) with zero MTE proration."""
    from types import SimpleNamespace

    from mindie_agent.sim.prediction.runtime.memory_physics import DirectionalAccessRecord
    from mindie_agent.sim.primitives.loader import load_primitives
    from mindie_agent.sim.rewrite import dual_cert as dc
    from mindie_agent.sim.rewrite.reload_bounds import compute_compulsory_hbm_cut
    from mindie_agent.sim.schema.datapath import datapath_for_die

    bundle_src = (SIM_SRC_ROOT / "prediction" / "origin_receipt.py").read_text(encoding="utf-8")
    assert "scale = hbm_total / copy_total" not in bundle_src

    # Explicit directional HBM bytes are never prorated by MTE2/MTE3 copy scalars.
    prorate_spec = OpSpec(
        op_id="s0.l0.asym_hbm", family="vector", recipe="vector_copy",
        stage=0, layer=0, requests=("r0",), phase="decode", dtype="bf16",
        local_shape=(1, SYN_MX_WIDTH), semantic_shape=(1, SYN_MX_WIDTH),
        padded_shape=(1, SYN_MX_WIDTH), launch_shape=(1, SYN_MX_WIDTH),
        hbm_bytes=HBM_MTE_COPY_BYTES, mte2_bytes=HBM_MTE_COPY_BYTES, mte3_bytes=HBM_MTE_COPY_BYTES,
        metadata=(("hbm_read_bytes", float(HBM_SECTOR_LINE_BYTES)), ("hbm_write_bytes", HBM_EXPLICIT_WRITE_BYTES)),
    )
    hbm_r, hbm_w, hbm_tot, *_ = origin_receipt._hbm_read_write_l2(prorate_spec)
    assert hbm_r == pytest.approx(float(HBM_SECTOR_LINE_BYTES))
    assert hbm_w == pytest.approx(HBM_EXPLICIT_WRITE_BYTES)
    assert hbm_tot == pytest.approx(HBM_MTE_COPY_BYTES)

    step_req = StepRequest(phase="decode", tokens=1, context=SYN_PROMPT_TOKENS)
    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        case_obj = parse_case(api.compose_case(
            "qwen3-32b", sku,
            options={"layers": 1, "tp": 1, "dp": 1, "ep": 1, "pp": 1, "num_devices": 1},
        ))
        pt = load_primitives(sku)
        dpath = datapath_for_die(case_obj.machine.dies[0])
        hbm_r_bps = float(dpath.hbm_read_bytes_per_s)
        hbm_w_bps = float(dpath.hbm_write_bytes_per_s)
        alpha = float(dpath.hbm_rw_alpha)

        rec_a = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_shared", tensor_version=0,
            sector_bytes=32, ranges=((0, HBM_SECTOR_LINE_BYTES),), address_runs=(), scale_intervals=(),
        )
        rec_same = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_shared", tensor_version=0,
            sector_bytes=32, ranges=((0, HBM_SECTOR_LINE_BYTES),), address_runs=(), scale_intervals=(),
        )
        rec_disj = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_shared", tensor_version=0,
            sector_bytes=32, ranges=((HBM_SECTOR_LINE_BYTES, HBM_DISJOINT_END_BYTES),), address_runs=(), scale_intervals=(),
        )
        rec_wr = DirectionalAccessRecord(
            direction="write", die=0, allocation_id="w_shared", tensor_version=0,
            sector_bytes=32, ranges=((0, HBM_SECTOR_LINE_BYTES),), address_runs=(), scale_intervals=(),
        )

        # Direct reload_bounds.compute_compulsory_hbm_cut & export directional interval-union byte verification.
        cut_same = compute_compulsory_hbm_cut(access_records=(rec_a, rec_same))[0]
        cut_disj = compute_compulsory_hbm_cut(access_records=(rec_a, rec_disj))[0]
        cut_rw = compute_compulsory_hbm_cut(access_records=(rec_a, rec_wr))[0]
        assert (cut_same.read_bytes, cut_same.write_bytes) == (HBM_SECTOR_LINE_BYTES, 0)
        assert (cut_disj.read_bytes, cut_disj.write_bytes) == (HBM_DISJOINT_END_BYTES, 0)
        assert (cut_rw.read_bytes, cut_rw.write_bytes) == (HBM_SECTOR_LINE_BYTES, HBM_SECTOR_LINE_BYTES)
        assert origin_receipt._union_directional_hbm_by_die((), (), (rec_a, rec_same))[0] == (HBM_SECTOR_LINE_BYTES, 0)
        assert origin_receipt._union_directional_hbm_by_die((), (), (rec_a, rec_disj))[0] == (HBM_DISJOINT_END_BYTES, 0)
        assert origin_receipt._union_directional_hbm_by_die((), (), (rec_a, rec_wr))[0] == (HBM_SECTOR_LINE_BYTES, HBM_SECTOR_LINE_BYTES)

        # Export bundle + dual_cert verification at exact SKU directional HBM ceiling (zero MTE proration).
        def _eval_pair(first_rec, second_rec, *, run_dual: bool = True, case_obj=case_obj, pt=pt):
            specs = []
            rows = []
            for idx, rec in enumerate((first_rec, second_rec)):
                oid = f"s0.l0.mem_op_{idx}"
                occ = OpOccurrence(replica=0, stage=0, op_id=oid, rank=0)
                sp = OpSpec(
                    op_id=oid, family="vector", recipe="vector_copy",
                    stage=0, layer=0, requests=("r0",), phase="decode", dtype="bf16",
                    local_shape=(1, HBM_SECTOR_LINE_BYTES), semantic_shape=(1, HBM_SECTOR_LINE_BYTES),
                    padded_shape=(1, HBM_SECTOR_LINE_BYTES), launch_shape=(1, HBM_SECTOR_LINE_BYTES),
                    mte2_bytes=HBM_MTE_COPY_BYTES, mte3_bytes=HBM_MTE_COPY_BYTES,
                    metadata=(("directional_hbm_accesses", (rec,)),),
                )
                specs.append(sp)
                rows.append(OperatorSequenceRow(
                    occurrence=occ, ordinal=idx, family="vector", implementation="TensorMove",
                    predecessors=(), stream="main", shape=(1, HBM_SECTOR_LINE_BYTES), dtype="bf16", work=(),
                    ready_ms=0.0, start_ms=0.0, end_ms=EVAL_OP_END_MS, recipe="vector_copy", op_spec=sp,
                ))
            se = StepEvaluation(
                graph_id="test_dir_hbm", request=step_req, tier="operator",
                span_ms=EVAL_STEP_SPAN_MS, operators=tuple(rows), pipelines=(), effective_case=case_obj,
            )
            bnd = _project_evaluation(case_obj, request=step_req, step_eval=se, fold_archetypes=False)
            if not run_dual:
                return bnd, 0, 0
            scen = SimpleNamespace(
                case=case_obj, machine=case_obj.machine,
                atomic_ops=(SimpleNamespace(replica=0, ops=tuple(specs)),),
                semantic_regions=(),
            )
            g_prog, g_dag, _ = dc.build_global_pre_lowering_inputs(scen, primitive_table=pt)
            c_prog, c_dag, _ = dc.build_dual_inputs_from_scenario(scen, primitive_table=pt)
            lg = dc.solve_dual_lower_bound(g_prog, g_dag, bound_scope="global_pre_lowering")[0].l_star_lean_ns
            lc = dc.solve_dual_lower_bound(c_prog, c_dag)[0].l_star_lean_ns
            return bnd, lg, lc

        # Exact 128B row accounting in export bundle (no 50/50 MTE proration).
        b_same, _, _ = _eval_pair(rec_a, rec_same, run_dual=False)
        assert b_same.operators[0].hbm_read_bytes == pytest.approx(float(HBM_SECTOR_LINE_BYTES))
        assert b_same.operators[0].hbm_write_bytes == 0.0

        # Macroscopic 128B-aligned union (1024 * 128B = 128 KiB same vs 256 KiB disjoint) gives strict non-zero ns separation.
        blk = HBM_SECTOR_LINE_BYTES * 1024
        big_a = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_big", tensor_version=0,
            sector_bytes=32, ranges=((0, blk),), address_runs=(), scale_intervals=(),
        )
        big_same = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_big", tensor_version=0,
            sector_bytes=32, ranges=((0, blk),), address_runs=(), scale_intervals=(),
        )
        big_disj = DirectionalAccessRecord(
            direction="read", die=0, allocation_id="w_big", tensor_version=0,
            sector_bytes=32, ranges=((blk, 2 * blk),), address_runs=(), scale_intervals=(),
        )
        big_wr = DirectionalAccessRecord(
            direction="write", die=0, allocation_id="w_big", tensor_version=0,
            sector_bytes=32, ranges=((0, blk),), address_runs=(), scale_intervals=(),
        )
        b_bsame, lg_bsame, lc_bsame = _eval_pair(big_a, big_same)
        b_bdisj, lg_bdisj, lc_bdisj = _eval_pair(big_a, big_disj)
        b_brw, lg_brw, lc_brw = _eval_pair(big_a, big_wr)
        exp_same_ns = inward_floor_ns(Fraction(blk) * NS_PER_SECOND_INT / Fraction(hbm_r_bps))
        exp_disj_ns = inward_floor_ns(Fraction(2 * blk) * NS_PER_SECOND_INT / Fraction(hbm_r_bps))
        exp_rw_ns = inward_floor_ns(
            (Fraction(blk) / Fraction(hbm_r_bps) + Fraction(alpha) * Fraction(blk) / Fraction(hbm_w_bps))
            * NS_PER_SECOND_INT
        )
        assert b_bsame.step_l_star_ns == exp_same_ns == lg_bsame == lc_bsame
        assert b_bdisj.step_l_star_ns == exp_disj_ns == lg_bdisj == lc_bdisj
        assert b_brw.step_l_star_ns == exp_rw_ns == lg_brw == lc_brw
        assert 0 < exp_same_ns < exp_disj_ns


def test_engram_h2d_and_kv_scatter_pre_lowering_chain_with_inward_rounding_zero_clamp() -> None:
    """Lock L_global_pre_lowering <= L_current <= predicted_wall (inward rounding, zero clamp) for Engram H2D and KV scatter."""
    from types import SimpleNamespace

    from mindie_agent.sim.catalog.ops import comm_op, vector_op
    from mindie_agent.sim.prediction.collectives.protocol import submit_lowered_collective
    from mindie_agent.sim.prediction.engine import Engine, Resource
    from mindie_agent.sim.prediction.offload.policy import resolve_sku_host_dma_rates
    from mindie_agent.sim.prediction.program.binding import RecipeContext
    from mindie_agent.sim.prediction.program.recipes import HostStaging
    from mindie_agent.sim.primitives.loader import load_primitives
    from mindie_agent.sim.rewrite import dual_cert as dc
    from mindie_agent.sim.schema.subgraphs import SemanticRegion

    # 1. Engram H2D executed live via HostStaging on Engine (service rate vs 64 GB/s physical ceiling).
    case_a3 = parse_case(api.compose_case(
        "qwen3-32b", DUAL_DIE_SKU,
        options={"layers": 1, "tp": 1, "dp": 1, "ep": 1, "pp": 1, "num_devices": 1},
    ))
    pt_a3 = load_primitives(DUAL_DIE_SKU)
    hr = resolve_sku_host_dma_rates(case_a3.machine)
    h2d_svc_bps = float(hr["h2d_service_bps"])
    h2d_phys_bps = float(hr["h2d_physical_ceiling_bps"])
    host_mem_bps = float(hr["host_memory_bps"])
    host_vec_ops = float(hr["host_vector_ops_per_s"])

    engram_spec = OpSpec(
        op_id="s0.l0.engram_host_t0", family="engram_rh2d",
        recipe="engram_cpu_decode_pinned_staging_h2d",
        stage=0, layer=0, requests=("r0",), phase="decode", dtype="bf16",
        local_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
        semantic_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
        padded_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
        launch_shape=(int(ENGRAM_LOOKUP_COUNT), ENGRAM_WIDTH),
        metadata=(("resource_work", {
            "host_memory": float(HOST_H2D_TEST_PAYLOAD_BYTES),
            "host_vector": ENGRAM_LOOKUP_COUNT,
            "h2d": float(HOST_H2D_TEST_PAYLOAD_BYTES),
        }),),
    )
    res_names = {"host_memory": "host_mem@r0", "host_vector": "host_vec@r0", "h2d": "h2d@r0"}
    eng = Engine((
        Resource("host_mem@r0", host_mem_bps / US_PER_MS, "bytes", "fifo"),
        Resource("host_vec@r0", host_vec_ops / US_PER_MS, "ops", "fifo"),
        Resource("h2d@r0", h2d_svc_bps / US_PER_MS, "bytes", "fifo"),
    ))
    prog = HostStaging().lower(RecipeContext(
        op=engram_spec,
        resource_names=res_names,
        work={
            "host_mem@r0": float(HOST_H2D_TEST_PAYLOAD_BYTES),
            "host_vec@r0": ENGRAM_LOOKUP_COUNT,
            "h2d@r0": float(HOST_H2D_TEST_PAYLOAD_BYTES),
        },
        rates={
            "host_mem@r0": host_mem_bps / US_PER_MS,
            "host_vec@r0": host_vec_ops / US_PER_MS,
            "h2d@r0": h2d_svc_bps / US_PER_MS,
        },
        core_count=1,
    ))
    ready = eng.submit("engram_ready", latency=0.0)
    prog.start(eng, "engram_live", ready)
    eng.advance()
    predicted_engram_ns = int(round(eng.now * NS_PER_MS))

    anchor_vec = vector_op(
        op_id="s0.l0.post_norm", deps=("s0.l0.engram_host_t0",), stage=0, layer=0,
        requests=("r0",), elements=int(ENGRAM_LOOKUP_COUNT * ENGRAM_WIDTH),
        ops_per_element=1.0, dtype="bf16", family="rmsnorm", phase="decode", recipe="rmsnorm",
    )
    # 1a. Semantic host-origin required (engram_cpu_offload=True): L_global == L_cur <= predicted_wall.
    case_host_req = replace(case_a3, runtime=replace(case_a3.runtime, engram_cpu_offload=True))
    scen_host_req = SimpleNamespace(
        case=case_host_req, machine=case_host_req.machine,
        atomic_ops=(SimpleNamespace(replica=0, ops=(engram_spec, anchor_vec)),),
        semantic_regions=(),
    )
    lg_req = dc.compute_global_compulsory_lower_bound_ns(scen_host_req, primitive_table=pt_a3)
    cp_req, cd_req, _ = dc.build_dual_inputs_from_scenario(scen_host_req, primitive_table=pt_a3)
    lc_req = dc.solve_dual_lower_bound(cp_req, cd_req)[0].l_star_lean_ns
    expected_h2d_cut_ns = inward_floor_ns(Fraction(HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(h2d_phys_bps))
    assert lg_req == expected_h2d_cut_ns == lc_req
    assert 0 < lg_req <= lc_req <= predicted_engram_ns

    # 1b. Optional host offload (engram_cpu_offload=False): pre-lowering omits H2D -> L_global < L_cur <= predicted_wall.
    case_host_opt = replace(case_a3, runtime=replace(case_a3.runtime, engram_cpu_offload=False))
    scen_host_opt = SimpleNamespace(
        case=case_host_opt, machine=case_host_opt.machine,
        atomic_ops=(SimpleNamespace(replica=0, ops=(engram_spec, anchor_vec)),),
        semantic_regions=(),
    )
    lg_opt = dc.compute_global_compulsory_lower_bound_ns(scen_host_opt, primitive_table=pt_a3)
    cp_opt, cd_opt, _ = dc.build_dual_inputs_from_scenario(scen_host_opt, primitive_table=pt_a3)
    lc_opt = dc.solve_dual_lower_bound(cp_opt, cd_opt)[0].l_star_lean_ns
    assert lc_opt == expected_h2d_cut_ns
    assert 0 < lg_opt < lc_opt <= predicted_engram_ns

    # 2. KV scatter (multi-path route cut B7) on 4-die per_pair mesh (GEN5_DT_SKU):
    # Direct pair 0->1 has 2-hop relay alternatives (0->2->1, 0->3->1), so L_global uses full 3-peer die cut
    # while L_cur binds the lowered single-pair 56 GB/s cut, and live Engine predicted_wall >= L_cur.
    case_a5 = parse_case(api.compose_case(
        "qwen3-32b", GEN5_DT_SKU,
        options={"layers": 1, "tp": HOST_H2D_FOUR_DIES, "dp": 1, "ep": 1, "pp": 1, "num_devices": HOST_H2D_FOUR_DIES},
    ))
    pt_a5 = load_primitives(GEN5_DT_SKU)
    par4 = ParallelSpec(tp=HOST_H2D_FOUR_DIES, dp=1, ep=1, pp=1)
    topo_a5 = Topology(case_a5.machine, par4)
    kv_act = ReshardAction(
        kind="alltoallv", axis="tp", group_width=HOST_H2D_FOUR_DIES,
        directional_bytes_per_rank=KV_SCATTER_PAYLOAD_BYTES,
        irreducible=True, reason="kv_cache_scatter",
        op_id="s0.l0.kv_scatter", group_ranks=(0, 1, 2, 3),
        directed_peer_bytes=((0, 1, KV_SCATTER_PAYLOAD_BYTES),),
    )
    kv_op = comm_op(
        op_id="s0.l0.kv_scatter", deps=(), stage=0, layer=0, requests=("r0",),
        family="alltoallv", phase="decode", recipe="kv_scatter",
        link_bytes=float(KV_SCATTER_PAYLOAD_BYTES), shape=(0,),
        metadata=(("group_axis", "tp"), ("comm_group_size", HOST_H2D_FOUR_DIES)),
    )
    kv_reg = SemanticRegion(
        "reg_kv", "softmax_attention", "attention", "target", 0, 0,
        ("s0.l0.kv_scatter",), (), ("s0.l0.kv_scatter",),
        irreducible_reshards=(kv_act,),
    )
    scen_kv = SimpleNamespace(
        case=case_a5, machine=case_a5.machine,
        atomic_ops=(SimpleNamespace(replica=0, ops=(kv_op,)),),
        semantic_regions=(kv_reg,),
    )
    lg_kv = dc.compute_global_compulsory_lower_bound_ns(scen_kv, primitive_table=pt_a5)
    cp_kv, cd_kv, _ = dc.build_dual_inputs_from_scenario(scen_kv, primitive_table=pt_a5)
    lc_kv = dc.solve_dual_lower_bound(cp_kv, cd_kv)[0].l_star_lean_ns

    # Execute live LoweredCollective on Engine for exact predicted_wall_ns (zero clamping).
    kv_matrix = (
        (0, KV_SCATTER_PAYLOAD_BYTES, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    )
    lowered_kv = lower_collective(
        "alltoallv", (0, 1, 2, 3), topo_a5, float(KV_SCATTER_PAYLOAD_BYTES),
        dtype="bf16", peer_matrix=kv_matrix,
    )
    eng_kv = Engine(topo_a5.resources())
    ready_kv = {rk: eng_kv.submit(f"kv_ready:r{rk}", latency=0.0) for rk in (0, 1, 2, 3)}
    submit_lowered_collective(eng_kv, "kv_scatter_live", lowered_kv, ready_kv)
    eng_kv.advance()
    pred_kv_ns = int(round(eng_kv.now * NS_PER_MS))

    ub_link = next(lnk for lnk in case_a5.machine.links if lnk.semantics == "per_pair")
    pair_bps = Fraction(ub_link.effective_peak_capacity_bytes_per_ms) * int(US_PER_MS)
    exp_lg_kv_ns = inward_floor_ns(Fraction(KV_SCATTER_PAYLOAD_BYTES) * NS_PER_SECOND_INT / (pair_bps * (HOST_H2D_FOUR_DIES - 1)))
    exp_lc_kv_ns = inward_floor_ns(Fraction(KV_SCATTER_PAYLOAD_BYTES) * NS_PER_SECOND_INT / pair_bps)
    assert lg_kv == exp_lg_kv_ns
    assert lc_kv == exp_lc_kv_ns
    assert 0 < lg_kv < lc_kv <= pred_kv_ns

    # 3. Dual-package KV scatter (0->2 across packages on DUAL_DIE_SKU with SIO + HCCS_SW):
    # Pre-lowering admits unavoidable 2-die package cut (2 * HCCS_SW) rather than single-die port cut.
    case_a3_4 = parse_case(api.compose_case(
        "qwen3-32b", DUAL_DIE_SKU,
        options={"layers": 1, "tp": HOST_H2D_FOUR_DIES, "dp": 1, "ep": 1, "pp": 1, "num_devices": HOST_H2D_FOUR_DIES},
    ))
    topo_a3_4 = Topology(case_a3_4.machine, par4)
    kv_xpkg_act = ReshardAction(
        kind="alltoallv", axis="tp", group_width=HOST_H2D_FOUR_DIES,
        directional_bytes_per_rank=KV_SCATTER_PAYLOAD_BYTES,
        irreducible=True, reason="kv_cache_scatter_xpkg",
        op_id="s0.l0.kv_scatter_xpkg", group_ranks=(0, 1, 2, 3),
        directed_peer_bytes=((0, 2, KV_SCATTER_PAYLOAD_BYTES),),
    )
    kv_xpkg_op = comm_op(
        op_id="s0.l0.kv_scatter_xpkg", deps=(), stage=0, layer=0, requests=("r0",),
        family="alltoallv", phase="decode", recipe="kv_scatter",
        link_bytes=float(KV_SCATTER_PAYLOAD_BYTES), shape=(0,),
        metadata=(("group_axis", "tp"), ("comm_group_size", HOST_H2D_FOUR_DIES)),
    )
    kv_xpkg_reg = SemanticRegion(
        "reg_kv_xpkg", "softmax_attention", "attention", "target", 0, 0,
        ("s0.l0.kv_scatter_xpkg",), (), ("s0.l0.kv_scatter_xpkg",),
        irreducible_reshards=(kv_xpkg_act,),
    )
    scen_kv_a3 = SimpleNamespace(
        case=case_a3_4, machine=case_a3_4.machine,
        atomic_ops=(SimpleNamespace(replica=0, ops=(kv_xpkg_op,)),),
        semantic_regions=(kv_xpkg_reg,),
    )
    lg_a3 = dc.compute_global_compulsory_lower_bound_ns(scen_kv_a3, primitive_table=pt_a3)
    cp_a3, cd_a3, _ = dc.build_dual_inputs_from_scenario(scen_kv_a3, primitive_table=pt_a3)
    lc_a3 = dc.solve_dual_lower_bound(cp_a3, cd_a3)[0].l_star_lean_ns
    xpkg_matrix = (
        (0, 0, KV_SCATTER_PAYLOAD_BYTES, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    )
    lowered_a3 = lower_collective(
        "alltoallv", (0, 1, 2, 3), topo_a3_4, float(KV_SCATTER_PAYLOAD_BYTES),
        dtype="bf16", peer_matrix=xpkg_matrix,
    )
    eng_a3 = Engine(topo_a3_4.resources())
    ready_a3 = {rk: eng_a3.submit(f"kv_a3_ready:r{rk}", latency=0.0) for rk in (0, 1, 2, 3)}
    submit_lowered_collective(eng_a3, "kv_scatter_a3_live", lowered_a3, ready_a3)
    eng_a3.advance()
    pred_a3_ns = int(round(eng_a3.now * NS_PER_MS))
    assert 0 < lg_a3 < lc_a3 <= pred_a3_ns
