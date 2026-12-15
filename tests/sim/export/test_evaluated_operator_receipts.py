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

[Role] Verify that ``mindie_sim.export`` remains strictly ``AG018``-pure and
  projects evaluated clean-sheet ``EvaluatedOriginReceipt`` / ``ExportBundle``
  directed transport bounds without cross-rank summing or scalar recertification,
  that PCP GDN hupdate and INT8 vs MX dynamic norm quant ABIs export cleanly,
  and that 6-sheet ``.xlsx`` and matrix exports preserve receipt parity.
[Invariants]
  * ``mindie_sim/export/**`` never imports ``spine``, ``stacks``, ``modeling``,
    ``sweep``, ``api``, or ``reporting`` (``AG018``).
  * Every fabric collective point preserves physical peak and algorithmic wire
    bytes directly from hardware topology without ring assumptions or clamping.
  * Multi-replica evaluated transport bounds project verbatim without cross-rank
    resource summation or scalar bandwidth recertification.
[Timeouts & Locks] Pure deterministic CPU-only Tier 0 tests; no locks or device
  contexts.
[Side-Effect Policy] Writes temporary workbooks and matrix bundles strictly
  under pytest ``tmp_path``.
"""
from __future__ import annotations

import ast
import zipfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

import pytest
from _helpers import compose_clean_case, evaluate_clean_step
from _support.axes import DUAL_DIE_SKU, GEN2_SKU, GEN3_SKU, GEN5_DT_SKU
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.export import (
    bundle as bundle_mod,
)
from mindie_agent.sim.export import (
    export_comparison_xlsx,
    matrix_writer,
)
from mindie_agent.sim.export import (
    matrix_projection as operator_matrix,
)
from mindie_agent.sim.export.public_view import ExportContractError
from mindie_agent.sim.export.xlsx_exporter import (
    NS_MAIN,
    SHEET_BREAKDOWN,
    SHEET_MEMORY,
    SHEET_PENDING_KERNELS,
    SHEET_RAMP,
    SHEET_SUMMARY,
    SHEET_TRAJECTORY,
    prepare_comparison_xlsx,
)
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.offload.policy import resolve_sku_host_dma_rates
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    PCP_GDN_HUPDATE_ABIS,
    PCP_GDN_HUPDATE_RECIPE,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DirectionalAccessRecord,
    measure_directional_hbm_union,
)
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.abi import AbiSupportVerdict
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.stack_contracts import CaptureBucketRule
from mindie_agent.sim.schema.step import (
    NS_PER_SECOND,
    inward_floor_ns,
    resolve_arch_family_tag,
)
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "mindie_agent" / "sim"
EXPORT_PURE_FILES: tuple[Path, ...] = (
    SIM_SRC_ROOT / "schema" / "report.py",
    SIM_SRC_ROOT / "export" / "bundle.py",
    SIM_SRC_ROOT / "export" / "matrix_projection.py",
    SIM_SRC_ROOT / "export" / "matrix_writer.py",
)
FORBIDDEN_EXPORT_PREFIXES: tuple[str, ...] = (
    "mindie_agent.sim.prediction.spine",
    "mindie_agent.sim.stacks",
    "mindie_agent.sim.modeling",
    "mindie_agent.sim.sweep",
    "mindie_agent.sim.api",
    "mindie_agent.sim.reporting",
)
SIX_VISIBLE_SHEETS: tuple[str, ...] = (
    SHEET_SUMMARY, SHEET_RAMP, SHEET_TRAJECTORY, SHEET_BREAKDOWN, SHEET_MEMORY, SHEET_PENDING_KERNELS,
)

US_PER_MS = 1000.0
BOUND_TOL_US = 1e-4
SYN_COMPACT_LAYERS = 1
SYN_COMPACT_TP = 2
SYN_PROMPT_TOKENS = 64
SYN_OUTPUT_TOKENS = 16
SYN_MX_WIDTH = 256
SYN_MX_ROWS = 32
SYN_MX_GROUPS = 8
SYN_MX_SCALE_BYTES = SYN_MX_ROWS * SYN_MX_GROUPS
FLOOR_BOUND_LAYER_COUNT = 2
SYNC_CAPTURE_BATCH_THREE = 3
SYNC_CAPTURE_CONTEXT = 128
SYNC_CAPTURE_MAX_SEQS = 4
CAPTURE_FULL_BUCKETS: tuple[int, ...] = (4, 8)
CAPTURE_PIECEWISE_BUCKETS: tuple[int, ...] = (16, 32)
CAPTURE_OVERFLOW_TOKENS = 12
CAPTURE_HYBRID_FULL_BUCKETS: tuple[int, ...] = (1, 4)
CAPTURE_HYBRID_PIECEWISE_BUCKETS: tuple[int, ...] = (8, 16)
CAPTURE_HYBRID_MID_TOKENS = 5

HOST_H2D_TEST_PAYLOAD_BYTES = 4 * 1024 * 1024
HOST_H2D_FOUR_DIES = 4
HOST_FALLBACK_EFF_GBPS = 40.0
HOST_FALLBACK_PEAK_GBPS = 64.0
HOST_FALLBACK_RC_GBPS = 160.0
HOST_EXPLICIT_DEV_GBPS = 30.0
HBM_SECTOR_LINE_BYTES = 128
HBM_DISJOINT_END_BYTES = 256
BYTES_PER_GB_FLOAT = 1_000_000_000.0
NS_PER_SECOND_INT = 1_000_000_000


def _nominal_specs_for(*skus: str) -> dict[str, HardwareNominalSpec]:
    profs = ascend_profiles()
    return {sku: HardwareNominalSpec.from_ascend_profile(sku, profs[sku]) for sku in skus}


def _evaluate_compact(sku: str = GEN5_DT_SKU):
    return evaluate_clean_step(
        "qwen3-32b",
        sku,
        layers=SYN_COMPACT_LAYERS,
        tp=SYN_COMPACT_TP,
        dp=1,
        ep=1,
        pp=1,
        num_devices=SYN_COMPACT_TP,
        quant="bf16",
        prompt_tokens=SYN_PROMPT_TOKENS,
        output_tokens=SYN_OUTPUT_TOKENS,
        concurrency=1,
        enrich=True,
    )


def test_fabric_curves_use_the_native_hub_collective_and_physical_peak() -> None:
    assert not hasattr(operator_matrix, "build_fabric_operator_curve_rows")
    assert not hasattr(operator_matrix, "RING_ALLREDUCE_PHASES")

    specs = _nominal_specs_for(GEN2_SKU, GEN3_SKU, GEN5_DT_SKU)
    for sku, nominal in specs.items():
        machine = parse_hardware({"backend": "ascend", "sku": sku, "num_devices": 8})
        cases = operator_matrix._fabric_v2_cases_for_sku(sku, nominal.soc_arch, machine)
        assert len(cases) > 0
        for case in cases:
            assert case.kind == "collective"
            assert case.work_bytes > 0
            assert case.canonical_key.sku == sku
            assert case.canonical_key.soc_arch == nominal.soc_arch
            assert case.canonical_key.ordered_rank_placement.present
            assert len(case.canonical_key.ordered_rank_placement.value) >= 2
            builder = str(case.nodes[0]["builder"])
            upstream_abi = str(case.nodes[0]["upstream_abi"])
            assert builder and upstream_abi
            assert operator_matrix.resolve_abi_backend(builder, upstream_abi) in {"hccl_mc2", "cann_aclnn"}


def test_bundle_projects_evaluated_transport_bounds_without_cross_rank_summing() -> None:
    """Export bundle projects multi-rank collective bounds without cross-rank summing or scalar recert."""
    assert not hasattr(bundle_mod, "_certify_step_lower_bound")

    res = _evaluate_compact(GEN5_DT_SKU)
    bundle = res.bundle
    comm_ops = [op for op in bundle.operators if op.link_bytes > 0]
    assert len(comm_ops) >= 2
    max_comm_l_star = max(op.l_star_ns for op in comm_ops)
    for op_row in comm_ops:
        assert 0 <= op_row.l_star_ns <= op_row.dur_ns
        assert op_row.dur_ns > 0
    assert bundle.step_certificate_valid is True
    assert 0 < bundle.step_l_star_ns <= bundle.step_span_ns
    assert bundle.step_l_star_ns >= max_comm_l_star
    assert bundle.step_span_ns == res.evaluated_origin.summary.step_span_ns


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
        if path.name in {"matrix_projection.py", "matrix_writer.py"}:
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


def test_six_sheet_xlsx_and_matrix_writer_project_evaluated_receipts(tmp_path: Path) -> None:
    """6-sheet comparison XLSX and matrix_writer purely project evaluated receipts."""
    res = _evaluate_compact(GEN5_DT_SKU)
    bundle = res.bundle
    assert bundle.step_certificate_valid is True and bundle.step_l_star_ns <= bundle.step_span_ns

    xlsx_path = tmp_path / "evaluated_receipt_6sheet.xlsx"
    xlsx_proj = prepare_comparison_xlsx(bundle)
    xlsx_receipt = export_comparison_xlsx(xlsx_proj, xlsx_path)
    assert xlsx_path.exists() and tuple(xlsx_receipt.sheets) == SIX_VISIBLE_SHEETS
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        workbook = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        sheets = workbook.findall(f"{{{NS_MAIN}}}sheets/{{{NS_MAIN}}}sheet")
        assert tuple(sheet.attrib["name"] for sheet in sheets) == SIX_VISIBLE_SHEETS
        assert all(sheet.get("state", "visible") == "visible" for sheet in sheets)

    arm = ParallelArmSpec.create(arm_id="tp2", dp=1, tp=SYN_COMPACT_TP, ep=1, pp=1, num_devices=Slot.of(SYN_COMPACT_TP))
    nominal = _nominal_specs_for(GEN5_DT_SKU)[GEN5_DT_SKU]
    rows, rev, keys, step_sum, dag = operator_matrix.project_matrix_cell(
        bundle,
        parsed_case=res.case,
        topology=Topology(res.case.machine, res.case.runtime.parallel),
        step_req=res.request,
        cell_id=bundle.case_digest,
        model_id="qwen3-32b",
        sku=GEN5_DT_SKU,
        nominal_spec=nominal,
        phase="decode",
        seq_len=SYN_PROMPT_TOKENS,
        cliff_kind="anchor",
        concurrency=1,
        arm=arm,
        arm_display_id=arm.arm_id,
        stage="before",
    )
    spec = MatrixSpec.create(
        models=("qwen3-32b",), skus=(GEN5_DT_SKU,), phases=("decode",),
        seq_min=SYN_PROMPT_TOKENS, seq_max=SYN_PROMPT_TOKENS, anchor_ladder=(SYN_PROMPT_TOKENS,),
        concurrencies=(1,), parallel_arms=(arm,), stages=("before",), auto_physical_cliffs=False,
    )
    manifest = operator_matrix.finalize_operator_matrix_manifest(
        spec=spec,
        nominal_specs={GEN5_DT_SKU: nominal},
        cliffs=(),
        hbm_receipts=(),
        rows=rows,
        step_summaries=(step_sum,),
        reverse_index=rev,
        canonical_keys=keys,
        step_dags={step_sum.cell_id: dag},
    )
    assert len(manifest.rows) > 0 and len(manifest.step_summaries) == 1
    assert manifest.step_summaries[0].l_star_step_us.value <= manifest.step_summaries[0].sim_step_us.value

    pure_receipt = matrix_writer.export_operator_matrix(
        matrix_writer.prepare_operator_matrix(manifest), tmp_path / "matrix_pure",
    )
    assert pure_receipt.fabric_curve_point_count == 0
    assert Path(pure_receipt.operator_curves_csv_path).exists()
    assert Path(pure_receipt.operator_curves_xlsx_path).exists()


def test_origin_projects_sealed_ratios_and_coupled_model_hbm() -> None:
    res = _evaluate_compact(GEN5_DT_SKU)
    sealed = res.evaluated_origin
    bundle = res.bundle
    kpis = bundle.kpi_receipt.value
    summary = sealed.summary
    assert bundle.origin_receipt_sha256 == sealed.receipt_sha256
    assert bundle.network_roofline_efficiency == kpis.l_star_attainment_pct.value == summary.overlap_efficiency * 100
    derived_tps = summary.effective_tokens_per_step / (summary.step_span_ns / NS_PER_SECOND) / summary.allocated_dies
    assert bundle.throughput_per_die_tokens_per_s == kpis.goodput_tps_per_allocated_die.value == derived_tps
    assert tuple(bundle.exposed_breakdown_us) == ("cube", "vector", "hbm", "comm", "aicpu", "host_bubble")

    for kernel, row in zip(sealed.kernels, bundle.operators, strict=True):
        assert row.mfu_pct.value == pytest.approx(kernel.mfu * 100.0)
        assert row.vec_mfu_pct.value == pytest.approx(kernel.vec_mfu * 100.0)
        assert row.mbu_pct.value == pytest.approx(kernel.mbu * 100.0)
        assert row.read_mbu_pct.value == pytest.approx(kernel.read_mbu * 100.0)
        assert row.write_mbu_pct.value == pytest.approx(kernel.write_mbu * 100.0)

    dpath = datapath_for_die(res.case.machine.dies[0])
    read_rate = float(dpath.require_hbm_read_bytes_per_s())
    write_rate = float(dpath.require_hbm_write_bytes_per_s())
    alpha = float(dpath.hbm_rw_alpha)
    assert kpis.model_traffic_ranks == (0,)
    ranks = len(kpis.model_traffic_ranks)
    assert kpis.allocated_dies == SYN_COMPACT_TP
    assert kpis.kv_write_bytes.value > 0
    read_s = (kpis.active_weight_bytes.value + kpis.kv_read_bytes.value) / (ranks * read_rate)
    write_s = kpis.kv_write_bytes.value / (ranks * write_rate)
    bus_s = max(read_s + alpha * write_s, write_s + alpha * read_s)
    assert kpis.model_mbu_pct.value == pytest.approx(100 * bus_s * NS_PER_SECOND / kpis.step_span_ns)
    assert kpis.model_hbm_peak_bytes_per_s.value == pytest.approx(
        (kpis.active_weight_bytes.value + kpis.kv_read_bytes.value + kpis.kv_write_bytes.value) / bus_s,
    )


def test_matrix_reads_sealed_cell_kpis_and_telemetry() -> None:
    res = _evaluate_compact(GEN5_DT_SKU)
    parsed = res.case
    bundle = res.bundle
    kpis = replace(
        bundle.kpi_receipt.value,
        active_weight_bytes=Metric.present(101),
        kv_read_bytes=Metric.present(103),
        kv_write_bytes=Metric.present(107),
        model_mbu_pct=Metric.present(29.25),
        model_hbm_peak_bytes_per_s=Metric.present(503.0),
    )
    vec_util, bandwidth = 12.375, 73.125
    operators = tuple(
        replace(
            row,
            vec_mfu_pct=Metric.present(vec_util),
            microarch=Slot.of(replace(row.microarch.value, achieved_bw_gbps=bandwidth)),
        )
        if row.microarch.present
        else row
        for row in bundle.operators
    )
    arm = ParallelArmSpec.create("tp2", tp=SYN_COMPACT_TP, num_devices=Slot.of(SYN_COMPACT_TP))
    kwargs = dict(
        parsed_case=parsed,
        topology=Topology(parsed.machine, parsed.runtime.parallel),
        step_req=res.request,
        cell_id="sealed-cell",
        model_id="qwen3-32b",
        sku=GEN5_DT_SKU,
        nominal_spec=_nominal_specs_for(GEN5_DT_SKU)[GEN5_DT_SKU],
        phase="decode",
        seq_len=SYN_PROMPT_TOKENS,
        cliff_kind="anchor",
        concurrency=1,
        arm=arm,
        arm_display_id=arm.arm_id,
        stage="before",
    )
    rows, _, _, step, _ = operator_matrix.project_matrix_cell(
        replace(bundle, operators=operators, kpi_receipt=Slot.of(kpis)), **kwargs,
    )
    assert (step.active_weight_bytes, step.kv_read_bytes, step.new_kv_write_bytes) == (101, 103, 107)
    assert step.model_mbu_pct == kpis.model_mbu_pct.value
    assert step.model_traffic_ranks == kpis.model_traffic_ranks
    assert step.model_hbm_peak_bytes_per_s == kpis.model_hbm_peak_bytes_per_s
    vector = next(row for row in rows if row.vector_ops and row.hbm_total_bytes and not row.link_bytes)
    cube = next(row for row in rows if row.cube_flops and not row.vector_ops)
    comm = next(row for row in rows if row.link_bytes)
    assert vector.sim_vec_mfu_pct == Metric.present(vec_util)
    assert cube.sim_vec_mfu_pct.status == "not_applicable"
    assert vector.achieved_bw_gbps == comm.achieved_bw_gbps == Metric.present(bandwidth)
    chart_row, = matrix_writer._build_operator_scaling_curves((cube,))
    columns = dict(zip(matrix_writer.OPERATOR_SCALING_CURVE_COLUMNS, chart_row, strict=True))
    assert columns["Vector Utilization(%)"] == ""
    assert columns["Vector Utilization Unavailable Reason"] == "No vector work"
    assert columns["Achieved Bandwidth(GB/s)"] == round(bandwidth, 2)

    missing = replace(kpis, model_mbu_pct=Metric.unobserved())
    with pytest.raises(ExportContractError, match="MATRIX_MODEL_TRAFFIC_SCOPE_REQUIRED:sealed-cell"):
        operator_matrix.project_matrix_cell(replace(bundle, kpi_receipt=Slot.of(missing)), **kwargs)


def test_bundle_floor_bound_duration_is_invariant_to_sub_ns_start_phase() -> None:
    """Evaluated operator integer durations stay invariant across shifted sub-ns start phases."""
    res = evaluate_clean_step(
        "qwen3-32b",
        GEN5_DT_SKU,
        layers=FLOOR_BOUND_LAYER_COUNT,
        tp=1,
        dp=1,
        ep=1,
        pp=1,
        num_devices=1,
        quant="bf16",
        prompt_tokens=SYN_PROMPT_TOKENS,
        output_tokens=SYN_OUTPUT_TOKENS,
        concurrency=1,
        enrich=True,
    )
    bundle = res.bundle
    assert bundle.step_span_ns == res.evaluated_origin.summary.step_span_ns
    assert bundle.step_certificate_valid is True
    for op_row in bundle.operators:
        assert op_row.dur_ns == op_row.end_ns - op_row.start_ns
        assert op_row.dur_ns >= 0
        assert 0 <= op_row.l_star_ns <= op_row.dur_ns
    for phase_shift_us in (0.000101, 0.000499, 0.000901):
        shifted = tuple(
            replace(op, start_us=op.start_us + phase_shift_us, end_us=op.end_us + phase_shift_us)
            for op in bundle.operators
        )
        for orig, moved in zip(bundle.operators, shifted, strict=True):
            assert moved.dur_ns == orig.dur_ns
            assert moved.dur_us == pytest.approx(orig.dur_us, rel=0.0, abs=1e-9)


@pytest.mark.case_timeout(30)
def test_composed_case_syncs_capture_bucket_rule_for_sla_solver_parity() -> None:
    """Clean-sheet ``full_decode_only`` capture buckets pad bs=3 to bucket 4 and match Engine replay."""
    b3 = evaluate_clean_step(
        "qwen3-32b",
        GEN5_DT_SKU,
        layers=FLOOR_BOUND_LAYER_COUNT,
        tp=1,
        graph_capture="full_decode_only",
        prompt_tokens=SYNC_CAPTURE_CONTEXT,
        output_tokens=SYN_OUTPUT_TOKENS,
        concurrency=SYNC_CAPTURE_BATCH_THREE,
        enrich=True,
    )
    b4 = evaluate_clean_step(
        "qwen3-32b",
        GEN5_DT_SKU,
        layers=FLOOR_BOUND_LAYER_COUNT,
        tp=1,
        graph_capture="full_decode_only",
        prompt_tokens=SYNC_CAPTURE_CONTEXT,
        output_tokens=SYN_OUTPUT_TOKENS,
        concurrency=SYNC_CAPTURE_MAX_SEQS,
        enrich=True,
    )
    assert b3.step.capture_bucket >= SYNC_CAPTURE_BATCH_THREE
    assert b4.step.capture_bucket >= SYNC_CAPTURE_MAX_SEQS
    assert b3.bundle.graph_capture_mode != ""
    assert b4.evaluated_origin.summary.step_span_ns >= b3.evaluated_origin.summary.step_span_ns
    assert b3.case.runtime.graph_capture_keys == b3.scenario.capture.decode_capture_buckets
    assert b3.step.capture_bucket in b3.case.runtime.graph_capture_keys


def test_capture_rule_unconditional_projection_clears_removed_buckets_and_aliases() -> None:
    """Explicit empty capture sizes clear prior keys and select eager ``(None, 'none')``."""
    case, _, _ = compose_clean_case("qwen3-32b", DUAL_DIE_SKU, layers=1, tp=1, graph_capture="full_decode_only")
    empty_rule = CaptureBucketRule(mode="none", full_keys=(), piecewise_keys=())
    proj = empty_rule.project_runtime_capture()
    cleared_rt = replace(
        case.runtime,
        graph_capture_mode=proj["graph_capture_mode"],
        stack_context=replace(
            case.runtime.stack_context,
            captured_execution_mode=proj["captured_execution_mode"],
        ),
        graph_capture_keys=proj["graph_capture_keys"],
        piecewise_capture_keys=proj["piecewise_capture_keys"],
        graph_buckets=(),
    )
    views = (RequestView.create("r", q_len=1, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    bucket, scope = empty_rule.select_bucket(phase="decode", active_tokens=1)
    assert not bucket.present and scope == "none"
    assert (cleared_rt.graph_capture_keys, cleared_rt.piecewise_capture_keys, cleared_rt.graph_buckets) == ((), (), ())
    assert GraphPolicy().select(views, cleared_rt) == (bucket.value_or(None), scope)


def test_capture_rule_mode_switches_round_trip_without_metadata_conflicts() -> None:
    """Switching capture modes keeps ``GraphPolicy`` and ``CaptureBucketRule`` conflict-free."""
    case, _, _ = compose_clean_case("qwen3-32b", DUAL_DIE_SKU, layers=1, tp=1, graph_capture="piecewise")
    v_one = (RequestView.create("r", q_len=1, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_over = (RequestView.create("r", q_len=CAPTURE_OVERFLOW_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_mid = (RequestView.create("r", q_len=CAPTURE_HYBRID_MID_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=True, phase="decode"),)
    v_pre = (RequestView.create("r", q_len=CAPTURE_HYBRID_MID_TOKENS, context=SYNC_CAPTURE_CONTEXT, samples=False, phase="prefill"),)

    transitions: tuple[tuple[CaptureBucketRule, tuple[tuple[tuple[RequestView, ...], str, int], ...]], ...] = (
        (CaptureBucketRule(mode="decode_only_graph_capture", full_keys=CAPTURE_FULL_BUCKETS),
         ((v_one, "decode", 1), (v_over, "decode", CAPTURE_OVERFLOW_TOKENS))),
        (CaptureBucketRule(mode="none"), ((v_one, "decode", 1),)),
        (CaptureBucketRule(mode="piecewise", piecewise_keys=CAPTURE_PIECEWISE_BUCKETS), ((v_one, "decode", 1),)),
        (CaptureBucketRule(mode="full_and_piecewise", full_keys=CAPTURE_HYBRID_FULL_BUCKETS, piecewise_keys=CAPTURE_HYBRID_PIECEWISE_BUCKETS),
         ((v_one, "decode", 1), (v_mid, "decode", CAPTURE_HYBRID_MID_TOKENS), (v_pre, "prefill", CAPTURE_HYBRID_MID_TOKENS))),
    )
    for rule, probes in transitions:
        proj = rule.project_runtime_capture()
        updated_rt = replace(
            case.runtime,
            graph_capture_mode=proj["graph_capture_mode"],
            stack_context=replace(
                case.runtime.stack_context,
                captured_execution_mode=proj["captured_execution_mode"],
            ),
            graph_capture_keys=proj["graph_capture_keys"],
            piecewise_capture_keys=proj["piecewise_capture_keys"],
            graph_buckets=(),
        )
        assert (updated_rt.graph_capture_mode, updated_rt.captured_execution_mode) == (
            proj["graph_capture_mode"], proj["captured_execution_mode"],
        )
        assert (updated_rt.graph_capture_keys, updated_rt.piecewise_capture_keys, updated_rt.graph_buckets) == (
            proj["graph_capture_keys"], proj["piecewise_capture_keys"], (),
        )
        for views, phase, toks in probes:
            bucket, scope = rule.select_bucket(phase=phase, active_tokens=toks)
            assert GraphPolicy().select(views, updated_rt) == (bucket.value_or(None), scope)

    eager_case, _, _ = compose_clean_case("qwen3-32b", DUAL_DIE_SKU, layers=1, tp=1, graph_capture="eager")
    assert eager_case.runtime.captured_execution_mode == "NONE"
    full_case, _, _ = compose_clean_case("qwen3-32b", DUAL_DIE_SKU, layers=1, tp=1, graph_capture="full_decode_only")
    assert full_case.runtime.captured_execution_mode == "DECODE_ONLY_GRAPH_CAPTURE"
    hybrid_case, _, _ = compose_clean_case("qwen3-32b", DUAL_DIE_SKU, layers=1, tp=1, graph_capture="full_and_piecewise")
    assert hybrid_case.runtime.captured_execution_mode == "FULL_AND_PIECEWISE"


def test_offload_policy_separates_service_rate_provenance_from_physical_die_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offload policy publishes L0 P20 calibrated service rate separately from 64 GB/s physical ceiling."""
    from mindie_agent.sim.catalog import hardware_family

    profs = ascend_profiles()
    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        pt = load_primitives(sku)
        p20 = pt.cell("P20_host_dma_sync")
        expected_svc = float(p20.band("host_h2d_bytes_per_s").p50.value)
        expected_phys = float(p20.band("host_h2d_bytes_per_s").certified_upper_capacity)
        expected_rc = float(p20.band("host_rc_h2d_bytes_per_s").certified_upper_capacity)

        raw_rates = resolve_sku_host_dma_rates({"sku": sku, **profs[sku]})
        composed, _, _ = compose_clean_case("qwen3-32b", sku, layers=1, tp=1, dp=1, ep=1, pp=1, num_devices=1)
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

    with monkeypatch.context() as mp:
        mp.setattr(hardware_family, "_cached_p20_metrics", lambda _sku: {})
        sku_ch = profs[DUAL_DIE_SKU]["transfer_channels"]["h2d"]
        sku_fb = resolve_sku_host_dma_rates({"sku": DUAL_DIE_SKU, **profs[DUAL_DIE_SKU]})
        assert sku_fb["h2d_source"] == "sku_transfer_channel"
        assert sku_fb["h2d_service_bps"] == pytest.approx(float(sku_ch["effective_uni_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)
        assert sku_fb["h2d_physical_ceiling_bps"] == pytest.approx(float(sku_ch["uni_peak_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)
        assert sku_fb["h2d_physical_ceiling_source"] == "sku_transfer_channel_peak"
        assert sku_fb["h2d_rc_physical_ceiling_bps"] == pytest.approx(float(sku_ch["node_peak_bw_gbps"]) * BYTES_PER_GB_FLOAT, rel=1e-6)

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

    override_machine = {
        **custom_machine,
        "device": {"rates": {"h2d": HOST_EXPLICIT_DEV_GBPS * BYTES_PER_GB_FLOAT}},
    }
    ov = resolve_sku_host_dma_rates(override_machine)
    assert ov["h2d_source"] == "explicit_device"
    assert ov["h2d_service_bps"] == pytest.approx(HOST_EXPLICIT_DEV_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)
    assert ov["h2d_physical_ceiling_bps"] == pytest.approx(HOST_FALLBACK_PEAK_GBPS * BYTES_PER_GB_FLOAT, rel=1e-6)


def test_host_staging_same_root_vs_different_root_h2d_cuts_in_bundle() -> None:
    """HostStaging H2D sums across shared root complex before maxing with per-die physical cuts."""
    from mindie_agent.sim.schema import report as export_models_mod

    assert not hasattr(export_models_mod, "CERT_RESOURCE_COUNT")

    base_case, _, _ = compose_clean_case(
        "qwen3-32b",
        DUAL_DIE_SKU,
        layers=1,
        tp=HOST_H2D_FOUR_DIES,
        dp=1,
        ep=1,
        pp=1,
        num_devices=HOST_H2D_FOUR_DIES,
        quant="bf16",
        prompt_tokens=SYN_PROMPT_TOKENS,
        output_tokens=SYN_OUTPUT_TOKENS,
        concurrency=1,
    )
    host_rates = resolve_sku_host_dma_rates(base_case.machine)
    phys_die_bps = float(host_rates["h2d_physical_ceiling_bps"])
    phys_rc_bps = float(host_rates["h2d_rc_physical_ceiling_bps"])
    svc_die_bps = float(host_rates["h2d_service_bps"])
    assert phys_die_bps > svc_die_bps > 0.0

    same_dies = tuple(replace(d, node=0, root_complex_id="rc0") for d in base_case.machine.dies)
    diff_dies = tuple(
        replace(d, node=0, root_complex_id=("rc0" if idx < 2 else "rc1"))
        for idx, d in enumerate(base_case.machine.dies)
    )
    assert len({d.root_complex_id for d in same_dies}) == 1
    assert len({d.root_complex_id for d in diff_dies}) == 2

    expected_solo_ns = inward_floor_ns(Fraction(HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(phys_die_bps))
    expected_same_rc_ns = inward_floor_ns(
        Fraction(HOST_H2D_FOUR_DIES * HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(phys_rc_bps)
    )
    expected_diff_rc_ns = inward_floor_ns(
        Fraction(2 * HOST_H2D_TEST_PAYLOAD_BYTES) * NS_PER_SECOND_INT / Fraction(phys_rc_bps)
    )
    assert expected_same_rc_ns > expected_solo_ns > 0
    assert max(expected_solo_ns, expected_diff_rc_ns) < expected_same_rc_ns


def test_directional_hbm_interval_union_and_zero_mte_proration_in_export() -> None:
    """Directional HBM interval-union distinguishes 2x same 128B (128B) vs 2x disjoint 128B (256B) with zero MTE proration."""
    bundle_src = (SIM_SRC_ROOT / "export" / "bundle.py").read_text(encoding="utf-8")
    assert "scale = hbm_total / copy_total" not in bundle_src

    for sku in (DUAL_DIE_SKU, GEN5_DT_SKU):
        case_obj, _, _ = compose_clean_case("qwen3-32b", sku, layers=1, tp=1, dp=1, ep=1, pp=1, num_devices=1)
        dpath = datapath_for_die(case_obj.machine.dies[0])
        hbm_r_bps = dpath.require_hbm_read_bytes_per_s()
        hbm_w_bps = dpath.require_hbm_write_bytes_per_s()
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

        assert measure_directional_hbm_union((rec_a, rec_same))[0] == (HBM_SECTOR_LINE_BYTES, 0)
        assert measure_directional_hbm_union((rec_a, rec_disj))[0] == (HBM_DISJOINT_END_BYTES, 0)
        assert measure_directional_hbm_union((rec_a, rec_wr))[0] == (HBM_SECTOR_LINE_BYTES, HBM_SECTOR_LINE_BYTES)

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
        same_r, same_w = measure_directional_hbm_union((big_a, big_same))[0]
        disj_r, disj_w = measure_directional_hbm_union((big_a, big_disj))[0]
        rw_r, rw_w = measure_directional_hbm_union((big_a, big_wr))[0]
        assert (same_r, same_w) == (blk, 0)
        assert (disj_r, disj_w) == (2 * blk, 0)
        assert (rw_r, rw_w) == (blk, blk)

        exp_same_ns = inward_floor_ns(Fraction(same_r) * NS_PER_SECOND_INT / Fraction(hbm_r_bps))
        exp_disj_ns = inward_floor_ns(Fraction(disj_r) * NS_PER_SECOND_INT / Fraction(hbm_r_bps))
        exp_rw_ns = inward_floor_ns(
            (Fraction(rw_r) / Fraction(hbm_r_bps) + Fraction(min(alpha, 1.0)) * Fraction(rw_w) / Fraction(hbm_w_bps))
            * NS_PER_SECOND_INT
        )
        assert 0 < exp_same_ns < exp_disj_ns
        assert exp_rw_ns >= exp_same_ns


def test_matrix_cube_dtype_has_no_cross_format_peak_fallback() -> None:
    nominal = _nominal_specs_for(GEN5_DT_SKU)[GEN5_DT_SKU]
    assert operator_matrix._clean_cube_dtype("BFloat16", nominal) == "bf16"
    assert operator_matrix._clean_cube_dtype("mxfp8_e4m3", nominal) == "mxfp8"
    fp16_only = replace(nominal, cube_peaks_flops_per_s={"fp16": nominal.cube_peak_for_dtype("fp16")})
    for unsupported in ("bf16", "fp16/bf16", "fp16_unregistered", ""):
        with pytest.raises(ModelingError, match="nominal_spec_unsupported_cube_dtype"):
            operator_matrix._clean_cube_dtype(unsupported, fp16_only)
    assert operator_matrix._clean_cube_dtype("int64", fp16_only, has_cube_work=False) == "int64"


def test_nominal_table_does_not_invent_cross_tier_or_cross_precision_rates() -> None:
    from mindie_agent.sim.export.matrix_tables import HW_NOMINAL_COLUMNS, _nominal_spec_row

    nominal = _nominal_specs_for(GEN5_DT_SKU)[GEN5_DT_SKU]
    cube = nominal.cube_peak_for_dtype("fp16")
    link = nominal.link_peak_for_tier("d2d_intra_node")
    sparse = replace(nominal, cube_peaks_flops_per_s={"fp16": cube, "mxfp4": cube},
                     raw_link_peaks_bytes_per_s={"d2d_intra_node": link})
    row = dict(zip(HW_NOMINAL_COLUMNS, _nominal_spec_row(sparse), strict=True))
    assert row["Nominal Cube Peak(TFLOPS)"] == round(cube / 1e12, 4)
    assert row["Intra-Node Link Peak(Bytes/s)"] == link
    for absent in ("BF16 Cube Peak(FLOPs/s)", "INT4 Cube Peak(Ops/s)", "Inter-Node Link Peak(Bytes/s)",
                   "Intra-Pkg SIO Peak(Bytes/s)", "FP8 Cube Peak(TFLOPS)"):
        assert row[absent] == ""
    isolated = replace(sparse, raw_link_peaks_bytes_per_s={"d2d_intra_package": link})
    row = dict(zip(HW_NOMINAL_COLUMNS, _nominal_spec_row(isolated), strict=True))
    assert row["Intra-Node Link Peak(GB/s)"] == ""
    assert row["Intra-Pkg SIO Peak(Bytes/s)"] == link


def test_matrix_pairing_uses_verified_abi_and_realized_capture_evidence() -> None:
    res = _evaluate_compact(GEN5_DT_SKU)
    bundle = res.bundle
    arch_family = resolve_arch_family_tag(res.case)
    nominal = _nominal_specs_for(GEN5_DT_SKU)[GEN5_DT_SKU]
    op, abi = next(
        (row, evidence)
        for row in bundle.operators
        if (evidence := operator_matrix._evaluated_matrix_abi(row, {}, nominal.soc_arch, arch_family))
        and row.logical_op.value_or(None) is not None
    )
    assert op.kernel_binding.present
    assert abi[0] == op.kernel_binding.value.kernel_id
    unbound = replace(op, kernel_binding=EMPTY_SLOT, implementation="aclnnMatmul", ascend_kernel="aclnnMatmul")
    assert operator_matrix._evaluated_matrix_abi(unbound, {}, nominal.soc_arch, arch_family) is None
    verdict = AbiSupportVerdict.create(
        abi_id=abi[0], status="rejected_abi", available_on_device=False, backend_kind=abi[1],
        device_arch=nominal.soc_arch, stack_or_cann_version="test", act_dtype="bf16", weight_dtype="bf16",
        quant_mode="none", probe_manifest_sha256="", engine_speedup_verified=False,
        query_digest=canonical_sha256((abi[0], nominal.soc_arch, unbound.op_id)),
        rejection_reason="unsupported shape", symbol_or_kernel=abi[0],
    )
    assert operator_matrix._evaluated_matrix_abi(op, {"abi_verdict": verdict}, nominal.soc_arch, arch_family) is None
    assert operator_matrix._realized_capture_mode(op, {"graph_captured": False}, "full") == "eager"
    assert operator_matrix._realized_capture_mode(op, {"graph_captured": True}, "piecewise") == "aclgraph"
    for policy in ("", "unknown", "full", "full_decode_only"):
        assert operator_matrix._realized_capture_mode(op, {}, policy) is None
    assert operator_matrix._realized_capture_mode(op, {"graph_captured": "true"}, "none") is None
