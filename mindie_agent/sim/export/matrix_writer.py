# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-English outward multi-file operator matrix writer & hard sanitization gate.

[Role] Emit the structured outward-facing multi-file English deliverable package
  (``README.md``, ``manifest.json``, ``hardware_nominal_specs.csv``,
  ``summary/{Executive_Summary.xlsx,model_step_summary.csv}``,
  ``models/<model_id>/{Operator_Breakdown.xlsx,op_breakdown_matrix.csv,
  scaling_curves.csv}``, ``operators/{unique_kernel_catalog.csv,
  Operator_Scaling_Curves.xlsx,operator_scaling_curves.csv}``, and standalone
  interactive ``charts/scaling_explorer.html``) plus optional ``.tar.gz``
  packaging and strictly separated internal ``--emit-bench-plan`` outputs
  (never inside the outward bundle).
[Invariants]
  * Verbatim CANN ``msprof`` (``op_summary_*.csv``) English column headers on
    all operator tables; live Excel formulas in ``Op_Breakdown`` referencing
    ``Hardware_Nominal_Specs``; native OOXML line charts (``xl/charts/chart*.xml``)
    in ``Scaling_Curves``, ``Operator_Scaling_Charts``, and ``Operator_Charts``.
  * ``assert_zero_internal_jargon`` scans EVERY emitted file (including every XML
    entry inside every ``.xlsx`` ZIP) and fails closed if any internal token,
    private path/IP, or CJK character appears anywhere.
  * Atomic writes via temporary sibling files + ``os.replace``; ``TimeoutError``
    is never masked by ``OSError``.
[Timeouts & Locks] Bounded local filesystem serialization; no locks or device calls.
[Side-Effect Policy] Writes exclusively into caller-specified ``out_dir``,
  optional ``<out_dir>.tar.gz``, and optional separate ``emit_bench_plan_dir``.
"""
from __future__ import annotations

import csv
import io
import ipaddress
import json
import os
import re
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.ir.total_values import JsonObject
from mindie_agent.sim.schema.bench_matrix import (
    BYTES_PER_GB,
    BenchJson,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    MatrixCellDisposition,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    StepSummary,
    assert_no_outward_internal_tokens,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_object, plain_json_value
from mindie_agent.sim.schema.report import FabricOperatorCurvePoint, matrix_hbm_bytes

from .ooxml import (
    STYLE_ALERT_HIGH,
    STYLE_FLOAT2,
    STYLE_FLOAT3,
    STYLE_HEADER,
    STYLE_INT,
    STYLE_TEXT,
    ChartSeries,
    LineChartSpec,
    Workbook,
    WorkbookParts,
    Worksheet,
    column_letter,
)
from .xlsx_summary import phase_label

# ---------------------------------------------------------------------------
# Constants, Verbatim msprof Headers & Sanitization Patterns
# ---------------------------------------------------------------------------

OUTWARD_OP_COLUMNS: tuple[str, ...] = (
    "Model",
    "Hardware SKU",
    "Phase",
    "Sequence Length",
    "Schedule Cliff",
    "Batch Size",
    "Parallel Config",
    "Submodule",
    "Op Name",
    "OP Type",
    "Kernel Name",
    "Accelerator Core",
    "Block Num",
    "Mix Block Num",
    "Stream ID",
    "Input Shapes",
    "Input Data Types",
    "Input Formats",
    "Output Shapes",
    "Output Data Types",
    "Output Formats",
    "Analytical Formula",
    "Formula Parameters",
    "FLOPs",
    "HBM Read(Bytes)",
    "HBM Write(Bytes)",
    "HBM Total(Bytes)",
    "L2 Traffic(Bytes)",
    "UB Working Set(Bytes)",
    "Comm Volume(Bytes)",
    "Arithmetic Intensity(FLOPs/Byte)",
    "Invocation Count",
    "Theoretical Roofline(us)",
    "Predicted Task Duration(us)",
    "Predicted Exposed Step Time(us)",
    "Step Time Share(%)",
    "msprof Task Duration P50(us)",
    "msprof Task Duration P99(us)",
    "Prediction APE(%)",
    "MFU(%)",
    "HBM Bandwidth Utilization(%)",
    "HBM Read MBU(%)",
    "Comm Bandwidth Utilization(%)",
    "Bound Type",
)

HW_NOMINAL_COLUMNS: tuple[str, ...] = (
    "Hardware SKU",
    "Architecture",
    "AIC Cores",
    "AIV Cores",
    "HBM Capacity(GiB)",
    "L2 Cache(MiB)",
    "UB per Core(KiB)",
    "Nominal Clock(MHz)",
    "Nominal Cube Peak(TFLOPS)",
    "Nominal Vector Peak(TFLOPS)",
    "Nominal Total Peak Cube+Vector(TFLOPS)",
    "INT8 Cube Peak(TOPS)",
    "FP8 Cube Peak(TFLOPS)",
    "Vector FP32 Lane Peak(TOPS)",
    "HBM Peak(GB/s)",
    "Intra-Node Link Peak(GB/s)",
    "BF16 Cube Peak(FLOPs/s)",
    "HF32 Cube Peak(FLOPs/s)",
    "FP32 Cube Peak(FLOPs/s)",
    "INT8 Cube Peak(Ops/s)",
    "FP8 Cube Peak(FLOPs/s)",
    "INT4 Cube Peak(Ops/s)",
    "Vector Peak(Ops/s)",
    "HBM Peak(Bytes/s)",
    "Intra-Pkg SIO Peak(Bytes/s)",
    "Intra-Node Link Peak(Bytes/s)",
    "Inter-Node Link Peak(Bytes/s)",
)

STEP_SUMMARY_COLUMNS: tuple[str, ...] = (
    "Model",
    "Hardware SKU",
    "Architecture",
    "Phase",
    "Sequence Length",
    "Batch Size",
    "Parallel Config",
    "Device Count",
    "HBM Admissible",
    "Admissibility Status",
    "Predicted Step Duration(us)",
    "Predicted Step Duration(ms)",
    "msprof Step Duration(us)",
    "Step Delta(us)",
    "Step MFU(%)",
    "Step Model MBU(%)",
    "Physical HBM Bandwidth Utilization(%)",
    "Step Comm Bandwidth Utilization(%)",
    "msprof Step MFU(%)",
    "msprof Model MBU(%)",
    "msprof Physical HBM Util(%)",
    "Active Weights(Bytes)",
    "KV Cache Read(Bytes)",
    "New KV Write(Bytes)",
    "HBM Traffic (GiB)",
    "Total TFLOPs",
    "Runtime Peak HBM(GiB)",
    "Load Peak HBM(GiB)",
    "Usable HBM per Die(GiB)",
    "Max Admissible Batch",
    "Cell",
    "Model Traffic Ranks",
    "Model HBM Peak(GB/s)",
)

SCALING_CURVE_COLUMNS: tuple[str, ...] = (
    "Model",
    "Hardware SKU",
    "Phase",
    "Parallel Config",
    "Operator Scope",
    "Sequence Length",
    "Batch Size",
    "Schedule Cliff",
    "Theoretical Roofline(us)",
    "Predicted Task Duration(us)",
    "msprof Task Duration P50(us)",
    "msprof Task Duration P99(us)",
    "MFU(%)",
    "HBM Bandwidth Utilization(%)",
    "Step Model MBU(%)",
    "HBM Read MBU(%)",
)

CATALOG_COLUMNS: tuple[str, ...] = (
    "Catalog ID",
    "Hardware SKU",
    "Architecture",
    "OP Type",
    "Kernel Name",
    "Accelerator Core",
    "Input Shapes",
    "Input Data Types",
    "Input Formats",
    "Output Shapes",
    "Output Data Types",
    "Output Formats",
    "Analytical Formula",
    "Formula Parameters",
    "FLOPs",
    "HBM Read(Bytes)",
    "HBM Write(Bytes)",
    "HBM Total(Bytes)",
    "Theoretical Roofline(us)",
    "Predicted Task Duration(us)",
    "msprof Task Duration P50(us)",
    "MFU(%)",
    "HBM Bandwidth Utilization(%)",
    "HBM Read MBU(%)",
    "Bound Type",
    "Model Count",
    "Total Invocations",
    "Aggregate Exposed Time(us)",
)

OPERATOR_SCALING_CURVE_COLUMNS: tuple[str, ...] = (
    "OP Type",
    "Kernel Name",
    "Accelerator Core",
    "Ascend SKU",
    "Model",
    "Phase",
    "Parallel Config",
    "Fixed Slice",
    "X Axis",
    "X Value",
    "Input Shapes",
    "Output Shapes",
    "Theoretical Roofline(us)",
    "Predicted Task Duration(us)",
    "msprof P50(us)",
    "msprof P99(us)",
    "Roofline Bound",
    "HBM Read(MB)",
    "HBM Write(MB)",
    "Cube Utilization(%)",
    "Vector Utilization(%)",
    "Achieved Bandwidth(GB/s)",
    "Bandwidth Resource",
    "Bandwidth Unavailable Reason",
    "Vector Utilization Unavailable Reason",
)

OPERATOR_CATALOG_INDEX_COLUMNS: tuple[str, ...] = (
    "OP Type",
    "Kernel Name",
    "Accelerator Core",
    "Scope",
    "SKU Count",
    "Model Count",
    "Curve Series Count",
    "Data Points",
    "X Axis",
    "Min X",
    "Max X",
    "Min Predicted(us)",
    "Max Predicted(us)",
    "Mean Roofline Efficiency(%)",
    "Measured Points",
    "Mean Prediction APE(%)",
    "Primary Roofline Bound",
)

OPERATOR_CHART_INDEX_COLUMNS: tuple[str, ...] = (
    "Chart #",
    "OP Type",
    "Kernel Name",
    "Ascend SKU",
    "Model",
    "Phase",
    "Parallel Config",
    "Fixed Slice",
    "X Axis",
    "Points",
    "Data Range",
)

_CLIFF_DISPLAY_LABELS: Mapping[str, str] = {
    "anchor": "Anchor",
    "wave_cliff": "Wave Boundary",
    "ub_cliff": "UB Reload Knee",
    "l2_cliff": "L2 Residency Knee",
    "kv_block_cliff": "KV Block Boundary",
    "index_pool_cliff": "Sparse Index Threshold",
}

_GIB_FLOAT = float(1024 ** 3)
_MIB_FLOAT = float(1024 ** 2)
_KIB_FLOAT = 1024.0
_BYTES_PER_MB = 1_000_000.0
_PCT_SCALE = 100.0
_TERA_FLOAT = 1e12
_US_PER_MS = 1000.0
_MAX_SCAN_BYTES = 64 * 1024 * 1024
# Datasheet FP16/BF16 Vector FMA peak = 8x unified FP32 single-instruction lane rate
# (2x full-register width * 2x FP16-vs-FP32 lane packing * 2 FLOPs/FMA).
_VECTOR_FP16_FMA_PER_FP32_LANE = 8.0
_PEAK_TFLOPS_DECIMALS = 4
_HEADER_ROW_HEIGHT_PT = 24.0
_MIN_COL_WIDTH_CHARS = 14.0
_MAX_COL_WIDTH_CHARS = 38.0
_COL_WIDTH_PAD_CHARS = 4.0
_STEP_CHART_ANCHOR_COL_START = len(SCALING_CURVE_COLUMNS) + 1
_STEP_CHART_ANCHOR_COL_END = 26
_STEP_CHART_LAT_ROW_START = 1
_STEP_CHART_LAT_ROW_END = 18
_STEP_CHART_UTIL_ROW_START = 20
_STEP_CHART_UTIL_ROW_END = 37
_OP_CHART_GRID_COLS = 2
_OP_CHART_COL_SPAN = 10
_OP_CHART_COL_GAP = 1
_OP_CHART_ROW_SPAN = 17
_OP_CHART_ROW_STRIDE = 19
_OP_CHART_DATA_TABLE_PAD_COLS = 1
_MAX_OPERATOR_CHARTS_PER_SHEET = 80
_OUTWARD_BUNDLE_SCHEMA = "ascend-operator-matrix-bundle/1"
_FABRIC_MODEL_LABEL = "Fabric Interconnect"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PRIVATE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])/(?:Users|home|root|mnt|dev/davinci)[^\s\"',;<>|)]*|"
    r"[A-Za-z]:\\(?:Users|Windows|ProgramData|Program Files)[^\s\"',;<>|)]*)"
)
_IP_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.:])(?:\d{1,3}(?:\.\d{1,3}){3}|"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4})(?![A-Za-z0-9_.:])"
)
_FORMULA_LEAD_CHARS = frozenset({"=", "+", "@", "\t", "\r"})
_MODEL_DIR_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_INTERNAL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("mindie_sim", "analytical_model"),
    ("mindie-sim", "analytical-model"),
    ("mindie_profiler", "msprof_bench"),
    ("Stage 0", "Baseline"),
    ("Stage 1", "Config"),
    ("Stage 2", "Framework"),
    ("Stage 3", "Optimized"),
    ("L*", "Roofline"),
    ("l_star", "roofline"),
    ("dual_cert", "bound_check"),
    ("Farkas", "Linear"),
    ("OpOccurrence", "Invocation"),
    ("LayerRunProgram", "LayerSchedule"),
    ("PlannedRecipe", "KernelPlan"),
    ("PrimitiveTable", "ProfileTable"),
    ("arch22", "gen2"),
    ("arch35", "gen5"),
    ("cohort", "batch_group"),
    ("rep_dedup", "layer_repeat"),
    ("unbound_formula", "analytical_formula"),
    ("cell_id", "point_key"),
    ("k2-", "KRN-"),
    ("sig-", "SIG_"),
)


@dataclass(frozen=True, slots=True)
class MatrixExportReceipt:
    """Immutable receipt describing exported outward bundle & optional internal plans."""

    out_dir: str
    tar_gz_path: str | None
    bench_plan_paths: tuple[str, ...]
    compat_v1_paths: tuple[str, ...]
    model_count: int
    sku_count: int
    row_count: int
    step_count: int
    unique_kernel_count: int
    sanitization_passed: bool
    unique_operator_count: int = 0
    fabric_curve_point_count: int = 0
    operator_curves_xlsx_path: str | None = None
    operator_curves_csv_path: str | None = None
    manifest_json_path: str | None = None
    cell_dispositions: tuple[MatrixCellDisposition, ...] = ()
    hbm_receipts: tuple[HbmAdmissibilityReceipt, ...] = ()
    admitted_cell_count: int = 0
    acquisition_case_count: int = 0
    fabric_acquisition_case_count: int = 0

    def to_dict(self) -> dict[str, PlainJsonValue]:
        return {
            "out_dir": self.out_dir,
            "tar_gz_path": self.tar_gz_path,
            "bench_plan_paths": list(self.bench_plan_paths),
            "compat_v1_paths": list(self.compat_v1_paths),
            "model_count": self.model_count,
            "sku_count": self.sku_count,
            "row_count": self.row_count,
            "step_count": self.step_count,
            "unique_kernel_count": self.unique_kernel_count,
            "unique_operator_count": self.unique_operator_count,
            "fabric_curve_point_count": self.fabric_curve_point_count,
            "operator_curves_xlsx_path": self.operator_curves_xlsx_path,
            "operator_curves_csv_path": self.operator_curves_csv_path,
            "manifest_json_path": self.manifest_json_path,
            "sanitization_passed": self.sanitization_passed,
            "requested_cell_count": len(self.cell_dispositions),
            "admitted_cell_count": self.admitted_cell_count,
            "acquisition_case_count": self.acquisition_case_count,
            "fabric_acquisition_case_count": self.fabric_acquisition_case_count,
            "cell_dispositions": [plain_json_value(cell.to_dict()) for cell in self.cell_dispositions],
            "hbm_receipts": [plain_json_value(receipt.to_dict()) for receipt in self.hbm_receipts],
        }


# ---------------------------------------------------------------------------
# Atomic Write & Outward Pure-English Sanitization Gate
# ---------------------------------------------------------------------------

_TableCell = str | int | float


def _is_private_ip_literal(token: str) -> bool:
    if ":" in token and not any(c in token for c in "0123456789abcdefABCDEF"):
        return False
    if token.count(":") == 1:
        return False
    try:
        addr = ipaddress.ip_address(token)
    except ValueError:
        return False
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local)


def _redact_private_ips(text: str) -> str:
    def redact(match: re.Match[str]) -> str:
        token = match[0]
        return "<addr>" if _is_private_ip_literal(token) else token

    return _IP_TOKEN_RE.sub(redact, text)


def _find_private_ip(text: str) -> str | None:
    for match in _IP_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if _is_private_ip_literal(tok):
            return tok
    return None


def _sanitize_outward_str(value: BenchJson | None) -> str:
    text = str(value if value is not None else "")
    for old, new in _INTERNAL_REPLACEMENTS:
        if old in text:
            text = text.replace(old, new)
    for tok in ("P01_", "P06_", "P18_"):
        if tok in text:
            text = text.replace(tok, "K_")
    if _CJK_RE.search(text):
        text = _CJK_RE.sub("", text).strip()
    text = _PRIVATE_PATH_RE.sub("<path>", text)
    text = _redact_private_ips(text)
    return text


def _neutralize_csv_cell(value: _TableCell | None) -> _TableCell:
    if value is None:
        return ""
    if not isinstance(value, str) or not value:
        return value
    lead = value[0]
    if lead in _FORMULA_LEAD_CHARS:
        return "'" + value
    if lead == "-":
        try:
            float(value)
        except ValueError:
            return "'" + value
    return value


def _safe_model_dirname(model_id: str) -> str:
    cleaned = _MODEL_DIR_SAFE_RE.sub("_", _sanitize_outward_str(model_id)).strip("._-")
    return cleaned or "model"


def _csv_bytes(headers: Sequence[str], rows: Sequence[Sequence[_TableCell | None]]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        cells = [_neutralize_csv_cell(value) for value in row]
        writer.writerow(cells)
    return buf.getvalue().encode()


def _scan_text_for_violations(text: str, *, context: str, allow_cjk: bool = False) -> None:
    assert_no_outward_internal_tokens(text, context=context)
    if not allow_cjk and (match := _CJK_RE.search(text)):
        raise ModelingError(f"outward_cjk_character_leak:{context}:{match[0]!r}")
    if _PRIVATE_PATH_RE.search(text):
        raise ModelingError(f"outward_private_path_leak:{context}")
    if _find_private_ip(text) is not None:
        raise ModelingError(f"outward_private_ip_leak:{context}")


def assert_zero_internal_jargon(bundle_dir: str | Path, *, allow_cjk: bool = False) -> None:
    """Scan EVERY file in ``bundle_dir`` (including XML entries inside ``.xlsx``) and fail closed."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise ModelingError(f"outward_bundle_dir_missing:{root.name}")
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if "bench_plan" in rel.lower() or rel.endswith(".bench_plan_v2.json"):
            raise ModelingError(f"outward_bundle_contains_internal_bench_plan:{rel}")
        if path.suffix.lower() == ".xlsx":
            with zipfile.ZipFile(path, "r") as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith((".xml", ".rels")):
                        raw = zf.read(member)
                        if len(raw) > _MAX_SCAN_BYTES:
                            raise ModelingError(f"outward_xml_too_large:{rel}!{member}")
                        _scan_text_for_violations(
                            raw.decode("utf-8", errors="strict"),
                            context=f"{rel}!{member}", allow_cjk=allow_cjk,
                        )
        else:
            raw = path.read_bytes()
            if len(raw) > _MAX_SCAN_BYTES:
                raise ModelingError(f"outward_file_too_large:{rel}")
            _scan_text_for_violations(raw.decode("utf-8", errors="strict"), context=rel, allow_cjk=allow_cjk)


# ---------------------------------------------------------------------------
# Row Projectors (Nominal Specs, Step Summary, msprof Operator Breakdown, Catalog)
# ---------------------------------------------------------------------------

def _nominal_spec_row(spec: HardwareNominalSpec) -> list[_TableCell]:
    bf16_flops = spec.cube_peaks_flops_per_s.get("bf16", spec.cube_peaks_flops_per_s.get("fp16", 0.0))
    fp32_flops = spec.cube_peaks_flops_per_s.get("fp32", spec.cube_peaks_flops_per_s.get("hf32", 0.0))
    hf32_flops = spec.cube_peaks_flops_per_s.get("hf32", fp32_flops)
    int8_ops = spec.cube_peaks_flops_per_s.get("int8", 0.0)
    fp8_flops = spec.cube_peaks_flops_per_s.get(
        "fp8_e4m3", spec.cube_peaks_flops_per_s.get("mxfp8", spec.cube_peaks_flops_per_s.get("hifloat8", 0.0)),
    )
    int4_ops = spec.cube_peaks_flops_per_s.get(
        "int4", spec.cube_peaks_flops_per_s.get("mxfp4", spec.cube_peaks_flops_per_s.get("fp4_e2m1", 0.0)),
    )
    vec_fma_flops = float(spec.vector_peak_ops_per_s) * _VECTOR_FP16_FMA_PER_FP32_LANE
    total_cube_vec_flops = float(bf16_flops) + vec_fma_flops
    sio_b_s = spec.raw_link_peaks_bytes_per_s.get(
        "d2d_intra_package",
        spec.raw_link_peaks_bytes_per_s.get("d2d_intra_pkg", spec.raw_link_peaks_bytes_per_s.get("sio", 0.0)),
    )
    link_b_s = spec.raw_link_peaks_bytes_per_s.get(
        "d2d_intra_node", next(iter(spec.raw_link_peaks_bytes_per_s.values()), 0.0),
    )
    inter_link_b_s = spec.raw_link_peaks_bytes_per_s.get(
        "roce_inter_node",
        spec.raw_link_peaks_bytes_per_s.get("d2d_inter_node", link_b_s),
    )
    return [
        _sanitize_outward_str(spec.sku),
        _sanitize_outward_str(spec.soc_arch),
        int(spec.aic_count),
        int(spec.aiv_count),
        round(float(spec.hbm_capacity_bytes) / _GIB_FLOAT, 2),
        round(float(spec.l2_capacity_bytes) / _MIB_FLOAT, 2),
        round(float(spec.ub_capacity_bytes) / _KIB_FLOAT, 2),
        round(float(spec.nominal_clock_mhz), 2),
        round(float(bf16_flops) / _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        round(vec_fma_flops / _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        round(total_cube_vec_flops / _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        round(int8_ops / _TERA_FLOAT, 3),
        round(fp8_flops / _TERA_FLOAT, 3),
        round(float(spec.vector_peak_ops_per_s) / _TERA_FLOAT, 3),
        round(float(spec.hbm_peak_bytes_per_s) / BYTES_PER_GB, 2),
        round(link_b_s / BYTES_PER_GB, 2),
        float(bf16_flops),
        float(hf32_flops),
        float(fp32_flops),
        float(int8_ops),
        float(fp8_flops),
        float(int4_ops),
        float(spec.vector_peak_ops_per_s),
        float(spec.hbm_peak_bytes_per_s),
        float(sio_b_s),
        float(link_b_s),
        float(inter_link_b_s),
    ]


def _display_arm_label(parallel_arm: str, *, stage: str = "before", multi_stage: bool = False) -> str:
    base = _sanitize_outward_str(parallel_arm)
    if not multi_stage:
        return base
    tag = "Optimized" if str(stage).strip().lower() == "after" else "Baseline"
    return f"{base} [{tag}]"


def _step_summary_row(
    step: StepSummary,
    receipt: HbmAdmissibilityReceipt | None,
    *,
    stage: str = "before",
    multi_stage: bool = False,
) -> list[_TableCell]:
    rt_gib = round(float(receipt.max_runtime_peak_hbm_bytes) / _GIB_FLOAT, 3) if receipt else ""
    ld_gib = round(float(receipt.max_load_peak_hbm_bytes) / _GIB_FLOAT, 3) if receipt else ""
    usable_gib = round(float(receipt.usable_hbm_bytes_per_die) / _GIB_FLOAT, 3) if receipt else ""
    max_conc = int(receipt.max_admissible_concurrency) if receipt else ""
    status_str = _sanitize_outward_str(receipt.reason if receipt else ("ADMISSIBLE" if step.admissible else "INFEASIBLE"))
    return [
        _sanitize_outward_str(step.model_id),
        _sanitize_outward_str(step.sku),
        _sanitize_outward_str(step.soc_arch),
        phase_label(step.phase),
        int(step.seq_len),
        int(step.concurrency),
        _display_arm_label(step.parallel_arm, stage=stage, multi_stage=multi_stage),
        int(step.num_dies),
        "Yes" if step.admissible else "No",
        status_str,
        round(step.sim_step_us.value, 3) if step.sim_step_us.status == "present" else "",
        round(step.sim_step_us.value / _US_PER_MS, 4) if step.sim_step_us.status == "present" else "",
        round(float(step.measured_step_us.value), 3) if step.measured_step_us.status == "present" else "",
        round(float(step.step_delta_us.value), 3) if step.step_delta_us.status == "present" else "",
        round(float(step.step_sim_mfu_pct), 2),
        round(float(step.model_mbu_pct), 2),
        round(float(step.hbm_bus_util_pct), 2),
        round(float(step.step_sim_link_bu_pct), 2),
        round(float(step.step_measured_mfu_pct.value), 2) if step.step_measured_mfu_pct.status == "present" else "",
        round(float(step.measured_model_mbu_pct.value), 2) if step.measured_model_mbu_pct.status == "present" else "",
        round(float(step.measured_hbm_bus_util_pct.value), 2) if step.measured_hbm_bus_util_pct.status == "present" else "",
        int(step.active_weight_bytes),
        int(step.kv_read_bytes),
        int(step.new_kv_write_bytes),
        step.total_step_hbm_rw_bytes / _GIB_FLOAT,
        step.total_step_cube_flops / _TERA_FLOAT,
        rt_gib,
        ld_gib,
        usable_gib,
        max_conc,
        step.cell_id,
        ", ".join(map(str, step.model_traffic_ranks)),
        step.model_hbm_peak_bytes_per_s.value / BYTES_PER_GB if step.model_hbm_peak_bytes_per_s.status == "present" else "",
    ]


def _format_formula_params(terms: Mapping[str, BenchJson]) -> str:
    parts = [f"{_sanitize_outward_str(k)}={_sanitize_outward_str(v)}" for k, v in sorted(terms.items())]
    return ", ".join(parts)


def _outward_op_row_values(row: OperatorMatrixRow, *, multi_stage: bool = False) -> list[_TableCell]:
    cliff_label = _CLIFF_DISPLAY_LABELS.get(row.seq_point_kind, "Anchor")
    submod = _sanitize_outward_str(row.layer_archetype_id or row.model_scope)
    return [
        _sanitize_outward_str(row.model_id),
        _sanitize_outward_str(row.sku),
        phase_label(row.phase),
        int(row.seq_len),
        cliff_label,
        int(row.concurrency),
        _display_arm_label(row.parallel_arm, stage=row.stage, multi_stage=multi_stage),
        submod,
        _sanitize_outward_str(row.op_name or row.op_id),
        _sanitize_outward_str(row.op_type or row.family),
        _sanitize_outward_str(row.kernel_name or row.upstream_abi),
        _sanitize_outward_str(row.accelerator_core),
        int(row.block_dim),
        int(row.mix_block_dim),
        int(row.stream_id),
        _sanitize_outward_str(row.input_shapes),
        _sanitize_outward_str(row.input_data_types),
        _sanitize_outward_str(row.input_formats),
        _sanitize_outward_str(row.output_shapes),
        _sanitize_outward_str(row.output_data_types),
        _sanitize_outward_str(row.output_formats),
        _sanitize_outward_str(row.formula_symbolic),
        _format_formula_params(row.formula_terms),
        int(row.cube_flops),
        int(row.hbm_read_bytes),
        int(row.hbm_write_bytes),
        matrix_hbm_bytes(row),
        int(row.l2_bytes),
        int(row.ub_bytes),
        int(row.link_bytes),
        round(float(row.arithmetic_intensity), 3),
        int(row.occurrence_count),
        round(float(row.nominal_theo_us), 3),
        round(float(row.per_call_stage0_us), 3),
        round(float(row.model_exposed_stage0_us), 3),
        round(float(row.step_share_pct), 2),
        round(float(row.measured_us.value), 3) if row.measured_us.status == "present" else "",
        round(float(row.measured_p99_us.value), 3) if row.measured_p99_us.status == "present" else "",
        round(float(row.ape_pct.value), 2) if row.ape_pct.status == "present" else "",
        round(float(row.sim_mfu_pct), 2),
        round(float(row.sim_mbu_rw_pct), 2),
        round(float(row.sim_mbu_read_pct), 2),
        round(float(row.sim_link_bu_pct), 2),
        _sanitize_outward_str(row.bound_type),
    ]


def _dominant_row_rank(row: OperatorMatrixRow) -> tuple[int, float, int, float, str]:
    return (
        1 if row.measured_us.status == "present" else 0,
        float(row.model_exposed_stage0_us),
        int(row.occurrence_count),
        float(row.per_call_stage0_us),
        str(row.op_id),
    )


def _build_scaling_curve_rows(
    model_rows: Sequence[OperatorMatrixRow],
    model_steps: Sequence[StepSummary],
    *,
    stage_by_cell: Mapping[str, str] | None = None,
    multi_stage: bool = False,
) -> list[list[_TableCell]]:
    out: list[list[_TableCell]] = []
    # 1. Step-level scaling rows (one per admissible step point; graph-derived bound, honest empty P99)
    by_cell_rows: dict[str, list[OperatorMatrixRow]] = defaultdict(list)
    for r in model_rows:
        by_cell_rows[r.cell_id].append(r)

    def step_key(step: StepSummary) -> tuple[str, str, str, int, int]:
        return step.sku, step.phase, step.parallel_arm, step.concurrency, step.seq_len

    for step in sorted(model_steps, key=step_key):
        if not step.admissible:
            continue
        c_rows = by_cell_rows.get(step.cell_id, [])
        st_lbl = (stage_by_cell or {}).get(step.cell_id, c_rows[0].stage if c_rows else "before")
        cliff_lbl = _CLIFF_DISPLAY_LABELS.get(c_rows[0].seq_point_kind, "Anchor") if c_rows else "Anchor"
        out.append([
            _sanitize_outward_str(step.model_id),
            _sanitize_outward_str(step.sku),
            phase_label(step.phase),
            _display_arm_label(step.parallel_arm, stage=st_lbl, multi_stage=multi_stage),
            "Step Total",
            int(step.seq_len),
            int(step.concurrency),
            cliff_lbl,
            round(step.l_star_step_us.value, 3),
            round(float(step.sim_step_us.value), 3),
            round(float(step.measured_step_us.value), 3) if step.measured_step_us.status == "present" else "",
            "",
            round(float(step.step_sim_mfu_pct), 2),
            round(float(step.hbm_bus_util_pct), 2),
            round(float(step.model_mbu_pct), 2),
            "",
        ])
    # 2. Per-operator scaling rows (deduplicated per cell & op_scope to eliminate duplicate-X sawtooth)
    best_by_point: dict[tuple[str, str, str, str, str, int, int], OperatorMatrixRow] = {}
    for r in model_rows:
        op_scope = _sanitize_outward_str(f"{r.op_type or r.family}: {r.kernel_name or r.upstream_abi}")
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        pt_key = (
            _sanitize_outward_str(r.model_id),
            _sanitize_outward_str(r.sku),
            phase_label(r.phase),
            arm_disp,
            op_scope,
            int(r.concurrency),
            int(r.seq_len),
        )
        prev = best_by_point.get(pt_key)
        if prev is None or _dominant_row_rank(r) > _dominant_row_rank(prev):
            best_by_point[pt_key] = r
    for pt_key in sorted(best_by_point):
        model_s, sku_s, phase_s, arm_disp, op_scope, conc_i, seq_i = pt_key
        r = best_by_point[pt_key]
        out.append([
            model_s,
            sku_s,
            phase_s,
            arm_disp,
            op_scope,
            seq_i,
            conc_i,
            _CLIFF_DISPLAY_LABELS.get(r.seq_point_kind, "Anchor"),
            round(float(r.nominal_theo_us), 3),
            round(float(r.per_call_stage0_us), 3),
            round(float(r.measured_us.value), 3) if r.measured_us.status == "present" else "",
            round(float(r.measured_p99_us.value), 3) if r.measured_p99_us.status == "present" else "",
            round(float(r.sim_mfu_pct), 2),
            round(float(r.sim_mbu_rw_pct), 2),
            "",
            round(float(r.sim_mbu_read_pct), 2),
        ])
    return out


def _build_operator_scaling_curves(
    op_rows: Sequence[OperatorMatrixRow],
    *,
    fabric_points: Sequence[FabricOperatorCurvePoint] = (),
    multi_stage: bool = False,
) -> list[list[str | int | float]]:
    """[Cohesive-Pipeline] Build deduplicated contiguous per-operator scaling curves across models and fabric."""
    seqs_by_grp: dict[tuple[str, str, str, str, str, str], set[int]] = defaultdict(set)
    batches_by_grp: dict[tuple[str, str, str, str, str, str], set[int]] = defaultdict(set)
    sigs_by_pt: dict[
        tuple[str, str, str, str, str, str, int, int], set[tuple[str, int, int, int, int, int]],
    ] = defaultdict(set)
    for r in op_rows:
        op_type = _sanitize_outward_str(r.op_type or r.family)
        kern = _sanitize_outward_str(r.kernel_name or r.upstream_abi)
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        grp_k = (
            op_type, kern, _sanitize_outward_str(r.sku), _sanitize_outward_str(r.model_id),
            phase_label(r.phase), arm_disp,
        )
        seq_i, batch_i = int(r.seq_len), int(r.concurrency)
        seqs_by_grp[grp_k].add(seq_i)
        batches_by_grp[grp_k].add(batch_i)
        phys_sig = (
            str(r.input_shapes),
            int(r.cube_flops),
            int(r.vector_ops),
            int(r.hbm_read_bytes),
            int(r.hbm_write_bytes),
            int(r.link_bytes),
        )
        sigs_by_pt[(*grp_k, seq_i, batch_i)].add(phys_sig)

    seq_sensitive_grp: dict[tuple[str, str, str, str, str, str], bool] = {}
    batch_sensitive_grp: dict[tuple[str, str, str, str, str, str], bool] = {}
    for grp_k in seqs_by_grp:
        seq_sensitive_grp[grp_k] = any(
            len({frozenset(sigs_by_pt[(*grp_k, s, b)]) for s in seqs_by_grp[grp_k] if (*grp_k, s, b) in sigs_by_pt}) > 1
            for b in batches_by_grp[grp_k]
        )
        batch_sensitive_grp[grp_k] = any(
            len({frozenset(sigs_by_pt[(*grp_k, s, b)]) for b in batches_by_grp[grp_k] if (*grp_k, s, b) in sigs_by_pt}) > 1
            for s in seqs_by_grp[grp_k]
        )

    dedup_model: dict[tuple[str, str, str, str, str, str, str, str, int], OperatorMatrixRow] = {}
    for r in op_rows:
        op_type = _sanitize_outward_str(r.op_type or r.family)
        kern = _sanitize_outward_str(r.kernel_name or r.upstream_abi)
        sku_s = _sanitize_outward_str(r.sku)
        model_s = _sanitize_outward_str(r.model_id)
        phase_s = phase_label(r.phase)
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        grp_k = (op_type, kern, sku_s, model_s, phase_s, arm_disp)
        has_multi_seq = len(seqs_by_grp[grp_k]) >= 2
        has_multi_batch = len(batches_by_grp[grp_k]) >= 2
        seq_sens = seq_sensitive_grp.get(grp_k, False)
        batch_sens = batch_sensitive_grp.get(grp_k, False)
        axes_to_emit: list[tuple[str, int, str]] = []
        if has_multi_batch and (batch_sens or not has_multi_seq):
            axes_to_emit.append(("Batch Size", int(r.concurrency), f"Seq={int(r.seq_len)}"))
        if (has_multi_seq and seq_sens) or not axes_to_emit:
            axes_to_emit.append(("Sequence Length", int(r.seq_len), f"Batch={int(r.concurrency)}"))
        for x_axis, x_val, fixed_slice in axes_to_emit:
            dedup_key = (op_type, kern, sku_s, model_s, phase_s, arm_disp, fixed_slice, x_axis, x_val)
            prev = dedup_model.get(dedup_key)
            if prev is None or _dominant_row_rank(r) > _dominant_row_rank(prev):
                dedup_model[dedup_key] = r

    merged_rows: dict[tuple[str, str, str, str, str, str, str, str, int], list[str | int | float]] = {}
    for dedup_key, r in dedup_model.items():
        op_type, kern, sku_s, model_s, phase_s, arm_disp, fixed_slice, x_axis, x_val = dedup_key
        bandwidth = r.achieved_bw_gbps
        merged_rows[dedup_key] = [
            op_type,
            kern,
            _sanitize_outward_str(r.accelerator_core),
            sku_s,
            model_s,
            phase_s,
            arm_disp,
            fixed_slice,
            x_axis,
            x_val,
            _sanitize_outward_str(r.input_shapes),
            _sanitize_outward_str(r.output_shapes),
            round(float(r.nominal_theo_us), 3),
            round(float(r.per_call_stage0_us), 3),
            round(float(r.measured_us.value), 3) if r.measured_us.status == "present" else "",
            round(float(r.measured_p99_us.value), 3) if r.measured_p99_us.status == "present" else "",
            _sanitize_outward_str(r.bound_type),
            round(float(r.hbm_read_bytes) / _BYTES_PER_MB, 4),
            round(float(r.hbm_write_bytes) / _BYTES_PER_MB, 4),
            round(r.sim_mfu_pct, 2) if r.cube_flops else "",
            round(r.sim_vec_mfu_pct.value, 2) if r.sim_vec_mfu_pct.status == "present" else "",
            round(bandwidth.value, 2) if bandwidth.status == "present" else "",
            r.link_tier if r.link_bytes else "HBM" if matrix_hbm_bytes(r) else "",
            "" if bandwidth.status == "present" else "No timed bandwidth traffic",
            "" if r.sim_vec_mfu_pct.status == "present" else "No vector work" if not r.vector_ops else "Vector utilization unavailable",
        ]

    for pt in fabric_points:
        op_type = _sanitize_outward_str(pt.op_type)
        kern = _sanitize_outward_str(pt.kernel_name)
        sku_s = _sanitize_outward_str(pt.sku)
        arm_disp = _sanitize_outward_str(f"{pt.route} ({pt.participants}P)")
        fixed_slice = _sanitize_outward_str(f"Ranks={pt.participants} ({pt.route})")
        x_axis = "Message Bytes"
        x_val = int(pt.payload_bytes)
        dedup_key = (op_type, kern, sku_s, _FABRIC_MODEL_LABEL, "Fabric", arm_disp, fixed_slice, x_axis, x_val)
        shape_tag = f"[{x_val}B x {int(pt.participants)}P]"
        merged_rows[dedup_key] = [
            op_type,
            kern,
            "HCCL",
            sku_s,
            _FABRIC_MODEL_LABEL,
            "Fabric",
            arm_disp,
            fixed_slice,
            x_axis,
            x_val,
            shape_tag,
            shape_tag,
            round(float(pt.nominal_theo_us), 3),
            round(float(pt.predicted_us), 3),
            round(pt.measured_p50_us.value, 3) if pt.measured_p50_us.status == "present" else "",
            round(pt.measured_p99_us.value, 3) if pt.measured_p99_us.status == "present" else "",
            _sanitize_outward_str(pt.bound_type),
            0.0,
            0.0,
            "",
            "",
            round(float(pt.achieved_bw_gb_s), 2),
            pt.route,
            "",
            "Fabric collective",
        ]

    return [merged_rows[k] for k in sorted(merged_rows)]


def _build_operator_catalog_index(curve_rows: Sequence[Sequence[_TableCell]]) -> list[list[_TableCell]]:
    idx_map = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    grouped: dict[tuple[str, str], list[Sequence[_TableCell]]] = defaultdict(list)
    for row in curve_rows:
        grouped[(str(row[idx_map["OP Type"]]), str(row[idx_map["Kernel Name"]]))].append(row)

    out: list[list[_TableCell]] = []
    for (op_type, kern), grp in sorted(grouped.items()):
        cores = sorted({str(r[idx_map["Accelerator Core"]]) for r in grp})
        phases = {str(r[idx_map["Phase"]]) for r in grp}
        scope = "Fabric Collective" if phases == {"Fabric"} else (
            "Model + Fabric" if "Fabric" in phases else "Model Operator"
        )
        skus = {str(r[idx_map["Ascend SKU"]]) for r in grp}
        models = {str(r[idx_map["Model"]]) for r in grp}
        series_keys = {
            (
                str(r[idx_map["Ascend SKU"]]),
                str(r[idx_map["Model"]]),
                str(r[idx_map["Phase"]]),
                str(r[idx_map["Parallel Config"]]),
                str(r[idx_map["Fixed Slice"]]),
                str(r[idx_map["X Axis"]]),
            )
            for r in grp
        }
        x_axes = sorted({str(r[idx_map["X Axis"]]) for r in grp})
        xs = [int(r[idx_map["X Value"]]) for r in grp]
        preds = [float(r[idx_map["Predicted Task Duration(us)"]]) for r in grp]
        effs = [
            (float(r[idx_map["Theoretical Roofline(us)"]]) / float(r[idx_map["Predicted Task Duration(us)"]])) * _PCT_SCALE
            for r in grp
            if float(r[idx_map["Predicted Task Duration(us)"]]) > 0.0 and float(r[idx_map["Theoretical Roofline(us)"]]) > 0.0
        ]
        apes = [
            abs(float(r[idx_map["Predicted Task Duration(us)"]]) - float(r[idx_map["msprof P50(us)"]]))
            / float(r[idx_map["msprof P50(us)"]]) * _PCT_SCALE
            for r in grp
            if r[idx_map["msprof P50(us)"]] != "" and float(r[idx_map["msprof P50(us)"]]) > 0.0
        ]
        bound_counts: dict[str, int] = defaultdict(int)
        for r in grp:
            bound_counts[str(r[idx_map["Roofline Bound"]])] += 1
        primary_bound = max(sorted(bound_counts.items()), key=itemgetter(1))[0]
        mean_eff = round(sum(effs) / float(len(effs)), 2) if effs else 0.0
        mean_ape: _TableCell = round(sum(apes) / float(len(apes)), 2) if apes else ""
        out.append([
            op_type,
            kern,
            ", ".join(cores),
            scope,
            len(skus),
            len(models),
            len(series_keys),
            len(grp),
            " / ".join(x_axes),
            min(xs),
            max(xs),
            round(min(preds), 3),
            round(max(preds), 3),
            mean_eff,
            len(apes),
            mean_ape,
            primary_bound,
        ])
    return out


def _build_unique_kernel_catalog(manifest: OperatorMatrixManifest) -> list[list[_TableCell]]:
    grouped: dict[str, list[OperatorMatrixRow]] = defaultdict(list)
    for row in manifest.rows:
        grouped[row.bench_case_id].append(row)

    def rank(group: list[OperatorMatrixRow]) -> tuple[float, str, str, str]:
        first = group[0]
        return -sum(row.model_exposed_stage0_us for row in group), first.sku, first.kernel_name, first.op_type

    ranked = sorted(grouped.values(), key=rank)
    out: list[list[_TableCell]] = []
    for idx, grp in enumerate(ranked, start=1):
        rep = grp[0]
        models_count = len({r.model_id for r in grp})
        total_inv = sum(r.occurrence_count for r in grp)
        agg_exposed = sum(r.model_exposed_stage0_us for r in grp)
        meas_p50 = next((r.measured_us.value for r in grp if r.measured_us.status == "present"), None)
        out.append([
            f"KRN-{idx:04d}",
            _sanitize_outward_str(rep.sku),
            _sanitize_outward_str(rep.soc_arch),
            _sanitize_outward_str(rep.op_type or rep.family),
            _sanitize_outward_str(rep.kernel_name or rep.upstream_abi),
            _sanitize_outward_str(rep.accelerator_core),
            _sanitize_outward_str(rep.input_shapes),
            _sanitize_outward_str(rep.input_data_types),
            _sanitize_outward_str(rep.input_formats),
            _sanitize_outward_str(rep.output_shapes),
            _sanitize_outward_str(rep.output_data_types),
            _sanitize_outward_str(rep.output_formats),
            _sanitize_outward_str(rep.formula_symbolic),
            _format_formula_params(rep.formula_terms),
            int(rep.cube_flops),
            int(rep.hbm_read_bytes),
            int(rep.hbm_write_bytes),
            matrix_hbm_bytes(rep),
            round(float(rep.nominal_theo_us), 3),
            round(float(rep.per_call_stage0_us), 3),
            round(float(meas_p50), 3) if meas_p50 is not None else "",
            round(float(rep.sim_mfu_pct), 2),
            round(float(rep.sim_mbu_rw_pct), 2),
            round(float(rep.sim_mbu_read_pct), 2),
            _sanitize_outward_str(rep.bound_type),
            int(models_count),
            int(total_inv),
            round(agg_exposed, 3),
        ])
    return out


# ---------------------------------------------------------------------------
# OOXML Workbook Builders (Live Formulas + Native Line Charts)
# ---------------------------------------------------------------------------

def _populate_table_sheet(
    ws: Worksheet, headers: Sequence[str], rows: Sequence[Sequence[_TableCell]],
) -> None:
    ws.freeze_panes(1, 0)
    ws.set_row_height(1, _HEADER_ROW_HEIGHT_PT)
    for col_idx, heading in enumerate(headers, start=1):
        ws.set_cell(1, col_idx, heading, style=STYLE_HEADER)
        ws.set_col_width(
            col_idx,
            max(_MIN_COL_WIDTH_CHARS, min(_MAX_COL_WIDTH_CHARS, float(len(heading)) + _COL_WIDTH_PAD_CHARS)),
        )
    for row_offset, rvals in enumerate(rows, start=2):
        for col_idx, val in enumerate(rvals, start=1):
            if val == "" or val is None:
                ws.set_cell(row_offset, col_idx, None, style=STYLE_TEXT)
            elif isinstance(val, bool):
                ws.set_cell(row_offset, col_idx, "Yes" if val else "No", style=STYLE_TEXT)
            elif isinstance(val, int):
                ws.set_cell(row_offset, col_idx, val, style=STYLE_INT)
            elif isinstance(val, float):
                style = STYLE_FLOAT2 if headers[col_idx - 1] == "Total TFLOPs" else STYLE_FLOAT3
                ws.set_cell(row_offset, col_idx, val, style=style)
            else:
                ws.set_cell(row_offset, col_idx, str(val), style=STYLE_TEXT)


_ChartSpan = tuple[int, int, Sequence[_TableCell], bool, float]


def _attach_operator_line_charts(
    chart_ws: Worksheet,
    data_sheet_name: str,
    curve_rows: Sequence[Sequence[_TableCell]],
    *,
    anchor_col_start: int,
    max_charts: int = _MAX_OPERATOR_CHARTS_PER_SHEET,
) -> list[list[_TableCell]]:
    """Attach non-overlapping native OOXML ``<c:lineChart>`` charts per unique canonical operator."""
    if not curve_rows:
        return []
    col_i = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    x_col = column_letter(col_i["X Value"] + 1)
    theo_col = column_letter(col_i["Theoretical Roofline(us)"] + 1)
    pred_col = column_letter(col_i["Predicted Task Duration(us)"] + 1)
    p50_col = column_letter(col_i["msprof P50(us)"] + 1)
    p99_col = column_letter(col_i["msprof P99(us)"] + 1)
    last_col_l = column_letter(len(OPERATOR_SCALING_CURVE_COLUMNS))

    # Identify contiguous series spans (start_row, end_row) in 1-based Excel row indices.
    spans_by_op: dict[tuple[str, str], list[_ChartSpan]] = defaultdict(list)
    cur_key: tuple[str, str, str, str, str, str, str, str] | None = None
    span_start = 2
    span_has_meas = False
    span_max_pred = 0.0
    span_first: Sequence[_TableCell] = curve_rows[0]

    def _flush_span(end_row: int) -> None:
        if cur_key is None:
            return
        spans_by_op[(cur_key[0], cur_key[1])].append(
            (span_start, end_row, span_first, span_has_meas, span_max_pred),
        )

    for offset, row in enumerate(curve_rows, start=2):
        series_key = (
            str(row[col_i["OP Type"]]),
            str(row[col_i["Kernel Name"]]),
            str(row[col_i["Ascend SKU"]]),
            str(row[col_i["Model"]]),
            str(row[col_i["Phase"]]),
            str(row[col_i["Parallel Config"]]),
            str(row[col_i["Fixed Slice"]]),
            str(row[col_i["X Axis"]]),
        )
        has_m = row[col_i["msprof P50(us)"]] != ""
        pred_v = float(row[col_i["Predicted Task Duration(us)"]])
        if series_key != cur_key:
            _flush_span(offset - 1)
            cur_key = series_key
            span_start = offset
            span_first = row
            span_has_meas = has_m
            span_max_pred = pred_v
        else:
            span_has_meas = span_has_meas or has_m
            span_max_pred = max(span_max_pred, pred_v)
    _flush_span(len(curve_rows) + 1)

    def span_key(span: _ChartSpan) -> tuple[int, int, float, int]:
        start, end, _, has_measurement, prediction = span
        return int(has_measurement), end - start + 1, prediction, -start

    def chart_key(item: tuple[tuple[str, str], _ChartSpan]) -> tuple[int, float, str, str]:
        (op_type, kernel), (start, end, _, _, prediction) = item
        return int(end - start + 1 < 2), -prediction, op_type, kernel

    selected = [(op_key, max(spans, key=span_key)) for op_key, spans in sorted(spans_by_op.items())]
    selected.sort(key=chart_key)
    chart_index_rows: list[list[_TableCell]] = []
    for chart_idx, ((op_type, kern), (r_start, r_end, rep, _has_m, _max_p)) in enumerate(selected[:max_charts]):
        sku_s = str(rep[col_i["Ascend SKU"]])
        model_s = str(rep[col_i["Model"]])
        phase_s = str(rep[col_i["Phase"]])
        arm_s = str(rep[col_i["Parallel Config"]])
        slice_s = str(rep[col_i["Fixed Slice"]])
        x_axis_s = str(rep[col_i["X Axis"]])
        grid_col = chart_idx % _OP_CHART_GRID_COLS
        grid_row = chart_idx // _OP_CHART_GRID_COLS
        c1 = anchor_col_start + grid_col * (_OP_CHART_COL_SPAN + _OP_CHART_COL_GAP)
        c2 = c1 + _OP_CHART_COL_SPAN
        r1 = 1 + grid_row * _OP_CHART_ROW_STRIDE
        r2 = r1 + _OP_CHART_ROW_SPAN
        cat_ref = f"{data_sheet_name}!${x_col}${r_start}:${x_col}${r_end}"
        chart_ws.add_line_chart(LineChartSpec(
            title=f"{op_type} ({kern}) | {sku_s} {phase_s} {slice_s}",
            x_title=x_axis_s,
            y_title="Duration (us)",
            anchor_from=(c1, r1),
            anchor_to=(c2, r2),
            series=(
                ChartSeries("Theoretical Roofline(us)", cat_ref, f"{data_sheet_name}!${theo_col}${r_start}:${theo_col}${r_end}", "1F4E78"),
                ChartSeries("Predicted Task Duration(us)", cat_ref, f"{data_sheet_name}!${pred_col}${r_start}:${pred_col}${r_end}", "E67E22"),
                ChartSeries("msprof P50(us)", cat_ref, f"{data_sheet_name}!${p50_col}${r_start}:${p50_col}${r_end}", "2E7D32"),
                ChartSeries("msprof P99(us)", cat_ref, f"{data_sheet_name}!${p99_col}${r_start}:${p99_col}${r_end}", "C62828"),
            ),
        ))
        chart_index_rows.append([
            chart_idx + 1,
            op_type,
            kern,
            sku_s,
            model_s,
            phase_s,
            arm_s,
            slice_s,
            x_axis_s,
            r_end - r_start + 1,
            f"{data_sheet_name}!A{r_start}:{last_col_l}{r_end}",
        ])
    return chart_index_rows


def _prepare_operator_scaling_curves_xlsx(
    catalog_index_rows: Sequence[Sequence[_TableCell]],
    all_op_curve_rows: Sequence[Sequence[_TableCell]],
) -> WorkbookParts:
    """Build standalone 3-sheet ``operators/Operator_Scaling_Curves.xlsx`` with native OOXML charts."""
    wb = Workbook()
    ws_idx = wb.create_sheet("Operator_Catalog_Index")
    _populate_table_sheet(ws_idx, OPERATOR_CATALOG_INDEX_COLUMNS, catalog_index_rows)
    ws_all = wb.create_sheet("All_Operator_Curves")
    _populate_table_sheet(ws_all, OPERATOR_SCALING_CURVE_COLUMNS, all_op_curve_rows)
    ws_charts = wb.create_sheet("Operator_Charts")
    chart_anchor_col = len(OPERATOR_CHART_INDEX_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS
    chart_idx_rows = _attach_operator_line_charts(
        ws_charts,
        "All_Operator_Curves",
        all_op_curve_rows,
        anchor_col_start=chart_anchor_col,
    )
    _populate_table_sheet(ws_charts, OPERATOR_CHART_INDEX_COLUMNS, chart_idx_rows)
    return wb.project()


def _populate_hardware_nominal_sheet(
    ws: Worksheet, nominal_rows: Sequence[Sequence[_TableCell]],
) -> None:
    _populate_table_sheet(ws, HW_NOMINAL_COLUMNS, nominal_rows)
    cube_idx = HW_NOMINAL_COLUMNS.index("Nominal Cube Peak(TFLOPS)") + 1
    vec_idx = HW_NOMINAL_COLUMNS.index("Nominal Vector Peak(TFLOPS)") + 1
    tot_idx = HW_NOMINAL_COLUMNS.index("Nominal Total Peak Cube+Vector(TFLOPS)") + 1
    cube_col = column_letter(cube_idx)
    vec_col = column_letter(vec_idx)
    for r_idx, row in enumerate(nominal_rows, start=2):
        ws.set_cell(r_idx, cube_idx, row[cube_idx - 1], style=STYLE_FLOAT2)
        ws.set_cell(r_idx, vec_idx, row[vec_idx - 1], style=STYLE_FLOAT2)
        ws.set_cell(
            r_idx,
            tot_idx,
            row[tot_idx - 1],
            formula=f"={cube_col}{r_idx}+{vec_col}{r_idx}",
            style=STYLE_FLOAT2,
        )


def _prepare_executive_summary_xlsx(
    nominal_rows: Sequence[Sequence[_TableCell]],
    step_rows: Sequence[Sequence[_TableCell]],
    catalog_rows: Sequence[Sequence[_TableCell]],
    operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
) -> WorkbookParts:
    wb = Workbook()
    ws_step = wb.create_sheet("Executive_Summary")
    _populate_table_sheet(ws_step, STEP_SUMMARY_COLUMNS, step_rows)
    adm_col = STEP_SUMMARY_COLUMNS.index("HBM Admissible") + 1
    for r_idx, row in enumerate(step_rows, start=2):
        if row[adm_col - 1] == "No":
            ws_step.set_cell(r_idx, adm_col, "No", style=STYLE_ALERT_HIGH)
    ws_hw = wb.create_sheet("Hardware_Nominal_Specs")
    _populate_hardware_nominal_sheet(ws_hw, nominal_rows)
    ws_cat = wb.create_sheet("Unique_Kernel_Catalog")
    _populate_table_sheet(ws_cat, CATALOG_COLUMNS, catalog_rows)
    ws_op_charts = wb.create_sheet("Operator_Scaling_Charts")
    _populate_table_sheet(ws_op_charts, OPERATOR_SCALING_CURVE_COLUMNS, operator_curve_rows)
    _attach_operator_line_charts(
        ws_op_charts,
        "Operator_Scaling_Charts",
        operator_curve_rows,
        anchor_col_start=len(OPERATOR_SCALING_CURVE_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS,
    )
    return wb.project()


def _first_contiguous_step_span(scaling_rows: Sequence[Sequence[_TableCell]]) -> tuple[int, int] | None:
    """Return 1-based ``(start_row, end_row)`` of the first clean single-slice Step Total curve."""
    first_slice: tuple[_TableCell, ...] | None = None
    start_row = 2
    end_row = 2
    for offset, row in enumerate(scaling_rows, start=2):
        if row[4] != "Step Total":
            if first_slice is not None:
                break
            continue
        slice_key = (row[0], row[1], row[2], row[3], row[6])
        if first_slice is None:
            first_slice = slice_key
            start_row = offset
            end_row = offset
        elif slice_key == first_slice:
            end_row = offset
        else:
            break
    if first_slice is None:
        return None
    return start_row, end_row


def _prepare_model_operator_breakdown_xlsx(
    nominal_rows: Sequence[Sequence[_TableCell]],
    model_step_rows: Sequence[Sequence[_TableCell]],
    model_op_rows: Sequence[OperatorMatrixRow],
    scaling_rows: Sequence[Sequence[_TableCell]],
    *,
    operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
    multi_stage: bool = False,
) -> WorkbookParts:
    """Build the five-sheet projection from evaluated rows and chart caches."""
    wb = Workbook()
    ws_step = wb.create_sheet("Step_Summary")
    _populate_table_sheet(ws_step, STEP_SUMMARY_COLUMNS, model_step_rows)
    ws_op = wb.create_sheet("Op_Breakdown")
    _populate_table_sheet(ws_op, OUTWARD_OP_COLUMNS, [
        _outward_op_row_values(row, multi_stage=multi_stage) for row in model_op_rows
    ])

    # Sheet 3: Scaling_Curves + Native OOXML Step-Level Line Charts (xl/charts/chart1..2.xml)
    ws_sc = wb.create_sheet("Scaling_Curves")
    _populate_table_sheet(ws_sc, SCALING_CURVE_COLUMNS, scaling_rows)
    if (step_span := _first_contiguous_step_span(scaling_rows)) is not None:
        chart_start, chart_end = step_span
        seq_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Sequence Length") + 1)
        theo_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Theoretical Roofline(us)") + 1)
        pred_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Predicted Task Duration(us)") + 1)
        p50_col_l = column_letter(SCALING_CURVE_COLUMNS.index("msprof Task Duration P50(us)") + 1)
        p99_col_l = column_letter(SCALING_CURVE_COLUMNS.index("msprof Task Duration P99(us)") + 1)
        mfu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("MFU(%)") + 1)
        mbu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("HBM Bandwidth Utilization(%)") + 1)
        model_mbu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Step Model MBU(%)") + 1)
        cat_ref = f"Scaling_Curves!${seq_col_l}${chart_start}:${seq_col_l}${chart_end}"
        ws_sc.add_line_chart(LineChartSpec(
            title="Latency Scaling: Theoretical Roofline vs Predicted vs msprof",
            x_title="Sequence Length (Tokens)",
            y_title="Duration (us)",
            anchor_from=(_STEP_CHART_ANCHOR_COL_START, _STEP_CHART_LAT_ROW_START),
            anchor_to=(_STEP_CHART_ANCHOR_COL_END, _STEP_CHART_LAT_ROW_END),
            series=(
                ChartSeries("Theoretical Roofline(us)", cat_ref, f"Scaling_Curves!${theo_col_l}${chart_start}:${theo_col_l}${chart_end}", "1F4E78"),
                ChartSeries("Predicted Task Duration(us)", cat_ref, f"Scaling_Curves!${pred_col_l}${chart_start}:${pred_col_l}${chart_end}", "E67E22"),
                ChartSeries("msprof P50(us)", cat_ref, f"Scaling_Curves!${p50_col_l}${chart_start}:${p50_col_l}${chart_end}", "2E7D32"),
                ChartSeries("msprof P99(us)", cat_ref, f"Scaling_Curves!${p99_col_l}${chart_start}:${p99_col_l}${chart_end}", "C62828"),
            ),
        ))
        ws_sc.add_line_chart(LineChartSpec(
            title="Hardware Efficiency Scaling: MFU(%) & HBM Utilization(%)",
            x_title="Sequence Length (Tokens)",
            y_title="Utilization (%)",
            anchor_from=(_STEP_CHART_ANCHOR_COL_START, _STEP_CHART_UTIL_ROW_START),
            anchor_to=(_STEP_CHART_ANCHOR_COL_END, _STEP_CHART_UTIL_ROW_END),
            series=(
                ChartSeries("MFU(%)", cat_ref, f"Scaling_Curves!${mfu_col_l}${chart_start}:${mfu_col_l}${chart_end}", "1F4E78"),
                ChartSeries("HBM Bandwidth Utilization(%)", cat_ref, f"Scaling_Curves!${mbu_col_l}${chart_start}:${mbu_col_l}${chart_end}", "2E7D32"),
                ChartSeries("Step Model MBU(%)", cat_ref, f"Scaling_Curves!${model_mbu_col_l}${chart_start}:${model_mbu_col_l}${chart_end}", "8E44AD"),
            ),
        ))

    # Sheet 4: Operator_Scaling_Charts (contiguous per-operator curves + native OOXML line charts)
    ws_op_charts = wb.create_sheet("Operator_Scaling_Charts")
    _populate_table_sheet(ws_op_charts, OPERATOR_SCALING_CURVE_COLUMNS, operator_curve_rows)
    _attach_operator_line_charts(
        ws_op_charts,
        "Operator_Scaling_Charts",
        operator_curve_rows,
        anchor_col_start=len(OPERATOR_SCALING_CURVE_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS,
    )
    ws_hw = wb.create_sheet("Hardware_Nominal_Specs")
    _populate_hardware_nominal_sheet(ws_hw, nominal_rows)
    return wb.project()


# ---------------------------------------------------------------------------
# Pure-English README.md & Interactive Zero-Dependency HTML Viewer
# ---------------------------------------------------------------------------

def _render_readme_md(
    manifest: OperatorMatrixManifest,
    nominal_rows: Sequence[Sequence[str | int | float]],
    *,
    unique_operator_count: int = 0,
    fabric_curve_point_count: int = 0,
) -> str:
    models = sorted({_sanitize_outward_str(s.model_id) for s in manifest.step_summaries} | {
        _sanitize_outward_str(r.model_id) for r in manifest.rows
    })
    lines: list[str] = [
        "# Ascend NPU Operator Performance Breakdown & Roofline Package",
        "",
        "## Package Layout",
        "",
        "- `manifest.json`: Machine-readable pure-English index of all workbooks, CSV tables, operator curves, and interactive explorer modes.",
        "- `hardware_nominal_specs.csv`: Un-derated public datasheet hardware nominal specifications per Ascend SKU.",
        "- `summary/Executive_Summary.xlsx` & `summary/model_step_summary.csv`: Cross-model step latency, MFU(%), Model MBU(%), Physical HBM Utilization(%), dual-peak HBM admissibility, and `Operator_Scaling_Charts` (per-operator native OOXML line charts).",
        "- `models/<model_id>/Operator_Breakdown.xlsx`: Per-model workbook containing `Step_Summary`, `Op_Breakdown`, `Scaling_Curves`, `Operator_Scaling_Charts`, and `Hardware_Nominal_Specs`.",
        "- `models/<model_id>/op_breakdown_matrix.csv` & `models/<model_id>/scaling_curves.csv`: Verbatim CANN `msprof`-aligned CSV tables.",
        f"- `operators/Operator_Scaling_Curves.xlsx` & `operators/operator_scaling_curves.csv`: Standalone all-operators scaling package covering all {unique_operator_count} unique canonical operators (including {fabric_curve_point_count} fabric interconnect collective ladder points over Message Bytes) with `Operator_Catalog_Index`, `All_Operator_Curves`, and `Operator_Charts` (native OOXML line charts per operator).",
        "- `operators/unique_kernel_catalog.csv`: Cross-model deduplicated unique kernel catalog ranked by aggregate exposed step time.",
        "- `charts/scaling_explorer.html`: Standalone zero-dependency interactive SVG chart viewer featuring both `By Model -> Operator` mode (with Parallel Config and Fixed Slice multi-series selectors) and `All Operators Catalog` mode (searchable across all model operators and fabric collectives).",
        "",
        "## Hardware Nominal Datasheet Specifications (Un-Derated, Utilization = 1.0)",
        "",
        "| Hardware SKU | Arch | AIC | AIV | HBM (GiB) | L2 (MiB) | UB (KiB) | Clock (MHz) | Nominal Cube Peak (TFLOPS) | Nominal Vector Peak (TFLOPS) | Nominal Total Peak Cube+Vector (TFLOPS) | INT8 Cube (TOPS) | FP8 Cube (TFLOPS) | HBM Peak (GB/s) | Intra-Node Link (GB/s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    hw_idx = {name: i for i, name in enumerate(HW_NOMINAL_COLUMNS)}
    for nr in nominal_rows:
        lines.append(
            f"| {nr[hw_idx['Hardware SKU']]} | {nr[hw_idx['Architecture']]} | {nr[hw_idx['AIC Cores']]} | "
            f"{nr[hw_idx['AIV Cores']]} | {nr[hw_idx['HBM Capacity(GiB)']]} | {nr[hw_idx['L2 Cache(MiB)']]} | "
            f"{nr[hw_idx['UB per Core(KiB)']]} | {nr[hw_idx['Nominal Clock(MHz)']]} | "
            f"{float(nr[hw_idx['Nominal Cube Peak(TFLOPS)']]):.2f} | "
            f"{float(nr[hw_idx['Nominal Vector Peak(TFLOPS)']]):.2f} | "
            f"{float(nr[hw_idx['Nominal Total Peak Cube+Vector(TFLOPS)']]):.2f} | "
            f"{nr[hw_idx['INT8 Cube Peak(TOPS)']]} | {nr[hw_idx['FP8 Cube Peak(TFLOPS)']]} | "
            f"{nr[hw_idx['HBM Peak(GB/s)']]} | {nr[hw_idx['Intra-Node Link Peak(GB/s)']]} |"
        )
    lines.extend([
        "",
        "## Roofline, MFU & MBU Definitions",
        "",
        "- **Nominal Cube Peak(TFLOPS)** and **Nominal Vector Peak(TFLOPS)** show the datasheet BF16/FP16 rates for the Cube and Vector units. Evaluated compute service uses the engine's per-dtype peaks `P_cube[dtype]` and `P_vec[dtype]`.",
        "- **Nominal Total Peak Cube+Vector(TFLOPS)**: `Nominal Cube Peak(TFLOPS) + Nominal Vector Peak(TFLOPS)`, reconciling pure unit peaks to headline Ascend datasheet totals (for example, `432.54 + 54.07 = 486.60 TFLOPS` on `Ascend950DT_9582` at `1650 MHz`, `270.34 + 16.90 = 287.23 TFLOPS` on `Ascend910B4-1` / `Ascend910_9362` at `1650 MHz`, `313.34 TFLOPS` on `Ascend910B3`, and `376.01 TFLOPS` on `Ascend910B2`).",
        "- **Theoretical Roofline(us)** shows the engine-sealed roofline ceiling on performance, expressed as a lower bound on time. Operator cells use the per-kernel physical service floors. Step cells use `max(T_resource_cut, T_critical_path)`, accounting for overlap.",
        "- **MFU(%)** uses `100 * T_cube / Duration_s`, with `T_cube = sum(FLOPs[dtype] / P_cube[dtype])`. **Vector Utilization(%)** uses `100 * T_vec / Duration_s`, with service normalized by the corresponding Vector rates.",
        "- **HBM Bandwidth Utilization(%)** uses `100 * T_bus / Duration_s` for the coupled two-row bus. `T_read = HBM_Read / B_hbm_read`, `T_write = HBM_Write / B_hbm_write`, and `T_bus = max(T_read + alpha*T_write, T_write + alpha*T_read)`.",
        "- **HBM Read MBU(%)** uses `100 * T_read / Duration_s`.",
        "- **Model MBU(%) (Step Level)** uses `100 * T_model_bus / StepDuration_s`. The coupled bus uses `ActiveWeights + KV_Read` for reads, `New_KV_Write` for writes, and aggregate directional rates over the sealed traffic ranks. **Model HBM Peak** is the effective bandwidth ceiling for that traffic mix.",
        "- **Comm Bandwidth Utilization(%)** uses the sealed link service time as a percentage of duration. **Achieved Bandwidth(GB/s)** shows sealed communication payload throughput or physical HBM throughput.",
        "",
        "## Verbatim CANN `msprof` Column Glossary",
        "",
        "- `Op Name`, `OP Type`, `Kernel Name`, `Accelerator Core` (`AI_CORE`, `AI_VECTOR_CORE`, `MIX_AIC`, `MIX_AIV`, `HCCL`, `DSA`), `Block Num`, `Mix Block Num`, `Stream ID`, `Input Shapes`, `Input Data Types`, `Input Formats`, `Output Shapes`, `Output Data Types`, `Output Formats`: Verbatim CANN `msprof` (`op_summary_*.csv`) field conventions.",
        "- `Predicted Task Duration(us)` vs `msprof Task Duration P50(us)` / `P99(us)`: Analytical duration compared against silicon `msprof` timing when attached.",
        "",
        f"## Included Models ({len(models)})",
        "",
        *[f"- `{m}`" for m in models],
        "",
    ])
    return "\n".join(lines)


def _render_bundle_manifest_json(
    *,
    model_ids: Sequence[str],
    skus: Sequence[str],
    unique_operator_count: int,
    unique_kernel_count: int,
    fabric_curve_point_count: int,
    campaign_attached: bool,
    manifest: OperatorMatrixManifest,
) -> str:
    def outward(record: JsonObject) -> JsonObject:
        names = {"cell_id": "cell", "equivalent_cell_id": "equivalent_cell", "op_id": "operator"}
        return {names.get(key, key): _sanitize_outward_str(value) if isinstance(value, str) else value
                for key, value in record.items()}

    doc: JsonObject = {
        "schema": _OUTWARD_BUNDLE_SCHEMA,
        "readme_md": "README.md",
        "hardware_nominal_specs_csv": "hardware_nominal_specs.csv",
        "summary": {
            "executive_summary_xlsx": "summary/Executive_Summary.xlsx",
            "model_step_summary_csv": "summary/model_step_summary.csv",
            "sheets": [
                "Executive_Summary",
                "Hardware_Nominal_Specs",
                "Unique_Kernel_Catalog",
                "Operator_Scaling_Charts",
            ],
        },
        "operators": {
            "unique_kernel_catalog_csv": "operators/unique_kernel_catalog.csv",
            "operator_scaling_curves_xlsx": "operators/Operator_Scaling_Curves.xlsx",
            "operator_scaling_curves_csv": "operators/operator_scaling_curves.csv",
            "sheets": [
                "Operator_Catalog_Index",
                "All_Operator_Curves",
                "Operator_Charts",
            ],
            "unique_operator_count": int(unique_operator_count),
            "unique_kernel_count": int(unique_kernel_count),
            "fabric_curve_point_count": int(fabric_curve_point_count),
        },
        "charts": {
            "scaling_explorer_html": "charts/scaling_explorer.html",
            "modes": ["By Model -> Operator", "All Operators Catalog"],
        },
        "models": [
            {
                "model_id": _sanitize_outward_str(mid),
                "operator_breakdown_xlsx": f"models/{_safe_model_dirname(mid)}/Operator_Breakdown.xlsx",
                "op_breakdown_matrix_csv": f"models/{_safe_model_dirname(mid)}/op_breakdown_matrix.csv",
                "scaling_curves_csv": f"models/{_safe_model_dirname(mid)}/scaling_curves.csv",
            }
            for mid in model_ids
        ],
        "skus": [_sanitize_outward_str(s) for s in skus],
        "campaign_attached": bool(campaign_attached),
        "cell_dispositions": [outward(cell.to_dict()) for cell in manifest.cell_dispositions],
        "hbm_receipts": [outward(receipt.to_dict()) for receipt in manifest.hbm_receipts],
        "operator_coverage": [outward(op.to_dict()) for op in manifest.operator_coverage],
    }
    return json.dumps(plain_json_object(doc), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _escape_script_json(obj: Sequence[dict[str, PlainJsonValue]]) -> str:
    return (
        json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_scaling_explorer_html(
    all_curve_rows: Sequence[Sequence[_TableCell]],
    all_operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
    operator_catalog_index: Sequence[Sequence[_TableCell]] = (),
) -> str:
    """[Cohesive-Pipeline] Render standalone zero-dependency pure-English SVG scaling explorer."""
    model_payload: list[dict[str, PlainJsonValue]] = []
    for r in all_curve_rows:
        model_payload.append({
            "model": str(r[0]),
            "sku": str(r[1]),
            "phase": str(r[2]),
            "arm": str(r[3]),
            "op": str(r[4]),
            "seq": int(r[5]),
            "batch": int(r[6]),
            "cliff": str(r[7]),
            "theo": float(r[8]),
            "pred": float(r[9]),
            "p50": float(r[10]) if r[10] != "" else None,
            "p99": float(r[11]) if r[11] != "" else None,
            "mfu": float(r[12]),
            "mbu": float(r[13]),
            "modelMbu": float(r[14]) if r[14] != "" else None,
            "mbuRd": float(r[15]) if r[15] != "" else None,
        })
    op_col = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    op_payload: list[dict[str, PlainJsonValue]] = []
    for r in all_operator_curve_rows:
        op_type = str(r[op_col["OP Type"]])
        kern = str(r[op_col["Kernel Name"]])
        op_payload.append({
            "opType": op_type,
            "kernel": kern,
            "opKey": f"{op_type} | {kern}",
            "core": str(r[op_col["Accelerator Core"]]),
            "sku": str(r[op_col["Ascend SKU"]]),
            "model": str(r[op_col["Model"]]),
            "phase": str(r[op_col["Phase"]]),
            "arm": str(r[op_col["Parallel Config"]]),
            "slice": str(r[op_col["Fixed Slice"]]),
            "xAxis": str(r[op_col["X Axis"]]),
            "xVal": int(r[op_col["X Value"]]),
            "inShapes": str(r[op_col["Input Shapes"]]),
            "outShapes": str(r[op_col["Output Shapes"]]),
            "theo": float(r[op_col["Theoretical Roofline(us)"]]),
            "pred": float(r[op_col["Predicted Task Duration(us)"]]),
            "p50": float(r[op_col["msprof P50(us)"]]) if r[op_col["msprof P50(us)"]] != "" else None,
            "p99": float(r[op_col["msprof P99(us)"]]) if r[op_col["msprof P99(us)"]] != "" else None,
            "bound": str(r[op_col["Roofline Bound"]]),
            "hbmRdMb": float(r[op_col["HBM Read(MB)"]]),
            "hbmWrMb": float(r[op_col["HBM Write(MB)"]]),
            "cubeUtil": float(r[op_col["Cube Utilization(%)"]]) if r[op_col["Cube Utilization(%)"]] != "" else None,
            "vecUtil": float(r[op_col["Vector Utilization(%)"]]) if r[op_col["Vector Utilization(%)"]] != "" else None,
            "bwGbS": float(r[op_col["Achieved Bandwidth(GB/s)"]]) if r[op_col["Achieved Bandwidth(GB/s)"]] != "" else None,
            "bwResource": r[op_col["Bandwidth Resource"]],
            "bwUnavailableReason": r[op_col["Bandwidth Unavailable Reason"]],
            "vecUnavailableReason": r[op_col["Vector Utilization Unavailable Reason"]],
        })
    idx_col = {name: i for i, name in enumerate(OPERATOR_CATALOG_INDEX_COLUMNS)}
    idx_payload: list[dict[str, PlainJsonValue]] = []
    for r in operator_catalog_index:
        op_type = str(r[idx_col["OP Type"]])
        kern = str(r[idx_col["Kernel Name"]])
        idx_payload.append({
            "opType": op_type,
            "kernel": kern,
            "opKey": f"{op_type} | {kern}",
            "core": str(r[idx_col["Accelerator Core"]]),
            "scope": str(r[idx_col["Scope"]]),
            "skuCount": int(r[idx_col["SKU Count"]]),
            "modelCount": int(r[idx_col["Model Count"]]),
            "seriesCount": int(r[idx_col["Curve Series Count"]]),
            "pointCount": int(r[idx_col["Data Points"]]),
            "xAxis": str(r[idx_col["X Axis"]]),
            "minX": int(r[idx_col["Min X"]]),
            "maxX": int(r[idx_col["Max X"]]),
            "minPred": float(r[idx_col["Min Predicted(us)"]]),
            "maxPred": float(r[idx_col["Max Predicted(us)"]]),
            "meanEff": float(r[idx_col["Mean Roofline Efficiency(%)"]]),
            "measCount": int(r[idx_col["Measured Points"]]),
            "meanApe": float(r[idx_col["Mean Prediction APE(%)"]]) if r[idx_col["Mean Prediction APE(%)"]] != "" else None,
            "bound": str(r[idx_col["Primary Roofline Bound"]]),
        })
    rows_json = _escape_script_json(model_payload)
    op_rows_json = _escape_script_json(op_payload)
    op_index_json = _escape_script_json(idx_payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ascend NPU Operator Scaling Explorer</title>
<style>
  :root {{ color-scheme:light; --bg:#f8fafc; --card:#fff; --fg:#0f172a; --muted:#475569; --border:#cbd5e1; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:20px; }}
  .topbar {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:20px; font-weight:600; }}
  .mode-tabs {{ display:inline-flex; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:3px; gap:4px; }}
  .mode-btn {{ background:transparent; color:var(--muted); border:none; border-radius:6px; padding:7px 14px; font-size:13px; font-weight:600; cursor:pointer; }}
  .mode-btn.active {{ background:#0284c7; color:#ffffff; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; background:var(--card); padding:14px; border-radius:8px; border:1px solid var(--border); margin-bottom:16px; }}
  .hidden {{ display:none !important; }}
  .ctrl {{ display:flex; flex-direction:column; gap:4px; min-width:148px; }}
  .ctrl.wide {{ min-width:240px; flex:1 1 240px; }}
  .ctrl label {{ font-size:11px; text-transform:uppercase; color:var(--muted); letter-spacing:0.04em; }}
  .ctrl select, .ctrl input {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr)); gap:16px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:14px; }}
  .panel h2 {{ margin:0 0 8px 0; font-size:15px; color:var(--fg); }}
  .legend {{ display:flex; flex-wrap:wrap; gap:12px; font-size:11px; color:var(--muted); margin-bottom:8px; min-height:18px; }}
  .swatch {{ display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:5px; }}
  .swatch.dashed {{ border-top:2px dashed; height:0; background:transparent !important; }}
  svg {{ width:100%; height:320px; display:block; }}
  .section-hdr {{ margin:18px 0 8px 0; font-size:14px; color:var(--muted); display:flex; justify-content:space-between; align-items:center; }}
  .table-wrap {{ overflow-x:auto; border-radius:8px; border:1px solid var(--border); background:var(--card); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; background:var(--card); }}
  th, td {{ padding:6px 10px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; background:#f1f5f9; }}
  tr.clickable {{ cursor:pointer; }}
  tr.clickable:hover {{ background:#e0f2fe; }}
  tr.selected-row {{ background:#dbeafe; }}
  .axis-scale {{ display:flex; align-items:center; gap:8px; font-size:13px; }}
  .empty-state {{ border-left:4px solid #b45309; padding:10px 14px; background:#fffbeb; color:#78350f; }}
  .chart-details {{ min-height:1.5em; font-size:12px; color:var(--muted); }}
  @media print {{
    body {{ padding:0; background:#fff; }}
    .controls, .mode-tabs, .axis-scale, .chart-details {{ display:none; }}
    .grid {{ display:block; }}
    .panel {{ break-inside:avoid; margin-bottom:12px; }}
    .table-wrap {{ overflow:visible; }}
  }}
</style>
</head>
<body>
<div class="topbar">
  <h1>Ascend NPU Operator &amp; Step Scaling Explorer</h1>
  <div class="mode-tabs" role="tablist">
    <button id="btnModeModel" type="button" class="mode-btn active" data-mode="model">By Model -&gt; Operator</button>
    <button id="btnModeCatalog" type="button" class="mode-btn" data-mode="catalog">All Operators Catalog</button>
  </div>
  <label class="axis-scale">X scale <select id="xScale"><option value="log2">Log2</option><option value="linear">Linear</option></select></label>
</div>
<p id="emptyState" class="empty-state" role="status" hidden></p>

<div id="modelControls" class="controls">
  <div class="ctrl"><label for="selModel">Model</label><select id="selModel"></select></div>
  <div class="ctrl"><label for="selSku">Hardware SKU</label><select id="selSku"></select></div>
  <div class="ctrl"><label for="selPhase">Phase</label><select id="selPhase"></select></div>
  <div class="ctrl"><label for="selArm">Parallel Config</label><select id="selArm"></select></div>
  <div class="ctrl wide"><label for="selOp">Operator Scope</label><select id="selOp"></select></div>
  <div class="ctrl"><label for="selAxis">X-Axis</label><select id="selAxis"><option value="seq">Sequence Length</option><option value="batch">Concurrency (Batch)</option></select></div>
  <div class="ctrl"><label id="lblFixedSlice" for="selFixedSlice">Batch Size</label><select id="selFixedSlice"></select></div>
</div>

<div id="catalogControls" class="controls hidden">
  <div class="ctrl wide"><label for="opSearch">Search Operators</label><input id="opSearch" type="search" placeholder="Filter OP Type, Kernel Name, Core, Bound..."></div>
  <div class="ctrl wide"><label for="catOp">Operator (OP Type | Kernel Name)</label><select id="catOp"></select></div>
  <div class="ctrl"><label for="catSku">Hardware SKU</label><select id="catSku"></select></div>
  <div class="ctrl"><label for="catPhase">Phase</label><select id="catPhase"></select></div>
  <div class="ctrl wide"><label for="catModelArm">Model / Parallel Config</label><select id="catModelArm"></select></div>
  <div class="ctrl"><label for="catSlice">Fixed Slice</label><select id="catSlice"></select></div>
</div>

<div class="grid">
  <div class="panel">
    <h2 id="latTitle">Latency Scaling (us): Theoretical Roofline vs Predicted vs msprof</h2>
    <div id="latLegend" class="legend"></div>
    <svg id="svgLatency" viewBox="0 0 640 320" role="img" aria-labelledby="latTitle"></svg>
    <div id="svgLatencyDetails" class="chart-details"></div>
  </div>
  <div class="panel">
    <h2 id="utilTitle">Hardware Efficiency Scaling (%): MFU &amp; HBM Bandwidth Utilization</h2>
    <div id="utilLegend" class="legend"></div>
    <svg id="svgUtil" viewBox="0 0 640 320" role="img" aria-labelledby="utilTitle"></svg>
    <div id="svgUtilDetails" class="chart-details"></div>
  </div>
</div>

<div id="catalogSummarySection" class="hidden">
  <div class="section-hdr">
    <span>All Operators Catalog Summary (click any operator to plot its scaling curves)</span>
    <span id="catSummaryCount"></span>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>OP Type</th><th>Kernel Name</th><th>Core</th><th>Scope</th><th>Curves</th>
          <th>Points</th><th>X Axis</th><th>Min Dur(us)</th><th>Max Dur(us)</th>
          <th>Roofline Eff(%)</th><th>Measured Pts</th><th>Mean APE(%)</th><th>Primary Bound</th>
        </tr>
      </thead>
      <tbody id="catSummaryBody"></tbody>
    </table>
  </div>
</div>

<div class="section-hdr">
  <span id="detailTableTitle">Active Scaling Points</span>
  <span id="detailTableCount"></span>
</div>
<div class="table-wrap">
  <table>
    <thead id="tblHead"></thead>
    <tbody id="tblBody"></tbody>
  </table>
</div>

<script>
const ROWS = {rows_json};
const OP_ROWS = {op_rows_json};
const OP_INDEX = {op_index_json};
const ALL_TOKEN = "__ALL__";
const ALL_MODELS_TOKEN = "__ALL_MODELS__";
const PALETTE = ["#b45309", "#0369a1", "#15803d", "#7e22ce", "#b91c1c", "#0f766e", "#be185d", "#854d0e", "#1d4ed8", "#be123c"];
const uniq = (arr) => Array.from(new Set(arr));
const SVG_NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs, text) => {{
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = String(text);
  return el;
}};
const fillSel = (el, items) => {{
  const prev = el.value;
  el.replaceChildren();
  const normalized = items.map(item => typeof item === "object" ? item : {{ value: String(item), label: String(item) }});
  for (const item of normalized) {{
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    el.appendChild(opt);
  }}
  if (normalized.some(it => it.value === prev)) el.value = prev;
}};
const fmtX = (v) => {{
  const n = Number(v);
  if (n >= 1048576 && n % 1048576 === 0) return `${{n / 1048576}}M`;
  if (n >= 1024 && n % 1024 === 0) return `${{n / 1024}}K`;
  return String(n);
}};

const btnModeModel = document.getElementById("btnModeModel");
const btnModeCatalog = document.getElementById("btnModeCatalog");
const modelControls = document.getElementById("modelControls");
const catalogControls = document.getElementById("catalogControls");
const catalogSummarySection = document.getElementById("catalogSummarySection");

const selModel = document.getElementById("selModel");
const selSku = document.getElementById("selSku");
const selPhase = document.getElementById("selPhase");
const selArm = document.getElementById("selArm");
const selOp = document.getElementById("selOp");
const selAxis = document.getElementById("selAxis");
const selFixedSlice = document.getElementById("selFixedSlice");
const lblFixedSlice = document.getElementById("lblFixedSlice");

const opSearch = document.getElementById("opSearch");
const catOp = document.getElementById("catOp");
const catSku = document.getElementById("catSku");
const catPhase = document.getElementById("catPhase");
const catModelArm = document.getElementById("catModelArm");
const catSlice = document.getElementById("catSlice");
const xScale = document.getElementById("xScale");
const displayNumber = (value, digits = 2) => value === null ? "-" : value.toFixed(digits);

function showEmptyState(count, sourceCount) {{
  const banner = document.getElementById("emptyState");
  banner.hidden = count > 0;
  banner.textContent = sourceCount
    ? "No scaling points match the current filters. Change the selected slice or search."
    : "No evaluated scaling points were recorded for this view.";
}}

let activeMode = "model";

function setLegend(el, seriesList) {{
  el.replaceChildren();
  for (const s of seriesList) {{
    if (!s.points?.some(point => Number.isFinite(point.y))) continue;
    const span = document.createElement("span");
    const sw = document.createElement("i");
    sw.className = s.dashed ? "swatch dashed" : "swatch";
    if (s.dashed) sw.style.borderTopColor = s.color;
    else sw.style.background = s.color;
    span.appendChild(sw);
    span.appendChild(document.createTextNode(s.label));
    el.appendChild(span);
  }}
}}

function dedupSortedSeries(rawPts) {{
  const byX = new Map();
  for (const pt of rawPts) {{
    if (pt.y === null || pt.y === undefined || Number.isNaN(pt.y)) continue;
    const prev = byX.get(pt.x);
    if (!prev || pt.y > prev.y) byX.set(pt.x, pt);
  }}
  return Array.from(byX.values()).sort((a, b) => a.x - b.x);
}}

function drawMultiSeriesChart(svg, seriesList, xAxisLabel, yAxisLabel, dualAxis = false) {{
  const W = 640, H = 320, L = 66, R = dualAxis ? 76 : 20, T = 14, B = 48;
  svg.replaceChildren();
  const details = document.getElementById(svg.id + "Details");
  details.textContent = "";
  svg.onpointermove = null;
  svg.onpointerleave = null;
  const series = seriesList.map(s => ({{ ...s, points: dedupSortedSeries(s.points) }})).filter(s => s.points.length);
  const ticks = uniq(series.flatMap(s => s.points.map(p => p.x))).sort((a, b) => a - b);
  if (!ticks.length) {{
    svg.appendChild(svgEl("text", {{ x: W / 2, y: H / 2, fill: "#475569", "text-anchor": "middle" }},
      "No evaluated points for this chart"));
    return;
  }}
  const log = xScale.value === "log2" && ticks[0] > 0;
  const scaleX = log ? Math.log2 : x => x;
  const xMin = scaleX(ticks[0]), xMax = scaleX(ticks[ticks.length - 1]);
  const xPos = x => xMax === xMin ? (L + W - R) / 2 : L + (scaleX(x) - xMin) / (xMax - xMin) * (W - L - R);
  let yMax = dualAxis ? 100 : 0;
  if (!dualAxis) {{
    for (const s of series) for (const point of s.points) yMax = Math.max(yMax, point.y);
    yMax = yMax > 0 ? yMax * 1.12 : 1;
  }}
  const rightMax = 4000;
  const yPos = (y, right = false) => H - B - (y / (right ? rightMax : yMax)) * (H - T - B);
  const text = (x, y, label, attrs = {{}}) => svg.appendChild(svgEl("text",
    {{ x, y, fill: "#475569", "text-anchor": "middle", "font-size": 11, ...attrs }}, label));
  for (let step = 0; step <= 4; step++) {{
    const value = yMax * step / 4, y = yPos(value);
    svg.appendChild(svgEl("line", {{ x1: L, y1: y, x2: W - R, y2: y, stroke: "#cbd5e1", "stroke-dasharray": "3,3" }}));
    text(L - 6, y + 4, value.toFixed(dualAxis ? 0 : 2), {{ "text-anchor": "end" }});
    if (dualAxis) text(W - R + 8, y + 4, rightMax * step / 4, {{ "text-anchor": "start" }});
  }}
  const tickStep = Math.max(1, Math.ceil(ticks.length / 9));
  ticks.forEach((x, i) => {{
    if (i % tickStep === 0 || i === ticks.length - 1) text(xPos(x), H - B + 16, fmtX(x));
  }});
  const axisMid = (T + H - B) / 2;
  text((L + W - R) / 2, H - 8, `${{xAxisLabel}} (${{log ? "Log2" : "Linear"}})`);
  text(14, axisMid, yAxisLabel, {{ transform: `rotate(-90 14 ${{axisMid}})` }});
  if (dualAxis) text(W - 14, axisMid, "Bandwidth (GB/s)", {{ transform: `rotate(90 ${{W - 14}} ${{axisMid}})` }});
  const clipId = svg.id + "Clip";
  const clip = svgEl("clipPath", {{ id: clipId }});
  clip.appendChild(svgEl("rect", {{ x: L - 4, y: T - 4, width: W - L - R + 8, height: H - T - B + 8 }}));
  svg.appendChild(clip);
  const curves = svgEl("g", {{ "clip-path": `url(#${{clipId}})` }});
  svg.appendChild(curves);
  const hoverValues = new Map();
  for (const s of series) {{
    const posY = p => yPos(p.y, s.axis === "right");
    const d = s.points.map((p, k) => `${{k === 0 ? "M" : "L"}}${{xPos(p.x).toFixed(1)}},${{posY(p).toFixed(1)}}`).join(" ");
    const pathAttrs = {{ d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, opacity: s.opacity || 1 }};
    if (s.dashed) pathAttrs["stroke-dasharray"] = "5,4";
    curves.appendChild(svgEl("path", pathAttrs));
    for (const point of s.points) {{
      const circle = svgEl("circle", {{ cx: xPos(point.x), cy: posY(point), r: s.radius || 3.2, fill: s.color }});
      circle.appendChild(svgEl("title", {{}}, `${{s.label}} @ ${{fmtX(point.x)}}: ${{point.y.toFixed(3)}}`));
      curves.appendChild(circle);
      if (!hoverValues.has(point.x)) hoverValues.set(point.x, []);
      hoverValues.get(point.x).push(`${{s.label}} ${{point.y.toFixed(3)}}`);
    }}
  }}
  const crosshair = svgEl("g", {{ visibility: "hidden", "pointer-events": "none", stroke: "#64748b", "stroke-dasharray": "4 3" }});
  const vertical = svgEl("line", {{ y1: T, y2: H - B }});
  const horizontal = svgEl("line", {{ x1: L, x2: W - R }});
  crosshair.append(vertical, horizontal);
  svg.appendChild(crosshair);
  const hideCrosshair = () => {{
    crosshair.setAttribute("visibility", "hidden");
    details.textContent = "";
  }};
  svg.onpointerleave = hideCrosshair;
  svg.onpointermove = event => {{
    const transform = svg.getScreenCTM();
    if (!transform) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
    if (point.x < L || point.x > W - R || point.y < T || point.y > H - B) {{
      hideCrosshair();
      return;
    }}
    const x = ticks.reduce((best, tick) => Math.abs(xPos(tick) - point.x) < Math.abs(xPos(best) - point.x) ? tick : best);
    vertical.setAttribute("x1", xPos(x));
    vertical.setAttribute("x2", xPos(x));
    horizontal.setAttribute("y1", point.y);
    horizontal.setAttribute("y2", point.y);
    crosshair.setAttribute("visibility", "visible");
    details.textContent = [fmtX(x), ...hoverValues.get(x)].join(" | ");
  }};
}}

function setTableHeader(cols) {{
  const thead = document.getElementById("tblHead");
  thead.replaceChildren();
  const tr = document.createElement("tr");
  for (const c of cols) {{
    const th = document.createElement("th");
    th.textContent = c;
    tr.appendChild(th);
  }}
  thead.appendChild(tr);
}}

function refreshModelSelectors() {{
  fillSel(selModel, uniq(ROWS.map(r => r.model)));
  const mRows = ROWS.filter(r => r.model === selModel.value);
  fillSel(selSku, uniq(mRows.map(r => r.sku)));
  const sRows = mRows.filter(r => r.sku === selSku.value);
  fillSel(selPhase, uniq(sRows.map(r => r.phase)));
  const pRows = sRows.filter(r => r.phase === selPhase.value);
  fillSel(selArm, uniq(pRows.map(r => r.arm)));
  const aRows = pRows.filter(r => r.arm === selArm.value);
  fillSel(selOp, uniq(aRows.map(r => r.op)));
  refreshModelFixedSlice();
}}

function refreshModelFixedSlice() {{
  const xKey = selAxis.value;
  const sliceKey = xKey === "seq" ? "batch" : "seq";
  lblFixedSlice.textContent = xKey === "seq" ? "Batch Size (Fixed Slice)" : "Sequence Length (Fixed Slice)";
  const base = ROWS.filter(r =>
    r.model === selModel.value &&
    r.sku === selSku.value &&
    r.phase === selPhase.value &&
    r.arm === selArm.value &&
    r.op === selOp.value
  );
  const slices = uniq(base.map(r => r[sliceKey])).sort((a, b) => a - b);
  const allLabel = xKey === "seq" ? "All Batches (Multi-Series)" : "All Seq Lengths (Multi-Series)";
  const prefix = xKey === "seq" ? "Batch" : "Seq";
  const opts = slices.map(v => ({{ value: String(v), label: `${{prefix}} = ${{fmtX(v)}}` }}));
  if (slices.length > 1) opts.unshift({{ value: ALL_TOKEN, label: allLabel }});
  else if (slices.length === 0) opts.push({{ value: ALL_TOKEN, label: allLabel }});
  fillSel(selFixedSlice, opts);
  renderModelMode();
}}

function renderModelMode() {{
  const xKey = selAxis.value;
  const sliceKey = xKey === "seq" ? "batch" : "seq";
  const xLabel = xKey === "seq" ? "Sequence Length (Tokens)" : "Concurrency (Batch Size)";
  const prefix = xKey === "seq" ? "Batch" : "Seq";
  const base = ROWS.filter(r =>
    r.model === selModel.value &&
    r.sku === selSku.value &&
    r.phase === selPhase.value &&
    r.arm === selArm.value &&
    r.op === selOp.value
  );
  const sliceVal = selFixedSlice.value;
  const latSeries = [];
  const utilSeries = [];
  let tableRows = [];

  if (sliceVal === ALL_TOKEN) {{
    const slices = uniq(base.map(r => r[sliceKey])).sort((a, b) => a - b);
    slices.forEach((sv, idx) => {{
      const col = PALETTE[idx % PALETTE.length];
      const sub = base.filter(r => r[sliceKey] === sv).sort((a, b) => a[xKey] - b[xKey]);
      tableRows.push(...sub);
      latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} Predicted(us)`, color: col, points: sub.map(p => ({{ x: p[xKey], y: p.pred }})) }});
      latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} Roofline(us)`, color: col, dashed: true, width: 1.5, opacity: 0.65, radius: 2.2, points: sub.map(p => ({{ x: p[xKey], y: p.theo }})) }});
      const meas = sub.filter(p => p.p50 !== null);
      if (meas.length) latSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} msprof P50(us)`, color: "#22c55e", dashed: true, width: 1.8, radius: 4.0, points: meas.map(p => ({{ x: p[xKey], y: p.p50 }})) }});
      utilSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} HBM Util(%)`, color: col, points: sub.map(p => ({{ x: p[xKey], y: p.mbu }})) }});
      utilSeries.push({{ label: `${{prefix}}=${{fmtX(sv)}} MFU(%)`, color: col, dashed: true, width: 1.5, opacity: 0.65, radius: 2.2, points: sub.map(p => ({{ x: p[xKey], y: p.mfu }})) }});
    }});
  }} else {{
    const targetSlice = Number(sliceVal);
    const sub = base.filter(r => r[sliceKey] === targetSlice).sort((a, b) => a[xKey] - b[xKey]);
    tableRows = sub;
    latSeries.push(
      {{ label: "Theoretical Roofline(us)", color: "#38bdf8", dashed: true, points: sub.map(p => ({{ x: p[xKey], y: p.theo }})) }},
      {{ label: "Predicted Task Duration(us)", color: "#f59e0b", points: sub.map(p => ({{ x: p[xKey], y: p.pred }})) }},
      {{ label: "msprof P50(us)", color: "#22c55e", points: sub.filter(p => p.p50 !== null).map(p => ({{ x: p[xKey], y: p.p50 }})) }},
      {{ label: "msprof P99(us)", color: "#ef4444", points: sub.filter(p => p.p99 !== null).map(p => ({{ x: p[xKey], y: p.p99 }})) }},
    );
    utilSeries.push(
      {{ label: "MFU(%)", color: "#38bdf8", points: sub.map(p => ({{ x: p[xKey], y: p.mfu }})) }},
      {{ label: "HBM Bandwidth Utilization(%)", color: "#22c55e", points: sub.map(p => ({{ x: p[xKey], y: p.mbu }})) }},
      {{ label: "Step Model MBU(%)", color: "#b45309", points: sub.map(p => ({{ x: p[xKey], y: p.modelMbu }})) }},
      {{ label: "HBM Read MBU(%)", color: "#7e22ce", points: sub.map(p => ({{ x: p[xKey], y: p.mbuRd }})) }},
    );
  }}

  document.getElementById("latTitle").textContent = `Latency Scaling (us): ${{selOp.value || ""}}`;
  document.getElementById("utilTitle").textContent = "Hardware Efficiency Scaling (%): MFU & HBM Bandwidth Utilization";
  setLegend(document.getElementById("latLegend"), latSeries);
  setLegend(document.getElementById("utilLegend"), utilSeries);
  drawMultiSeriesChart(document.getElementById("svgLatency"), latSeries, xLabel, "Duration (us)");
  drawMultiSeriesChart(document.getElementById("svgUtil"), utilSeries, xLabel, "Utilization (%)", true);
  showEmptyState(tableRows.length, ROWS.length);

  setTableHeader(["Parallel Config", "Schedule Cliff", "Seq Len", "Batch", "Theoretical(us)", "Predicted(us)", "msprof P50(us)", "msprof P99(us)", "MFU(%)", "HBM Util(%)", "Step Model MBU(%)", "HBM Read MBU(%)"]);
  document.getElementById("detailTableTitle").textContent = `Model Operator Points: ${{selModel.value}} / ${{selOp.value}}`;
  document.getElementById("detailTableCount").textContent = `${{tableRows.length}} points`;
  const tbody = document.getElementById("tblBody");
  tbody.replaceChildren();
  for (const p of tableRows) {{
    const tr = document.createElement("tr");
    const cells = [
      p.arm, p.cliff, p.seq, p.batch, p.theo.toFixed(3), p.pred.toFixed(3),
      p.p50 === null ? "-" : p.p50.toFixed(3), p.p99 === null ? "-" : p.p99.toFixed(3),
      p.mfu.toFixed(2), p.mbu.toFixed(2), displayNumber(p.modelMbu), displayNumber(p.mbuRd),
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }}
}}

function filteredCatalogIndex() {{
  const q = (opSearch.value || "").trim().toLowerCase();
  if (!q) return OP_INDEX;
  return OP_INDEX.filter(item =>
    item.opType.toLowerCase().includes(q) ||
    item.kernel.toLowerCase().includes(q) ||
    item.core.toLowerCase().includes(q) ||
    item.scope.toLowerCase().includes(q) ||
    item.bound.toLowerCase().includes(q)
  );
}}

function renderCatalogSummaryTable(items) {{
  document.getElementById("catSummaryCount").textContent = `${{items.length}} / ${{OP_INDEX.length}} canonical operators`;
  const tbody = document.getElementById("catSummaryBody");
  tbody.replaceChildren();
  for (const item of items) {{
    const tr = document.createElement("tr");
    tr.className = item.opKey === catOp.value ? "clickable selected-row" : "clickable";
    const cells = [
      item.opType, item.kernel, item.core, item.scope, item.seriesCount,
      item.pointCount, item.xAxis, item.minPred.toFixed(3), item.maxPred.toFixed(3),
      item.meanEff.toFixed(2), item.measCount, item.meanApe === null ? "-" : item.meanApe.toFixed(2), item.bound,
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tr.addEventListener("click", () => {{
      catOp.value = item.opKey;
      refreshCatalogCascades();
    }});
    tbody.appendChild(tr);
  }}
}}

function refreshCatalogOperators() {{
  const items = filteredCatalogIndex();
  fillSel(catOp, items.map(it => ({{ value: it.opKey, label: `${{it.opType}} | ${{it.kernel}} (${{it.pointCount}} pts)` }})));
  refreshCatalogCascades();
}}

function refreshCatalogCascades() {{
  const opRows = OP_ROWS.filter(r => r.opKey === catOp.value);
  fillSel(catSku, uniq(opRows.map(r => r.sku)));
  const sRows = opRows.filter(r => r.sku === catSku.value);
  const phases = uniq(sRows.map(r => r.phase));
  const phaseOpts = phases.map(p => ({{ value: p, label: p }}));
  if (phases.length > 1) phaseOpts.unshift({{ value: ALL_TOKEN, label: "All Phases" }});
  fillSel(catPhase, phaseOpts);
  const pRows = catPhase.value === ALL_TOKEN ? sRows : sRows.filter(r => r.phase === catPhase.value);
  const maKeys = uniq(pRows.map(r => `${{r.model}} | ${{r.arm}}`));
  const maOpts = maKeys.map(k => ({{ value: k, label: k }}));
  if (maKeys.length > 1) maOpts.unshift({{ value: ALL_MODELS_TOKEN, label: "All Models Overlay" }});
  fillSel(catModelArm, maOpts);
  const maRows = catModelArm.value === ALL_MODELS_TOKEN ? pRows : pRows.filter(r => `${{r.model}} | ${{r.arm}}` === catModelArm.value);
  const slices = uniq(maRows.map(r => r.slice));
  const sliceOpts = slices.map(s => ({{ value: s, label: s }}));
  if (slices.length > 1) sliceOpts.unshift({{ value: ALL_TOKEN, label: "All Slices (Multi-Series)" }});
  fillSel(catSlice, sliceOpts);
  renderCatalogMode();
}}

function renderCatalogMode() {{
  renderCatalogSummaryTable(filteredCatalogIndex());
  let pts = OP_ROWS.filter(r => r.opKey === catOp.value && r.sku === catSku.value);
  if (catPhase.value && catPhase.value !== ALL_TOKEN) pts = pts.filter(r => r.phase === catPhase.value);
  if (catModelArm.value && catModelArm.value !== ALL_MODELS_TOKEN) pts = pts.filter(r => `${{r.model}} | ${{r.arm}}` === catModelArm.value);
  if (catSlice.value && catSlice.value !== ALL_TOKEN) pts = pts.filter(r => r.slice === catSlice.value);

  const groups = new Map();
  for (const p of pts) {{
    const gKey = `${{p.model}} | ${{p.arm}} | ${{p.phase}} | ${{p.slice}}`;
    if (!groups.has(gKey)) groups.set(gKey, []);
    groups.get(gKey).push(p);
  }}
  const xAxes = uniq(pts.map(p => p.xAxis));
  const xAxisTitle = xAxes.length ? xAxes.join(" / ") : "Tokens / Message Bytes";
  const latSeries = [];
  const utilSeries = [];

  if (groups.size === 1) {{
    const onlyPts = Array.from(groups.values())[0].sort((a, b) => a.xVal - b.xVal);
    latSeries.push(
      {{ label: "Theoretical Roofline(us)", color: "#38bdf8", dashed: true, points: onlyPts.map(p => ({{ x: p.xVal, y: p.theo }})) }},
      {{ label: "Predicted Task Duration(us)", color: "#f59e0b", points: onlyPts.map(p => ({{ x: p.xVal, y: p.pred }})) }},
      {{ label: "msprof P50(us)", color: "#22c55e", points: onlyPts.filter(p => p.p50 !== null).map(p => ({{ x: p.xVal, y: p.p50 }})) }},
      {{ label: "msprof P99(us)", color: "#ef4444", points: onlyPts.filter(p => p.p99 !== null).map(p => ({{ x: p.xVal, y: p.p99 }})) }},
    );
    utilSeries.push(
      {{ label: "Cube Utilization(%)", color: "#38bdf8", points: onlyPts.map(p => ({{ x: p.xVal, y: p.cubeUtil }})) }},
      {{ label: "Vector Utilization(%)", color: "#a855f7", points: onlyPts.map(p => ({{ x: p.xVal, y: p.vecUtil }})) }},
      {{ label: "Achieved Bandwidth(GB/s)", axis: "right", color: "#22c55e", points: onlyPts.map(p => ({{ x: p.xVal, y: p.bwGbS }})) }},
    );
  }} else {{
    let gIdx = 0;
    for (const [gKey, gPts] of groups.entries()) {{
      const col = PALETTE[gIdx % PALETTE.length];
      gIdx += 1;
      const sorted = [...gPts].sort((a, b) => a.xVal - b.xVal);
      latSeries.push({{ label: `${{gKey}} Pred(us)`, color: col, points: sorted.map(p => ({{ x: p.xVal, y: p.pred }})) }});
      latSeries.push({{ label: `${{gKey}} Roofline(us)`, color: col, dashed: true, width: 1.4, opacity: 0.55, radius: 2.0, points: sorted.map(p => ({{ x: p.xVal, y: p.theo }})) }});
      const meas = sorted.filter(p => p.p50 !== null);
      if (meas.length) latSeries.push({{ label: `${{gKey}} msprof P50(us)`, color: "#22c55e", dashed: true, width: 1.8, radius: 4.0, points: meas.map(p => ({{ x: p.xVal, y: p.p50 }})) }});
      utilSeries.push({{ label: `${{gKey}} Achieved BW(GB/s)`, axis: "right", color: col, points: sorted.map(p => ({{ x: p.xVal, y: p.bwGbS }})) }});
    }}
  }}

  document.getElementById("latTitle").textContent = `Operator Latency Scaling (us): ${{catOp.value || ""}}`;
  document.getElementById("utilTitle").textContent = "Operator Utilization (%) & Achieved Bandwidth (GB/s)";
  setLegend(document.getElementById("latLegend"), latSeries);
  setLegend(document.getElementById("utilLegend"), utilSeries);
  drawMultiSeriesChart(document.getElementById("svgLatency"), latSeries, xAxisTitle, "Duration (us)");
  drawMultiSeriesChart(document.getElementById("svgUtil"), utilSeries, xAxisTitle, "Utilization (%)", true);
  showEmptyState(pts.length, OP_ROWS.length);

  setTableHeader(["Model", "Phase", "Parallel Config", "Fixed Slice", "X Axis", "X Value", "Theoretical(us)", "Predicted(us)", "msprof P50(us)", "msprof P99(us)", "Cube Util(%)", "Vector Util(%)", "Achieved BW(GB/s)", "Roofline Bound"]);
  document.getElementById("detailTableTitle").textContent = `Operator Curve Points: ${{catOp.value || ""}}`;
  const sortedAll = [...pts].sort((a, b) => a.model.localeCompare(b.model) || a.arm.localeCompare(b.arm) || a.slice.localeCompare(b.slice) || a.xVal - b.xVal);
  document.getElementById("detailTableCount").textContent = `${{sortedAll.length}} points`;
  const tbody = document.getElementById("tblBody");
  tbody.replaceChildren();
  for (const p of sortedAll) {{
    const tr = document.createElement("tr");
    const cells = [
      p.model, p.phase, p.arm, p.slice, p.xAxis, fmtX(p.xVal),
      p.theo.toFixed(3), p.pred.toFixed(3),
      p.p50 === null ? "-" : p.p50.toFixed(3), p.p99 === null ? "-" : p.p99.toFixed(3),
      displayNumber(p.cubeUtil), displayNumber(p.vecUtil), displayNumber(p.bwGbS), p.bound,
    ];
    for (const val of cells) {{
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    }}
    tbody.appendChild(tr);
  }}
}}

function setMode(mode) {{
  activeMode = mode;
  btnModeModel.classList.toggle("active", mode === "model");
  btnModeCatalog.classList.toggle("active", mode === "catalog");
  modelControls.classList.toggle("hidden", mode !== "model");
  catalogControls.classList.toggle("hidden", mode !== "catalog");
  catalogSummarySection.classList.toggle("hidden", mode !== "catalog");
  if (mode === "model") refreshModelSelectors();
  else refreshCatalogOperators();
}}

btnModeModel.addEventListener("click", () => setMode("model"));
btnModeCatalog.addEventListener("click", () => setMode("catalog"));
[selModel, selSku, selPhase, selArm].forEach(el => el.addEventListener("change", refreshModelSelectors));
[selOp, selAxis].forEach(el => el.addEventListener("change", refreshModelFixedSlice));
selFixedSlice.addEventListener("change", renderModelMode);

opSearch.addEventListener("input", refreshCatalogOperators);
[catOp, catSku, catPhase, catModelArm].forEach(el => el.addEventListener("change", refreshCatalogCascades));
catSlice.addEventListener("change", renderCatalogMode);
xScale.addEventListener("change", () => activeMode === "model" ? renderModelMode() : renderCatalogMode());

setMode("model");
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Main Export Entrypoint (Outward Package + Optional .tar.gz + Separate Plan)
# ---------------------------------------------------------------------------

def _assert_separate_bench_plan_dir(out_dir: Path, bench_plan_dir: Path) -> None:
    resolved_out = out_dir.resolve()
    resolved_plan = bench_plan_dir.resolve()
    if resolved_plan == resolved_out or resolved_out in resolved_plan.parents:
        raise ModelingError(
            "bench_plan_dir_must_be_outside_outward_bundle:pass_separate_directory"
        )


def _package_tar_gz(bundle_dir: Path, files: Sequence[Path]) -> Path:
    tar_path = bundle_dir.with_name(f"{bundle_dir.name}.tar.gz")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{bundle_dir.name}.", suffix=".tar.gz", dir=tar_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tf:
            for item in sorted({p.resolve() for p in files}, key=Path.as_posix):
                arcname = f"{bundle_dir.name}/{item.relative_to(bundle_dir.resolve()).as_posix()}"
                tf.add(item, arcname=arcname, recursive=False)
        os.replace(tmp_path, tar_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return tar_path


@dataclass(frozen=True, slots=True)
class MatrixExportProjection:
    """Frozen matrix workbook parts, public tables and timing-free plan documents."""

    files: tuple[tuple[str, bytes | WorkbookParts], ...]
    plans: tuple[tuple[str, bytes], ...]
    legacy_plans: tuple[tuple[str, bytes], ...]
    summary: MatrixExportReceipt
    lang: Literal["en", "zh"] = "en"


def prepare_operator_matrix(
    manifest: OperatorMatrixManifest,
    *,
    plans: tuple[tuple[str, bytes], ...] = (),
    legacy_plans: tuple[tuple[str, bytes], ...] = (),
    plan_only: bool = False,
    fabric_points: Sequence[FabricOperatorCurvePoint] = (),
    lang: Literal["en", "zh"] = "en",
) -> MatrixExportProjection:
    """[Cohesive-Pipeline] Materialize matrix tables, chart series and workbook caches."""
    admitted = sum(step.admissible for step in manifest.step_summaries)
    if not admitted:
        plans = legacy_plans = ()
    acquisition_cases = fabric_cases = 0
    for _, data in plans:
        document: PlainJsonValue = json.loads(data)
        if not isinstance(document, dict) or not isinstance(cases := document["cases"], list):
            raise ValueError("invalid_matrix_plan_cases")
        acquisition_cases += len(cases)
        for case in cases:
            if not isinstance(case, dict) or not isinstance(uid := case["acquisition_uid"], str):
                raise ValueError("invalid_matrix_acquisition_uid")
            fabric_cases += uid.startswith("acq-fab-")
    summary = MatrixExportReceipt(
        out_dir="", tar_gz_path=None, bench_plan_paths=(), compat_v1_paths=(),
        model_count=len({s.model_id for s in manifest.step_summaries}),
        sku_count=len(manifest.nominal_specs), row_count=len(manifest.rows),
        step_count=len(manifest.step_summaries),
        unique_kernel_count=len({r.bench_case_id for r in manifest.rows}),
        sanitization_passed=True,
        cell_dispositions=manifest.cell_dispositions,
        hbm_receipts=manifest.hbm_receipts,
        admitted_cell_count=admitted,
        acquisition_case_count=acquisition_cases,
        fabric_acquisition_case_count=fabric_cases,
    )
    if plan_only and summary.admitted_cell_count:
        return MatrixExportProjection((), plans, legacy_plans, summary, lang)
    files: list[tuple[str, bytes | WorkbookParts]] = []
    multi_stage = len(manifest.spec.stages) > 1 or len({r.stage for r in manifest.rows}) > 1
    stage_by_cell = {r.cell_id: r.stage for r in manifest.rows}
    receipt_by_cell = {r.cell_id: r for r in manifest.hbm_receipts if r.cell_id}
    nominal_rows = [_nominal_spec_row(spec) for _, spec in sorted(manifest.nominal_specs.items())]
    step_rows = [
        _step_summary_row(
            step, receipt_by_cell.get(step.cell_id),
            stage=stage_by_cell.get(step.cell_id, "before"), multi_stage=multi_stage,
        )
        for step in manifest.step_summaries
    ]
    catalog_rows = _build_unique_kernel_catalog(manifest)

    all_operator_curve_rows = _build_operator_scaling_curves(
        manifest.rows,
        fabric_points=fabric_points,
        multi_stage=multi_stage,
    )
    operator_catalog_index = _build_operator_catalog_index(all_operator_curve_rows)

    rows_by_model: dict[str, list[OperatorMatrixRow]] = defaultdict(list)
    steps_by_model: dict[str, list[StepSummary]] = defaultdict(list)
    for row in manifest.rows:
        rows_by_model[row.model_id].append(row)
    for step in manifest.step_summaries:
        steps_by_model[step.model_id].append(step)
    model_ids = sorted(set(rows_by_model) | set(steps_by_model))

    files.extend((
        ("README.md", _render_readme_md(
            manifest, nominal_rows, unique_operator_count=len(operator_catalog_index),
            fabric_curve_point_count=len(fabric_points),
        ).encode()),
        ("manifest.json", _render_bundle_manifest_json(
            model_ids=model_ids, skus=sorted(manifest.nominal_specs),
            unique_operator_count=len(operator_catalog_index), unique_kernel_count=len(catalog_rows),
            fabric_curve_point_count=len(fabric_points), campaign_attached=manifest.campaign_id.present,
            manifest=manifest,
        ).encode()),
        ("hardware_nominal_specs.csv", _csv_bytes(HW_NOMINAL_COLUMNS, nominal_rows)),
        ("summary/model_step_summary.csv", _csv_bytes(STEP_SUMMARY_COLUMNS, step_rows)),
        ("summary/Executive_Summary.xlsx", _prepare_executive_summary_xlsx(
            nominal_rows, step_rows, catalog_rows, all_operator_curve_rows,
        )),
    ))

    all_curve_rows: list[list[_TableCell]] = []
    for model_id in model_ids:
        model_dir = f"models/{_safe_model_dirname(model_id)}"
        model_rows = rows_by_model[model_id]
        model_steps = steps_by_model[model_id]
        model_step_rows = [
            _step_summary_row(
                step, receipt_by_cell.get(step.cell_id),
                stage=stage_by_cell.get(step.cell_id, "before"), multi_stage=multi_stage,
            )
            for step in model_steps
        ]
        model_curve_rows = _build_scaling_curve_rows(
            model_rows, model_steps, stage_by_cell=stage_by_cell, multi_stage=multi_stage,
        )
        operator_curve_rows = _build_operator_scaling_curves(
            model_rows, multi_stage=multi_stage,
        )
        all_curve_rows.extend(model_curve_rows)
        files.extend((
            (f"{model_dir}/op_breakdown_matrix.csv", _csv_bytes(OUTWARD_OP_COLUMNS, [
                _outward_op_row_values(row, multi_stage=multi_stage) for row in model_rows
            ])),
            (f"{model_dir}/scaling_curves.csv", _csv_bytes(SCALING_CURVE_COLUMNS, model_curve_rows)),
            (f"{model_dir}/Operator_Breakdown.xlsx", _prepare_model_operator_breakdown_xlsx(
                nominal_rows, model_step_rows, model_rows, model_curve_rows,
                operator_curve_rows=operator_curve_rows, multi_stage=multi_stage,
            )),
        ))

    files.extend((
        ("operators/unique_kernel_catalog.csv", _csv_bytes(CATALOG_COLUMNS, catalog_rows)),
        ("operators/operator_scaling_curves.csv", _csv_bytes(OPERATOR_SCALING_CURVE_COLUMNS, all_operator_curve_rows)),
        ("operators/Operator_Scaling_Curves.xlsx", _prepare_operator_scaling_curves_xlsx(
            operator_catalog_index, all_operator_curve_rows,
        )),
        ("charts/scaling_explorer.html", _render_scaling_explorer_html(
            all_curve_rows, all_operator_curve_rows, operator_catalog_index,
        ).encode()),
    ))
    summary = replace(
        summary, model_count=len(model_ids), unique_kernel_count=len(catalog_rows),
        unique_operator_count=len(operator_catalog_index), fabric_curve_point_count=len(fabric_points),
        operator_curves_xlsx_path="operators/Operator_Scaling_Curves.xlsx",
        operator_curves_csv_path="operators/operator_scaling_curves.csv", manifest_json_path="manifest.json",
    )
    return MatrixExportProjection(tuple(files), plans, legacy_plans, summary, lang)


def _check_projection_file(name: str, data: bytes | WorkbookParts, *, allow_cjk: bool) -> None:
    if isinstance(data, WorkbookParts):
        for member, text in data.entries:
            if len(text.encode()) > _MAX_SCAN_BYTES:
                raise ModelingError(f"outward_xml_too_large:{name}!{member}")
            _scan_text_for_violations(text, context=f"{name}!{member}", allow_cjk=allow_cjk)
        return
    if len(data) > _MAX_SCAN_BYTES:
        raise ModelingError(f"outward_file_too_large:{name}")
    _scan_text_for_violations(data.decode(), context=name, allow_cjk=allow_cjk)


def _export_matrix_file(destination: Path, data: bytes | WorkbookParts) -> None:
    if isinstance(data, WorkbookParts):
        data.save(destination)
    else:
        atomic_write_bytes(destination, data)


def export_operator_matrix(
    projection: MatrixExportProjection,
    out_dir: str | Path,
    *,
    emit_bench_plan_dir: str | Path | None = None,
    tar_gz: bool = False,
) -> MatrixExportReceipt:
    """Write prepared matrix files and optional blind plans atomically per file."""
    root = Path(out_dir)
    plan_root = Path(emit_bench_plan_dir) if emit_bench_plan_dir is not None else root
    if projection.files and (projection.plans or projection.legacy_plans):
        _assert_separate_bench_plan_dir(root, plan_root)
    for name, data in projection.files:
        _check_projection_file(name, data, allow_cjk=(projection.lang == "zh"))
    emitted = []
    for name, data in projection.files:
        destination = root / name
        _export_matrix_file(destination, data)
        emitted.append(destination)
    archive_path = _package_tar_gz(root, emitted) if emitted and tar_gz else None
    for name, data in (*projection.plans, *projection.legacy_plans):
        atomic_write_bytes(plan_root / name, data)
    summary = projection.summary
    return replace(
        summary, out_dir=str(root if emitted else plan_root),
        tar_gz_path=str(archive_path) if archive_path is not None else None,
        bench_plan_paths=tuple(str(plan_root / name) for name, _ in projection.plans),
        compat_v1_paths=tuple(str(plan_root / name) for name, _ in projection.legacy_plans),
        operator_curves_xlsx_path=str(root / summary.operator_curves_xlsx_path) if summary.operator_curves_xlsx_path else None,
        operator_curves_csv_path=str(root / summary.operator_curves_csv_path) if summary.operator_curves_csv_path else None,
        manifest_json_path=str(root / summary.manifest_json_path) if summary.manifest_json_path else None,
    )


__all__ = [
    "CATALOG_COLUMNS",
    "HW_NOMINAL_COLUMNS",
    "OPERATOR_CATALOG_INDEX_COLUMNS",
    "OPERATOR_CHART_INDEX_COLUMNS",
    "OPERATOR_SCALING_CURVE_COLUMNS",
    "OUTWARD_OP_COLUMNS",
    "SCALING_CURVE_COLUMNS",
    "STEP_SUMMARY_COLUMNS",
    "MatrixExportReceipt",
    "assert_zero_internal_jargon",
    "export_operator_matrix",
]
