# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Outward column layouts, receipt fields and public text sanitization."""
from __future__ import annotations

import csv
import io
import ipaddress
import re
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.bench_matrix import (
    BYTES_PER_GB,
    BenchJson,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    StepSummary,
    assert_no_outward_internal_tokens,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import matrix_hbm_bytes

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

def _reported_peak(rates: Mapping[str, float], *keys: str) -> Slot[float]:
    """Resolve only synonymous channels or precisions explicitly named by a column."""
    for key in keys:
        if key in rates:
            return Slot.of(rates[key])
    return Slot.empty()


def _peak_cell(rate: Slot[float], unit: float = 1.0, decimals: int = 0) -> _TableCell:
    if not rate.present:
        return ""
    return round(rate.value / unit, decimals) if decimals else rate.value


def _nominal_spec_row(spec: HardwareNominalSpec) -> list[_TableCell]:
    peaks = spec.cube_peaks_flops_per_s
    links = spec.raw_link_peaks_bytes_per_s
    cube = _reported_peak(peaks, "bf16", "fp16")
    int8 = _reported_peak(peaks, "int8")
    fp8 = _reported_peak(peaks, "fp8_e4m3", "fp8_e5m2")
    vec_fma_flops = float(spec.vector_peak_ops_per_s) * _VECTOR_FP16_FMA_PER_FP32_LANE
    combined = cube.map(lambda value: value + vec_fma_flops)
    # A channel on another tier is not a bound for this physical link.
    sio = _reported_peak(links, "d2d_intra_package", "d2d_intra_pkg", "sio")
    intra_node = _reported_peak(links, "d2d_intra_node")
    inter_node = _reported_peak(links, "roce_inter_node", "d2d_inter_node")
    return [
        _sanitize_outward_str(spec.sku),
        _sanitize_outward_str(spec.soc_arch),
        int(spec.aic_count),
        int(spec.aiv_count),
        round(float(spec.hbm_capacity_bytes) / _GIB_FLOAT, 2),
        round(float(spec.l2_capacity_bytes) / _MIB_FLOAT, 2),
        round(float(spec.ub_capacity_bytes) / _KIB_FLOAT, 2),
        round(float(spec.nominal_clock_mhz), 2),
        _peak_cell(cube, _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        round(vec_fma_flops / _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        _peak_cell(combined, _TERA_FLOAT, _PEAK_TFLOPS_DECIMALS),
        _peak_cell(int8, _TERA_FLOAT, 3),
        _peak_cell(fp8, _TERA_FLOAT, 3),
        round(float(spec.vector_peak_ops_per_s) / _TERA_FLOAT, 3),
        round(float(spec.hbm_peak_bytes_per_s) / BYTES_PER_GB, 2),
        _peak_cell(intra_node, BYTES_PER_GB, 2),
        _peak_cell(_reported_peak(peaks, "bf16")),
        _peak_cell(_reported_peak(peaks, "hf32")),
        _peak_cell(_reported_peak(peaks, "fp32")),
        _peak_cell(int8),
        _peak_cell(fp8),
        _peak_cell(_reported_peak(peaks, "int4")),
        float(spec.vector_peak_ops_per_s),
        float(spec.hbm_peak_bytes_per_s),
        _peak_cell(sio),
        _peak_cell(intra_node),
        _peak_cell(inter_node),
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
    rt_gib: _TableCell = round(float(receipt.max_runtime_peak_hbm_bytes) / _GIB_FLOAT, 3) if receipt else ""
    ld_gib: _TableCell = round(float(receipt.max_load_peak_hbm_bytes) / _GIB_FLOAT, 3) if receipt else ""
    usable_gib: _TableCell = round(float(receipt.usable_hbm_bytes_per_die) / _GIB_FLOAT, 3) if receipt else ""
    max_conc: _TableCell = int(receipt.max_admissible_concurrency) if receipt else ""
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
    cliff_label = _CLIFF_DISPLAY_LABELS[row.seq_point_kind]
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
