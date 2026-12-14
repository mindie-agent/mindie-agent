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

import json
import os
import tarfile
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from html import escape
from operator import itemgetter
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.ir.modeling_contracts import FusionOpportunity, ModelingReport
from mindie_agent.sim.ir.total_values import JsonObject
from mindie_agent.sim.schema.bench_matrix import (
    HbmAdmissibilityReceipt,
    MatrixCellDisposition,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    StepSummary,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_object, plain_json_value
from mindie_agent.sim.schema.report import FabricOperatorCurvePoint

from .matrix_explorer import (
    _render_scaling_explorer_html,
)
from .matrix_tables import (
    _MAX_SCAN_BYTES,
    _OUTWARD_BUNDLE_SCHEMA,
    CATALOG_COLUMNS,
    HW_NOMINAL_COLUMNS,
    OPERATOR_CATALOG_INDEX_COLUMNS,
    OPERATOR_CHART_INDEX_COLUMNS,
    OPERATOR_SCALING_CURVE_COLUMNS,
    OUTWARD_OP_COLUMNS,
    SCALING_CURVE_COLUMNS,
    STEP_SUMMARY_COLUMNS,
    _build_unique_kernel_catalog,
    _csv_bytes,
    _nominal_spec_row,
    _outward_op_row_values,
    _safe_model_dirname,
    _sanitize_outward_str,
    _scan_text_for_violations,
    _step_summary_row,
    _TableCell,
    assert_zero_internal_jargon,
)
from .matrix_workbook import (
    _build_operator_catalog_index,
    _build_operator_scaling_curves,
    _build_scaling_curve_rows,
    _prepare_executive_summary_xlsx,
    _prepare_model_operator_breakdown_xlsx,
    _prepare_operator_scaling_curves_xlsx,
)
from .modeling import intervention_label, ranked_opportunities
from .ooxml import (
    WorkbookParts,
)
from .xlsx_labels import projection_labels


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
            def order(path: Path) -> str:
                return path.as_posix()

            for item in sorted({p.resolve() for p in files}, key=order):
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
    "render_modeling_html",
    "assert_zero_internal_jargon",
    "export_operator_matrix",
]


def render_modeling_html(report: ModelingReport, *, lang: Literal["en", "zh"] = "en") -> str:
    """Build an offline, script-free execution report. Text is always escaped."""
    labels = projection_labels(lang)
    bounds = report.bounds
    gap = bounds.gaps
    fragments = [
        f'<!doctype html><html lang="{escape(lang)}"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{labels["summary"]}</title>',
        """<style>
        :root{--ink:#152934;--accent:#006d65;--line:#d8e1e7;--paper:#f4f7fa}
        *{box-sizing:border-box}
        body{margin:auto;max-width:1080px;padding:3vw;color:var(--ink);background:var(--paper);
             font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
        h1,h2{line-height:1.15;letter-spacing:-.02em;margin:1em 0 .6em}
        h1{font-size:clamp(1.8rem,4vw,2.6rem)} h2{font-size:1.18rem;color:var(--accent)}
        section,header,details{background:white;border:1px solid var(--line);border-radius:.75rem;
             padding:1em 1.25em;margin:1em 0;overflow:auto}
        section h2,header h1{margin-top:0}
        header{background:var(--ink);color:#fff} header strong{display:block;font-size:1.6rem;color:#7ee2ce}
        header div{display:grid;gap:.75em;grid-template-columns:repeat(auto-fit,minmax(12em,1fr))}
        table{border-collapse:collapse;width:100%;font-size:.92rem}td,th{text-align:right;white-space:nowrap;
              padding:.6em .75em;border-bottom:1px solid var(--line)}
        td:first-child,th:first-child{text-align:left}td:last-child{white-space:normal;overflow-wrap:anywhere}
        tbody tr:hover{background:var(--paper)}summary{cursor:pointer;font-weight:650}
        progress{width:100%;accent-color:var(--accent);height:.9rem;min-width:5rem}
        small{display:block;margin-top:.75em}code{display:block;overflow-wrap:anywhere}
        </style><main>""",
        f'<header><h1>{labels["summary"]}</h1><div>',
    ]
    for key, ns in (("clock", report.t_sim_ns), ("hardware", bounds.l_hw_global_ns), ("practical", bounds.l_arch_practical_ns)):
        fragments.append(f'<span>{labels[key]}<strong>{ns:,}</strong></span>')
    fragments.append(f'</div><small>{labels["scope"]}</small></header>')

    def headings(*keys: str) -> str:
        cells = "".join(f'<th scope="col">{labels[key]}</th>' for key in keys)
        return f"<table><thead><tr>{cells}</tr></thead><tbody>"

    def bar(name: str, value: int, total: int) -> str:
        share = 100 * value / total if total else 0.0
        return (
            f'<tr><td>{escape(name)}</td><td>{value:,}</td>'
            f'<td><progress aria-label="{escape(name)}" value="{value}" max="{max(1, total)}"></progress></td>'
            f'<td>{share:.2f}%</td></tr>'
        )

    fragments.append(f'<section><h2>{labels["gaps"]}</h2><table><tbody>')
    for key, value in (
        ("capacity", gap.capacity_ns), ("dependency", gap.dependency_ns),
        ("contention", gap.contention_ns), ("wait", gap.wait_ns),
    ):
        fragments.append(bar(labels[key], value, gap.total_ns))
    fragments.append(f'</tbody></table></section><section><h2>{labels["timing"]}</h2><table><tbody>')
    for resource, value in sorted(report.attribution.by_resource_ns, key=itemgetter(1), reverse=True):
        if value:
            fragments.append(bar(resource.value, value, report.t_sim_ns))
    fragments.append(f'</tbody></table></section><section><h2>{labels["coverage"]}</h2>')
    fragments.append(headings("kind", "candidates", "evaluated", "positive"))
    for key, count, evaluated, positive in (
        ("fusion", report.fusion_candidates, report.fusion_evaluated, len(report.fusion_opportunities)),
        ("optimization", report.optimization_candidates, report.optimization_evaluated, len(report.optimization_opportunities)),
    ):
        fragments.append(f'<tr><td>{labels[key]}</td><td>{count}</td><td>{evaluated}</td><td>{positive}</td></tr>')
    fragments.append("</tbody></table>")
    if report.fusion_candidates > report.fusion_evaluated or report.optimization_candidates > report.optimization_evaluated:
        fragments.append(f'<small>{labels["unknown"]}</small>')
    items = ranked_opportunities(report)
    if items:
        fragments.append(f'<p>{labels["alternatives"]}</p>')
        fragments.append(headings("kind", "before", "after", "saving", "traffic", "launches", "kernels"))
        for item in items:
            if isinstance(item, FusionOpportunity):
                name = labels["fusion"]
                traffic, launches = f"{item.proof.eliminated_intermediate_hbm_bytes:,}", str(item.launches_saved)
            else:
                name, traffic, launches = intervention_label(item), "—", "—"
            kernels = ", ".join(escape(key.value) for key in item.kernel_ids)
            fragments.append(
                f'<tr><td>{escape(name)}</td><td>{item.before_ns:,}</td><td>{item.after_ns:,}</td>'
                f'<td>{item.before_ns - item.after_ns:,}</td><td>{traffic}</td><td>{launches}</td><td>{kernels}</td></tr>'
            )
        fragments.append("</tbody></table>")
    fragments.append(f'</section><details><summary>{labels["resources"]}</summary>')
    fragments.append(headings("resource", "basis", "hardware", "installed", "witness", "denominator"))
    cert = bounds.farkas
    for row, numerator in zip(bounds.resources, cert.lambda_num, strict=True):
        fragments.append(
            f'<tr><td>{escape(row.row_name)}</td><td>{escape(row.capacity_source)}</td>'
            f'<td>{row.hardware_ns:,}</td><td>{row.installed_ns:,}</td><td>{numerator}</td><td>{cert.scale_d}</td></tr>'
        )
    fragments.append("</tbody></table>")
    for key, digest in (("plan", report.physical_plan_sha256), ("origin", report.origin_receipt_sha256),
                        ("table", report.primitive_table_sha256)):
        if digest:
            fragments.append(f'<small>{labels[key]}</small><code>{escape(digest)}</code>')
    fragments.append("</details></main></html>")
    return "".join(fragments)
