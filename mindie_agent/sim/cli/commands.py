# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Command executors for the 7 canonical ``mindie sim`` CLI subcommands.

[Role] Execute ``explain``, ``predict``, ``compare``, ``reconcile``, ``sweep``,
  ``catalog``, and ``calibrate`` exclusively above clean-sheet ``sim.spec``,
  ``sim.resolve``, ``sim.agent``, ``sim.explain``, ``sim.backends``,
  ``sim.model_catalog``, and ``sim.calibration``.
[Invariants] Zero legacy ``sim/compose``, ``sim/public``, ``sim/stacks``, or
  ``sim/schema/{case,scenario,stack}`` imports; every command returns an
  immutable ``CliCommandOutput`` carrying structured JSON and rendered text.
[Timeouts & Locks] Bounded CPU-only execution; ``sweep`` honors ``--budget-s``.
[Side-Effect Policy] Read-only except when ``calibrate --fit --out`` seals a
  bundle or caller writes ``--out``.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mindie_agent.contracts.ascend_identity import (
    HARDWARE_TOPOLOGY_ALIASES,
    ascend_sku_aliases,
)
from mindie_agent.contracts.calibration_custody import verify_calibration_bundle
from mindie_agent.sim.agent import (
    CalibrationBadge,
    ServicePrediction,
    StepPrediction,
    SweepRankKey,
    compare,
    explain,
    predict,
    reconcile,
    sweep,
)
from mindie_agent.sim.backends.ascend import profile as ascend_profile
from mindie_agent.sim.backends.ascend import profiles as ascend_profiles
from mindie_agent.sim.backends.ascend import resolve_ascend_sku
from mindie_agent.sim.calibration.primitive_fitter import (
    decode_fit_capture,
    fit_primitives,
    seal_calibration_bundle,
)
from mindie_agent.sim.explain import RenderFormat
from mindie_agent.sim.model_catalog import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
    CATALOG,
    MODEL_ALIASES,
    load_model,
)
from mindie_agent.sim.primitives import load_primitives
from mindie_agent.sim.reconciliation.ruler import require_reconciliation_runtime
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_object,
    wire_mapping,
)
from mindie_agent.sim.spec import SimulationSpec
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import resolve_or

from .inputs import (
    build_spec_and_receipt,
    build_step_request,
    expected_kernels_from_prediction,
    load_cli_json,
    load_trace_kernels,
    parse_csv_tokens,
    parse_int_grid,
    parse_interventions,
)
from .parser import SimCliArgs
from .render import (
    PlainJsonObject,
    format_json_document,
    render_comparison,
    render_explain_output,
    render_service_prediction,
    render_step_prediction,
    render_sweep_result,
)

_BYTES_PER_GIB: Final[float] = float(1024 ** 3)
_CATALOG_PREVIEW_LIMIT: Final[int] = 12
_CANONICAL_QUANT_PRESETS: Final[tuple[str, ...]] = (
    "bf16",
    "fp16",
    "w8a8",
    "w8a8_dynamic",
    "w4a8",
    "w4a8_dynamic",
    "w4a16",
    "w8a16",
    "fp8",
    "mxfp8",
    "mxfp4",
    "fp4_e2m1",
    "hif8",
)


@dataclass(frozen=True, slots=True)
class CliCommandOutput:
    """Immutable result of one ``mindie sim`` command invocation."""

    command: str
    payload: PlainJsonObject
    rendered: str
    exit_code: int = 0
    domain_error_code: str | None = None


def _render_fmt(args: SimCliArgs) -> RenderFormat:
    if args.output_format == "md":
        return "md"
    if args.output_format == "json":
        return "json"
    return "text"


def run_explain(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim explain`` with optional ``--against-trace`` diff."""
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    fmt = _render_fmt(args)
    report = explain(
        spec,
        request=request,
        spec_field=args.spec_field,
        kernel_id=args.kernel_id,
        bottleneck=args.bottleneck,
        fmt=fmt,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    reconcile_summary = None
    if args.against_trace is not None:
        observed = load_trace_kernels(args.against_trace)
        expected = expected_kernels_from_prediction(report.prediction)
        reconcile_summary = reconcile(
            report.prediction,
            expected,
            observed,
            explain_map=report.explain_map,
            fmt=fmt,
        )
    payload, rendered = render_explain_output(
        report,
        fmt=fmt,
        receipt=receipt,
        reconcile_summary=reconcile_summary,
    )
    return CliCommandOutput(command="explain", payload=payload, rendered=rendered)


def run_predict(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim predict`` in ``--step`` (default) or ``--service`` mode."""
    spec, receipt = build_spec_and_receipt(args)
    fmt = _render_fmt(args)
    if args.service:
        svc_pred = predict(spec, mode="service", kv_pool_num_blocks=args.kv_pool_num_blocks)
        payload, rendered = render_service_prediction(svc_pred, fmt=fmt, receipt=receipt)
        return CliCommandOutput(command="predict", payload=payload, rendered=rendered)
    request = build_step_request(args, spec)
    step_pred = predict(
        spec,
        request=request,
        mode="step",
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    payload, rendered = render_step_prediction(step_pred, fmt=fmt, receipt=receipt)
    return CliCommandOutput(command="predict", payload=payload, rendered=rendered)


def run_compare(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim compare`` with controlled counterfactual arms."""
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    interventions = parse_interventions(args)
    fmt = _render_fmt(args)
    baseline = predict(
        spec,
        request=request,
        mode="step",
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    comparison = compare(
        baseline,
        target_reduction_pct=args.target_reduction_pct,
        interventions=interventions,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    payload, rendered = render_comparison(baseline, comparison, fmt=fmt, receipt=receipt)
    return CliCommandOutput(command="compare", payload=payload, rendered=rendered)


def run_reconcile(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim reconcile`` against an observed trace or profiler capture."""
    fmt = _render_fmt(args)
    if args.capture is not None and args.kernel_csv is not None and args.case is not None:
        runtime = require_reconciliation_runtime()
        report_obj = plain_json_object(runtime.reconcile_case_from_cli_args(args))
        rendered = format_json_document(report_obj)
        return CliCommandOutput(command="reconcile", payload=report_obj, rendered=rendered)
    if args.trace is None:
        raise invalid_value_error(
            "trace",
            None,
            reason="Reconcile requires --trace <kernel_details.csv|trace.json> (or --case + --capture + --kernel-csv).",
            suggested_fix="Pass --trace <kernel_details.csv> alongside --from-script or --model/--hardware.",
            code="SIM_CLI_MISSING_TRACE",
        )
    spec, receipt = build_spec_and_receipt(args)
    request = build_step_request(args, spec)
    report = explain(
        spec,
        request=request,
        fmt=fmt,
        kv_pool_num_blocks=args.kv_pool_num_blocks,
    )
    observed = load_trace_kernels(args.trace)
    expected = expected_kernels_from_prediction(report.prediction)
    summary = reconcile(
        report.prediction,
        expected,
        observed,
        explain_map=report.explain_map,
        fmt=fmt,
    )
    payload, rendered = render_explain_output(
        report,
        fmt=fmt,
        receipt=receipt,
        reconcile_summary=summary,
    )
    payload["schema"] = "mindie-sim.reconcile/2"
    payload["matched"] = summary.matched
    if fmt == "json":
        rendered = format_json_document(payload)
    return CliCommandOutput(command="reconcile", payload=payload, rendered=rendered)


def _build_sweep_candidates(
    args: SimCliArgs, base_spec: SimulationSpec,
) -> list[tuple[str, SimulationSpec]]:
    tps: tuple[int | None, ...] = parse_int_grid(args.tp_grid, "tp_grid") or (None,)
    dps: tuple[int | None, ...] = parse_int_grid(args.dp_grid, "dp_grid") or (None,)
    eps: tuple[int | None, ...] = parse_int_grid(args.ep_grid, "ep_grid") or (None,)
    pps: tuple[int | None, ...] = parse_int_grid(args.pp_grid, "pp_grid") or (None,)
    batches: tuple[int | None, ...] = parse_int_grid(args.batch_grid, "batch_grid") or (None,)
    quants: tuple[str | None, ...] = parse_csv_tokens(args.quant_grid) or (None,)
    captures: tuple[str | None, ...] = parse_csv_tokens(args.graph_capture_grid) or (None,)

    candidates: list[tuple[str, SimulationSpec]] = []
    for tp, dp, ep, pp, bs, quant, cap in itertools.product(tps, dps, eps, pps, batches, quants, captures):
        spec = base_spec
        parts: list[str] = []
        if tp is not None:
            spec = spec.with_parallel(tp=tp)
            parts.append(f"tp={tp}")
        if dp is not None:
            spec = spec.with_parallel(dp=dp)
            parts.append(f"dp={dp}")
        if ep is not None:
            spec = spec.with_parallel(ep=ep)
            parts.append(f"ep={ep}")
        if pp is not None:
            spec = spec.with_parallel(pp=pp)
            parts.append(f"pp={pp}")
        if bs is not None:
            spec = spec.with_workload(concurrency=bs)
            parts.append(f"bs={bs}")
        if quant is not None:
            spec = spec.with_opt(quant=quant)
            parts.append(f"quant={quant}")
        if cap is not None:
            spec = spec.with_opt(
                graph_capture="eager" if cap == "eager" else ("piecewise" if cap == "piecewise" else "full")
            )
            parts.append(f"cap={cap}")
        eff_tp = resolve_or(spec.parallel.tp, 1)
        eff_dp = resolve_or(spec.parallel.dp, 1)
        eff_pp = resolve_or(spec.parallel.pp, 1)
        eff_pcp = resolve_or(spec.parallel.pcp, 1)
        needed = max(1, eff_tp * eff_dp * eff_pp * eff_pcp)
        if needed != spec.hardware.num_devices:
            spec = spec.with_hardware(num_devices=needed)
        label = ",".join(parts) if parts else "baseline"
        candidates.append((label, spec))
    return candidates


def run_sweep(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim sweep`` across orthogonal parameter grids with budget support."""
    base_spec, _receipt = build_spec_and_receipt(args)
    candidates = _build_sweep_candidates(args, base_spec)
    fmt = _render_fmt(args)
    rank_by: SweepRankKey = (
        "tpot_ms"
        if args.rank_by == "tpot_ms"
        else ("throughput_tokens_per_s" if args.rank_by == "throughput_tokens_per_s" else "step_time_ns")
    )
    started = time.monotonic()
    budget_s = args.budget_s
    if budget_s is not None and budget_s <= 0.0:
        raise invalid_value_error(
            "budget_s",
            budget_s,
            reason="budget_s must be positive.",
            suggested_fix="Provide a positive --budget-s value.",
            code="SIM_CLI_INVALID_BUDGET",
        )

    def _eval_one(item: SimulationSpec) -> StepPrediction | ServicePrediction:
        if args.mode == "service":
            return predict(item, mode="service", kv_pool_num_blocks=args.kv_pool_num_blocks)
        req = build_step_request(args, item)
        return predict(item, request=req, mode="step", kv_pool_num_blocks=args.kv_pool_num_blocks)

    evaluated_pairs: list[tuple[str, SimulationSpec]] = []
    budget_exceeded = False
    for label, cand in candidates:
        if budget_s is not None and (time.monotonic() - started) >= budget_s:
            budget_exceeded = True
            break
        evaluated_pairs.append((label, cand))

    sweep_res = sweep(evaluated_pairs, evaluator=_eval_one, rank_by=rank_by)
    elapsed_s = max(time.monotonic() - started, 0.0)
    if budget_s is not None and elapsed_s >= budget_s and len(evaluated_pairs) < len(candidates):
        budget_exceeded = True
    badge: CalibrationBadge | None = None
    for pt in sweep_res.points:
        if pt.prediction is not None:
            badge = pt.prediction.calibration
            break
    partial_receipt: PlainJsonObject | None = None
    if budget_exceeded and budget_s is not None:
        partial_receipt = {
            "status": "partial_budget_exceeded",
            "budget_exceeded": True,
            "budget_s": budget_s,
            "elapsed_s": round(max(elapsed_s, budget_s), 6),
            "completed_candidates": len(evaluated_pairs),
            "total_candidates": len(candidates),
        }
    payload, rendered = render_sweep_result(
        sweep_res,
        fmt=fmt,
        sku=base_spec.hardware.sku,
        calibration=badge,
        partial_budget=partial_receipt,
    )
    if args.stdout_only:
        payload["artifact_availability"] = "not_published_stdout_only"
    if budget_exceeded:
        return CliCommandOutput(
            command="sweep",
            payload=payload,
            rendered=rendered,
            exit_code=3,
            domain_error_code="SIM_BUDGET_EXHAUSTED",
        )
    return CliCommandOutput(command="sweep", payload=payload, rendered=rendered)


def _hardware_catalog_rows(query: str) -> list[PlainJsonValue]:
    rows: list[PlainJsonValue] = []
    for sku, raw in sorted(ascend_profiles().items()):
        if query and query not in sku.lower():
            continue
        arch = str(raw["architecture"]) if "architecture" in raw else ""
        device = wire_mapping(raw["device"], "catalog_hardware_device")
        mem_raw = device.get("memory_bytes")
        mem_bytes = int(mem_raw) if isinstance(mem_raw, int) and not isinstance(mem_raw, bool) else 0
        aliases: list[PlainJsonValue] = []
        for alias in ascend_sku_aliases(sku):
            topo = HARDWARE_TOPOLOGY_ALIASES.get(alias)
            if topo is not None and topo[1] is not None:
                aliases.append(f"{alias} ({topo[1]})")
            else:
                aliases.append(alias)
        rows.append({
            "sku": sku,
            "architecture": arch,
            "memory_bytes": mem_bytes,
            "memory_gib": round(mem_bytes / _BYTES_PER_GIB, 2),
            "aliases": aliases,
        })
    return rows


def _model_catalog_rows(query: str) -> list[PlainJsonValue]:
    alias_map: dict[str, list[str]] = {}
    for alias, target in MODEL_ALIASES.items():
        alias_map.setdefault(target, []).append(alias)
    rows: list[PlainJsonValue] = []
    for key in sorted(CATALOG):
        if query and query not in key.lower():
            continue
        aliases: list[PlainJsonValue] = [str(a) for a in sorted(alias_map[key])] if key in alias_map else []
        rows.append({"name": key, "aliases": aliases})
    return rows


def _preset_catalog_rows(query: str) -> list[PlainJsonValue]:
    alias_map: dict[str, list[str]] = {}
    for alias, target in ARCHITECTURE_PRESET_ALIASES.items():
        alias_map.setdefault(target, []).append(alias)
    rows: list[PlainJsonValue] = []
    for key in sorted(ARCHITECTURE_PRESET_CATALOG):
        if query and query not in key.lower():
            continue
        aliases: list[PlainJsonValue] = [str(a) for a in sorted(alias_map[key])] if key in alias_map else []
        rows.append({"name": key, "aliases": aliases})
    return rows


def run_catalog(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim catalog`` to inspect models, SKUs, presets, and quant."""
    fmt = _render_fmt(args)
    if args.name:
        target = args.name.strip()
        low = target.lower()
        is_known_model = (
            low in CATALOG
            or low in MODEL_ALIASES
            or low in ARCHITECTURE_PRESET_CATALOG
            or low in ARCHITECTURE_PRESET_ALIASES
            or Path(target).expanduser().exists()
        )
        if is_known_model:
            model = load_model(target)
            quant_name = model.quant.value.name if model.quant.present else model.weight_dtype
            payload: PlainJsonObject = {
                "schema": "mindie-sim.catalog-entry/2",
                "kind": "model",
                "name": model.name,
                "layers": model.layers,
                "hidden_size": model.hidden_size,
                "num_heads": model.num_heads,
                "num_kv_heads": model.num_kv_heads,
                "ffn": model.ffn,
                "num_experts": model.num_experts,
                "top_k": model.top_k,
                "vocab_size": model.vocab_size,
                "quant": quant_name,
            }
            if fmt == "json":
                return CliCommandOutput(command="catalog", payload=payload, rendered=format_json_document(payload))
            text = (
                f"Model: {model.name} | layers={model.layers} hidden={model.hidden_size} "
                f"heads={model.num_heads}/{model.num_kv_heads} ffn={model.ffn} "
                f"experts={model.num_experts}(top_k={model.top_k}) quant={quant_name}"
            )
            return CliCommandOutput(command="catalog", payload=payload, rendered=text)
        known_skus = {s.lower(): s for s in ascend_profiles()}
        matched_sku = known_skus.get(low)
        canonical_sku = matched_sku if matched_sku is not None else ""
        if not canonical_sku:
            for sku in ascend_profiles():
                if low == sku.lower().removeprefix("ascend") or low in {a.lower() for a in ascend_sku_aliases(sku)}:
                    canonical_sku = sku
                    break
        prof_slot = ascend_profile(canonical_sku) if canonical_sku else None
        if prof_slot is not None and prof_slot.present:
            table = load_primitives(canonical_sku)
            cal = sum(1 for c in table.primitives.values() if c.status == "calibrated")
            raw_prof = prof_slot.value
            device = wire_mapping(raw_prof["device"], "catalog_hardware_device")
            mem_raw = device.get("memory_bytes")
            mem_bytes = int(mem_raw) if isinstance(mem_raw, int) and not isinstance(mem_raw, bool) else 0
            mem_gib = round(mem_bytes / _BYTES_PER_GIB, 2)
            arch_name = str(raw_prof["architecture"]) if "architecture" in raw_prof else ""
            sku_payload: PlainJsonObject = {
                "schema": "mindie-sim.catalog-entry/2",
                "kind": "hardware",
                "sku": canonical_sku,
                "architecture": arch_name,
                "memory_bytes": mem_bytes,
                "memory_gib": mem_gib,
                "calibrated_primitives": cal,
                "total_primitives": len(table.primitives),
                "calibrated": table.provenance.calibrated,
            }
            if fmt == "json":
                return CliCommandOutput(command="catalog", payload=sku_payload, rendered=format_json_document(sku_payload))
            text = (
                f"[SKU:{canonical_sku} | {'calibrated' if table.provenance.calibrated else 'nominal_uncalibrated'} "
                f"{cal}/{len(table.primitives)}] arch={arch_name} mem={mem_gib} GiB"
            )
            return CliCommandOutput(command="catalog", payload=sku_payload, rendered=text)
        raise invalid_value_error(
            "name",
            target,
            reason=f"Catalog entry {target!r} not found in models or hardware SKUs.",
            suggested_fix="Run 'mindie sim catalog --models --hardware' to list valid entries.",
            code="SIM_CATALOG_NOT_FOUND",
        )

    query = (args.search or "").strip().lower()
    show_all = not (args.models or args.hardware_list or args.presets or args.quant_list)
    cat_payload: PlainJsonObject = {"schema": "mindie-sim.catalog/2"}
    lines: list[str] = ["MindIE-Sim Catalog"]
    if show_all or args.models:
        models = _model_catalog_rows(query)
        cat_payload["models"] = models
        names = [str(m["name"]) for m in models[:_CATALOG_PREVIEW_LIMIT] if isinstance(m, dict)]
        lines.append(f"Models ({len(models)}): {', '.join(names)}{' ...' if len(models) > _CATALOG_PREVIEW_LIMIT else ''}")
    if show_all or args.hardware_list:
        hw_rows = _hardware_catalog_rows(query)
        cat_payload["hardware"] = hw_rows
        skus = [str(h["sku"]) for h in hw_rows[:_CATALOG_PREVIEW_LIMIT] if isinstance(h, dict)]
        lines.append(f"Hardware SKUs ({len(hw_rows)}): {', '.join(skus)}{' ...' if len(hw_rows) > _CATALOG_PREVIEW_LIMIT else ''}")
    if show_all or args.presets:
        presets = _preset_catalog_rows(query)
        cat_payload["presets"] = presets
        lines.append(f"Architecture Presets ({len(presets)})")
    if show_all or args.quant_list:
        q_names: list[PlainJsonValue] = [
            q for q in _CANONICAL_QUANT_PRESETS if not query or query in q.lower()
        ]
        cat_payload["quant"] = q_names
        lines.append(f"Quantization Presets ({len(q_names)}): {', '.join(str(x) for x in q_names[:_CATALOG_PREVIEW_LIMIT])}")
    if fmt == "json":
        return CliCommandOutput(command="catalog", payload=cat_payload, rendered=format_json_document(cat_payload))
    if fmt == "md":
        rendered = "\n".join(f"- {line}" if idx > 0 else f"## {line}" for idx, line in enumerate(lines))
    else:
        rendered = "\n".join(lines)
    return CliCommandOutput(command="catalog", payload=cat_payload, rendered=rendered)


def run_calibrate(args: SimCliArgs) -> CliCommandOutput:
    """Execute ``mindie sim calibrate`` for SKU status, bundle verification, or fitting."""
    fmt = _render_fmt(args)
    if args.fit_captures:
        captures = []
        for path_str in args.fit_captures:
            raw = load_cli_json(path_str)
            if not isinstance(raw, dict):
                raise invalid_value_error(
                    "fit",
                    path_str,
                    reason="Calibration fit capture must be a JSON object.",
                    suggested_fix="Provide valid primitive fit capture JSON files.",
                    code="SIM_CALIBRATE_INVALID_CAPTURE",
                )
            captures.append(decode_fit_capture(raw))
        fit = fit_primitives(tuple(captures), campaign_id=args.campaign_id)
        sealed_dir: str | None = None
        bundle_sha = ""
        if args.out is not None and not args.stdout_only:
            out_dir = Path(args.out).expanduser()
            custody = seal_calibration_bundle(fit, out_dir)
            sealed_dir = str(out_dir)
            bundle_sha = custody.bundle_sha256
        fit_sku = fit.environment.sku
        prim_count = len(fit.table.primitives)
        fit_payload: PlainJsonObject = {
            "schema": "mindie-sim.calibrate-fit/2",
            "sku": fit_sku,
            "campaign_id": args.campaign_id,
            "fitted_primitives": prim_count,
            "bundle_dir": sealed_dir,
            "bundle_sha256": bundle_sha,
        }
        if fmt == "json":
            return CliCommandOutput(command="calibrate", payload=fit_payload, rendered=format_json_document(fit_payload))
        text = (
            f"[SKU:{fit_sku} | calibrated {prim_count} primitives] "
            f"campaign={args.campaign_id} bundle={sealed_dir or 'in-memory'}"
        )
        return CliCommandOutput(command="calibrate", payload=fit_payload, rendered=text)

    if args.bundle is not None:
        bundle_path = Path(args.bundle).expanduser()
        custody = verify_calibration_bundle(bundle_path)
        b_payload: PlainJsonObject = {
            "schema": "mindie-sim.calibrate-bundle/2",
            "bundle_dir": str(bundle_path),
            "sku": custody.sku_id,
            "bundle_sha256": custody.bundle_sha256,
            "verified": True,
        }
        if fmt == "json":
            return CliCommandOutput(command="calibrate", payload=b_payload, rendered=format_json_document(b_payload))
        text = f"[SKU:{custody.sku_id} | bundle_verified] sha256={custody.bundle_sha256[:12]} path={bundle_path}"
        return CliCommandOutput(command="calibrate", payload=b_payload, rendered=text)

    skus: tuple[str, ...]
    if args.sku is not None:
        canonical, _ = resolve_ascend_sku(args.sku)
        skus = (canonical,)
    else:
        skus = tuple(sorted(ascend_profiles()))
    entries: list[PlainJsonValue] = []
    lines: list[str] = []
    for sku in skus:
        table = load_primitives(sku)
        cal = sum(1 for cell in table.primitives.values() if cell.status == "calibrated")
        total = len(table.primitives)
        status = (
            "nominal_uncalibrated"
            if not table.provenance.calibrated
            else ("transferred_analytical" if table.sku != sku else ("calibrated" if cal == total else "partial_calibrated"))
        )
        entries.append({
            "sku": sku,
            "status": status,
            "calibrated_primitives": cal,
            "total_primitives": total,
            "table_sha256": table.envelope_sha256,
            "effective_table_sha256": table.canonical_envelope_sha256(),
            "cann_version": table.cann_version,
        })
        lines.append(f"[SKU:{sku} | {status} {cal}/{total}] table={table.envelope_sha256[:12]}")
    cal_payload: PlainJsonObject = {
        "schema": "mindie-sim.calibrate-status/2",
        "skus": entries,
    }
    if fmt == "json":
        return CliCommandOutput(command="calibrate", payload=cal_payload, rendered=format_json_document(cal_payload))
    return CliCommandOutput(command="calibrate", payload=cal_payload, rendered="\n".join(lines[:20]))


def execute_command(args: SimCliArgs) -> CliCommandOutput:
    """Dispatch parsed ``SimCliArgs`` to its canonical command executor."""
    if args.command == "explain":
        return run_explain(args)
    if args.command == "predict":
        return run_predict(args)
    if args.command == "compare":
        return run_compare(args)
    if args.command == "reconcile":
        return run_reconcile(args)
    if args.command == "sweep":
        return run_sweep(args)
    if args.command == "catalog":
        return run_catalog(args)
    if args.command == "calibrate":
        return run_calibrate(args)
    raise invalid_value_error(
        "command",
        args.command,
        reason=f"Unknown or missing sim subcommand {args.command!r}.",
        suggested_fix="Choose one of: explain, predict, compare, reconcile, sweep, catalog, calibrate.",
        code="SIM_CLI_UNKNOWN_COMMAND",
    )


__all__ = [
    "CliCommandOutput",
    "execute_command",
    "run_calibrate",
    "run_catalog",
    "run_compare",
    "run_explain",
    "run_predict",
    "run_reconcile",
    "run_sweep",
]
