# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project candidate sensitivity and reconcile observed serving KPIs."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard

from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.reconciliation import error_percent, percentile
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.bindings import _CaseValue
from mindie_agent.sim.ir.bindings import canonical_json_value, canonical_sha256
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, ReceiptScope
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Metric, Slot
from mindie_agent.sim.prediction.network.peaks import resolve_efficiency_scope
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import VerifiedCalibrationBundle
from mindie_agent.sim.reconciliation.campaign_integrity import (
    normalize_observation_row_us,
    observation_duration_us,
    observation_schema,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.step import Phase, ReplayOptions, Scope, StepRequest

from .api_support import compile_origin_step, evaluate_origin_step
from .calibration_bundle import (
    MAX_BUNDLE_FILE_BYTES,
    STANDARD_CALIBRATION_FAMILIES,
    CalibrationBundleInfo,
    _apply_calibration_overlay_to_case,
    _verify_manifest,
    load_bound_primitives,
)
from .sdk import _reject_diagnostic
from .values import _safe_float
from .workflow_catalog import normalize_hardware_probe, require_hardware
from .workflow_efficiency import (
    _resolve_case_for_facade,
    _unwrap_model_input,
    project_origin_efficiency_4d,
)
from .workflow_launch import DEFAULT_SERVING_STACK, audit_stack_launch
from .workflow_screen import (
    _calibrate,
    _CalibrationProfile,
    _candidate_int,
    _CaseDocument,
    _extract_knob_dict,
    _screen_report,
    _ScreenReport,
    check_resident_weights,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.evaluation import ExecutionProgramSelection
    from mindie_agent.sim.prediction.program.binding import Recipe

    from .api_support import _DeclaredOperator
    from .environment import ExecutionEnvironment

CALIBRATION_RECONCILE_SCHEMA = "mindie-sim.calibration-reconciliation/1"
DEFAULT_CALIBRATION_INPUT_TOKENS = 128
DEFAULT_CALIBRATION_OUTPUT_TOKENS = 32
PARITY_UPPER_QUANTILE = 0.9

RSI_TARGET_PLAN_SCHEMA = "mindie-sim.rsi-target-plan/1"
SERVICE_RECONCILIATION_SCHEMA = "mindie-sim.service-reconciliation/1"
DEFAULT_TOLERANCE_PCT: float = 15.0
MS_PER_SECOND: float = 1000.0
PERCENT_SCALE: float = 100.0
REGRESSION_MAPE_PCT_THRESHOLD: float = 10.0
REGRESSION_ABS_US_THRESHOLD: float = 2.0
HBM_MISMATCH_ABS_GIB_FLOOR: float = 4.0
HOST_GAP_DOMINANT_SHARE: float = 0.25
DEFAULT_MAX_LADDER_TRIALS: int = 8
DEFAULT_EXP_NOISE_MARGIN: float = 0.01
MAX_EXP_NOISE_MARGIN: float = 0.05
JITTER_TO_NOISE_MULTIPLIER: float = 1.5
MIN_SPEEDUP_FLOOR: float = 1.01
MAX_SPEEDUP_CAP: float = 1.05
MIN_POSITIVE_DENOM = 1e-9
HEADROOM_CAPTURE_FRACTION: float = 0.35
_UNOBSERVED_RATIO_ON_WIRE = 0.0
TOP_BOTTLENECK_FAMILIES_LIMIT: int = 3
DEFAULT_RSI_CANDIDATE_KNOBS: tuple[str, ...] = (
    "aclgraph",
    "kv_cache_dtype",
    "chunked_prefill",
    "parallel",
    "mtp",
    "quant",
)
_Record: TypeAlias = Mapping[str, _CaseValue]
_ModelReference: TypeAlias = str | Path | _Record


@dataclass(frozen=True, slots=True)
class _KnobPerturbation:
    layer: str
    before: _CaseValue
    after: _CaseValue
    candidate: _CaseDocument


def _required_record(value: _CaseValue, field: str) -> _Record:
    if not isinstance(value, Mapping):
        raise TypeError(f"workflow_expected_mapping:{field}")
    return value


def _record_if_mapping(value: _CaseValue) -> _Record:
    return value if isinstance(value, Mapping) else {}


def _is_record_array(value: _CaseValue) -> TypeGuard[Sequence[_Record]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and all(
        isinstance(row, Mapping) for row in value
    )


def _require_path(value: _CaseValue | Path) -> str | Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"workflow_expected_path:{value!r}")
    return value


def _build_knob_perturbation(
    base_candidate: _Record,
    knob: str,
    arch: str,
) -> Slot[_KnobPerturbation]:
    knobs = _extract_knob_dict(base_candidate.get("extra_knobs"))
    if knob == "aclgraph":
        before = knobs.get("graph_capture_mode", "none")
        after = "full" if str(before).lower() in {"none", "eager", ""} else "piecewise"
        if before == after:
            return EMPTY_SLOT
        mut = deepcopy(dict(base_candidate))
        knobs["graph_capture_mode"] = after
        mut["extra_knobs"] = knobs
        return Slot.of(_KnobPerturbation("serving_runtime", before, after, mut))
    if knob == "kv_cache_dtype":
        before = knobs.get("kv_cache_dtype")
        if not isinstance(before, str) or not before.strip():
            raise ModelingError("rsi_baseline_kv_cache_dtype_required")
        after = "fp8_e4m3" if arch == "A5" else "int8"
        if str(before).lower() == after:
            return EMPTY_SLOT
        mut = deepcopy(dict(base_candidate))
        knobs["kv_cache_dtype"] = after
        mut["extra_knobs"] = knobs
        return Slot.of(_KnobPerturbation("serving_runtime", before, after, mut))
    if knob == "chunked_prefill":
        before = knobs.get("enable_chunked_prefill", False)
        enabled = not bool(before)
        mut = deepcopy(dict(base_candidate))
        knobs["enable_chunked_prefill"] = enabled
        mut["extra_knobs"] = knobs
        return Slot.of(_KnobPerturbation("serving_scheduler", before, enabled, mut))
    if knob == "parallel":
        tp = _candidate_int(base_candidate.get("tp") or 1)
        dp = _candidate_int(base_candidate.get("dp") or 1)
        if tp >= 2 and tp % 2 == 0:
            after_tp, after_dp = tp // 2, dp * 2
        elif dp >= 2 and dp % 2 == 0:
            after_tp, after_dp = tp * 2, dp // 2
        else:
            return EMPTY_SLOT
        mut = deepcopy(dict(base_candidate))
        mut["tp"] = after_tp
        mut["dp"] = after_dp
        return Slot.of(_KnobPerturbation("parallel_topology", {"tp": tp, "dp": dp}, {"tp": after_tp, "dp": after_dp}, mut))
    if knob == "mtp":
        before = _candidate_int(knobs.get("mtp_proposal_tokens") or 0)
        if before > 0:
            return EMPTY_SLOT
        mut = deepcopy(dict(base_candidate))
        knobs["mtp_proposal_tokens"] = 1
        mut["extra_knobs"] = knobs
        return Slot.of(_KnobPerturbation("speculative_decoding", before, 1, mut))
    if knob == "quant":
        quant = base_candidate.get("quant")
        before = (quant.get("name") or quant.get("preset")) if isinstance(quant, Mapping) else quant
        if not isinstance(before, str) or not before.strip():
            raise ModelingError("rsi_baseline_quant_required")
        before = before.strip().lower()
        after = "fp8" if arch == "A5" else "w8a8"
        if before == after:
            return EMPTY_SLOT
        mut = deepcopy(dict(base_candidate))
        mut["quant"] = after
        return Slot.of(_KnobPerturbation("quantization", before, after, mut))
    return EMPTY_SLOT


def formulate_rsi_targets(
    case_or_spec: Case | _ModelReference,
    *,
    phase: str = "decode",
    tokens: int = 1,
    context: int | None = None,
    sequences: int | None = None,
    observed_profile: _Record | None = None,
    advisor_report: _Record | None = None,
    launch_script: str | Path | None = None,
    candidate_knobs: Sequence[str] | None = None,
    max_ladder_trials: int = DEFAULT_MAX_LADDER_TRIALS,
    calibration_profile: _CalibrationProfile | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _CaseDocument:
    """[Cohesive-Pipeline] Emit ``mindie-sim.rsi-target-plan/1`` with headroom, ranked knob targets, and calibrated ``exp`` gate."""
    del max_ladder_trials
    _reject_diagnostic(case_or_spec, observed_profile, advisor_report, calibration_profile, admission_mode)
    admission_mode = SimulationAdmissionMode(admission_mode)
    resolved_case: tuple[_CaseDocument, str] = _resolve_case_for_facade(case_or_spec)
    case_dict, resolved_sku = resolved_case
    hw = require_hardware(resolved_sku, "formulate_rsi_targets")
    arch = str(hw["arch"])

    model_section = _required_record(case_dict["model"], "model")
    runtime = _required_record(case_dict["runtime"], "runtime")
    par = _required_record(runtime.get("parallel") or {}, "parallel")
    workload = _required_record(case_dict["workload"], "workload")
    reqs = workload.get("requests") or ()
    if not _is_record_array(reqs):
        raise TypeError("workflow_expected_request_array")
    first_req = reqs[0] if reqs else {}
    input_len = context if context is not None else _candidate_int(first_req.get("prompt_tokens") or 1024)
    output_len = _candidate_int(first_req.get("output_tokens") or 256)
    batch_size = max(1, sequences if sequences is not None else len(reqs))

    if phase not in ("prefill", "decode"):
        raise ModelingError(f"efficiency_invalid_phase:{phase}")
    calibrated, table, _ = _calibrate(case_dict, calibration_profile, resolved_sku)
    case = parse_case(calibrated)
    scope: Scope = "body" if resolve_efficiency_scope(case, None) == "body" else "model"
    baseline_phase: Phase = "prefill" if phase == "prefill" else "decode"
    baseline_request = StepRequest(
        baseline_phase, int(tokens), input_len, batch_size, scope, admission_mode=admission_mode,
    )
    spine, _, _, plan = compile_origin_step(case, baseline_request, primitive_table=table.value if table.present else None)
    baseline = evaluate_origin_step(spine, plan, baseline_request, ReplayOptions())
    eff_report = project_origin_efficiency_4d(baseline, baseline_request)
    roofline = _required_record(eff_report["roofline"], "roofline")
    t_ship_ms = _required_float(roofline["realized_ms"])
    l_star_ms = _required_float(roofline["physical_lower_bound_ms"])
    t_obs_ms = None
    observed_jitter = 0.0
    if observed_profile:
        t_obs_ms = _safe_float(
            observed_profile.get("tpot_p50_ms")
            or observed_profile.get("step_time_ms")
            or observed_profile.get("tpot_ms")
        )
        cv_pct = _safe_float(observed_profile.get("step_cv_pct") or observed_profile.get("cv_pct"))
        if cv_pct is not None and cv_pct >= 0.0:
            observed_jitter = cv_pct / PERCENT_SCALE

    base_model_ref = model_section.get("name") or model_section
    quant = _required_record(model_section.get("quant") or {}, "quant")
    kv_dtype = quant.get("kv_dtype") or model_section.get("kv_dtype")
    base_candidate: _CaseDocument = {
        "candidate_id": "rsi-baseline",
        "model": base_model_ref,
        "sku": resolved_sku,
        "deployment_mode": "colocated",
        "tp": _candidate_int(par.get("tp") or 1),
        "dp": _candidate_int(par.get("dp") or 1),
        "ep": _candidate_int(par.get("ep") or 1),
        "pp": _candidate_int(par.get("pp") or 1),
        "dcp": _candidate_int(par.get("cp", par.get("dcp", 1))),
        "pcp": _candidate_int(par.get("pcp") or 1),
        "batch_size": batch_size,
        "input_len": input_len,
        "output_len": output_len,
        "quant": quant or model_section.get("quantization"),
        "layers": model_section.get("layers"),
        "extra_knobs": {"kv_cache_dtype": kv_dtype} if kv_dtype else {},
    }

    warnings: list[str] = []
    base_screen = _screen_rsi_candidate(base_candidate, calibration_profile, admission_mode)
    base_tpot_ms = base_screen["predicted_metric"] or t_ship_ms
    base_hbm_gib = base_screen["hbm_used_gib"]

    knobs_to_test = tuple(candidate_knobs) if candidate_knobs is not None else DEFAULT_RSI_CANDIDATE_KNOBS
    ranked_targets = _rank_candidates(
        base_candidate, knobs_to_test, arch, base_tpot_ms, base_hbm_gib, calibration_profile, admission_mode, warnings,
    )
    launch_audit = _audit_launch(launch_script, base_candidate, warnings)

    anchor_ms = t_obs_ms if (t_obs_ms is not None and t_obs_ms > 0.0) else t_ship_ms
    ceiling_ratio = max(1.0, anchor_ms / max(l_star_ms, MIN_POSITIVE_DENOM)) if anchor_ms > 0.0 else 1.0
    headroom_pct = ((ceiling_ratio - 1.0) / max(ceiling_ratio, MIN_POSITIVE_DENOM)) * PERCENT_SCALE
    rec_noise = round(
        max(DEFAULT_EXP_NOISE_MARGIN, min(MAX_EXP_NOISE_MARGIN, JITTER_TO_NOISE_MULTIPLIER * observed_jitter)),
        4,
    )
    rec_min_speedup = round(
        max(MIN_SPEEDUP_FLOOR, min(MAX_SPEEDUP_CAP, 1.0 + HEADROOM_CAPTURE_FRACTION * (ceiling_ratio - 1.0))),
        4,
    )

    return {
        "schema": RSI_TARGET_PLAN_SCHEMA,
        "sku": resolved_sku,
        "headroom": {
            "t_obs_ms": t_obs_ms,
            "t_ship_ms": round(t_ship_ms, 6),
            "l_star_hw_ms": round(l_star_ms, 6),
            "ceiling_ratio": round(ceiling_ratio, 4),
            "headroom_total_pct": round(headroom_pct, 2),
            "primary_bottleneck": _required_record(eff_report["efficiency_4d"], "efficiency_4d")["primary_bottleneck"],
            "top_families": eff_report["top_bottleneck_families"],
        },
        "ranked_targets": ranked_targets,
        "knob_sensitivity": ranked_targets,
        "launch_audit": launch_audit,
        "advisor_hints": _advisor_hints(advisor_report),
        "exp_gate_recommendation": {
            "recommended_min_speedup_ratio": rec_min_speedup,
            "recommended_noise_margin": rec_noise,
            "ceiling_ratio": round(ceiling_ratio, 4),
            "rationale": (
                f"Grounded in causal ceiling_ratio={ceiling_ratio:.3f} "
                f"(headroom={headroom_pct:.1f}%) and observed_jitter={observed_jitter:.3f}."
            ),
        },
        "warnings": warnings,
    }


def _required_float(value: _CaseValue) -> float:
    if isinstance(value, (int, float, str, bytes, bytearray)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _rank_target(row: _CaseDocument) -> tuple[bool, float]:
    return bool(row["hbm_feasible"]), _required_float(row["predicted_speedup_ratio"])


def _screen_rsi_candidate(
    candidate: _Record, calibration_profile: _CalibrationProfile | None, admission_mode: SimulationAdmissionMode,
) -> _ScreenReport:
    sku = str(candidate["sku"])
    hw = require_hardware(sku, "formulate_rsi_targets")
    prompt = _candidate_int(candidate["input_len"])
    concurrency = _candidate_int(candidate["batch_size"])
    options = {
        **{key: value for key, value in candidate.items()
           if key not in {"model", "sku", "candidate_id", "input_len", "output_len", "batch_size", "extra_knobs"}
           and value is not None},
        **_extract_knob_dict(candidate.get("extra_knobs")),
        "prompt_tokens": prompt, "concurrency": concurrency, "output_tokens": _candidate_int(candidate["output_len"]),
        "topology_preset": hw["topology_preset"], "_stack_phase": "decode", "admission_mode": admission_mode.value,
    }
    compose: partial[_CaseDocument] = partial(compose_case)
    raw = compose(_unwrap_model_input(candidate["model"]), sku, **options)
    calibrated, table, provenance = _calibrate(raw, calibration_profile, sku)
    case = parse_case(calibrated)
    parallel = case.runtime.parallel
    request = StepRequest(
        "decode", 1 + resolve_speculative_proposals(case.runtime, phase="decode"), prompt,
        math.ceil(concurrency / parallel.dp), admission_mode=admission_mode,
    )
    if memory := check_resident_weights(case, request.phase):
        return _screen_report(candidate, hw, "tpot_ms", "minimize", parallel.world_size,
                              memory, EMPTY_SLOT, "sim-builtin-baseline")
    spine, _, _, plan = compile_origin_step(case, request, primitive_table=table.value if table.present else None)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    return _screen_report(candidate, hw, "tpot_ms", "minimize", parallel.world_size,
                          receipt.memory, Slot.of(receipt.summary), provenance)


def _rank_candidates(
    base_candidate: _Record, knobs_to_test: Sequence[str], arch: str, base_tpot_ms: float,
    base_hbm_gib: float | None, calibration_profile: _CalibrationProfile | None,
    admission_mode: SimulationAdmissionMode, warnings: list[str],
) -> list[_CaseDocument]:
    ranked_targets: list[_CaseDocument] = []
    for knob_id in knobs_to_test:
        pert = _build_knob_perturbation(base_candidate, str(knob_id), arch)
        if not pert.present:
            continue
        perturbation = pert.value
        mut_cand = perturbation.candidate
        mut_cand["candidate_id"] = f"rsi-{knob_id}"
        try:
            screened = _screen_rsi_candidate(mut_cand, calibration_profile, admission_mode)
        except TimeoutError:
            raise
        except ValueError as exc:
            warnings.append(f"rsi_knob_skipped:{knob_id}:{type(exc).__name__}:{exc}")
            continue
        cand_tpot = _safe_float(screened.get("predicted_metric"))
        cand_hbm = _safe_float(screened.get("hbm_used_gib"))
        speedup: Metric[float] = (
            Metric.present(base_tpot_ms / cand_tpot)
            if (cand_tpot is not None and cand_tpot > 0.0 and base_tpot_ms > 0.0)
            else Metric.unobserved()
        )
        ranked_targets.append({
            "knob_id": str(knob_id),
            "layer": perturbation.layer,
            "before": perturbation.before,
            "after": perturbation.after,
            "hbm_feasible": bool(screened.get("hbm_feasible")),
            "delta_tpot_ms": round(cand_tpot - base_tpot_ms, 6) if cand_tpot is not None else None,
            "predicted_speedup_ratio": (
                round(speedup.value, 6) if speedup.status == "present" else _UNOBSERVED_RATIO_ON_WIRE
            ),
            "hbm_delta_gib": (
                round(cand_hbm - base_hbm_gib, 4)
                if (cand_hbm is not None and base_hbm_gib is not None)
                else None
            ),
            "provenance": screened["sim_provenance"]["source"],
            "sim_screen_candidate": mut_cand,
        })

    ranked_targets.sort(key=_rank_target, reverse=True)

    return ranked_targets


def _audit_launch(
    launch_script: str | Path | None, base_candidate: _Record, warnings: list[str],
) -> _CaseDocument | None:
    launch_audit: _CaseDocument | None = None
    script_text: str | None = None
    if isinstance(launch_script, Path):
        try:
            if launch_script.is_file() and launch_script.stat().st_size <= MAX_BUNDLE_FILE_BYTES:
                script_text = launch_script.read_text(encoding="utf-8")
            else:
                warnings.append(f"launch_script_audit_skipped:invalid_path:{launch_script}")
        except TimeoutError:
            raise
        except OSError as exc:
            warnings.append(f"launch_script_audit_skipped:{type(exc).__name__}:{exc}")
    elif isinstance(launch_script, str) and launch_script.strip():
        script_text = launch_script

    if script_text:
        try:
            audit_res: _CaseValue = audit_stack_launch(
                script_text, base_candidate, stack=str(base_candidate.get("runtime_stack") or DEFAULT_SERVING_STACK),
            )
            launch_audit = deepcopy(dict(audit_res)) if isinstance(audit_res, Mapping) else {"raw": audit_res}
        except TimeoutError:
            raise
        except ValueError as exc:
            warnings.append(f"launch_script_audit_skipped:{type(exc).__name__}:{exc}")

    return launch_audit


def _advisor_hints(advisor_report: _Record | None) -> Sequence[_CaseValue]:
    if advisor_report:
        for key in ("findings", "recommendations", "advisor_findings"):
            val = advisor_report.get(key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                return list(val)[:5]
    return []


def _extract_kpi_float(source: _Record, *keys: str) -> float | None:
    for key in keys:
        val = _safe_float(source.get(key))
        if val is not None:
            return val
    metrics = source.get("metrics")
    if isinstance(metrics, Mapping):
        for key in keys:
            val = _safe_float(metrics.get(key))
            if val is not None:
                return val
    return None


def reconcile_service_observation(
    predicted: _Record,
    observed: _Record,
    *,
    profiler_summary: _Record | None = None,
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
) -> _CaseDocument:
    """Compare predicted vs observed serving KPIs and classify closed-loop next action."""
    _reject_diagnostic(predicted, observed, profiler_summary)
    if not isinstance(predicted, Mapping) or not isinstance(observed, Mapping):
        raise ValueError("predicted and observed must be mappings")
    tol = float(tolerance_pct)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tolerance_pct must be finite and > 0, got {tolerance_pct!r}")

    kpi_specs = (
        ("tps", ("tps", "throughput_tok_s", "goodput_output_tps_per_die")),
        ("ttft_ms", ("ttft_ms", "ttft_p50_ms")),
        ("tpot_ms", ("tpot_ms", "tpot_p50_ms", "itl_ms")),
        ("step_ms", ("step_ms", "step_time_ms")),
        ("hbm_used_gib", ("hbm_used_gib", "hbm_peak_gib")),
    )
    kpi_deltas: dict[str, dict[str, float | bool]] = {}
    for kpi_name, aliases in kpi_specs:
        pred_v = _extract_kpi_float(predicted, *aliases)
        obs_v = _extract_kpi_float(observed, *aliases)
        if pred_v is None or obs_v is None or pred_v <= 0.0:
            continue
        rel_pct = ((obs_v - pred_v) / pred_v) * PERCENT_SCALE
        kpi_deltas[kpi_name] = {
            "predicted": round(pred_v, 6),
            "observed": round(obs_v, 6),
            "delta": round(obs_v - pred_v, 6),
            "rel_error_pct": round(rel_pct, 4),
            "ratio": round(obs_v / pred_v, 6),
            "within_tolerance": abs(rel_pct) <= tol,
        }

    prof = profiler_summary if isinstance(profiler_summary, Mapping) else {}
    host_share = sum(
        (share for key in ("host_share", "aicpu_share") if (share := _safe_float(prof.get(key)))), 0.0,
    )
    host_gap_ms = _safe_float(prof.get("host_gap_ms"))
    obs_step = _extract_kpi_float(observed, "step_ms", "tpot_ms", "tpot_p50_ms")
    host_gap_share: Metric[float] = (
        Metric.present(host_gap_ms / obs_step)
        if host_gap_ms is not None and host_gap_ms > 0.0 and obs_step is not None and obs_step > 0.0
        else Metric.unobserved()
    )
    has_large_host_gap = host_gap_share.status == "present" and host_gap_share.value >= HOST_GAP_DOMINANT_SHARE
    dom_bneck = str(prof.get("dominant_bottleneck") or "").lower()
    host_dominated = (
        host_share >= HOST_GAP_DOMINANT_SHARE
        or has_large_host_gap
        or dom_bneck == "launch_host_bound"
    )

    hbm_entry = kpi_deltas.get("hbm_used_gib")
    hbm_oom_mismatch = observed.get("oom") is True and predicted.get("hbm_feasible") is True
    hbm_exceeded = bool(
        hbm_oom_mismatch
        or (
            hbm_entry is not None
            and not hbm_entry["within_tolerance"]
            and abs(float(hbm_entry["delta"])) >= HBM_MISMATCH_ABS_GIB_FLOOR
        )
        or (hbm_entry is not None and not hbm_entry["within_tolerance"] and len(kpi_deltas) == 1)
    )
    perf_exceeded = any(
        not entry["within_tolerance"]
        for name, entry in kpi_deltas.items()
        if name != "hbm_used_gib"
    )

    if not kpi_deltas and not hbm_oom_mismatch:
        status = "insufficient_observation"
        next_action = "Collect comparable serving KPIs (tps, ttft_ms, tpot_ms, or hbm_used_gib) before reconciling."
    elif hbm_exceeded:
        status = "hbm_mismatch"
        next_action = "Re-run model-advisor HBM attribution and audit KV/allocator overhead."
    elif perf_exceeded and host_dominated:
        status = "host_bottleneck_rsi"
        next_action = "Run RSI target formulation focusing on host dispatch, ACLGraph, or Python GC/sync stalls."
    elif perf_exceeded:
        status = "drift_calibrate_stack"
        next_action = "Run `mindie workflow calibrate-stack` to refresh stack operator/HCCL calibration curves."
    else:
        status = "verified"
        next_action = "Predicted and observed service KPIs match within configured tolerance."

    return {
        "schema": SERVICE_RECONCILIATION_SCHEMA,
        "status": status,
        "verdict": status,
        "tolerance_pct": tol,
        "kpi_deltas": kpi_deltas,
        "residual_attribution": {
            "host_plus_aicpu_share": round(host_share, 4),
            "host_gap_share": (
                round(host_gap_share.value, 4) if host_gap_share.status == "present" else _UNOBSERVED_RATIO_ON_WIRE
            ),
            "dominant_profiler_bottleneck": dom_bneck or None,
            "host_dominated": host_dominated,
            "hbm_oom_mismatch": hbm_oom_mismatch,
        },
        "next_action": next_action,
        "warnings": [] if kpi_deltas or hbm_oom_mismatch else ["no_comparable_kpis_provided"],
    }


# Times, observation/receipt digests, locator and declared observation lineage.
_ParityPair = tuple[float, float, str, str, str, tuple[tuple[str, str], ...]]
_ShapeDims = tuple[int | None, int | None, int | None, int | None, str]


def _observation_lineage(row: _Record) -> tuple[tuple[str, str], ...]:
    fields = ("sample_id", "acquisition_uid", "run_id", "source", "capture_uri", "raw_sha256",
              "env_fingerprint_id", "boundary", "clock_operator", "timing_mode", "residency")
    return tuple((key, value) for key in fields if isinstance(value := row.get(key), str))


def _opt_pos_int_field(mapping: _Record, *keys: str) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            ival = int(val)
            if ival > 0:
                return ival
    return None


def _extract_last_two_pos_ints(seq: _CaseValue) -> tuple[int, int] | None:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)) or len(seq) < 2:
        return None
    d0 = _opt_pos_int_field({"v": seq[-2]}, "v")
    d1 = _opt_pos_int_field({"v": seq[-1]}, "v")
    if d0 is None or d1 is None:
        return None
    return d0, d1


def _extract_l0_shape_dims(
    row: _Record,
) -> _ShapeDims:
    """Extract positive ``(m, n, k, groups, dtype)`` geometry from an L0 observation row."""
    dtype = str(row.get("dtype") or row.get("activation_dtype") or "").strip().lower()
    sources: list[_Record] = [row]
    for nested_key in ("shape", "shapes", "params", "canonical_shapes", "op_attrs"):
        nested = row.get(nested_key)
        if isinstance(nested, Mapping):
            sources.append(nested)

    m = n = k = groups = None
    for src in sources:
        m = m or _opt_pos_int_field(src, "m", "M", "tokens", "rows", "batch_tokens")
        n = n or _opt_pos_int_field(src, "n", "N", "out_features", "hidden_size", "cols")
        k = k or _opt_pos_int_field(src, "k", "K", "in_features")
        groups = groups or _opt_pos_int_field(src, "groups", "group_count", "num_experts", "experts", "E")

    if m is not None and n is not None and k is not None:
        return m, n, k, groups, dtype

    raw_shapes = row.get("canonical_shapes") or row.get("shapes") or row.get("shape")
    if isinstance(raw_shapes, Mapping):
        a_dims = _extract_last_two_pos_ints(
            raw_shapes.get("self") or raw_shapes.get("a") or raw_shapes.get("x") or raw_shapes.get("input")
        )
        b_dims = _extract_last_two_pos_ints(
            raw_shapes.get("mat2") or raw_shapes.get("b") or raw_shapes.get("weight") or raw_shapes.get("w")
        )
        if a_dims is not None:
            m = m or a_dims[0]
            if b_dims is not None:
                k = k or a_dims[1]
                n = n or (b_dims[1] if b_dims[0] == a_dims[1] else b_dims[0])
            else:
                n = n or a_dims[1]
        return m, n, k, groups, dtype

    if isinstance(raw_shapes, Sequence) and not isinstance(raw_shapes, (str, bytes)):
        if len(raw_shapes) >= 2:
            a_dims = _extract_last_two_pos_ints(raw_shapes[0])
            b_dims = _extract_last_two_pos_ints(raw_shapes[1])
            if a_dims is not None and b_dims is not None:
                m = m or a_dims[0]
                k = k or a_dims[1]
                n = n or (b_dims[1] if b_dims[0] == a_dims[1] else b_dims[0])
                return m, n, k, groups, dtype
        pair = _extract_last_two_pos_ints(raw_shapes)
        if pair is not None and len(raw_shapes) == 2:
            m = m or pair[0]
            n = n or pair[1]
    return m, n, k, groups, dtype


def _get_standalone_env(sku: str, env_cache: dict[str, ExecutionEnvironment]) -> ExecutionEnvironment:
    if sku in env_cache:
        return env_cache[sku]
    from mindie_agent.sim.backends.ascend import normalize_ascend_machine
    from mindie_agent.sim.public.environment import ExecutionEnvironment

    runtime: _Record = {"submission": {"device_only": True}}
    env = ExecutionEnvironment.from_hardware(
        normalize_ascend_machine({"sku": sku, "num_devices": 1}),
        runtime=normalize_json_object(runtime),
    )
    env_cache[sku] = env
    return env


def _evaluate_l0_baseline(
    family: str,
    row: _Record,
    *,
    sku: str,
    env_cache: dict[str, ExecutionEnvironment],
) -> tuple[float, str] | None:
    """Execute a declared standalone ABI and seal its canonical baseline projection."""
    fam = str(family or "").strip().lower()
    m, n, k, groups, dtype = _extract_l0_shape_dims(row)
    res = _simulate_l0(row, _get_standalone_env(sku, env_cache), fam, (m, n, k, groups, dtype))
    if not isinstance(res, Mapping) or res.get("boundary") != "standalone_declared_call":
        return None
    events = res["timeline"]
    if not _is_record_array(events):
        raise TypeError("workflow_expected_timeline_array")
    timeline = [event for event in events if event.get("zero_work") is False]
    if len(timeline) != 1:
        return None
    event = timeline[0]
    time_ms = _safe_float(event.get("elapsed_ms"))
    if time_ms is None or time_ms <= 0:
        return None
    receipt_sha = canonical_sha256({
        "schema": res["schema"], "boundary": "device_kernel", "sku": sku,
        "operator": event["operator"], "program": event["program"],
        "protocol": res["protocol"], "elapsed_ms": time_ms,
    })
    return time_ms * MS_PER_SECOND, receipt_sha


class _NativeCall(Protocol):
    @property
    def ops(self) -> tuple[_DeclaredOperator, ...]: ...

    @property
    def recipes(self) -> ExecutionProgramSelection | Mapping[str, Recipe]: ...


# The timing reader also handles legacy rows with Python nulls and tuple geometry.
_observation_schema: partial[JsonValue | None] = partial(observation_schema)
_normalize_observation_us: partial[float | None] = partial(normalize_observation_row_us)
_observation_duration_us: partial[float | None] = partial(observation_duration_us)


def _simulate_l0(
    row: _Record, env: ExecutionEnvironment, family: str, dims: _ShapeDims,
) -> _Record | None:
    from mindie_agent.sim.prediction.call_builders import build_native_call

    from .api import simulate_native_call

    m, n, k, groups, dtype = dims
    api = row.get("upstream_abi") or row.get("api")
    arguments: _CaseDocument
    if api and row.get("tensors"):
        arguments = {"api": api, "tensors": row["tensors"], "attrs": row.get("attrs")}
    else:
        if not dtype and _observation_schema(row) is None:
            dtype = "bf16"
        if not dtype:
            return None
        if m and n and k and family in {"matmul", "gemm", "gmm", "moe", "grouped_gemm"}:
            grouped = family not in {"matmul", "gemm"}
            signature = DEFAULT_ABI_REGISTRY.resolve(name="GroupedMatmulV4" if grouped else "Matmul")
            if signature is None:
                return None
            arguments = {"api": signature.abi_id, "m": m, "n": n, "k": k, "dtype": dtype}
            if grouped:
                arguments["groups"] = groups or 1
        elif m and n and family == "norm":
            signature = DEFAULT_ABI_REGISTRY.resolve(name="RmsNorm")
            if signature is None:
                return None
            arguments = {"api": signature.abi_id, "tensors": {
                "x": {"shape": [m, n], "dtype": dtype}, "gamma": {"shape": [n], "dtype": dtype},
            }}
        else:
            return None
    build_call: Callable[[_Record], _NativeCall] = build_native_call
    call = build_call(arguments)
    report = simulate_native_call(env, call.ops, recipes=call.recipes)
    return normalize_json_object(report)


def _is_receipt_scope(value: _CaseValue) -> TypeGuard[ReceiptScope]:
    return value in ("body", "model", "subgraph")


def _evaluate_subgraph_baseline(
    row: _Record,
    *,
    model_spec_or_id: _ModelReference | None,
    sku: str,
    topology_preset: str | None,
    bundle: CalibrationBundleInfo | None = None,
    admission_mode: SimulationAdmissionMode,
) -> EvaluatedOriginReceipt | None:
    """Evaluate only the declared step geometry and scope."""
    model_ref = row.get("model") or model_spec_or_id
    phase = row.get("phase")
    scope = row.get("scope", "model")
    batch = _opt_pos_int_field(row, "sequences", "batch_size")
    input_len = _opt_pos_int_field(row, "input_len", "prompt_tokens")
    output_len = _opt_pos_int_field(row, "output_len", "output_tokens")
    if not model_ref or phase not in {"prefill", "decode"} or batch is None or input_len is None or output_len is None:
        return None
    if row.get("measurement_basis") == "device_elapsed" and not (
        row.get("step") is not None and row.get("window") and row.get("rank_id") is not None
    ):
        return None
    if row.get("rank_id") not in (None, 0, "0") or row.get("replica_id") not in (None, 0, "0"):
        return None

    model: _ModelReference = _unwrap_model_input(model_ref)
    quant = row.get("quant")
    if quant is not None and not isinstance(quant, (str, Mapping)):
        raise ModelingError("workflow_subgraph_quant_invalid")
    case_doc = compose_case(
        model, sku, layers=_opt_pos_int_field(row, "layers"),
        tp=_opt_pos_int_field(row, "tp") or 1, dp=_opt_pos_int_field(row, "dp") or 1,
        ep=_opt_pos_int_field(row, "ep") or 1, pp=_opt_pos_int_field(row, "pp") or 1,
        prompt_tokens=input_len, output_tokens=output_len, concurrency=batch,
        topology_preset=topology_preset, quant=quant, admission_mode=admission_mode,
    )
    tokens = _opt_pos_int_field(row, "tokens") or (input_len if phase == "prefill" else 1)
    context = row.get("context", 0 if phase == "prefill" else input_len)
    if not _is_receipt_scope(scope):
        raise ModelingError(f"workflow_subgraph_scope_invalid:{scope!r}")
    request_for_scope: partial[StepRequest] = partial(StepRequest)
    request = request_for_scope(phase=phase, tokens=tokens, context=context, sequences=batch,
                                scope=scope, admission_mode=admission_mode)
    if bundle is not None:
        overlaid, _, _ = _apply_calibration_overlay_to_case(normalize_json_object(case_doc), bundle)
        case_doc = {**overlaid}
    table = load_bound_primitives(bundle)
    spine, _, _, physical = compile_origin_step(parse_case(case_doc), request, primitive_table=table)
    return spine.evaluate(physical, scope)


def _read_jsonl_sample_pairs(
    shard_path: Path,
    warnings_out: list[str],
    *,
    family: str = "",
    sku: str | None = None,
    env_cache: dict[str, ExecutionEnvironment] | None = None,
    verified: VerifiedCalibrationBundle | None = None,
) -> list[_ParityPair]:
    if verified is not None:
        lines = verified.read_member(shard_path, "l0_observations").decode("utf-8").splitlines()
    else:
        lines = _read_empirical_shard(shard_path, warnings_out)
    pairs: list[_ParityPair] = []
    cache = env_cache if env_cache is not None else {}
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row: PlainJsonValue = json.loads(stripped)
        except json.JSONDecodeError as exc:
            warnings_out.append(f"shard_invalid_json:{shard_path.name}:{line_no}:{exc.msg}")
            continue
        if not isinstance(row, dict):
            continue
        locator = f"{shard_path.name}:{line_no}"
        if pair := _pair_l0(row, family, sku, cache, locator, warnings_out):
            pairs.append(pair)
    return pairs


def _read_empirical_shard(path: Path, warnings: list[str]) -> list[str]:
    if not path.is_file():
        return []
    try:
        if path.stat().st_size > MAX_BUNDLE_FILE_BYTES:
            warnings.append(f"shard_exceeds_limit:{path.name}")
            return []
        return path.read_text(encoding="utf-8").splitlines()
    except TimeoutError:
        raise
    except OSError as exc:
        warnings.append(f"shard_read_failed:{path.name}:{type(exc).__name__}")
        return []


def _pair_l0(
    row: _Record, family: str, sku: str | None, cache: dict[str, ExecutionEnvironment],
    locator: str, warnings_out: list[str],
) -> _ParityPair | None:
    if _observation_schema(row) is not None:
        observed = _normalize_observation_us(row, expected_boundary="device_kernel")
    else:
        observed = _observation_duration_us(row) or _safe_float(
            row.get("p50_us") or row.get("meas_p50_us") or row.get("observed_us")
        )
        if ("qualified" in row and row["qualified"] is not True):
            return None
    if observed is None or observed <= 0:
        return None
    family = str(row.get("op_family") or family).strip()
    baseline = None
    try:
        if sku:
            baseline = _evaluate_l0_baseline(family, row, sku=sku, env_cache=cache)
    except ValueError as exc:
        warnings_out.append(f"calibration_baseline_receipt_unavailable:{locator}:{exc}")
        return None
    if baseline is None:
        warnings_out.append(f"calibration_baseline_receipt_unavailable:{locator}")
        return None
    return observed, baseline[0], canonical_sha256(row), baseline[1], locator, _observation_lineage(row)


def _collect_family_samples(
    raw_bundle: _Record,
    bundle_dir: Path | None,
    warnings_out: list[str],
    *,
    sku: str | None = None,
    env_cache: dict[str, ExecutionEnvironment] | None = None,
    verified: VerifiedCalibrationBundle | None = None,
) -> dict[str, list[_ParityPair]]:
    """Extract ``(observed_us, baseline_us)`` pairs per operator family from bundle summary/shards."""
    samples: dict[str, list[_ParityPair]] = {}
    emp = _record_if_mapping(raw_bundle.get("empirical_summary"))
    l0_fams = _record_if_mapping(emp.get("l0_families"))
    cache = env_cache if env_cache is not None else {}

    for fam_name, family_summary in l0_fams.items():
        if not isinstance(family_summary, Mapping):
            continue
        fam_key = str(fam_name)
        fam_rows = samples.setdefault(fam_key, [])
        if pair := _pair_l0(family_summary, fam_key, sku, cache, f"empirical_summary.l0_families.{fam_key}", warnings_out):
            fam_rows.append(pair)
        if bundle_dir is not None and (artifact_rel := family_summary.get("artifact")):
            path = (bundle_dir / _require_path(artifact_rel)).resolve()
            if not path.is_relative_to(bundle_dir.resolve()):
                raise ModelingError(f"calibration_bundle_member_path_invalid:{artifact_rel}")
            fam_rows.extend(_read_jsonl_sample_pairs(
                path, warnings_out, family=fam_key, sku=sku, env_cache=cache, verified=verified,
            ))
    return samples


def _compute_parity_stats(pairs: Sequence[_ParityPair]) -> _CaseDocument:
    if not pairs:
        return {
            "sample_count": 0,
            "mape_pct": None,
            "p90_ape_pct": None,
            "signed_bias_pct": None,
            "max_abs_diff_us": None,
            "regression_flag": False,
            "paired_evidence": [],
        }
    errors = [error_percent(pair[1], pair[0]) for pair in pairs]
    apes = [ape for ape, _ in errors if ape is not None]
    mape = mean(apes)
    p90_ape = percentile(apes, PARITY_UPPER_QUANTILE)
    bias = mean(signed for _, signed in errors if signed is not None)
    max_abs = max(abs(pair[0] - pair[1]) for pair in pairs)
    is_reg = mape > REGRESSION_MAPE_PCT_THRESHOLD and max_abs > REGRESSION_ABS_US_THRESHOLD
    return {
        "sample_count": len(pairs),
        "mape_pct": round(mape, 4),
        "p90_ape_pct": round(p90_ape, 4) if p90_ape is not None else None,
        "signed_bias_pct": round(bias, 4),
        "max_abs_diff_us": round(max_abs, 4),
        "regression_flag": is_reg,
        "paired_evidence": [
            {"observed_us": observed, "baseline_us": modeled, "signed_residual_us": modeled - observed,
             "observation_sha256": observation_sha,
             "baseline_receipt_sha256": receipt_sha, "observation_locator": locator,
             "observation_lineage": dict(lineage)}
            for observed, modeled, observation_sha, receipt_sha, locator, lineage in pairs
        ],
    }


def _text_sequence(value: _CaseValue) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or not all(isinstance(item, str) for item in value):
        raise TypeError("workflow_expected_text_sequence")
    return tuple(item for item in value if isinstance(item, str))


def _subgraph_pairs(
    observed: _Record | Sequence[_Record] | None, model_spec_or_id: _ModelReference | None,
    hardware: _Record, warnings_out: list[str], *,
    calibrated_bundle: CalibrationBundleInfo | None = None, holdout_results: list[_CaseDocument] | None = None,
    holdout_receipts: dict[str, PlainJsonValue] | None = None, compared_scopes: set[str],
    admission_mode: SimulationAdmissionMode,
) -> list[_ParityPair]:
    if observed is None:
        return []
    rows: Sequence[_Record] = [observed] if isinstance(observed, Mapping) else observed
    pairs = []
    fitted_table = load_bound_primitives(calibrated_bundle)
    fitted_metrics: set[str] = set()
    prior_bands: tuple[str, ...] = ()
    fitted_cells: tuple[str, ...] = ()
    if fitted_table is not None:
        provenance = _required_record(fitted_table.to_envelope_dict()["provenance"], "provenance")
        fitted_metrics = set(_text_sequence(provenance.get("fitted_metrics", ())))
        prior_bands = _text_sequence(provenance.get("packaged_prior_bands", ()))
        fitted_cells = _text_sequence(provenance.get("fitted_cells", ()))
    sku = hardware["sku"]
    preset = hardware["topology_preset"]
    if not isinstance(sku, str) or (preset is not None and not isinstance(preset, str)):
        raise ModelingError("workflow_subgraph_invalid_hardware")
    for index, row in enumerate(rows):
        _reject_diagnostic(row, row.get("model"))
        locator = f"observed_subgraphs[{index}]"
        basis = row.get("measurement_basis")
        elapsed_ms = _safe_float(row.get("elapsed_span_ms"))
        elapsed_us = _safe_float(row.get("elapsed_span_us"))
        obs_us = elapsed_ms * MS_PER_SECOND if elapsed_ms is not None else elapsed_us
        if basis not in {None, "device_elapsed"} or not obs_us or obs_us <= 0 or row.get("qualified") is False:
            warnings_out.append(f"calibration_device_elapsed_unavailable:{locator}")
            continue
        try:
            receipt = _evaluate_subgraph_baseline(
                row, model_spec_or_id=model_spec_or_id, sku=sku, topology_preset=preset, admission_mode=admission_mode,
            ) if hardware["supported"] else None
        except ModelingError as exc:
            warnings_out.append(f"calibration_baseline_receipt_unavailable:{locator}:{exc}")
            continue
        if receipt is None or receipt.summary.step_span_us <= 0:
            warnings_out.append(f"calibration_baseline_receipt_unavailable:{locator}")
            continue
        pairs.append((obs_us, receipt.summary.step_span_us, canonical_sha256(row), receipt.receipt_sha256,
                      locator, _observation_lineage(row)))
        compared_scopes.add(receipt.scope)
        if calibrated_bundle is not None and holdout_results is not None:
            calibrated = _evaluate_subgraph_baseline(
                row, model_spec_or_id=model_spec_or_id, sku=sku, topology_preset=preset,
                bundle=calibrated_bundle, admission_mode=admission_mode,
            )
            if calibrated is None:
                continue
            baseline_ms = receipt.summary.step_span_us / MS_PER_SECOND
            calibrated_ms = calibrated.summary.step_span_us / MS_PER_SECOND
            baseline_durations = {kernel.occurrence_key: kernel.duration_us for kernel in receipt.kernels}
            changed = sorted({
                kernel.family for kernel in calibrated.kernels
                if kernel.occurrence_key in baseline_durations
                and kernel.duration_us != baseline_durations[kernel.occurrence_key]
            })
            applied_metrics = {}
            baseline_bands = dict(receipt.hardware_env.primitive_binding.bands)
            if changed:
                applied_metrics = {
                    metric: value for key, value in calibrated.hardware_env.primitive_binding.bands
                    if key.endswith(".p50") and baseline_bands.get(key) != value
                    and ((metric := key.removesuffix(".p50")) in fitted_metrics
                         or (not fitted_metrics and metric.partition(".")[0] in fitted_cells
                             and not any(metric == prior or metric.startswith(prior + ".") for prior in prior_bands)))
                }
                prior_links = {link.fabric_tier: link.bw_gbps for link in receipt.hardware_env.links}
                applied_metrics.update({
                    f"fabric.{link.fabric_tier}.bw_gbps": link.bw_gbps
                    for link in calibrated.hardware_env.links
                    if prior_links.get(link.fabric_tier) != link.bw_gbps
                    and any(kernel.fabric_tier == link.fabric_tier for kernel in calibrated.kernels)
                })
            holdout_results.append({
                "observation_sha256": canonical_sha256(row),
                "scope": receipt.scope,
                "baseline_receipt_sha256": receipt.receipt_sha256,
                "calibrated_receipt_sha256": calibrated.receipt_sha256,
                "bundle_sha256": calibrated_bundle["bundle_sha256"],
                "measured_device_elapsed_ms": obs_us / MS_PER_SECOND,
                "baseline_device_elapsed_ms": baseline_ms,
                "calibrated_device_elapsed_ms": calibrated_ms,
                "baseline_signed_residual_ms": baseline_ms - obs_us / MS_PER_SECOND,
                "calibrated_signed_residual_ms": calibrated_ms - obs_us / MS_PER_SECOND,
                "changed_kernel_families": changed,
                "applied_metrics": applied_metrics,
            })
            if holdout_receipts is not None:
                for evidence in (receipt, calibrated):
                    holdout_receipts[evidence.receipt_sha256] = {
                        "canonical_receipt": plain_json_value(canonical_json_value(evidence)),
                        "summary": plain_json_value(project_json(evidence.summary)),
                    }
    return pairs


def reconcile_bundle_observations(
    loaded: CalibrationBundleInfo,
    model_spec_or_id: _ModelReference | None,
    observed_subgraphs: _Record | Sequence[_Record] | None,
    *, admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> _CaseDocument:
    """Project canonical baseline evidence into the calibration report schema."""
    _reject_diagnostic(loaded, model_spec_or_id, observed_subgraphs, admission_mode)
    admission_mode = SimulationAdmissionMode(admission_mode)
    bundle_path_str = loaded.get("bundle_path")
    bundle_file = Path(_require_path(bundle_path_str)) if bundle_path_str else None
    bundle_dir = bundle_file.parent if bundle_file is not None else None
    raw_bundle = loaded["raw_bundle"]
    verified = _verify_manifest(raw_bundle, bundle_file)
    if verified is not None and verified.manifest_sha256 != loaded["bundle_sha256"]:
        raise ModelingError("calibration_bundle_sha256_mismatch")
    declared_sku = loaded.get("target_sku") or loaded.get("bundle_sku")
    if not declared_sku:
        raise ModelingError("calibration_baseline_sku_required")
    resolved_sku = str(declared_sku)
    hw_info = plain_json_object(normalize_json_object(normalize_hardware_probe(resolved_sku)))

    parse_warnings: list[str] = []
    env_cache: dict[str, ExecutionEnvironment] = {}
    samples_by_family = _collect_family_samples(
        raw_bundle,
        bundle_dir,
        parse_warnings,
        sku=resolved_sku if hw_info.get("supported") else None,
        env_cache=env_cache, verified=verified,
    )
    family_parity: dict[str, _CaseDocument] = {}
    all_pairs: list[_ParityPair] = []
    regression_flags: list[_CaseDocument] = []

    for fam, pairs in sorted(samples_by_family.items()):
        stats = _compute_parity_stats(pairs)
        family_parity[fam] = stats
        all_pairs.extend(pairs)
        if stats["regression_flag"]:
            regression_flags.append({
                "family": fam,
                "mape_pct": stats["mape_pct"],
                "signed_bias_pct": stats["signed_bias_pct"],
                "max_abs_diff_us": stats["max_abs_diff_us"],
            })

    holdout_results: list[_CaseDocument] = []
    holdout_receipts: dict[str, PlainJsonValue] = {}
    compared_scopes: set[str] = set()
    qualified_fit = raw_bundle.get("schema_version") == "mindie-calibration-bundle/2"
    sub_pairs = _subgraph_pairs(
        observed_subgraphs, model_spec_or_id, hw_info, parse_warnings,
        calibrated_bundle=loaded if qualified_fit else None, holdout_results=holdout_results,
        holdout_receipts=holdout_receipts,
        compared_scopes=compared_scopes, admission_mode=admission_mode,
    )
    subgraph_parity = _compute_parity_stats(sub_pairs) if observed_subgraphs is not None else None
    all_pairs.extend(sub_pairs)

    overall_stats = _compute_parity_stats(all_pairs)
    covered = sorted(
        fam for fam, stats in family_parity.items() if _candidate_int(stats["sample_count"]) > 0
    )
    if not covered:
        covered = sorted("one_layer_subgraph" if scope == "subgraph" else scope for scope in compared_scopes)
    covered_set = set(covered)
    fallback_fams = [fam for fam in STANDARD_CALIBRATION_FAMILIES if fam not in covered_set]
    for fam in sorted(family_parity):
        if fam not in covered_set and fam not in fallback_fams:
            fallback_fams.append(fam)

    aligned = _candidate_int(overall_stats["sample_count"]) > 0 and bool(covered)
    resolved_phase = "phase_b_sim_aligned" if aligned else "phase_a_empirical"
    resolved_provenance = "user-calibrated-sim-aligned" if aligned else "user-calibrated-empirical"
    out_warnings = [*_text_sequence(loaded["warnings"]), *parse_warnings]
    if not aligned:
        out_warnings.append("sim_alignment_zero_matched_samples")

    raw_align = _record_if_mapping(raw_bundle.get("sim_alignment"))
    overlay_refs = deepcopy(dict(_required_record(raw_align.get("overlay_refs") or {}, "overlay_refs")))
    model_id_label = (
        str(model_spec_or_id)
        if isinstance(model_spec_or_id, (str, Path))
        else (str(model_spec_or_id.get("model_id") or model_spec_or_id.get("model_type") or "inline")
              if isinstance(model_spec_or_id, Mapping) else None)
    )

    return {
        "schema": CALIBRATION_RECONCILE_SCHEMA,
        "phase": resolved_phase,
        "bundle_tier": resolved_phase,
        "provenance": resolved_provenance,
        "sku": resolved_sku,
        "model_id": model_id_label,
        "bundle_sha256": loaded["bundle_sha256"],
        "holdout_receipts": holdout_receipts,
        "sim_alignment": {
            "present": aligned,
            "phase": resolved_phase,
            "baseline_id": f"sim-builtin:{resolved_sku}",
            "sample_count": overall_stats["sample_count"],
            "overall_mape_pct": overall_stats["mape_pct"],
            "overall_p90_ape_pct": overall_stats["p90_ape_pct"],
            "overall_bias_pct": overall_stats["signed_bias_pct"],
            "covered_families": covered,
            "baseline_fallback_families": fallback_fams,
            "family_parity": family_parity,
            "regression_flags": regression_flags,
            "subgraph_parity": subgraph_parity,
            "holdout_comparisons": holdout_results,
            "overlay_refs": overlay_refs,
        },
        "warnings": out_warnings,
    }
