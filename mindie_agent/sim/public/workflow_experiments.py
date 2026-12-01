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

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .calibration_bundle import MAX_BUNDLE_FILE_BYTES
from .values import _safe_float
from .workflow_catalog import require_hardware
from .workflow_efficiency import _resolve_case_for_facade, analyze_efficiency_4d
from .workflow_screen import _extract_knob_dict, screen_candidate_public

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
TOP_BOTTLENECK_FAMILIES_LIMIT: int = 3
DEFAULT_RSI_CANDIDATE_KNOBS: tuple[str, ...] = (
    "aclgraph",
    "kv_cache_dtype",
    "chunked_prefill",
    "parallel",
    "mtp",
    "quant",
)


def _build_knob_perturbation(
    base_candidate: Mapping[str, Any],
    knob: str,
    arch: str,
) -> tuple[str, Any, Any, dict[str, Any]] | None:
    knobs = _extract_knob_dict(base_candidate.get("extra_knobs"))
    if knob == "aclgraph":
        before = knobs.get("graph_capture_mode", "none")
        after = "full" if str(before).lower() in {"none", "eager", ""} else "piecewise"
        if before == after:
            return None
        mut = deepcopy(dict(base_candidate))
        knobs["graph_capture_mode"] = after
        mut["extra_knobs"] = knobs
        return "serving_runtime", before, after, mut
    if knob == "kv_cache_dtype":
        before = knobs.get("kv_cache_dtype", "bf16")
        after = "fp8_e4m3" if arch == "A5" else "int8"
        if str(before).lower() == after:
            return None
        mut = deepcopy(dict(base_candidate))
        knobs["kv_cache_dtype"] = after
        mut["extra_knobs"] = knobs
        return "serving_runtime", before, after, mut
    if knob == "chunked_prefill":
        before = knobs.get("enable_chunked_prefill", False)
        after = not bool(before)
        mut = deepcopy(dict(base_candidate))
        knobs["enable_chunked_prefill"] = after
        mut["extra_knobs"] = knobs
        return "serving_scheduler", before, after, mut
    if knob == "parallel":
        tp = int(base_candidate.get("tp") or 1)
        dp = int(base_candidate.get("dp") or 1)
        if tp >= 2 and tp % 2 == 0:
            after_tp, after_dp = tp // 2, dp * 2
        elif dp >= 2 and dp % 2 == 0:
            after_tp, after_dp = tp * 2, dp // 2
        else:
            return None
        mut = deepcopy(dict(base_candidate))
        mut["tp"] = after_tp
        mut["dp"] = after_dp
        return "parallel_topology", {"tp": tp, "dp": dp}, {"tp": after_tp, "dp": after_dp}, mut
    if knob == "mtp":
        before = int(knobs.get("mtp_proposal_tokens") or 0)
        if before > 0:
            return None
        mut = deepcopy(dict(base_candidate))
        knobs["mtp_proposal_tokens"] = 1
        mut["extra_knobs"] = knobs
        return "speculative_decoding", before, 1, mut
    if knob == "quant":
        before = str(base_candidate.get("quant") or "bf16").lower()
        after = "fp8" if arch == "A5" else "w8a8"
        if before == after:
            return None
        mut = deepcopy(dict(base_candidate))
        mut["quant"] = after
        return "quantization", before, after, mut
    return None


def formulate_rsi_targets(
    case_or_spec: Any,
    *,
    phase: str = "decode",
    tokens: int = 1,
    context: int | None = None,
    sequences: int | None = None,
    observed_profile: Mapping[str, Any] | None = None,
    advisor_report: Mapping[str, Any] | None = None,
    launch_script: str | Path | None = None,
    candidate_knobs: Sequence[str] | None = None,
    max_ladder_trials: int = DEFAULT_MAX_LADDER_TRIALS,
    calibration_profile: Mapping[str, Any] | Path | str | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Emit ``mindie-sim.rsi-target-plan/1`` with headroom, ranked knob targets, and calibrated ``exp`` gate."""
    del max_ladder_trials
    case_dict, resolved_sku = _resolve_case_for_facade(case_or_spec)
    hw = require_hardware(resolved_sku, "formulate_rsi_targets")
    arch = hw["arch"]

    model_section = case_dict["model"]
    par = case_dict["runtime"].get("parallel") or {}
    reqs = case_dict["workload"].get("requests") or ()
    first_req = reqs[0] if reqs else {}
    input_len = context if context is not None else int(first_req.get("prompt_tokens") or 1024)
    output_len = int(first_req.get("output_tokens") or 256)
    batch_size = max(1, sequences if sequences is not None else len(reqs))

    eff_report = analyze_efficiency_4d(
        case_dict,
        sku=resolved_sku,
        calibration_bundle=calibration_profile,
        phase=phase,
        tokens=int(tokens),
        context=input_len,
        sequences=batch_size,
    )
    roofline = eff_report["roofline"]
    t_ship_ms = float(roofline["realized_ms"])
    l_star_ms = float(roofline["physical_lower_bound_ms"])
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

    base_model_ref: Any = model_section.get("name") or model_section
    base_candidate: dict[str, Any] = {
        "candidate_id": "rsi-baseline",
        "model": base_model_ref,
        "sku": resolved_sku,
        "deployment_mode": "colocated",
        "tp": int(par.get("tp") or 1),
        "dp": int(par.get("dp") or 1),
        "ep": int(par.get("ep") or 1),
        "pp": int(par.get("pp") or 1),
        "dcp": int(par.get("cp", par.get("dcp", 1))),
        "pcp": int(par.get("pcp") or 1),
        "batch_size": batch_size,
        "input_len": input_len,
        "output_len": output_len,
        "quant": (model_section.get("quant") or {}).get("preset"),
        "layers": model_section.get("layers"),
        "extra_knobs": {},
    }

    warnings: list[str] = []
    base_screen: dict[str, Any] | None = None
    try:
        base_screen = screen_candidate_public(
            base_candidate,
            metric_name="tpot_ms",
            direction="minimize",
            calibration_profile=calibration_profile,
        )
    except TimeoutError:
        raise
    except ValueError as exc:
        warnings.append(f"rsi_baseline_screen_skipped:{type(exc).__name__}:{exc}")

    base_tpot_ms = (base_screen or {}).get("predicted_metric") or t_ship_ms
    base_hbm_gib = (base_screen or {}).get("hbm_used_gib")

    knobs_to_test = tuple(candidate_knobs) if candidate_knobs is not None else DEFAULT_RSI_CANDIDATE_KNOBS
    ranked_targets = _rank_candidates(
        base_candidate, knobs_to_test, arch, base_tpot_ms, base_hbm_gib, calibration_profile, warnings,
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
            "primary_bottleneck": eff_report["efficiency_4d"]["primary_bottleneck"],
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


def _rank_candidates(base_candidate, knobs_to_test, arch, base_tpot_ms, base_hbm_gib,
                     calibration_profile, warnings):
    ranked_targets: list[dict[str, Any]] = []
    for knob_id in knobs_to_test:
        pert = _build_knob_perturbation(base_candidate, str(knob_id), arch)
        if pert is None:
            continue
        layer_name, before_val, after_val, mut_cand = pert
        mut_cand["candidate_id"] = f"rsi-{knob_id}"
        try:
            screened = screen_candidate_public(
                mut_cand,
                metric_name="tpot_ms",
                direction="minimize",
                calibration_profile=calibration_profile,
            )
        except TimeoutError:
            raise
        except ValueError as exc:
            warnings.append(f"rsi_knob_skipped:{knob_id}:{type(exc).__name__}:{exc}")
            continue
        cand_tpot = _safe_float(screened.get("predicted_metric"))
        cand_hbm = _safe_float(screened.get("hbm_used_gib"))
        speedup = (
            (base_tpot_ms / cand_tpot)
            if (cand_tpot is not None and cand_tpot > 0.0 and base_tpot_ms > 0.0)
            else 0.0
        )
        ranked_targets.append({
            "knob_id": str(knob_id),
            "layer": layer_name,
            "before": before_val,
            "after": after_val,
            "hbm_feasible": bool(screened.get("hbm_feasible")),
            "delta_tpot_ms": round(cand_tpot - base_tpot_ms, 6) if cand_tpot is not None else None,
            "predicted_speedup_ratio": round(speedup, 6),
            "hbm_delta_gib": (
                round(cand_hbm - base_hbm_gib, 4)
                if (cand_hbm is not None and base_hbm_gib is not None)
                else None
            ),
            "provenance": (screened.get("sim_provenance") or {}).get("source", "sim-builtin-baseline"),
            "sim_screen_candidate": mut_cand,
        })

    ranked_targets.sort(
        key=lambda row: (bool(row["hbm_feasible"]), float(row["predicted_speedup_ratio"])),
        reverse=True,
    )

    return ranked_targets


def _audit_launch(launch_script, base_candidate, warnings):
    launch_audit: dict[str, Any] | None = None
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
            from mindie_agent.sim.stacks.registry import get_stack

            codec = get_stack("vllm-ascend").launch_codec
            ingress = codec.parse_launch_config(script_text)
            audit_res = codec.audit_launch_config(ingress, base_candidate, base_candidate)
            launch_audit = deepcopy(dict(audit_res)) if isinstance(audit_res, Mapping) else {"raw": audit_res}
        except TimeoutError:
            raise
        except ValueError as exc:
            warnings.append(f"launch_script_audit_skipped:{type(exc).__name__}:{exc}")

    return launch_audit


def _advisor_hints(advisor_report):
    if advisor_report:
        for key in ("findings", "recommendations", "advisor_findings"):
            val = advisor_report.get(key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                return list(val)[:5]
    return []


def _extract_kpi_float(source: Mapping[str, Any], *keys: str) -> float | None:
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
    predicted: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    profiler_summary: Mapping[str, Any] | None = None,
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
) -> dict[str, Any]:
    """Compare predicted vs observed serving KPIs and classify closed-loop next action."""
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
    kpi_deltas: dict[str, dict[str, Any]] = {}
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
    host_share = (_safe_float(prof.get("host_share")) or 0.0) + (_safe_float(prof.get("aicpu_share")) or 0.0)
    host_gap_ms = _safe_float(prof.get("host_gap_ms")) or 0.0
    obs_step = _extract_kpi_float(observed, "step_ms", "tpot_ms", "tpot_p50_ms") or 0.0
    host_gap_share = (host_gap_ms / obs_step) if (host_gap_ms > 0.0 and obs_step > 0.0) else 0.0
    dom_bneck = str(prof.get("dominant_bottleneck") or "").lower()
    host_dominated = (
        host_share >= HOST_GAP_DOMINANT_SHARE
        or host_gap_share >= HOST_GAP_DOMINANT_SHARE
        or dom_bneck == "launch_host_bound"
    )

    hbm_entry = kpi_deltas.get("hbm_used_gib")
    hbm_oom_mismatch = bool(observed.get("oom") is True and predicted.get("hbm_feasible", True) is True)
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
            "host_gap_share": round(host_gap_share, 4),
            "dominant_profiler_bottleneck": dom_bneck or None,
            "host_dominated": host_dominated,
            "hbm_oom_mismatch": hbm_oom_mismatch,
        },
        "next_action": next_action,
        "warnings": [] if kpi_deltas or hbm_oom_mismatch else ["no_comparable_kpis_provided"],
    }
