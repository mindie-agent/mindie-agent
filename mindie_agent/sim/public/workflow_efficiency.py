# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project network efficiency and calibration provenance for workflow callers."""
from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from .calibration_bundle import (
    _apply_calibration_overlay_to_case,
    load_bound_primitives,
    load_calibration_bundle,
)
from .values import _safe_float, _unwrap_model_input
from .workflow_catalog import require_hardware

DEFAULT_CONTEXT_TOKENS = 4096
TOP_BOTTLENECK_FAMILIES_LIMIT = 3
MIN_POSITIVE_DENOM = 1e-9
EFFICIENCY_4D_SCHEMA = "mindie-sim.efficiency-4d/1"
_BOUND_TO_PRIMARY_BOTTLENECK: Mapping[str, str] = {
    "cube_bound": "compute_cube",
    "vector_bound": "compute_vector",
    "memory_bound": "hbm_bandwidth",
    "link_bound": "hccl_comm_exposed",
    "launch_bound": "scheduling_host_or_bubble",
}

def _clamp_unit(value: float | None) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    return round(max(0.0, min(1.0, float(value))), 6)


def _resolve_case_for_facade(
    case_or_spec: Any,
    *,
    sku: str | None = None,
) -> tuple[dict[str, Any], str]:
    from mindie_agent.sim.compose import compose_case
    from mindie_agent.sim.schema.case import Case

    if isinstance(case_or_spec, Case):
        raw_dict = case_or_spec.to_dict()
        resolved_sku = case_or_spec.machine.sku or sku or "Ascend910_9392"
        return raw_dict, resolved_sku
    if isinstance(case_or_spec, Mapping) and {"machine", "model", "runtime"} <= case_or_spec.keys():
        resolved_sku = str(case_or_spec["machine"].get("sku") or sku or "Ascend910_9392")
        return deepcopy(dict(case_or_spec)), resolved_sku
    if isinstance(case_or_spec, Mapping) and "model" in case_or_spec:
        target_sku = str(sku or case_or_spec.get("sku") or case_or_spec.get("hardware") or "Ascend910_9392")
        hw = require_hardware(target_sku, "analyze_efficiency_4d")
        compose_kw = {
            k: v for k, v in case_or_spec.items()
            if k not in {"model", "sku", "hardware", "batch_size"} and v is not None
        }
        if "concurrency" not in compose_kw and case_or_spec.get("batch_size") is not None:
            compose_kw["concurrency"] = int(case_or_spec["batch_size"])
        compose_kw.setdefault("topology_preset", hw["topology_preset"])
        composed = compose_case(_unwrap_model_input(case_or_spec["model"]), hw["sku"], **compose_kw)
        return composed, hw["sku"]
    if isinstance(case_or_spec, (str, Path)):
        hw = require_hardware(sku or "Ascend910_9392", "analyze_efficiency_4d")
        return compose_case(str(case_or_spec), hw["sku"], topology_preset=hw["topology_preset"]), hw["sku"]
    raise ValueError(f"Unsupported case_or_spec type: {type(case_or_spec).__name__}")


def _extract_primary_bottleneck(breakdown_by_bound: Mapping[str, Any]) -> str:
    best_bound = "hbm_bandwidth"
    best_share = -1.0
    for bound_key, label in _BOUND_TO_PRIMARY_BOTTLENECK.items():
        row = breakdown_by_bound.get(bound_key)
        if not isinstance(row, Mapping):
            continue
        share = _safe_float(row.get("share_of_step") or row.get("duration_ms")) or 0.0
        if share > best_share:
            best_share = share
            best_bound = label
    return best_bound


def analyze_efficiency_4d(
    case_or_spec: Any,
    *,
    sku: str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run ``analyze_network_efficiency`` and project the canonical 4D efficiency vector & roofline."""
    from mindie_agent.sim.prediction.network.analysis import analyze_network_efficiency
    from mindie_agent.sim.schema.case import Case

    case_input: Any
    overlay_applied = False
    overlay_applied_keys: list[str] = []
    if isinstance(case_or_spec, Case) and calibration_bundle is None:
        case_input = case_or_spec
        resolved_sku = case_or_spec.machine.sku or sku or "Ascend910_9392"
        bundle_info = None
    else:
        case_dict, resolved_sku = _resolve_case_for_facade(case_or_spec, sku=sku)
        bundle_info = None
        if calibration_bundle is not None:
            bundle_info = load_calibration_bundle(
                calibration_bundle,
                target_sku=resolved_sku,
                allow_cross_sku_overlay=allow_cross_sku_overlay,
            )
            case_dict, overlay_applied, overlay_applied_keys = _apply_calibration_overlay_to_case(
                case_dict, bundle_info
            )
        case_input = case_dict

    phase = str(kwargs.pop("phase", "decode"))
    tokens = int(kwargs.pop("tokens", 1))
    context = int(kwargs.pop("context", DEFAULT_CONTEXT_TOKENS))
    sequences = int(kwargs.pop("sequences", 1))
    scope = kwargs.pop("scope", None)

    evaluation = _calibrated_evaluation(case_input, bundle_info)
    if evaluation is not None:
        overlay_applied = True
        overlay_applied_keys.append("primitive_table")
    eff = analyze_network_efficiency(
        case_input,
        phase=phase,
        tokens=tokens,
        context=context,
        sequences=sequences,
        scope=scope, evaluation_context=evaluation,
    )

    return _efficiency_report(eff, resolved_sku, phase, bundle_info, overlay_applied, overlay_applied_keys)


def _efficiency_report(eff, resolved_sku, phase, bundle_info, overlay_applied, overlay_applied_keys):
    graph_ms = _safe_float(eff.get("graph_duration_ms")) or 0.0
    breakdown_bound = eff.get("breakdown_by_bound") or {}
    link_bound_row = breakdown_bound.get("link_bound") or {}
    exposed_comm_ms = _safe_float(link_bound_row.get("duration_ms")) or 0.0
    total_link_bytes = _safe_float(eff.get("total_link_bytes")) or 0.0
    total_link_ideal_ms = _safe_float(eff.get("total_link_ideal_ms")) or 0.0
    if total_link_bytes > 0.0:
        comm_denom = max(total_link_ideal_ms, exposed_comm_ms, MIN_POSITIVE_DENOM)
        comm_overlap_eff = _clamp_unit(1.0 - (exposed_comm_ms / comm_denom))
    else:
        comm_overlap_eff = 1.0

    serial_eff = _safe_float(eff.get("operator_serial_roofline_efficiency"))
    if serial_eff is None and graph_ms > 0.0:
        serial_ideal = _safe_float(eff.get("operator_serial_roofline_ideal_ms")) or 0.0
        serial_eff = serial_ideal / graph_ms

    families_raw = eff.get("breakdown_by_family") or ()
    sorted_fams = sorted(
        families_raw,
        key=lambda row: _safe_float(row.get("duration_ms")) or 0.0,
        reverse=True,
    )
    top_families = [
        {
            "family": str(row.get("family") or ""),
            "recipe": str(row.get("recipe") or ""),
            "share_of_step": round(_safe_float(row.get("share_of_step")) or 0.0, 6),
            "exposed_ms": round(_safe_float(row.get("duration_ms")) or 0.0, 6),
        }
        for row in sorted_fams[:TOP_BOTTLENECK_FAMILIES_LIMIT]
    ]

    accel_status = eff.get("accel_status") or {}
    fallback_reason = accel_status.get("fallback_reason")
    degraded_reasons: list[str] = []
    if fallback_reason and str(fallback_reason) not in {"explicit_python", "auto_tiny_workload"}:
        degraded_reasons.append(f"sim_accel_fallback:{fallback_reason}")

    cube_ideal_ms = _safe_float(eff.get("total_cube_ideal_ms")) or 0.0
    vec_ideal_ms = _safe_float(eff.get("total_vec_ideal_ms")) or 0.0
    hbm_ideal_ms = _safe_float(eff.get("total_hbm_ideal_ms")) or 0.0
    phys_cut_ms = _safe_float(eff.get("physical_resource_cut_ms"))
    crit_roof_ms = _safe_float(eff.get("critical_path_roofline_ms"))
    phys_lb_ms = phys_cut_ms if phys_cut_ms is not None else max(cube_ideal_ms, vec_ideal_ms, hbm_ideal_ms, total_link_ideal_ms)

    return {
        "schema": EFFICIENCY_4D_SCHEMA,
        "sku": resolved_sku,
        "phase": phase,
        "provenance": (
            bundle_info["provenance"]
            if (bundle_info is not None and overlay_applied)
            else "sim-builtin-baseline"
        ),
        "dev_zero_ctx_verified": True,
        "efficiency_4d": {
            "compute_eff": _clamp_unit(_safe_float(eff.get("network_cube_mfu"))),
            "vector_eff": _clamp_unit(_safe_float(eff.get("network_vec_mfu"))),
            "memory_bw_eff": _clamp_unit(_safe_float(eff.get("network_mbu"))),
            "comm_overlap_eff": comm_overlap_eff,
            "link_util": _clamp_unit(_safe_float(eff.get("network_link_util"))),
            "cv_overlap": _safe_float(eff.get("network_cv_overlap")),
            "sched_batch_bubble_eff": _clamp_unit(serial_eff),
            "primary_bottleneck": _extract_primary_bottleneck(breakdown_bound),
        },
        "roofline": {
            "cube_ideal_ms": round(cube_ideal_ms, 6),
            "vec_ideal_ms": round(vec_ideal_ms, 6),
            "hbm_ideal_ms": round(hbm_ideal_ms, 6),
            "link_ideal_ms": round(total_link_ideal_ms, 6),
            "physical_lower_bound_ms": round(phys_lb_ms, 6),
            "critical_path_roofline_ms": round(crit_roof_ms, 6) if crit_roof_ms is not None else None,
            "realized_ms": round(graph_ms, 6),
        },
        "top_bottleneck_families": top_families,
        "engine_backend": str(eff.get("engine_backend") or accel_status.get("accel_backend") or "python"),
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
        "calibration_overlay": (
            {
                "applied": overlay_applied,
                "reason": None if overlay_applied else "no_applicable_overlay_parameters",
                "applied_overrides": overlay_applied_keys,
                "bundle_sha256": bundle_info["bundle_sha256"],
                "covered_families": bundle_info["covered_families"],
                "baseline_fallback_families": bundle_info["baseline_fallback_families"],
                "warnings": (
                    list(bundle_info["warnings"])
                    if overlay_applied
                    else [*bundle_info["warnings"], "calibration_overlay_no_applicable_parameters"]
                ),
            }
            if bundle_info is not None
            else None
        ),
    }




def _calibrated_evaluation(case, bundle):
    table = load_bound_primitives(bundle)
    if table is None:
        return None
    from mindie_agent.sim.prediction.evaluation import EvaluationContext
    from mindie_agent.sim.prediction.structure import parse_case

    return EvaluationContext.create(parse_case(case), primitive_table=table)
