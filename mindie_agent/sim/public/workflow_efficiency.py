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

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Protocol, TypeAlias, TypedDict

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.roofline import US_PER_MS, ratio
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.prediction.network.peaks import resolve_efficiency_scope
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    normalize_json_object,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.step import Phase, ReplayOptions, Scope, StepRequest

from .api_support import compile_origin_step, evaluate_origin_step
from .calibration_bundle import (
    CalibrationBundleInput,
    _apply_calibration_overlay_to_case,
    load_bound_primitives,
    load_calibration_bundle,
)
from .values import _unwrap_model_input as _legacy_unwrap_model_input
from .workflow_catalog import require_hardware

_CaseValue: TypeAlias = JsonTree
_CaseRecord: TypeAlias = dict[str, _CaseValue]
_ModelInput: TypeAlias = str | Path | Mapping[str, _CaseValue]
_BundleInput: TypeAlias = CalibrationBundleInput
_CaseInput: TypeAlias = Case | _ModelInput



class _ComposeForwarder(Protocol):
    def __call__(self, model: _ModelInput, hardware: str, /, **options: _CaseValue) -> _CaseRecord: ...


DEFAULT_CONTEXT_TOKENS = 4096
TOP_BOTTLENECK_FAMILIES_LIMIT = 3
_REPORT_DIGITS = 6
EFFICIENCY_4D_SCHEMA = "mindie-sim.efficiency-4d/1"
_BOUND_TO_PRIMARY_BOTTLENECK: Mapping[str, str] = {
    "cube_bound": "compute_cube",
    "vector_bound": "compute_vector",
    "memory_bound": "hbm_bandwidth",
    "link_bound": "hccl_comm_exposed",
    "launch_bound": "scheduling_host_or_bubble",
}


def _clamp_unit(value: float) -> float:
    return round(max(0.0, min(1.0, value)), _REPORT_DIGITS)


def _unwrap_model_input(model: _CaseValue | Path) -> _ModelInput:
    result = _legacy_unwrap_model_input(model)
    if isinstance(result, (str, Path, Mapping)):
        return result
    raise ModelingError("workflow_model_input_invalid")


def _require_efficiency_sku(value: _CaseValue) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError("workflow_efficiency_sku_required")
    return value.strip()


def _resolve_case_for_facade(
    case_or_spec: _CaseInput,
    *,
    sku: str | None = None,
) -> tuple[_CaseRecord, str]:
    from mindie_agent.sim.compose import compose_case

    if isinstance(case_or_spec, Case):
        case_doc: _CaseRecord = {**case_or_spec.to_dict()}
        return case_doc, _require_efficiency_sku(case_or_spec.machine.sku or sku)
    if isinstance(case_or_spec, Mapping) and {"machine", "model", "runtime"} <= case_or_spec.keys():
        machine = case_or_spec["machine"]
        if not isinstance(machine, Mapping):
            raise AttributeError(f"'{type(machine).__name__}' object has no attribute 'get'")
        resolved_sku = _require_efficiency_sku(machine.get("sku") or sku)
        return deepcopy(dict(case_or_spec)), resolved_sku
    if isinstance(case_or_spec, Mapping) and "model" in case_or_spec:
        # Preserve compose_case's own handling of dynamically forwarded options.
        compose: _ComposeForwarder = partial(compose_case)
        target_sku = _require_efficiency_sku(sku or case_or_spec.get("sku") or case_or_spec.get("hardware"))
        hw = require_hardware(target_sku, "analyze_efficiency_4d")
        compose_kw: _CaseRecord = {
            k: v for k, v in case_or_spec.items()
            if k not in {"model", "sku", "hardware", "batch_size"} and v is not None
        }
        if "concurrency" not in compose_kw and (batch_size := case_or_spec.get("batch_size")) is not None:
            compose_kw["concurrency"] = _option_int(batch_size)
        compose_kw.setdefault("topology_preset", hw["topology_preset"])
        composed = compose(_unwrap_model_input(case_or_spec["model"]), hw["sku"], **compose_kw)
        return composed, hw["sku"]
    if isinstance(case_or_spec, (str, Path)):
        hw = require_hardware(_require_efficiency_sku(sku), "analyze_efficiency_4d")
        return compose_case(str(case_or_spec), hw["sku"], topology_preset=hw["topology_preset"]), hw["sku"]
    raise ValueError(f"Unsupported case_or_spec type: {type(case_or_spec).__name__}")


def _option_int(value: _CaseValue) -> int:
    # Legacy options use Python's int conversion, including its error behavior.
    return partial(int)(value)


def analyze_efficiency_4d(
    case_or_spec: _CaseInput,
    *,
    sku: str | None = None,
    calibration_bundle: _BundleInput | None = None,
    allow_cross_sku_overlay: bool = False,
    primitive_table: PrimitiveTable | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    **kwargs: _CaseValue,
) -> dict[str, PlainJsonValue]:
    """Evaluate a fixed step and project its canonical efficiency and roofline."""
    phase_name = str(kwargs.pop("phase", "decode"))
    tokens = _option_int(kwargs.pop("tokens", 1))
    context = _option_int(kwargs.pop("context", DEFAULT_CONTEXT_TOKENS))
    sequences = _option_int(kwargs.pop("sequences", 1))
    requested_scope = kwargs.pop("scope", None)
    if kwargs:
        raise ValueError(f"efficiency_unknown_options:{','.join(sorted(kwargs))}")

    bundle_info = None
    overlay_applied = False
    overlay_applied_keys: list[str] = []
    if isinstance(case_or_spec, Case) and calibration_bundle is None:
        _require_efficiency_sku(case_or_spec.machine.sku or sku)
        case = case_or_spec
    else:
        case_dict, resolved_sku = _resolve_case_for_facade(case_or_spec, sku=sku)
        if calibration_bundle is not None:
            bundle_info = load_calibration_bundle(
                calibration_bundle, target_sku=resolved_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
            )
            overlaid, overlay_applied, overlay_applied_keys = _apply_calibration_overlay_to_case(
                normalize_json_object(case_dict), bundle_info,
            )
            case_dict = {**overlaid}
        case = parse_case(case_dict)

    # The legacy resolver passes explicit scope values through to validation.
    scope_name = (
        resolve_efficiency_scope(case, requested_scope)
        if requested_scope is None or isinstance(requested_scope, str) else requested_scope
    )
    if phase_name not in ("prefill", "decode") or scope_name not in ("body", "model"):
        raise ValueError(f"efficiency_invalid_phase_or_scope:{phase_name}:{scope_name}")
    phase: Phase = "prefill" if phase_name == "prefill" else "decode"
    scope: Scope = "body" if scope_name == "body" else "model"
    for name, value, minimum in (("tokens", tokens, 1), ("sequences", sequences, 1), ("context", context, 0)):
        if value < minimum:
            raise ValueError(f"efficiency_invalid_{name}:{value}")
    request = StepRequest(phase, tokens, context, sequences, scope, admission_mode=admission_mode)

    if primitive_table is None:
        primitive_table = load_bound_primitives(bundle_info)
    if primitive_table is not None and bundle_info is not None:
        overlay_applied = True
        overlay_applied_keys.append("primitive_table")
    spine, _, _, plan = compile_origin_step(case, request, primitive_table=primitive_table)
    origin = evaluate_origin_step(spine, plan, request, ReplayOptions())
    return project_origin_efficiency_4d(
        origin, request, bundle_info=(
            {key: project_json(bundle_info[key]) for key in (
                "warnings", "bundle_sha256", "covered_families", "baseline_fallback_families", "provenance",
            )} if bundle_info is not None else None
        ), overlay_applied=overlay_applied,
        overlay_applied_keys=overlay_applied_keys,
    )


class _FamilyTiming(TypedDict):
    family: str
    recipe: str
    duration_ms: float
    exposed_ms: float
    share_of_step: float


def _family_breakdown(
    kernels: tuple[EvaluatedKernelReceipt, ...], span_us: float,
) -> list[_FamilyTiming]:
    # Exposure is partitioned across all replicas. Duration describes the lead replica.
    lead_replica = min((kernel.occurrence_key[0] for kernel in kernels), default=0)
    exposed_by_family: dict[tuple[str, str], float] = defaultdict(float)
    duration_by_family: dict[tuple[str, str], float] = defaultdict(float)
    for kernel in kernels:
        key = kernel.family, kernel.implementation_id or kernel.aclnn_symbol
        exposed_by_family[key] += kernel.exposed_us
        if kernel.occurrence_key[0] == lead_replica:
            duration_by_family[key] += kernel.duration_us
    rows: list[_FamilyTiming] = []
    for (family, recipe), exposed_us in exposed_by_family.items():
        duration_us = duration_by_family[family, recipe]
        rows.append({
            "family": family,
            "recipe": recipe,
            "duration_ms": round(duration_us / US_PER_MS, _REPORT_DIGITS),
            "exposed_ms": round(exposed_us / US_PER_MS, _REPORT_DIGITS),
            "share_of_step": round(ratio(duration_us, span_us), _REPORT_DIGITS),
        })
    return sorted(rows, key=_family_duration_order)


def _family_duration_order(row: _FamilyTiming) -> tuple[float, str, str]:
    return -row["duration_ms"], row["family"], row["recipe"]


def _family_exposure(row: _FamilyTiming) -> float:
    return row["exposed_ms"]


def project_origin_efficiency_4d(
    origin: EvaluatedOriginReceipt,
    request: StepRequest,
    *,
    bundle_info: Mapping[str, JsonValue] | None = None,
    overlay_applied: bool = False,
    overlay_applied_keys: list[str] | None = None,
) -> dict[str, PlainJsonValue]:
    """Project the workflow efficiency payload from a finalized Track A step receipt."""
    summary = origin.summary
    span_us = summary.step_span_us
    bounds_us = {
        "cube_bound": summary.exposed_cube_us,
        "vector_bound": summary.exposed_vector_us,
        "memory_bound": summary.exposed_hbm_us,
        "link_bound": summary.exposed_comm_us,
        "launch_bound": summary.exposed_host_bubble_us,
    }
    primary = _BOUND_TO_PRIMARY_BOTTLENECK[max(bounds_us, key=bounds_us.__getitem__)]
    link_ideal_us = summary.link_util * span_us
    comm_denom = max(link_ideal_us, summary.exposed_comm_us)
    comm_overlap = 1.0 - ratio(summary.exposed_comm_us, comm_denom)
    serial_eff = ratio(
        sum(kernel.l_star_us for kernel in origin.kernels),
        sum(kernel.duration_us for kernel in origin.kernels),
    )
    fused = [kernel for kernel in origin.kernels if kernel.core_type == "MIX"]
    fused_us = sum(kernel.duration_us for kernel in fused)
    cv_overlap: JsonValue = (
        _clamp_unit(sum(kernel.cv_overlap_ratio * kernel.duration_us for kernel in fused) / fused_us)
        if fused_us else JsonNull.NULL
    )
    family_breakdown = _family_breakdown(origin.kernels, span_us)
    top_families = sorted(family_breakdown, key=_family_exposure, reverse=True)

    native_steps = summary.native_op_count
    python_steps = summary.python_continuation_count
    # Some receipts have kernel-level backend evidence but no step counters.
    has_step_counts = bool(native_steps or python_steps)
    backend = "unobserved"
    if native_steps or any(kernel.native_accel_used for kernel in origin.kernels):
        backend = "c_native"
    elif python_steps or origin.kernels:
        backend = "python"
    degraded_reasons = [
        f"sim_accel_fallback:{reason}"
        for reason in summary.native_disabled_reasons
        if reason not in {"explicit_python", "auto_tiny_workload", "no_native_window"}
    ]

    calibration: JsonValue = JsonNull.NULL
    if bundle_info is not None:
        warnings = bundle_info["warnings"]
        if not isinstance(warnings, list):
            raise ModelingError("efficiency_calibration_warnings_not_array")
        calibration = {
            "applied": overlay_applied,
            "reason": JsonNull.NULL if overlay_applied else "no_applicable_overlay_parameters",
            "applied_overrides": [*(overlay_applied_keys or ())],
            "bundle_sha256": project_json(bundle_info["bundle_sha256"]),
            "covered_families": bundle_info["covered_families"],
            "baseline_fallback_families": bundle_info["baseline_fallback_families"],
            "warnings": (
                list(warnings) if overlay_applied
                else [*warnings, "calibration_overlay_no_applicable_parameters"]
            ),
        }
    report: JsonObject = {
        "schema": EFFICIENCY_4D_SCHEMA,
        "sku": origin.hardware_env.canonical_sku,
        "phase": request.phase,
        "admission_mode": origin.admission_mode.value,
        "provenance_tier": origin.provenance_tier.value,
        "ledger_sha256": origin.ledger_sha256,
        "provenance": (
            bundle_info["provenance"]
            if (bundle_info is not None and overlay_applied)
            else "sim-builtin-baseline"
        ),
        "dev_zero_ctx_verified": True,
        "accelerator_use": {
            "backend": backend,
            "native_steps": native_steps if has_step_counts else JsonNull.NULL,
            "python_steps": python_steps if has_step_counts else JsonNull.NULL,
            "scope": "winner_replay",
        },
        "efficiency_4d": {
            "compute_eff": _clamp_unit(summary.mfu),
            "vector_eff": _clamp_unit(summary.vec_mfu),
            "memory_bw_eff": _clamp_unit(summary.mbu),
            "comm_overlap_eff": _clamp_unit(comm_overlap),
            "link_util": _clamp_unit(summary.link_util),
            "cv_overlap": cv_overlap,
            "sched_batch_bubble_eff": _clamp_unit(serial_eff),
            "primary_bottleneck": primary,
        },
        "roofline": {
            "cube_ideal_ms": round(summary.mfu * span_us / US_PER_MS, _REPORT_DIGITS),
            "vec_ideal_ms": round(summary.vec_mfu * span_us / US_PER_MS, _REPORT_DIGITS),
            "hbm_ideal_ms": round(summary.mbu * span_us / US_PER_MS, _REPORT_DIGITS),
            "link_ideal_ms": round(link_ideal_us / US_PER_MS, _REPORT_DIGITS),
            "physical_lower_bound_ms": round(summary.l_star_resource_cut_us / US_PER_MS, _REPORT_DIGITS),
            "critical_path_roofline_ms": round(summary.l_star_critical_path_us / US_PER_MS, _REPORT_DIGITS),
            "realized_ms": round(span_us / US_PER_MS, _REPORT_DIGITS),
            "roofline_efficiency": _clamp_unit(summary.overlap_efficiency),
        },
        "breakdown_by_bound": {
            bound: {
                "duration_ms": round(duration_us / US_PER_MS, _REPORT_DIGITS),
                "share_of_step": round(ratio(duration_us, span_us), _REPORT_DIGITS),
            }
            for bound, duration_us in bounds_us.items()
        },
        "breakdown_by_family": [
            {
                "family": row["family"], "recipe": row["recipe"], "duration_ms": row["duration_ms"],
                "exposed_ms": row["exposed_ms"], "share_of_step": row["share_of_step"],
            }
            for row in family_breakdown
        ],
        "top_bottleneck_families": [
            {
                "family": row["family"], "recipe": row["recipe"],
                "share_of_step": row["share_of_step"], "exposed_ms": row["exposed_ms"],
            }
            for row in top_families[:TOP_BOTTLENECK_FAMILIES_LIMIT]
        ],
        "engine_backend": backend,
        "degraded": bool(degraded_reasons),
        "degraded_reasons": [*degraded_reasons],
        "calibration_overlay": calibration,
    }
    return {key: plain_json_value(value) for key, value in report.items()}
