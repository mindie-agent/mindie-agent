# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public workflow entrypoints for the simulation engine.

[Role] Orchestrate solver, canonical step evaluation and report projections.
[Invariants] Keep model and hardware resolution in the composer and hub.
[Timeouts & Locks] Uses the underlying evaluation and solver deadlines.
[Side-Effect Policy] Reads declared inputs and returns data to callers.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeGuard, Unpack

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

from ...contracts.wire import ONE_LAYER_PROBE_SUMMARY_SCHEMA
from ..ir.origin_receipt import EvaluatedOriginReceipt
from ..primitives.schema import PrimitiveTable
from ..schema.json_wire import PlainJsonValue
from ..schema.scenario import missing_scenario_error
from ..schema.step import StepRequest
from .calibration_bundle import (
    CALIBRATION_BUNDLE_SCHEMA,
    CalibrationBundleInfo,
    _build_calibrated_solver_hardware,
    load_bound_primitives,
    load_calibration_bundle,
)
from .values import _safe_float
from .workflow_catalog import (
    PUBLIC_CAPABILITIES_SCHEMA,
    WORKFLOW_FACADE_HOOKS,
    _SupportedHardware,
    list_ascend_profiles,
    list_catalog_models,
    list_hardware_skus,
    list_model_catalog,
    normalize_hardware_probe,
    probe_public_capabilities,
    require_hardware,
    resolve_model_catalog_key,
)
from .workflow_efficiency import (
    EFFICIENCY_4D_SCHEMA,
    _BundleInput,
    _CaseInput,
    _CaseRecord,
    _CaseValue,
    _ModelInput,
    _unwrap_model_input,
    analyze_efficiency_4d,
    project_origin_efficiency_4d,
)
from .workflow_experiments import (
    CALIBRATION_RECONCILE_SCHEMA,
    RSI_TARGET_PLAN_SCHEMA,
    SERVICE_RECONCILIATION_SCHEMA,
    formulate_rsi_targets,
    reconcile_bundle_observations,
    reconcile_service_observation,
)
from .workflow_launch import (
    DEFAULT_SERVING_STACK,
    LAUNCH_CONFIG_SCHEMA,
    StackAdapterUnshipped,
    render_stack_launch_config,
)
from .workflow_screen import SCREEN_CANDIDATE_SCHEMA, screen_candidate_public

if TYPE_CHECKING:
    from .reporting import _SolveOptions, _SolveOptionsWithoutMode

DEFAULT_INPUT_LEN = 2048
DEFAULT_OUTPUT_LEN = 128
MS_PER_SECOND = 1000.0

ONE_LAYER_PROBE_PLAN_SCHEMA = ONE_LAYER_PROBE_SUMMARY_SCHEMA
SKU_COMPARISON_PUBLIC_SCHEMA = "mindie-sim.sku-comparison-public/1"
_VALID_DEPLOYMENT_MODES = frozenset({
    "colocated",
    "pd_disaggregated",
    "pd_prefill",
    "pd_decode",
})
_FORBIDDEN_READONLY_EXPORT_KWARGS = frozenset({
    "xlsx_path",
    "trace_path",
    "output_path",
    "export_path",
    "out_path",
    "report_path",
    "output_dir",
    "out_dir",
    "export_dir",
    "bundle_dir",
    "write_path",
})


class _EfficiencyAnalyzer(Protocol):
    def __call__(
        self, case_or_spec: _CaseInput, *, sku: str | None = None,
        calibration_bundle: _BundleInput | None = None, allow_cross_sku_overlay: bool = False,
        primitive_table: PrimitiveTable | None = None, **kwargs: _CaseValue,
    ) -> dict[str, PlainJsonValue]: ...


_EfficiencyProjector: TypeAlias = Callable[[EvaluatedOriginReceipt, StepRequest], dict[str, PlainJsonValue]]
_SolverOption: TypeAlias = "_CaseValue | Path | PrimitiveTable | _EfficiencyAnalyzer | _EfficiencyProjector"
_WorkflowValue: TypeAlias = "None | bool | int | float | str | Sequence[_WorkflowValue] | Mapping[str, _WorkflowValue] | _SupportedHardware | _CaseValue"
_WorkflowRecord: TypeAlias = dict[str, _WorkflowValue]


class _PublicSolver(Protocol):
    def __call__(
        self, model: _ModelInput, /, *, sku: str, deployment_mode: str, stack: str,
        calibration_bundle: _BundleInput | None, allow_cross_sku_overlay: bool,
        **kwargs: _SolverOption,
    ) -> _WorkflowRecord: ...


def _mutable_record(value: _WorkflowValue) -> TypeGuard[_WorkflowRecord]:
    return isinstance(value, dict)


def _reject_readonly_export_kwargs(entry_name: str, kwargs: Iterable[str]) -> None:
    """Enforce strictly read-only contract by rejecting any file-export keyword arguments."""
    forbidden = sorted(str(k) for k in kwargs if str(k) in _FORBIDDEN_READONLY_EXPORT_KWARGS)
    if forbidden:
        raise ValueError(
            f"Read-only public facade {entry_name} does not allow file-export kwargs: "
            + ", ".join(forbidden)
        )


def reconcile_calibration_bundle(
    bundle_path_or_dict: _BundleInput,
    *,
    model_spec_or_id: _ModelInput | None = None,
    sku: str | None = None,
    observed_subgraphs: Mapping[str, _CaseValue] | Sequence[Mapping[str, _CaseValue]] | None = None,
) -> _WorkflowRecord:
    """Validate a calibration bundle and project its measured-to-modeled parity."""
    loaded = load_calibration_bundle(bundle_path_or_dict, target_sku=sku)
    report: _WorkflowRecord = {**reconcile_bundle_observations(loaded, model_spec_or_id, observed_subgraphs)}
    return report


def solve_deployment_public(
    model_spec_or_id: _ModelInput,
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: _BundleInput | None = None,
    allow_cross_sku_overlay: bool = False,
    stack_representable_only: bool = False,
    render_launch: bool = False,
    **kwargs: Unpack[_SolveOptionsWithoutMode],
) -> _WorkflowRecord:
    """Solve a deployment using the normalized hardware and calibration inputs.

    Shipping policy qualification is applied to every serving-stack winner. The
    ``stack_representable_only`` keyword remains accepted by existing callers.
    """
    _reject_readonly_export_kwargs("solve_deployment_public", kwargs.keys())
    if deployment_mode not in _VALID_DEPLOYMENT_MODES:
        raise ValueError(
            f"Invalid deployment_mode={deployment_mode!r}; expected one of {sorted(_VALID_DEPLOYMENT_MODES)}"
        )
    hw = require_hardware(sku, "solve_deployment_public")
    bundle_info: CalibrationBundleInfo | None = None
    if calibration_bundle is not None:
        bundle_info = load_calibration_bundle(
            calibration_bundle,
            target_sku=hw["sku"],
            allow_cross_sku_overlay=allow_cross_sku_overlay,
        )

    from .reporting import solve_deployment

    call_kwargs: _SolveOptions = {**kwargs, "deployment_mode": deployment_mode}
    call_kwargs.setdefault("topology_preset", hw["topology_preset"])
    call_kwargs["runtime_stack"] = stack
    if "efficiency_options" in call_kwargs and call_kwargs["efficiency_options"] is not None:
        call_kwargs.setdefault("efficiency_analyzer", analyze_efficiency_4d)
        call_kwargs.setdefault("winner_efficiency_projector", project_origin_efficiency_4d)

    solver_hw_arg: str | _CaseRecord = hw["sku"]
    overlay_applied = False
    applied_override_keys: list[str] = []
    overlay_extra_warnings: list[str] = []
    if bundle_info is not None:
        calibration = (
            _build_calibrated_solver_hardware(
                hw["sku"],
                bundle_info,
                deployment_mode=deployment_mode,
                caller_kv_bw_gbps=_safe_float(call_kwargs.get("kv_transfer_bw_gbps")),
            )
        )
        hw_override, derived_kv_bw, applied_override_keys, overlay_extra_warnings = calibration
        if hw_override is not None:
            solver_hw_arg = {**hw_override}
            overlay_applied = True
            if (
                derived_kv_bw is not None
                and call_kwargs.get("kv_transfer_bw_gbps") is None
                and deployment_mode == "pd_disaggregated"
            ):
                call_kwargs["kv_transfer_bw_gbps"] = derived_kv_bw

    primitive_table = load_bound_primitives(bundle_info)
    if primitive_table is not None:
        call_kwargs["primitive_table"] = primitive_table
        overlay_applied = True

    model = _unwrap_model_input(model_spec_or_id)
    solved = solve_deployment(str(model) if isinstance(model, Path) else model, solver_hw_arg, **call_kwargs)
    out: _WorkflowRecord = {**solved}
    if render_launch and out.get("feasible"):
        if not out.get("resolved_deployment_bindings"):
            raise StackAdapterUnshipped(stack)
        launch_config = render_stack_launch_config(
            solved, stack=stack, runtime_binding=call_kwargs.get("launch_runtime_binding"),
        )
        out["launch_config"] = launch_config

    provenance = (
        bundle_info["provenance"]
        if (bundle_info is not None and overlay_applied)
        else "sim-builtin-baseline"
    )
    out["provenance"] = provenance
    if _mutable_record(efficiency := out.get("efficiency_4d")):
        efficiency["provenance"] = provenance
    out["dev_zero_ctx_verified"] = True
    out["normalized_hardware"] = hw
    if bundle_info is not None:
        bundle_warnings = bundle_info["warnings"]
        if not isinstance(bundle_warnings, list):
            raise ValueError("calibration_bundle_warnings_not_array")
        overlay_warnings: list[_WorkflowValue] = [*bundle_warnings, *overlay_extra_warnings]
        out["calibration_overlay"] = {
            "applied": overlay_applied,
            "reason": None if overlay_applied else "no_applicable_overlay_parameters",
            "applied_overrides": applied_override_keys,
            "bundle_path": bundle_info["bundle_path"],
            "bundle_sha256": bundle_info["bundle_sha256"],
            "stack_fingerprint": bundle_info["stack_fingerprint"],
            "covered_families": bundle_info["covered_families"],
            "baseline_fallback_families": bundle_info["baseline_fallback_families"],
            "cross_sku_overlay": bundle_info["cross_sku_overlay"],
            "warnings": overlay_warnings,
        }
        if overlay_extra_warnings:
            warnings = out.setdefault("warnings", [])
            if not isinstance(warnings, list):
                raise ValueError("deployment_warnings_not_array")
            warnings.extend(overlay_extra_warnings)
    return out


def compare_skus_public(
    model_spec_or_id: _ModelInput,
    *,
    skus: Sequence[str],
    deployment_mode: str = "colocated",
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: _BundleInput | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: _SolverOption,
) -> _WorkflowRecord:
    """Compare a model across multiple canonical Ascend SKUs read-only."""
    _reject_readonly_export_kwargs("compare_skus_public", kwargs)
    if not skus:
        raise ValueError("skus must be a non-empty sequence of Ascend SKU names")
    if deployment_mode not in _VALID_DEPLOYMENT_MODES:
        raise ValueError(
            f"Invalid deployment_mode={deployment_mode!r}; expected one of {sorted(_VALID_DEPLOYMENT_MODES)}"
        )

    compare_options = dict(kwargs)
    incompatible = set(compare_options).intersection({
        "scenarios", "sensitivity", "phase", "scope", "query_tokens_per_sequence",
        "emit_advisory", "c11_active", "deadline", "progress_cb",
    })
    if incompatible:
        raise ValueError(f"compare_skus_public_incompatible_options:{','.join(sorted(incompatible))}")
    sla_key = "ttft_slo_ms" if deployment_mode == "pd_prefill" else "tpot_slo_ms"
    for alias, key in (
        ("context", "prompt_tokens"),
        ("output_budget", "output_tokens"),
        ("sla_ms", sla_key),
        ("max_batch", "max_sequences_per_dp"),
    ):
        if alias in compare_options:
            compare_options.setdefault(key, compare_options.pop(alias))
    required: tuple[str, ...] = ("num_devices", "prompt_tokens", "output_tokens")
    if deployment_mode == "pd_prefill" or compare_options.get("output_tokens") != 1:
        required = (*required, sla_key)
    missing = [key for key in required if compare_options.get(key) is None]
    if missing:
        raise missing_scenario_error(missing)

    hw_records = [require_hardware(sku, "compare_skus_public") for sku in skus]
    normalized_skus = [hw["sku"] for hw in hw_records]
    if calibration_bundle is not None:
        for normalized_sku in normalized_skus:
            load_calibration_bundle(
                calibration_bundle, target_sku=normalized_sku,
                allow_cross_sku_overlay=allow_cross_sku_overlay,
            )

    model_arg = _unwrap_model_input(model_spec_or_id)
    per_sku = {}
    bundle_provenances: set[str] = set()
    solve: _PublicSolver = partial(solve_deployment_public)
    for raw_sku, hw in zip(skus, hw_records, strict=True):
        sku_result = solve(
            model_arg,
            sku=raw_sku,
            deployment_mode=deployment_mode,
            stack=stack,
            calibration_bundle=calibration_bundle,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
            **compare_options,
        )
        per_sku[hw["sku"]] = sku_result
        bundle_provenances.add(str(sku_result["provenance"]))

    if "user-calibrated-bundle-cross-sku-warning" in bundle_provenances:
        provenance = "user-calibrated-bundle-cross-sku-warning"
    elif "user-calibrated-bundle" in bundle_provenances:
        provenance = "user-calibrated-bundle"
    else:
        provenance = "sim-builtin-baseline"

    return {
        "schema": SKU_COMPARISON_PUBLIC_SCHEMA,
        "deployment_mode": deployment_mode,
        "stack": stack,
        "skus": normalized_skus,
        "normalized_hardware": hw_records,
        "provenance": provenance,
        "dev_zero_ctx_verified": True,
        "comparison": {"per_sku": per_sku},
    }


def export_one_layer_probe_plan(
    model_spec_or_id: _ModelInput, *,
    sku: str, stack: str = DEFAULT_SERVING_STACK, batch_size: int = 1,
    input_len: int = DEFAULT_INPUT_LEN, output_len: int = DEFAULT_OUTPUT_LEN,
) -> _WorkflowRecord:
    """Return timing-free structural references for one-layer prefill and decode probes."""
    from ..compose import compose_case
    from .structure import export_structure

    hw = require_hardware(sku, "export_one_layer_probe_plan")
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_case(
        _unwrap_model_input(model_spec_or_id), hw["sku"], layers=1, tp=1, dp=1, ep=1, pp=1,
        prompt_tokens=input_len, output_tokens=output_len, concurrency=batch_size,
        topology_preset=hw["topology_preset"], runtime_stack=stack, admission_mode=probe,
    )
    cases: list[_WorkflowRecord] = []
    geometries: tuple[tuple[Literal["prefill", "decode"], int, int, str], ...] = (
        ("prefill", input_len, 0, f"s{input_len}"),
        ("decode", 1, input_len, f"c{input_len}"),
    )
    for phase, tokens, context, signature in geometries:
        structure = export_structure(
            normalize_json_object(case), phase=phase, tokens=tokens, context=context, sequences=batch_size, scope="model",
            admission_mode=probe,
        )
        structure_fields = plain_json_object(normalize_json_object(structure))
        nodes, subgraphs = structure_fields["nodes"], structure_fields["subgraphs"]
        if not isinstance(nodes, list) or not isinstance(subgraphs, list):
            raise ValueError("one_layer_probe_structure_rows_required")
        cases.append({
            "case_id": f"1layer-{phase}-b{batch_size}-{signature}", "phase": phase, "scope": "model",
            "layers": 1, "batch_size": batch_size, "input_len": input_len, "output_len": output_len,
            "tokens": tokens, "context": context, "graph_id": structure_fields["graph_id"],
            "node_count": len(nodes), "subgraph_count": len(subgraphs),
        })
    model_record = case["model"]
    if not isinstance(model_record, Mapping):
        raise ValueError("one_layer_probe_model_not_mapping")
    model = model_record["name"]
    return {
        "schema": ONE_LAYER_PROBE_PLAN_SCHEMA, "plan_id": f"one-layer-{model}-{hw['sku']}",
        "model": model, "sku": hw["sku"], "arch": hw["arch"], "topology_preset": hw["topology_preset"],
        "stack": stack, "layers": 1, "timing_free": True, "admission_mode": probe.value, "cases": cases,
    }


__all__ = [
    "CALIBRATION_BUNDLE_SCHEMA",
    "CALIBRATION_RECONCILE_SCHEMA",
    "EFFICIENCY_4D_SCHEMA",
    "LAUNCH_CONFIG_SCHEMA",
    "ONE_LAYER_PROBE_PLAN_SCHEMA",
    "PUBLIC_CAPABILITIES_SCHEMA",
    "RSI_TARGET_PLAN_SCHEMA",
    "SCREEN_CANDIDATE_SCHEMA",
    "SERVICE_RECONCILIATION_SCHEMA",
    "SKU_COMPARISON_PUBLIC_SCHEMA",
    "WORKFLOW_FACADE_HOOKS",
    "analyze_efficiency_4d",
    "compare_skus_public",
    "export_one_layer_probe_plan",
    "formulate_rsi_targets",
    "list_ascend_profiles",
    "list_catalog_models",
    "list_hardware_skus",
    "list_model_catalog",
    "load_calibration_bundle",
    "normalize_hardware_probe",
    "probe_public_capabilities",
    "reconcile_calibration_bundle",
    "reconcile_service_observation",
    "render_stack_launch_config",
    "resolve_model_catalog_key",
    "screen_candidate_public",
    "solve_deployment_public",
]
