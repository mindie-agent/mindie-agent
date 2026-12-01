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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.contracts.wire import ONE_LAYER_PROBE_SUMMARY_SCHEMA

from .calibration_bundle import (
    CALIBRATION_BUNDLE_SCHEMA,
    _build_calibrated_solver_hardware,
    load_bound_primitives,
    load_calibration_bundle,
)
from .calibration_reconciliation import CALIBRATION_RECONCILE_SCHEMA, reconcile_calibration_bundle
from .values import _safe_float, _unwrap_model_input
from .workflow_catalog import (
    PUBLIC_CAPABILITIES_SCHEMA,
    WORKFLOW_FACADE_HOOKS,
    list_ascend_profiles,
    list_catalog_models,
    list_hardware_skus,
    list_model_catalog,
    normalize_hardware_probe,
    probe_public_capabilities,
    require_hardware,
    resolve_model_catalog_key,
)
from .workflow_efficiency import EFFICIENCY_4D_SCHEMA, analyze_efficiency_4d
from .workflow_experiments import (
    RSI_TARGET_PLAN_SCHEMA,
    SERVICE_RECONCILIATION_SCHEMA,
    formulate_rsi_targets,
    reconcile_service_observation,
)
from .workflow_launch import LAUNCH_CONFIG_SCHEMA, render_stack_launch_config
from .workflow_screen import SCREEN_CANDIDATE_SCHEMA, screen_candidate_public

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


def _reject_readonly_export_kwargs(entry_name: str, kwargs: Mapping[str, Any]) -> None:
    """Enforce strictly read-only contract by rejecting any file-export keyword arguments."""
    forbidden = sorted(str(k) for k in kwargs if str(k) in _FORBIDDEN_READONLY_EXPORT_KWARGS)
    if forbidden:
        raise ValueError(
            f"Read-only public facade {entry_name} does not allow file-export kwargs: "
            + ", ".join(forbidden)
        )


def _filter_vllm_ascend_representable_solution(result: dict[str, Any]) -> dict[str, Any]:
    """Annotate/check partial EP compatibility for vLLM-Ascend when solver lacks native filter."""
    rec = result.get("recommended_deployment")
    if not isinstance(rec, Mapping):
        return result
    best = rec.get("best_configuration")
    if not isinstance(best, Mapping):
        return result
    par = best.get("parallel") if isinstance(best.get("parallel"), Mapping) else best
    ep = int(par.get("ep") or 1)
    tp = int(par.get("tp") or 1)
    dp = int(par.get("dp") or 1)
    pcp = int(par.get("pcp") or 1)
    if ep not in {1, dp * tp * pcp}:
        result.setdefault("warnings", []).append(
            f"vllm_ascend_partial_ep_unrepresentable:ep={ep},domain={dp * tp * pcp}"
        )
    return result


def solve_deployment_public(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = "vllm-ascend",
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    stack_representable_only: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve a deployment using the normalized hardware and calibration inputs."""
    _reject_readonly_export_kwargs("solve_deployment_public", kwargs)
    if deployment_mode not in _VALID_DEPLOYMENT_MODES:
        raise ValueError(
            f"Invalid deployment_mode={deployment_mode!r}; expected one of {sorted(_VALID_DEPLOYMENT_MODES)}"
        )
    hw = require_hardware(sku, "solve_deployment_public")
    bundle_info: dict[str, Any] | None = None
    if calibration_bundle is not None:
        bundle_info = load_calibration_bundle(
            calibration_bundle,
            target_sku=hw["sku"],
            allow_cross_sku_overlay=allow_cross_sku_overlay,
        )

    from ..solve import solve_deployment

    call_kwargs = dict(kwargs)
    call_kwargs.setdefault("topology_preset", hw["topology_preset"])
    call_kwargs["deployment_mode"] = deployment_mode
    call_kwargs["runtime_stack"] = stack

    solver_hw_arg: str | dict[str, Any] = hw["sku"]
    overlay_applied = False
    applied_override_keys: list[str] = []
    overlay_extra_warnings: list[str] = []
    if bundle_info is not None:
        hw_override, derived_kv_bw, applied_override_keys, overlay_extra_warnings = (
            _build_calibrated_solver_hardware(
                hw["sku"],
                bundle_info,
                deployment_mode=deployment_mode,
                caller_kv_bw_gbps=_safe_float(call_kwargs.get("kv_transfer_bw_gbps")),
            )
        )
        if hw_override is not None:
            solver_hw_arg = hw_override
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

    out = solve_deployment(_unwrap_model_input(model_spec_or_id), solver_hw_arg, **call_kwargs)
    if stack_representable_only and stack == "vllm-ascend":
        _filter_vllm_ascend_representable_solution(out)

    provenance = (
        bundle_info["provenance"]
        if (bundle_info is not None and overlay_applied)
        else "sim-builtin-baseline"
    )
    out["provenance"] = provenance
    out["dev_zero_ctx_verified"] = True
    out["normalized_hardware"] = hw
    if bundle_info is not None:
        overlay_warnings = [*bundle_info["warnings"], *overlay_extra_warnings]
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
            out.setdefault("warnings", []).extend(overlay_extra_warnings)
    return out


def compare_skus_public(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    skus: Sequence[str],
    deployment_mode: str = "colocated",
    stack: str = "vllm-ascend",
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare a model across multiple canonical Ascend SKUs read-only."""
    _reject_readonly_export_kwargs("compare_skus_public", kwargs)
    if not skus:
        raise ValueError("skus must be a non-empty sequence of Ascend SKU names")
    if deployment_mode not in _VALID_DEPLOYMENT_MODES:
        raise ValueError(
            f"Invalid deployment_mode={deployment_mode!r}; expected one of {sorted(_VALID_DEPLOYMENT_MODES)}"
        )

    hw_records = [require_hardware(sku, "compare_skus_public") for sku in skus]
    normalized_skus = [hw["sku"] for hw in hw_records]

    if calibration_bundle is not None:
        for canon_sku in normalized_skus:
            load_calibration_bundle(
                calibration_bundle,
                target_sku=canon_sku,
                allow_cross_sku_overlay=allow_cross_sku_overlay,
            )

    model_arg = _unwrap_model_input(model_spec_or_id)
    solver_only_keys = {
        "num_devices",
        "tpot_slo_ms",
        "ttft_slo_ms",
        "pinned_parallel",
        "pinned_prefill_parallel",
        "pinned_decode_parallel",
        "mode",
        "stack_representable_only",
        "granted_workers",
        "kv_pooling",
        "max_sequences_per_dp",
        "ablate_prs",
        "compare_track",
        "target_track",
        "rewrite_plan",
    }
    use_per_sku_solver = (
        not isinstance(model_arg, str)
        or deployment_mode != "colocated"
        or calibration_bundle is not None
        or bool(solver_only_keys.intersection(kwargs))
    )
    bundle_provenances: set[str] = set()
    if not use_per_sku_solver:
        from ..sku_comparison import compare_skus

        comp_kwargs = dict(kwargs)
        comp_kwargs.setdefault("runtime_stack", stack)
        comparison = compare_skus(model_arg, [
            {"sku": hw["sku"], "topology_preset": comp_kwargs.get("topology_preset", hw["topology_preset"])}
            for hw in hw_records
        ], **comp_kwargs)
    else:
        per_sku: dict[str, Any] = {}
        for raw_sku, canon_sku in zip(skus, normalized_skus, strict=True):
            sku_res = solve_deployment_public(
                model_arg,
                sku=raw_sku,
                deployment_mode=deployment_mode,
                stack=stack,
                calibration_bundle=calibration_bundle,
                allow_cross_sku_overlay=allow_cross_sku_overlay,
                **kwargs,
            )
            per_sku[canon_sku] = sku_res
            prov_item = str(sku_res.get("provenance") or "")
            if prov_item and prov_item != "sim-builtin-baseline":
                bundle_provenances.add(prov_item)
        comparison = {"per_sku": per_sku}

    if "user-calibrated-bundle-cross-sku-warning" in bundle_provenances:
        provenance = "user-calibrated-bundle-cross-sku-warning"
    elif bundle_provenances:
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
        "comparison": comparison,
    }


def export_one_layer_probe_plan(
    model_spec_or_id: str | Path | Mapping[str, Any], *,
    sku: str, stack: str = "vllm-ascend", batch_size: int = 1,
    input_len: int = DEFAULT_INPUT_LEN, output_len: int = DEFAULT_OUTPUT_LEN,
) -> dict[str, Any]:
    """Return timing-free structural references for one-layer prefill and decode probes."""
    from mindie_agent.sim.public.structure import export_structure

    from ..compose import compose_case

    hw = require_hardware(sku, "export_one_layer_probe_plan")
    case = compose_case(
        _unwrap_model_input(model_spec_or_id), hw["sku"], layers=1, tp=1, dp=1, ep=1, pp=1,
        prompt_tokens=input_len, output_tokens=output_len, concurrency=batch_size,
        topology_preset=hw["topology_preset"], runtime_stack=stack,
    )
    cases = []
    for phase, tokens, context, signature in (
        ("prefill", input_len, 0, f"s{input_len}"),
        ("decode", 1, input_len, f"c{input_len}"),
    ):
        structure = export_structure(
            case, phase=phase, tokens=tokens, context=context, sequences=batch_size, scope="model",
        )
        cases.append({
            "case_id": f"1layer-{phase}-b{batch_size}-{signature}", "phase": phase, "scope": "model",
            "layers": 1, "batch_size": batch_size, "input_len": input_len, "output_len": output_len,
            "tokens": tokens, "context": context, "graph_id": structure["graph_id"],
            "node_count": len(structure["nodes"]), "subgraph_count": len(structure["subgraphs"]),
        })
    model = case["model"]["name"]
    return {
        "schema": ONE_LAYER_PROBE_PLAN_SCHEMA, "plan_id": f"one-layer-{model}-{hw['sku']}",
        "model": model, "sku": hw["sku"], "arch": hw["arch"], "topology_preset": hw["topology_preset"],
        "stack": stack, "layers": 1, "timing_free": True, "cases": cases,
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
