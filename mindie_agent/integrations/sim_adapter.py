# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy Sim entry points for the CLI and workflow orchestration."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, PreconditionError
from mindie_agent.core.result import InputRepairHint

from .api import CatalogModelConfig, DeploymentMode


class DevZeroContextError(MindieCoreError):
    def __init__(self) -> None:
        super().__init__(
            "Simulation requires a CPU-only process",
            error_code="DEV_ZERO_CTX_VIOLATION",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )


def assert_dev_zero_ctx() -> None:
    if "torch_npu" in sys.modules:
        raise DevZeroContextError()


def sim_engine_available() -> tuple[bool, str | None]:
    from importlib.util import find_spec

    available = find_spec("mindie_agent.sim") is not None
    return available, None if available else "sim_engine_not_installed"


def run_cli(argv: Sequence[str]) -> int:
    from mindie_agent.sim.cli import _main

    return _main(argv, preflight=_preflight_cli, run_placed=run_placed_cli, execute=_execute_cli)


def _execute_cli(args: argparse.Namespace) -> object:
    from mindie_agent.sim.cli import run

    if args.command in {"onboard-sku", "onboard-operator"}:
        from mindie_agent.sim.onboarding.profiler_normalizer import use_profiler_rank_launcher

        from .profiler_adapter import launch_bench_ranks

        with use_profiler_rank_launcher(launch_bench_ranks):
            return run(args)
    return run(args)


def _preflight_cli(args: argparse.Namespace) -> None:
    from .context import guard_resource_write

    assert_dev_zero_ctx()
    for dest in ("output", "out_dir"):
        path = vars(args).get(dest)
        if path:
            guard_resource_write(path)


def run_placed_cli(argv: tuple[str, ...], host: str, *, force_local: bool, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import Deadline, SubmissionState
    from mindie_agent.core.result import ToolResult, rehydrate_worker_error

    from .api import IntegrationBudget, IntegrationRequest
    from .context import placement_target
    from .runner import run_typed

    command, *options = argv
    heavy = command in {"sweep", "optimize"}
    target = placement_target(host, force_local=force_local, tier="T2" if heavy else "T1")
    result = run_typed(
        IntegrationRequest("sim", (command, "--json", *options), 8 if heavy else 1),
        target,
        IntegrationBudget(Deadline.from_timeout(280)),
    )
    if result.outcome is not OutcomeState.SUCCEEDED or result.exit_code != 0:
        code = result.exit_code or (
            ExitCode.UNCERTAIN if result.outcome is OutcomeState.UNKNOWN else ExitCode.RUNTIME_ERROR
        )
        error = rehydrate_worker_error(
            {"error_type": "MindieCoreError", "exit_code": code, "error_code": result.error_code},
            default_message=result.error_message or result.stderr_tail or "Simulation failed",
            default_error_code="SIM_EXECUTION_FAILED",
        )
        return emit_error_result(error, as_json=as_json)
    payload = result.parsed_json
    if isinstance(payload, Mapping) and _valid_placed_sim_document(command, payload):
        try:
            rendered = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            rendered = None
        if rendered is not None:
            if as_json:
                return emit_tool_result(
                    ToolResult(
                        outcome=OutcomeState.SUCCEEDED,
                        op_id=generate_op_id(),
                        submission=SubmissionState.NOT_SENT,
                        payload=payload,
                    ),
                    as_json=True,
                )
            print(rendered)
            return 0
    return emit_error_result(MindieCoreError(
        f"Placed Sim {command} worker exited without a valid result document",
        error_code="SIM_RESULT_MISSING",
        exit_code=ExitCode.RUNTIME_ERROR,
        reportable=False,
    ), as_json=as_json)


# Every placed command produces a result document. File sinks still need
# an execution receipt before they can be acknowledged at this boundary.
_PLACED_SIM_SCHEMAS = {
    "accuracy": {"mindie-sim.accuracy-report/1"},
    "call": {"mindie-sim.call-costs/1"},
    "compare-calls": {"mindie-sim.call-alignment/1"},
    "compare-skus": {"mindie-sim.sku-comparison/1"},
    "efficiency": {"mindie-sim.efficiency/1"},
    "feature-tracks": {"mindie-sim.feature-waterfall/1"},
    "graph": {"mindie-sim.graph/1"},
    "operators": {"mindie-sim.operators/1"},
    "optimize": {"mindie-sim.five-level-report/1"},
    "predict": {"mindie-sim.predict/2"},
    "quickstart": {"mindie-sim.quickstart/1"},
    "sla": {"mindie-sim.hardware-sla/1"},
    "solve": {"mindie-sim.deployment-solution/1"},
    "study": {"mindie-sim.study/1"},
    "sweep": {"mindie-sim.topology-sweep/1", "mindie-sim.pd-sweep/1", "mindie-sim.optimal-deployment/1"},
    "validate": {"mindie-sim.validation/1"},
}


_PLACED_SIM_FIELDS = {
    "bind-profiler": {"imported_samples", "inventory"},
    "build-accel": {"ok", "backend", "abi"},
    "predict-service": {"summary", "completed_requests", "emitted_tokens", "span_ms"},
    "predict-tiers": {"unmerge", "mainline", "should_achieve"},
}


def _valid_placed_sim_document(command: str, payload: Mapping[str, Any]) -> bool:
    if not payload or payload.get("is_error") is True or payload.get("status") in ("failed", "error"):
        return False
    if "outcome" in payload and payload["outcome"] != OutcomeState.SUCCEEDED:
        return False
    if command in {"study", "compare-calls"} and payload.get("status") != "completed":
        return False
    if command in {"doctor", "remote-guide"}:
        return payload.get("command") == command and isinstance(payload.get("runtime_environment"), Mapping)
    if payload.get("ok") is False:
        return False
    if command in {"export", "export-trace", "export-xlsx", "report"}:
        return payload.get("ok") is True and payload.get("command") == command
    if command == "compose":
        return all(isinstance(payload.get(key), Mapping) for key in ("machine", "model", "runtime"))
    if command == "inspect":
        return isinstance(payload.get("case"), Mapping) and isinstance(payload.get("operators"), list)
    if command == "catalog":
        return (
            payload.get("schema") == "mindie-sim.catalog/1"
            and bool(payload.keys() & {"hardware", "presets", "quant"})
        ) or (isinstance(payload.get("name"), str) and type(payload.get("layers")) is int)
    if command in _PLACED_SIM_FIELDS:
        return _PLACED_SIM_FIELDS[command] <= payload.keys()
    if command in {"calibrate", "observations"}:
        fields = {"repeats", "conditions"} if command == "calibrate" else {"files", "bytes"}
        return all(isinstance(row, Mapping) and fields <= row.keys() for row in payload.values())

    schema = payload.get("schema", payload.get("schema_version"))
    if command == "predict-step":
        return schema in ("mindie-sim.efficiency/1", "mindie-sim.graph/1", "mindie-sim.operators/1") or {
            "graph_id", "request", "tier", "span_ms", "operators",
        } <= payload.keys()
    if command == "solve" and (
        not isinstance(payload.get("recommended_deployment"), Mapping) or type(payload.get("feasible")) is not bool
    ):
        return False
    if command == "sweep" and not any(
        isinstance(payload.get(key), list) for key in ("rows", "candidates", "ratios")
    ):
        return False
    return (
        isinstance(schema, str) and schema in _PLACED_SIM_SCHEMAS.get(command, ())
        and len(payload) > 1
    )


_DEPLOYMENT_MODES = ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode")


def validate_deployment_mode(
    raw: str | None, *, command_name: str
) -> tuple[DeploymentMode | None, InputRepairHint | None]:
    from typing import cast

    mode = raw.strip().lower() if raw is not None else None
    if mode in _DEPLOYMENT_MODES:
        return cast(DeploymentMode, mode), None
    choices = ", ".join(_DEPLOYMENT_MODES)
    return None, InputRepairHint(
        field="--deployment-mode",
        problem=f"Invalid deployment mode {raw!r} for {command_name}",
        expected=choices,
        suggestion=f"Choose one of {choices}.",
    )


def _require_valid_deployment_mode(deployment_mode: str, *, command_name: str) -> DeploymentMode:
    mode, hint = validate_deployment_mode(deployment_mode, command_name=command_name)
    if hint is not None or mode is None:
        raise MindieCoreError(
            hint.problem if hint is not None else f"Invalid deployment_mode={deployment_mode!r}",
            error_code="INVALID_DEPLOYMENT_MODE",
            remediation=hint.suggestion if hint is not None else "",
            exit_code=ExitCode.USAGE_ERROR,
        )
    return mode


def load_sim_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> dict[str, Any]:
    "Validate and load a Phase A/B calibration bundle read-only via `mindie_agent.sim.public`."
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import load_calibration_bundle

    return load_calibration_bundle(
        bundle_path_or_dict, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay
    )


def reconcile_sim_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
    *,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    sku: str | None = None,
    observed_subgraphs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile empirical calibration bundle curves against `mindie_sim` baseline on CPU."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import reconcile_calibration_bundle

    return reconcile_calibration_bundle(
        bundle_path_or_dict,
        model_spec_or_id=model_spec_or_id,
        sku=sku,
        observed_subgraphs=observed_subgraphs,
    )


def export_sim_one_layer_probe_plan(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    sku: str,
    stack: str = "vllm-ascend",
    batch_size: int = 1,
    input_len: int = 2048,
    output_len: int = 128,
) -> dict[str, Any]:
    """Export the timing-free one-layer structural probe summary."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import export_one_layer_probe_plan

    return export_one_layer_probe_plan(
        model_spec_or_id,
        sku=sku,
        stack=stack,
        batch_size=batch_size,
        input_len=input_len,
        output_len=output_len,
    )


@lru_cache(maxsize=1)
def _cached_sim_hardware_skus() -> tuple[dict[str, Any], ...]:
    from mindie_agent.sim.public.workflow_facade import list_hardware_skus

    return tuple(list_hardware_skus())


def list_sim_hardware_skus() -> list[dict[str, Any]]:
    """Return read-only inventory of all canonical Ascend hardware SKUs from `mindie_sim`."""
    assert_dev_zero_ctx()
    return [deepcopy(row) for row in _cached_sim_hardware_skus()]


@lru_cache(maxsize=1)
def _cached_sim_catalog_models() -> tuple[dict[str, Any], ...]:
    from mindie_agent.sim.public.workflow_facade import list_catalog_models

    return tuple(list_catalog_models())


@lru_cache(maxsize=1)
def _cached_sim_catalog_model_identities() -> tuple[dict[str, Any], ...]:
    from mindie_agent.sim.model_catalog import (
        ARCHITECTURE_PRESET_ALIASES,
        ARCHITECTURE_PRESET_CATALOG,
        CATALOG,
        MODEL_ALIASES,
    )

    alias_map: dict[str, list[str]] = {}
    for alias, target in {**MODEL_ALIASES, **ARCHITECTURE_PRESET_ALIASES}.items():
        alias_map.setdefault(target, []).append(alias)
    rows: list[dict[str, Any]] = []
    for key in {**CATALOG, **ARCHITECTURE_PRESET_CATALOG}:
        rows.append({"key": key, "name": key, "aliases": tuple(sorted(alias_map.get(key, ())))})
    return tuple(rows)


def list_sim_catalog_model_identities() -> list[dict[str, Any]]:
    """Return lightweight catalog keys/aliases without heavy per-model tensor accounting."""
    assert_dev_zero_ctx()
    return [dict(row) for row in _cached_sim_catalog_model_identities()]


def list_sim_catalog_models() -> list[dict[str, Any]]:
    """Return read-only inventory of all registered model catalog entries from `mindie_sim`."""
    assert_dev_zero_ctx()
    return [deepcopy(row) for row in _cached_sim_catalog_models()]


def render_sim_launch_config(
    plan_or_solution: Mapping[str, Any],
    *,
    stack: str = "vllm-ascend",
    runtime_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render stack launch arguments and environment variables from a solved plan."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import render_stack_launch_config

    return render_stack_launch_config(
        plan_or_solution, stack=stack, runtime_binding=runtime_binding
    )


def analyze_sim_efficiency_4d(
    case_or_spec: Any,
    *,
    sku: str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute canonical 4D efficiency vector and roofline lower bounds on CPU."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import analyze_efficiency_4d

    return analyze_efficiency_4d(
        case_or_spec,
        sku=sku,
        calibration_bundle=calibration_bundle,
        allow_cross_sku_overlay=allow_cross_sku_overlay,
        **kwargs,
    )


def compare_sim_skus(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    skus: Sequence[str],
    deployment_mode: str = "colocated",
    stack: str = "vllm-ascend",
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare one model across multiple Ascend SKUs on CPU."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import compare_skus_public

    mode = _require_valid_deployment_mode(deployment_mode, command_name="compare")
    return compare_skus_public(
        model_spec_or_id,
        skus=skus,
        deployment_mode=mode,
        stack=stack,
        calibration_bundle=calibration_bundle,
        allow_cross_sku_overlay=allow_cross_sku_overlay,
        **kwargs,
    )


def _honest_solve_provenance(solve_out: Mapping[str, Any]) -> str:
    provenance = solve_out.get("provenance")
    baseline = "sim-builtin-baseline"
    calibrated = "user-calibrated-bundle"
    cross_sku = "user-calibrated-bundle-cross-sku-warning"
    overlay = solve_out.get("calibration_overlay")
    if provenance == baseline and (
        "calibration_overlay" not in solve_out
        or (isinstance(overlay, Mapping) and overlay.get("applied") is False)
    ):
        return baseline
    if (
        provenance in (calibrated, cross_sku)
        and isinstance(overlay, Mapping) and overlay.get("applied") is True
        and overlay.get("cross_sku_overlay") is (provenance == cross_sku)
    ):
        return provenance
    raise MindieCoreError(
        "Simulation solver provenance is missing or conflicts with its calibration overlay",
        error_code="SIM_SOLVE_PROVENANCE_INVALID",
        exit_code=ExitCode.RUNTIME_ERROR,
    )


def rank_sim_advisor_strategies(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = "vllm-ascend",
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    stack_representable_only: bool = True,
    render_launch: bool = True,
    runtime_binding: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve & rank stack-representable deployment strategies + launch config for Workflow 4 (`model-advisor`)."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import render_stack_launch_config

    mode = _require_valid_deployment_mode(deployment_mode, command_name="solve")
    canonical_sim_stacks = frozenset({"vllm-ascend", "raw-eager", "ideal-target", "diffusion-native"})
    template_launch_stacks = frozenset({"mindie-llm", "sglang"})
    norm_stack = str(stack or "").strip().lower().replace("_", "-")
    if norm_stack in canonical_sim_stacks:
        solve_stack = norm_stack
    elif norm_stack in template_launch_stacks:
        solve_stack = "raw-eager"
    else:
        raise PreconditionError(
            "SIM_STACK_UNSUPPORTED",
            f"Unsupported simulation stack {stack!r}",
            "Pass one of: vllm-ascend, mindie-llm, sglang, raw-eager, ideal-target, diffusion-native.",
        )
    solve_out = dict(
        solve_sim_deployment(
            model_spec_or_id,
            sku=sku,
            deployment_mode=mode,
            stack=solve_stack,
            calibration_bundle=calibration_bundle,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
            stack_representable_only=stack_representable_only,
            **kwargs,
        )
    )
    provenance = _honest_solve_provenance(solve_out)
    launch_cfg: dict[str, Any] | None = None
    if render_launch:
        launch_cfg = dict(
            render_stack_launch_config(
                solve_out,
                stack=norm_stack,
                runtime_binding=runtime_binding,
            )
        )
    return {
        "schema": "mindie-bridge.advisor-strategies/1",
        "deployment_mode": mode,
        "stack": norm_stack,
        "stack_representable_only": bool(stack_representable_only),
        "provenance": provenance,
        "dev_zero_ctx_verified": True,
        "normalized_hardware": solve_out.get("normalized_hardware"),
        "calibration_overlay": solve_out.get("calibration_overlay"),
        "solve": solve_out,
        "launch_config": launch_cfg,
    }


def formulate_sim_rsi_targets(
    case_or_spec: Any,
    *,
    observed_profile: Mapping[str, Any] | None = None,
    advisor_report: Mapping[str, Any] | None = None,
    launch_script: str | Path | None = None,
    candidate_knobs: Sequence[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Emit ranked RSI optimization targets and calibrated `exp` gate recommendation."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import formulate_rsi_targets

    return formulate_rsi_targets(
        case_or_spec,
        observed_profile=observed_profile,
        advisor_report=advisor_report,
        launch_script=launch_script,
        candidate_knobs=candidate_knobs,
        **kwargs,
    )


def reconcile_sim_service_observation(
    predicted: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    profiler_summary: Mapping[str, Any] | None = None,
    tolerance_pct: float = 15.0,
) -> dict[str, Any]:
    """Compare predicted vs observed serving KPIs and classify closed-loop next action."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import reconcile_service_observation

    return reconcile_service_observation(
        predicted, observed, profiler_summary=profiler_summary, tolerance_pct=tolerance_pct
    )


def load_catalog_config(model: str) -> CatalogModelConfig | None:
    from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, CONFIG_DIR

    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_facade import resolve_model_catalog_key

    key = resolve_model_catalog_key(model)
    if key is None:
        return None
    return CatalogModelConfig(key, CONFIG_DIR / ({**CATALOG, **ARCHITECTURE_PRESET_CATALOG}[key]))


def project_advisor_model(model: str | Path | Mapping[str, Any], *, quant: str | None = None, **parallel: int,
) -> dict[str, Any]:
    """Compose the canonical ModelSpec, LayerPlan and QuantSpec for checkpoint inspection."""
    from mindie_agent.sim.compose import compose_case

    assert_dev_zero_ctx()
    return compose_case(
        model, "a5", runtime_stack="raw-eager", va_recommended=False, quant=quant,
        prompt_tokens=8, output_tokens=2, mtp_proposal_tokens=0, **parallel,
    )


def evaluate_ceiling_step(
    case: Mapping[str, Any], *, sku: str, phase: str, tokens: int, context: int, sequences: int,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
):
    """Evaluate a ceiling step from the same inputs used for the roofline."""
    from dataclasses import replace

    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.public.calibration_bundle import (
        _apply_calibration_overlay_to_case,
        load_bound_primitives,
        load_calibration_bundle,
    )
    from mindie_agent.sim.schema.step import StepRequest

    assert_dev_zero_ctx()
    bundle = None
    primitive_table = None
    if calibration_bundle is not None:
        bundle = load_calibration_bundle(
            calibration_bundle, target_sku=sku,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
        case, _, _ = _apply_calibration_overlay_to_case(case, bundle)
        primitive_table = load_bound_primitives(bundle)
    spine = CanonicalOriginSpine(case, primitive_table=primitive_table)
    request = StepRequest(phase=phase, scope="model", tokens=tokens, context=context, sequences=sequences)
    env = spine.resolve_environment(request)
    if bundle and bundle["bundle_path"] and not bundle["cross_sku_overlay"]:
        hardware = resolve_hardware_env(
            spine.case.machine, usable_hbm_ratio=spine.case.runtime.gpu_memory_utilization,
            calibration_bundle=bundle["bundle_path"], runtime_env=env.hardware.runtime_env,
        )
        env = replace(env, hardware=hardware)
    graph = spine.build_logical_graph(request, env)
    return spine.evaluate(spine.compile_physical_plan(graph, env.hardware), request.scope)


def bind_profiler_abi_occurrence(row: Mapping[str, Any], *, soc_arch: str, cann_version: str) -> dict[str, Any]:
    """Pair Profiler's captured signature with Sim's release qualification."""
    from mindie_agent.profiler.abi.op_abi_binding import bind_resolved_occurrence, operator_name
    from mindie_agent.profiler.abi.op_api_registry import catalog_operator

    from .abi_catalog import resolve_abi_eligibility

    name = operator_name(row)
    match = catalog_operator(name, cann_version=cann_version, abi_id=row.get("abi_id"))
    eligibility = resolve_abi_eligibility(match["name"] if match else name, soc_arch, cann_version)
    return bind_resolved_occurrence(row, match, cann_version=cann_version, eligibility=eligibility)


def stage_primitive_fit(captures: Sequence[Mapping[str, Any]], output: Path, *, campaign_id: str):
    """Fit and seal qualified primitive captures outside the installed resources."""
    from mindie_agent.sim.calibration.primitive_fitter import (
        decode_fit_capture,
        fit_primitives,
        seal_calibration_bundle,
    )

    assert_dev_zero_ctx()
    fit = fit_primitives(tuple(decode_fit_capture(capture) for capture in captures), campaign_id=campaign_id)
    return seal_calibration_bundle(fit, output)


def solve_sim_deployment(model: str | Path | Mapping[str, Any], **options: Any) -> dict[str, Any]:
    import tempfile

    from mindie_agent.sim.public.workflow_facade import solve_deployment_public

    assert_dev_zero_ctx()
    if isinstance(model, Mapping):
        declared = model.get("sim_config_projection")
        hf_config = declared.get("hf_config") if isinstance(declared, Mapping) else None
        projection = hf_config if isinstance(hf_config, Mapping) else model
        if "model_type" in projection:
            # The solver consults the catalog a second time for stack recommendations.
            # Pass a supported config path so that lookup retains this exact HF geometry.
            with tempfile.TemporaryDirectory(prefix="mindie-sim-config-") as stage:
                config = Path(stage) / "config.json"
                config.write_text(json.dumps(projection, allow_nan=False), encoding="utf-8")
                result = solve_deployment_public(str(config), **options)
            if result.get("model") == str(config):
                result["model"] = str(model.get("model_id") or projection.get("name") or projection["model_type"])
            return result
        raise PreconditionError(
            "SIM_RESOLVED_MODEL_INPUT_UNSUPPORTED",
            "The Sim solver cannot use an inline model projection without HF model_type for stack recommendations",
            "Pass a canonical catalog ID, an existing checkpoint configuration path, or an HF-config-backed blueprint.",
        )
    return solve_deployment_public(str(model) if isinstance(model, Path) else model, **options)


def run_sim_model_ceiling(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = "vllm-ascend",
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    include_efficiency_4d: bool = True,
    efficiency_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the deployment ceiling through the solver that owns its winning cases."""
    mode = _require_valid_deployment_mode(deployment_mode, command_name="solve")
    eff_kw = dict(efficiency_kwargs or {})
    eff_phase = eff_kw.setdefault("phase", "prefill" if mode == "pd_prefill" else "decode")
    if include_efficiency_4d and (
        eff_phase not in ("prefill", "decode")
        or (mode == "pd_prefill" and eff_phase != "prefill")
        or (mode == "pd_decode" and eff_phase != "decode")
        or bool(eff_kw.keys() - {"phase", "tokens", "context", "sequences", "scope"})
    ):
        raise PreconditionError(
            "SIM_CEILING_PHASE_PLAN_CONFLICT",
            f"Invalid efficiency phase or overrides for {mode}",
            "Request a phase provided by the deployment and specify only efficiency workload inputs.",
        )
    if include_efficiency_4d:
        raise PreconditionError(
            "SIM_CEILING_PHASE_PLAN_UNAVAILABLE",
            f"The Sim solver does not expose a resolved {eff_phase} case for 4D efficiency analysis",
            "Use the solver's built-in roofline with include_efficiency_4d=False.",
        )
    solve_out = dict(
        solve_sim_deployment(
            model_spec_or_id,
            sku=sku,
            deployment_mode=mode,
            stack=stack,
            calibration_bundle=calibration_bundle,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
            **kwargs,
        )
    )
    provenance = _honest_solve_provenance(solve_out)
    return {
        "schema": "mindie-bridge.model-ceiling/1",
        "deployment_mode": mode,
        "stack": stack,
        "provenance": provenance,
        "dev_zero_ctx_verified": True,
        "normalized_hardware": solve_out.get("normalized_hardware"),
        "calibration_overlay": solve_out.get("calibration_overlay"),
        "solve": solve_out,
        "efficiency_4d": None,
    }
