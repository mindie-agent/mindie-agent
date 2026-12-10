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
import atexit
import json
import posixpath
import shlex
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, overload

from mindie_agent.contracts.calibration_custody import CalibrationBundleCustody
from mindie_agent.contracts.reconciliation import RECONCILIATION_REPORT_SCHEMA_V3
from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, PreconditionError
from mindie_agent.core.platform import resolve_cache_home
from mindie_agent.core.result import InputRepairHint

from .api import (
    DEFAULT_SERVING_STACK,
    CatalogModelConfig,
    DeploymentMode,
    IntegrationBudget,
    IntegrationOutcome,
    IntegrationRequest,
    IntegrationTarget,
    NormalizedLaunchInput,
    StackAdapterUnshippedError,
)
from .api import (
    SUPPORTED_SERVING_STACKS as SUPPORTED_SERVING_STACKS,
)

SIMULATION_SERVING_STACKS = frozenset({DEFAULT_SERVING_STACK, "raw-eager", "ideal-target", "diffusion-native"})
_SERVING_STACK_ALIASES = {
    "vllm": DEFAULT_SERVING_STACK,
    "vllm_ascend": DEFAULT_SERVING_STACK,
    "mindie": "mindie-llm",
    "mindie_llm": "mindie-llm",
}


def normalize_serving_stack_id(stack: str, *, canonical_separators: bool = False) -> str:
    """Resolve workflow stack aliases and retain unregistered extension IDs."""
    cleaned = stack.strip().lower() if isinstance(stack, str) else ""
    if canonical_separators:
        cleaned = cleaned.replace("_", "-")
        if cleaned == "ideal":
            return "ideal-target"
    return _SERVING_STACK_ALIASES.get(cleaned, cleaned)


_MAX_LAUNCH_INPUT_BYTES = 8 * 1024 * 1024
_CHECKPOINT_CONFIG_LOCK = Lock()
_CHECKPOINT_CONFIGS: dict[tuple[Path, str], CatalogModelConfig] = {}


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


def evaluate_preflight_admission(
    command: str, *, candidate_count: int, safe_workers: int, c11_active: bool,
    allow_slow_local: bool = False, budget_s: float | None = None,
):
    from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission as evaluate

    return evaluate(
        command, candidate_count=candidate_count, safe_workers=safe_workers, c11_active=c11_active,
        allow_slow_local=allow_slow_local, budget_s=budget_s,
    )


def install_parent_death_watchdog() -> None:
    import os

    from mindie_agent.sim.sweep.mapreduce import install_parent_death_watchdog as install

    install(os.getppid())


def active_body_parameter_count(case: Mapping[str, Any], total_params: int) -> int:
    from mindie_agent.sim.catalog.serialization import parse_model_spec
    from mindie_agent.sim.catalog.weights import active_body_parameter_count as count_active
    from mindie_agent.sim.model_catalog import normalize_model

    return count_active(normalize_model(parse_model_spec(case["model"])), total_params)


def advisor_checkpoint_weight_bytes(case: Mapping[str, Any]) -> tuple[int, int]:
    """Project checkpoint payload and scale bytes without allocating runtime cache."""
    from mindie_agent.sim.catalog.weights import stage_weight_decomposition
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.structure import parse_case

    parsed = parse_case(case)
    runtime = parsed.runtime
    stage, = stage_weight_decomposition(parsed.model, runtime.parallel, runtime=Slot.of(runtime))
    return int(stage["total_bytes"]), int(stage["quant_metadata_bytes"])


def run_cli(argv: Sequence[str]) -> int:
    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result
    from mindie_agent.sim.cli import _main

    head = argv[:argv.index("--")] if "--" in argv else argv
    try:
        return _main(argv, preflight=_preflight_cli, run_placed=run_placed_cli, execute=_execute_cli)
    except _SimDomainFailure as exc:
        return _emit_sim_domain_failure(exc.payload, as_json="--json" in head)
    except InputPayloadError as exc:
        return emit_error_result(exc, as_json="--json" in head, read_only=True)


class _SimDomainFailure(Exception):
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = payload


def _emit_sim_domain_failure(payload: Mapping[str, Any], *, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import SubmissionState
    from mindie_agent.core.result import ToolResult

    receipt = {key: payload[key] for key in ("domain_outcome", "infeasible_receipt", "coverage_receipt")
               if key in payload}
    witness = payload.get("infeasible_receipt") or payload.get("coverage_receipt") or {}
    reason = witness.get("reason") or witness.get("status") or payload["domain_outcome"]
    return emit_tool_result(ToolResult(
        outcome=OutcomeState.FAILED, op_id=generate_op_id(), submission=SubmissionState.NOT_SENT,
        payload=receipt, is_error=True, exit_code=ExitCode.DOMAIN_GATE_3, error_code=payload["error_code"],
        message=f"Simulation {payload['domain_outcome']} ({reason}).",
        remediation=witness.get("suggested_cmd"),
        reportable=False,
    ), as_json=as_json, read_only=True)


def _execute_cli(args: argparse.Namespace) -> object:
    from mindie_agent.sim.cli import run

    if args.command in {"onboard-sku", "onboard-operator"}:
        from mindie_agent.sim.onboarding.profiler_normalizer import use_profiler_rank_launcher

        from .profiler_adapter import launch_bench_ranks

        with use_profiler_rank_launcher(launch_bench_ranks):
            return run(args)
    if getattr(args, "from_script", None) == "-":
        launch = _read_launch_stdin()
        with TemporaryDirectory(prefix="mindie-launch-input-") as directory:
            path = _stage_launch_input(launch, Path(directory))
            payload = run(argparse.Namespace(**{**vars(args), "from_script": str(path)}))
    else:
        payload = run(args)
    if isinstance(payload, Mapping) and _has_domain_failure(payload):
        raise _SimDomainFailure(payload)
    return payload


def sim_accel_status_readonly() -> dict[str, Any]:
    """Probe cached C11 _engine_accel readiness read-only without importing the full Sim engine."""
    from mindie_agent.sim.prediction.runtime import accel_build

    return dict(accel_build.build_accel(check_only=True, read_only=True))


def ceiling_host_readiness(*, compile_accel: bool) -> dict[str, Any]:
    """Publish evidence from the native step completed by the Sim doctor."""
    from mindie_agent.sim.prediction.runtime.accel_bridge import ABI_VERSION
    from mindie_agent.sim.runtime_advisor import doctor_report

    report = doctor_report(compile_accel=compile_accel)
    env = report["runtime_environment"]
    if env["native_step_verified"]:
        env.update(c11_accel_active=True, c11_abi_version=ABI_VERSION, native_steps=1)
    return report


def _read_launch_stdin() -> NormalizedLaunchInput:
    from mindie_agent.core.cli_kit import InputPayloadError

    raw = sys.stdin.buffer.read(_MAX_LAUNCH_INPUT_BYTES + 1)
    if len(raw) > _MAX_LAUNCH_INPUT_BYTES:
        raise InputPayloadError("Launch input exceeds the byte limit", error_code="LAUNCH_SCRIPT_INVALID")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InputPayloadError("Launch input must be UTF-8", error_code="LAUNCH_SCRIPT_INVALID") from None
    return NormalizedLaunchInput(sha256(raw).hexdigest(), raw)


def _stage_launch_input(launch: NormalizedLaunchInput, directory: Path) -> Path:
    from mindie_agent.core.cli_kit import InputPayloadError

    if sha256(launch.utf8).hexdigest() != launch.sha256:
        raise InputPayloadError("Launch input digest mismatch", error_code="LAUNCH_SCRIPT_INVALID")
    path = directory / "launch.sh"
    path.touch(mode=0o600, exist_ok=False)
    path.write_bytes(launch.utf8)
    return path


def _has_domain_failure(payload: Mapping[str, Any]) -> bool:
    return isinstance(payload.get("error_code"), str) and (
        (payload.get("domain_outcome") == "infeasible" and isinstance(payload.get("infeasible_receipt"), Mapping))
        or (payload.get("domain_outcome") == "partial" and isinstance(payload.get("coverage_receipt"), Mapping))
    )


def _preflight_cli(args: argparse.Namespace) -> None:
    from .context import guard_resource_write

    assert_dev_zero_ctx()
    for dest in ("output", "out_dir"):
        path = vars(args).get(dest)
        if path:
            guard_resource_write(path)
    if args.command in {"reconcile", "diff-trace", "export", "report"}:
        from .reconciliation_bridge import install_reconciliation_runtime

        install_reconciliation_runtime()


def _placed_launch_stdin_option(argv: tuple[str, ...]) -> int | None:
    """Locate the effective report script option, honoring argparse's last-value rule."""
    index = None
    if argv[0] == "report":
        for position, option in enumerate(argv):
            if option == "--":
                break
            if option == "--from-script":
                index = position + 1 if argv[position + 1:position + 2] == ("-",) else None
            elif option.startswith("--from-script="):
                index = position if option == "--from-script=-" else None
    return index


def _run_placed_sim(
    request: IntegrationRequest, target: IntegrationTarget, budget: IntegrationBudget,
) -> IntegrationOutcome:
    from .runner import run_typed

    index = _placed_launch_stdin_option(request.argv)
    if index is None:
        return run_typed(request, target, budget)
    launch = _read_launch_stdin()
    with TemporaryDirectory(prefix="mindie-launch-input-") as directory:
        path = _stage_launch_input(launch, Path(directory))
        if target.host == "local":
            return run_typed(_replace_placed_launch_option(request, index, str(path)), target, budget)
        return _run_remote_launch_input(request, target, budget, index, path, launch)


def _replace_placed_launch_option(request: IntegrationRequest, index: int, path: str) -> IntegrationRequest:
    prefix = "--from-script=" if request.argv[index] == "--from-script=-" else ""
    return replace(request, argv=(*request.argv[:index], prefix + path, *request.argv[index + 1:]))


def _run_remote_launch_input(
    request: IntegrationRequest, target: IntegrationTarget, budget: IntegrationBudget,
    index: int, path: Path, launch: NormalizedLaunchInput,
) -> IntegrationOutcome:
    from mindie_agent.core.observability import generate_op_id, record_degraded
    from mindie_agent.remote.api import RemoteBashRequest, RemoteError
    from mindie_agent.remote.artifact_stream import artifact_push
    from mindie_agent.remote.ops_exec import remote_bash
    from mindie_agent.remote.ops_files import result_from_remote_error
    from mindie_agent.remote.target import resolve_target

    from .runner import run_typed

    staged_path = None
    result = None
    try:
        spec = resolve_target(target.host)
        remote_path = posixpath.join(spec.root or "/tmp", f"{path.parent.name}.sh")
        pushed = artifact_push(spec, path, remote_path, overwrite=False, deadline=budget.deadline)
        staged_path = remote_path
        if len(pushed) != 1 or pushed[0].sha256 != launch.sha256:
            raise MindieCoreError("Staged launch input digest mismatch", error_code="LAUNCH_SCRIPT_INVALID")
        result = run_typed(_replace_placed_launch_option(request, index, pushed[0].target_path), target, budget)
        return result
    except RemoteError as exc:
        error = result_from_remote_error(generate_op_id(), exc)
        result = IntegrationOutcome(error.outcome, error.exit_code, None,
                                    error_code=error.error_code, error_message=error.message)
        return result
    finally:
        if staged_path is not None and (result is None or result.outcome is not OutcomeState.UNKNOWN):
            cleanup = remote_bash(RemoteBashRequest(
                command=f"rm -f -- {shlex.quote(staged_path)}", target=target.host,
            ))
            if cleanup.is_error or (cleanup.payload or {}).get("exit_code") != ExitCode.OK:
                record_degraded("SIM_LAUNCH_INPUT_CLEANUP_FAILED", staged_path, component="integrations.sim")


def run_placed_cli(argv: tuple[str, ...], host: str, *, force_local: bool, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import Deadline, SubmissionState
    from mindie_agent.core.result import ToolResult, rehydrate_worker_error

    from .context import placement_target

    command, *options = argv
    heavy = command in {"sweep", "optimize"}
    target = placement_target(host, force_local=force_local, tier="T2" if heavy else "T1")
    try:
        result = _run_placed_sim(
            IntegrationRequest("sim", (command, "--json", *options), 8 if heavy else 1),
            target,
            IntegrationBudget(Deadline.from_timeout(280)),
        )
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, read_only=True)
    payload = result.parsed_json
    if isinstance(payload, Mapping) and payload.get("schema") == "mindie.result/1":
        code = result.exit_code
        inner = payload.get("payload")
        declared_code = payload.get("exit_code", code)
        domain_failure = (
            code == ExitCode.DOMAIN_GATE_3 and result.outcome is OutcomeState.FAILED
            and payload.get("is_error") is True and payload.get("outcome") == OutcomeState.FAILED
            and isinstance(inner, Mapping)
            and _has_domain_failure({**inner, "error_code": payload.get("error_code")})
        )
        success = (
            code == ExitCode.OK and result.outcome is OutcomeState.SUCCEEDED
            and payload.get("is_error") is False and payload.get("outcome") == OutcomeState.SUCCEEDED
            and isinstance(inner, Mapping) and _valid_placed_sim_document(command, inner)
        )
        if declared_code == code and domain_failure and not as_json:
            return _emit_sim_domain_failure({**inner, "error_code": payload["error_code"]}, as_json=False)
        if declared_code == code and (domain_failure or success):
            try:
                rendered = json.dumps(payload if as_json else inner, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                rendered = None
            if rendered is not None:
                print(rendered)
                return code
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
    if isinstance(payload, Mapping) and _valid_placed_sim_document(command, payload):
        if _has_domain_failure(payload):
            return _emit_sim_domain_failure(payload, as_json=as_json)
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
    "diff-trace": {RECONCILIATION_REPORT_SCHEMA_V3},
    "efficiency": {"mindie-sim.efficiency/1"},
    "feature-tracks": {"mindie-sim.feature-waterfall/1"},
    "graph": {"mindie-sim.graph/1"},
    "operators": {"mindie-sim.operators/1"},
    "optimize": {"mindie-sim.five-level-report/1"},
    "predict": {"mindie-sim.predict/2"},
    "quickstart": {"mindie-sim.quickstart/1"},
    "reconcile": {RECONCILIATION_REPORT_SCHEMA_V3},
    "screen": {"sim-screen-result/1"},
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
    stack: str = DEFAULT_SERVING_STACK,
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


def resolve_ceiling_hardware(name: str) -> tuple[str, str | None] | None:
    """Resolve a registered physical SKU or topology alias without enumerating hardware."""
    from mindie_agent.sim.backends.ascend import profiles, resolved_custom_sku_profile
    from mindie_agent.sim.compose.inputs import HARDWARE_ALIASES, HARDWARE_TOPOLOGY_ALIASES

    token = name.lower()
    if token in HARDWARE_TOPOLOGY_ALIASES:
        return HARDWARE_TOPOLOGY_ALIASES[token]
    sku = HARDWARE_ALIASES.get(token)
    if sku is None:
        sku = next((candidate for candidate in profiles() if candidate.lower() == token), None)
    if sku is None and (custom := resolved_custom_sku_profile(token)).present:
        sku = custom.value.sku
    return None if sku is None else (sku, None)


def ceiling_hardware_facts(sku: str) -> dict[str, Any]:
    """Read the capacity and rates needed by a single ceiling target."""
    from mindie_agent.sim.backends.ascend import profile
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.public.workflow_catalog import BYTES_PER_GIB, normalize_hardware_probe
    from mindie_agent.sim.schema.json_wire import wire_mapping, wire_number

    declaration = profile(sku)
    if not declaration.present:
        raise ValueError(f"Unknown registered ceiling SKU {sku!r}")
    device = wire_mapping(declaration.value["device"], "ceiling_profile_device_invalid")
    rates = wire_mapping(device["rates"], "ceiling_profile_rates_invalid")
    compute_peaks = wire_mapping(device["compute_peaks"], "ceiling_profile_compute_peaks_invalid")
    hardware = normalize_hardware_probe(sku)
    preset = hardware["topology_preset"]
    env = resolve_hardware_env(sku, topology_preset=preset or "", mode="disabled")
    return {
        "sku": sku, "default_topology_preset": preset,
        "memory_bytes": env.installed_hbm_bytes, "memory_gib": env.installed_hbm_bytes / BYTES_PER_GIB,
        "hbm_bytes_per_s": wire_number(rates["hbm"], "ceiling_profile_hbm_rate_invalid"),
        "compute_peaks": dict(compute_peaks),
    }


@lru_cache(maxsize=1)
def _cached_sim_catalog_models() -> tuple[dict[str, Any], ...]:
    from mindie_agent.sim.public.workflow_facade import list_catalog_models

    return tuple(list_catalog_models())


@lru_cache(maxsize=1)
def _cached_sim_catalog_model_identities() -> tuple[dict[str, Any], ...]:
    from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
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
    for key in {**CATALOG, **ARCHITECTURE_PRESET_CATALOG, **CHECKPOINT_MODELS}:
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
    stack: str = DEFAULT_SERVING_STACK,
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
    stack: str = DEFAULT_SERVING_STACK,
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
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    stack_representable_only: bool = True,
    render_launch: bool = True,
    runtime_binding: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve & rank stack-representable deployment strategies + launch config for Workflow 4 (`model-advisor`)."""
    assert_dev_zero_ctx()
    from mindie_agent.sim.public.workflow_launch import (
        StackAdapterUnshipped,
        require_simulation_stack,
    )

    mode = _require_valid_deployment_mode(deployment_mode, command_name="solve")
    try:
        norm_stack = require_simulation_stack(stack, serving=render_launch)
    except StackAdapterUnshipped as exc:
        raise StackAdapterUnshippedError(exc.gap) from exc
    if kwargs.get("efficiency_options") is not None:
        from mindie_agent.sim.public.workflow_efficiency import project_origin_efficiency_4d

        kwargs.setdefault("winner_efficiency_projector", project_origin_efficiency_4d)
    solve_out = dict(
        solve_sim_deployment(
            model_spec_or_id,
            sku=sku,
            deployment_mode=mode,
            stack=norm_stack,
            calibration_bundle=calibration_bundle,
            allow_cross_sku_overlay=allow_cross_sku_overlay,
            stack_representable_only=stack_representable_only,
            launch_runtime_binding=runtime_binding,
            render_launch=render_launch,
            **kwargs,
        )
    )
    provenance = _honest_solve_provenance(solve_out)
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
        "launch_config": solve_out.get("launch_config") if render_launch else None,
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
    from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
    from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, CONFIG_DIR

    assert_dev_zero_ctx()
    token = _compact_model_name(model.rstrip("/").rsplit("/", 1)[-1])
    for row in _cached_sim_catalog_model_identities():
        key = row["key"]
        if token not in {_compact_model_name(name) for name in (key, *row["aliases"])}:
            continue
        if key in CHECKPOINT_MODELS:
            cache_home = resolve_cache_home().resolve()
            cache_key = (cache_home, key)
            with _CHECKPOINT_CONFIG_LOCK:
                if (cached := _CHECKPOINT_CONFIGS.get(cache_key)) is not None and cached.path.is_file():
                    return cached
                cache_home.mkdir(parents=True, exist_ok=True)
                staging = TemporaryDirectory(prefix="mindie-catalog-config-", dir=cache_home)
                path = Path(staging.name) / "config.json"
                try:
                    path.write_text(json.dumps(CHECKPOINT_MODELS[key], allow_nan=False), encoding="utf-8")
                except BaseException:
                    staging.cleanup()
                    raise
                atexit.register(staging.cleanup)
                config = CatalogModelConfig(key, path)
                _CHECKPOINT_CONFIGS[cache_key] = config
                return config
        return CatalogModelConfig(key, CONFIG_DIR / ({**CATALOG, **ARCHITECTURE_PRESET_CATALOG}[key]))
    return None


def _compact_model_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def project_advisor_model(model: str | Path | Mapping[str, Any], *, quant: str | None = None, **parallel: int,
) -> dict[str, Any]:
    """Compose the canonical ModelSpec, LayerPlan and QuantSpec for checkpoint inspection."""
    from mindie_agent.sim.compose import compose_case

    assert_dev_zero_ctx()
    return compose_case(
        model, "a5", runtime_stack="ideal-target", va_recommended=False, quant=quant,
        prompt_tokens=8, output_tokens=2, mtp_proposal_tokens=0, **parallel,
    )


def evaluate_ceiling_step(
    case: Mapping[str, Any], *, sku: str, phase: str, tokens: int, context: int, sequences: int,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
):
    """Evaluate a ceiling step from the same inputs used for the roofline."""
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.structure import parse_case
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
    spine = CanonicalOriginSpine(
        parse_case(case),
        primitive_table=Slot.of(primitive_table) if primitive_table is not None else EMPTY_SLOT,
    )
    request = StepRequest(phase=phase, scope="model", tokens=tokens, context=context, sequences=sequences)
    env = spine.resolve_environment(request)
    if bundle and bundle["bundle_path"] and not bundle["cross_sku_overlay"]:
        hardware = resolve_hardware_env(
            spine.case.machine, usable_hbm_ratio=spine.case.runtime.gpu_memory_utilization,
            calibration_bundle=Slot.of(bundle["bundle_path"]), runtime_env=env.hardware.runtime_env,
        )
        env = replace(env, hardware=hardware)
    invocation = spine.resolve_invocation(request, environment=env)
    return spine.evaluate(spine.compile_physical_plan(invocation.program, invocation), request.scope)


def bind_profiler_abi_occurrence(row: Mapping[str, Any], *, soc_arch: str, cann_version: str) -> dict[str, Any]:
    """Pair Profiler's captured signature with Sim's release qualification."""
    from mindie_agent.profiler.abi.op_abi_binding import bind_resolved_occurrence, operator_name
    from mindie_agent.profiler.abi.op_api_registry import catalog_operator

    from .abi_catalog import resolve_abi_eligibility

    name = operator_name(row)
    match = catalog_operator(name, cann_version=cann_version, abi_id=row.get("abi_id"))
    eligibility = resolve_abi_eligibility(match["name"] if match else name, soc_arch, cann_version)
    return bind_resolved_occurrence(row, match, cann_version=cann_version, eligibility=eligibility)


@overload
def stage_primitive_fit(
    captures: Sequence[Mapping[str, Any]], output: Path, *, campaign_id: str,
) -> CalibrationBundleCustody: ...


@overload
def stage_primitive_fit(
    captures: Sequence[Mapping[str, Any]], output: None, *, campaign_id: str,
) -> None: ...


def stage_primitive_fit(
    captures: Sequence[Mapping[str, Any]], output: Path | None, *, campaign_id: str,
) -> CalibrationBundleCustody | None:
    """Validate primitive captures and seal their fit when given a destination."""
    from mindie_agent.sim.calibration.primitive_fitter import (
        decode_fit_capture,
        fit_primitives,
        seal_calibration_bundle,
    )

    assert_dev_zero_ctx()
    fit = fit_primitives(tuple(decode_fit_capture(capture) for capture in captures), campaign_id=campaign_id)
    return seal_calibration_bundle(fit, output) if output is not None else None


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
    stack: str = DEFAULT_SERVING_STACK,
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
        from mindie_agent.sim.public.workflow_efficiency import project_origin_efficiency_4d

        kwargs["efficiency_options"] = eff_kw
        kwargs["winner_efficiency_projector"] = project_origin_efficiency_4d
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
        "efficiency_4d": solve_out.get("efficiency_4d") if include_efficiency_4d else None,
    }
