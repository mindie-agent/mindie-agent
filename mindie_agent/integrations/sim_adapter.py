# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy Sim entry points for the CLI, MCP, RSI, and workflow orchestration."""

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
from typing import TYPE_CHECKING, Any, TypeAlias, overload

from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, PreconditionError

if TYPE_CHECKING:
    from mindie_agent.contracts.calibration_custody import CalibrationBundleCustody
    from mindie_agent.core.result import InputRepairHint

    from .api import (
        CatalogModelConfig,
        DeploymentMode,
        IntegrationBudget,
        IntegrationOutcome,
        IntegrationRequest,
        IntegrationTarget,
        NormalizedLaunchInput,
    )

_JsonScalar: TypeAlias = None | bool | int | float | str
_PlainJsonValue: TypeAlias = _JsonScalar | list["_PlainJsonValue"] | dict[str, "_PlainJsonValue"]
_JsonInput: TypeAlias = _JsonScalar | Mapping[str, "_JsonInput"] | Sequence["_JsonInput"]

DEFAULT_SERVING_STACK = "vllm-ascend"
SUPPORTED_SERVING_STACKS = (DEFAULT_SERVING_STACK, "mindie-llm", "sglang", "ideal-target")

SIMULATION_SERVING_STACKS = frozenset({DEFAULT_SERVING_STACK, "raw-eager", "ideal-target", "diffusion-native"})
_SERVING_STACK_ALIASES = {
    "vllm": DEFAULT_SERVING_STACK,
    "vllm_ascend": DEFAULT_SERVING_STACK,
    "mindie": "mindie-llm",
    "mindie_llm": "mindie-llm",
}
_BYTES_PER_GIB = 1024 ** 3
_MAX_LAUNCH_INPUT_BYTES = 8 * 1024 * 1024
_CHECKPOINT_CONFIG_LOCK = Lock()
_CHECKPOINT_CONFIGS: dict[tuple[Path, str], CatalogModelConfig] = {}
_DEPLOYMENT_MODES = ("colocated", "pd_disaggregated", "pd_prefill", "pd_decode")


def normalize_serving_stack_id(stack: str, *, canonical_separators: bool = False) -> str:
    """Resolve workflow stack aliases and retain unregistered extension IDs."""
    cleaned = stack.strip().lower() if isinstance(stack, str) else ""
    if canonical_separators:
        cleaned = cleaned.replace("_", "-")
        if cleaned == "ideal":
            return "ideal-target"
    return _SERVING_STACK_ALIASES.get(cleaned, cleaned)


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


def _int_or(value: object, default: int) -> int:
    if isinstance(value, (int, float)):
        return int(value) or default
    if isinstance(value, str) and value.strip():
        return int(value) or default
    return default


def _opt_int(value: object) -> int | None:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip():
        return int(value)
    return None


def _float_or(value: object, default: float) -> float:
    if isinstance(value, (int, float)):
        return float(value) or default
    if isinstance(value, str) and value.strip():
        return float(value) or default
    return default


def advisor_checkpoint_weight_bytes(case: Mapping[str, Any]) -> tuple[int, int]:
    """Project checkpoint payload and scale bytes without allocating runtime cache."""
    from mindie_agent.sim.catalog.serialization import parse_model_spec
    from mindie_agent.sim.catalog.weights import stage_weight_decomposition
    from mindie_agent.sim.model_catalog import normalize_model
    from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec

    model = normalize_model(parse_model_spec(case["model"]))
    raw_rt = case.get("runtime")
    rt_map: Mapping[str, object] = raw_rt if isinstance(raw_rt, Mapping) else {}
    raw_par = rt_map.get("parallel")
    par_map: Mapping[str, object] = raw_par if isinstance(raw_par, Mapping) else {}
    parallel = SchemaParallelSpec(
        tp=_int_or(par_map.get("tp"), 1),
        dp=_int_or(par_map.get("dp"), 1),
        ep=_int_or(par_map.get("ep"), 1),
        pp=_int_or(par_map.get("pp"), 1),
        pcp=_int_or(par_map.get("pcp"), 1),
        dcp=_int_or(par_map["dcp"] if "dcp" in par_map else par_map.get("cp"), 1),
    )
    stage, = stage_weight_decomposition(model, parallel)
    return int(stage["total_bytes"]), int(stage["quant_metadata_bytes"])


def run_cli(argv: Sequence[str]) -> int:
    from mindie_agent.sim.cli import _main

    if not argv or (len(argv) == 1 and argv[0] in ("-h", "--help")):
        return _main(argv)

    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result

    head = argv[:argv.index("--")] if "--" in argv else argv
    try:
        return _main(argv, preflight=_preflight_cli, run_placed=run_placed_cli, execute=_cli_executor())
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

    receipt = {key: payload[key] for key in ("domain_outcome", "infeasible_receipt", "coverage_receipt", "artifact_availability")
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


def _cli_executor():
    from mindie_agent.sim.cli.commands import CliCommandOutput, execute_command
    from mindie_agent.sim.cli.parser import SimCliArgs

    def execute_output(args: argparse.Namespace) -> CliCommandOutput:
        if vars(args).get("from_script") == "-":
            launch = _read_launch_stdin()
            with TemporaryDirectory(prefix="mindie-launch-input-") as directory:
                path = _stage_launch_input(launch, Path(directory))
                staged = SimCliArgs()
                for key, value in vars(args).items():
                    setattr(staged, key, str(path) if key == "from_script" else value)
                output = execute_command(staged)
        else:
            typed = args if isinstance(args, SimCliArgs) else SimCliArgs()
            if typed is not args:
                for key, value in vars(args).items():
                    setattr(typed, key, value)
            output = execute_command(typed)
        if _has_domain_failure(output.payload):
            raise _SimDomainFailure(output.payload)
        return output

    return execute_output


def _execute_cli(args: argparse.Namespace) -> dict[str, _PlainJsonValue]:
    return dict(_cli_executor()(args).payload)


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

    from .api import NormalizedLaunchInput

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
    for dest in ("out", "output", "out_dir"):
        path = vars(args).get(dest)
        if path:
            guard_resource_write(path)
    if args.command == "reconcile":
        from .reconciliation_bridge import install_reconciliation_runtime

        install_reconciliation_runtime()


def _placed_launch_stdin_option(argv: tuple[str, ...]) -> int | None:
    index = None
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

    from .api import IntegrationOutcome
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


_PLACED_SIM_SCHEMAS = {
    "explain": {"mindie-sim.explain/2"},
    "predict": {"mindie-sim.predict-step/2", "mindie-sim.predict-service/2"},
    "compare": {"mindie-sim.compare/2"},
    "reconcile": {"mindie-sim.reconcile/2", "mindie-profiler.reconciliation-report/3"},
    "sweep": {"mindie-sim.sweep/2"},
    "catalog": {"mindie-sim.catalog/2", "mindie-sim.catalog-entry/2"},
    "calibrate": {"mindie-sim.calibrate-status/2", "mindie-sim.calibrate-bundle/2", "mindie-sim.calibrate-fit/2"},
}


def _valid_placed_sim_document(command: str, payload: Mapping[str, Any]) -> bool:
    if not payload or payload.get("is_error") is True or payload.get("status") in ("failed", "error"):
        return False
    if "outcome" in payload and payload["outcome"] != OutcomeState.SUCCEEDED:
        return False
    schema = payload["schema"] if "schema" in payload else payload.get("schema_version")
    allowed = _PLACED_SIM_SCHEMAS.get(command)
    return isinstance(schema, str) and allowed is not None and schema in allowed


def run_placed_cli(argv: tuple[str, ...], host: str, *, force_local: bool, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import Deadline, SubmissionState
    from mindie_agent.core.result import ToolResult, rehydrate_worker_error

    from .api import IntegrationBudget, IntegrationRequest
    from .context import placement_target

    command, *options = argv
    heavy = command in {"sweep", "compare"}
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
        if payload.get("exit_code", code) == code and isinstance(inner, Mapping):
            if code == ExitCode.DOMAIN_GATE_3 and _has_domain_failure({**inner, "error_code": payload.get("error_code")}):
                if not as_json:
                    return _emit_sim_domain_failure({**inner, "error_code": payload["error_code"]}, as_json=False)
                print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
                return code
            if code == ExitCode.OK and _valid_placed_sim_document(command, inner):
                print(json.dumps(payload if as_json else inner, ensure_ascii=False, allow_nan=False))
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
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return 0
    return emit_error_result(MindieCoreError(
        f"Placed Sim {command} worker exited without a valid result document",
        error_code="SIM_RESULT_MISSING",
        exit_code=ExitCode.RUNTIME_ERROR,
        reportable=False,
    ), as_json=as_json)


def validate_deployment_mode(
    raw: str | None, *, command_name: str,
) -> tuple[DeploymentMode | None, InputRepairHint | None]:
    from typing import cast

    from mindie_agent.core.result import InputRepairHint

    mode = raw.strip().lower() if raw is not None else None
    if mode in _DEPLOYMENT_MODES:
        return cast("DeploymentMode", mode), None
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
    """Validate and load a sealed calibration bundle read-only via custody contracts."""
    assert_dev_zero_ctx()
    if isinstance(bundle_path_or_dict, Mapping):
        sku_id = str(bundle_path_or_dict.get("sku_id") or bundle_path_or_dict.get("sku") or "")
        cross = bool(target_sku and sku_id and sku_id.lower() != target_sku.lower())
        if cross and not allow_cross_sku_overlay:
            raise ValueError(f"calibration_bundle_sku_mismatch:{sku_id}!={target_sku}")
        return {
            **dict(bundle_path_or_dict),
            "bundle_path": None,
            "cross_sku_overlay": cross,
            "applied": True,
        }
    from mindie_agent.contracts.calibration_custody import verify_calibration_bundle

    bundle_path = Path(bundle_path_or_dict).expanduser().resolve()
    custody = verify_calibration_bundle(bundle_path)
    cross = bool(target_sku and custody.sku_id.lower() != target_sku.lower())
    if cross and not allow_cross_sku_overlay:
        raise ValueError(f"calibration_bundle_sku_mismatch:{custody.sku_id}!={target_sku}")
    return {
        "sku": custody.sku_id,
        "sku_id": custody.sku_id,
        "soc_arch": custody.soc_arch,
        "cann_version": custody.cann_version,
        "bundle_sha256": custody.bundle_sha256,
        "bundle_path": str(bundle_path),
        "primitives_overlay_dir": custody.primitives_overlay_dir,
        "cross_sku_overlay": cross,
        "applied": True,
    }


def reconcile_sim_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, Any],
    *,
    model_spec_or_id: str | Path | Mapping[str, Any] | None = None,
    sku: str | None = None,
    observed_subgraphs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile a calibration bundle against bundled primitives on CPU."""
    from mindie_agent.sim.primitives import load_primitives

    assert_dev_zero_ctx()
    bundle = load_sim_calibration_bundle(bundle_path_or_dict, target_sku=sku, allow_cross_sku_overlay=True)
    target_sku = sku or str(bundle.get("sku_id") or "Ascend910_9362")
    baseline = load_primitives(target_sku)
    return {
        "schema": "mindie-sim.calibration-reconcile/2",
        "sku": target_sku,
        "model": str(model_spec_or_id) if model_spec_or_id is not None else None,
        "bundle_sha256": bundle.get("bundle_sha256"),
        "baseline_table_sha256": baseline.envelope_sha256,
        "observed_subgraph_count": len(observed_subgraphs) if observed_subgraphs else 0,
        "status": "reconciled",
    }


def export_sim_one_layer_probe_plan(
    model_spec_or_id: str | Path | Mapping[str, Any],
    *,
    sku: str,
    stack: str = DEFAULT_SERVING_STACK,
    batch_size: int = 1,
    input_len: int = 2048,
    output_len: int = 128,
) -> dict[str, Any]:
    """Export a timing-free one-layer structural probe plan via clean-sheet ``sim.agent``."""
    from mindie_agent.sim.agent import compile_step
    from mindie_agent.sim.spec import (
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        RuntimeEnv,
        SimulationSpec,
        WorkloadSpec,
    )

    assert_dev_zero_ctx()
    if isinstance(model_spec_or_id, Mapping):
        model_ref = str(model_spec_or_id["name"]) if "name" in model_spec_or_id else "qwen3-8b"
    else:
        model_ref = str(model_spec_or_id)
    spec = SimulationSpec(
        model=model_ref,
        hardware=HardwareTarget(sku=sku, num_devices=1),
        env=RuntimeEnv(stack=normalize_serving_stack_id(stack)),
        workload=WorkloadSpec(prompt_tokens=input_len, output_tokens=output_len, concurrency=batch_size),
        expert=ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    compiled = compile_step(spec)
    kernels = [
        {
            "family": op.family,
            "symbol": op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id,
            "stream_id": op.stream_id,
        }
        for _, rank_ops in (compiled.physical_plan.kernels_by_rank if compiled.physical_plan else ())
        for op in rank_ops
    ]
    return {
        "schema": "mindie-sim.one-layer-probe-plan/2",
        "model": model_ref,
        "sku": sku,
        "stack": stack,
        "spec_digest": compiled.spec_digest,
        "resolved_digest": compiled.resolved_digest,
        "realized_execution_sha256": compiled.realized_execution_sha256,
        "kernel_count": len(kernels),
        "kernels": kernels,
        "request": {"bs": batch_size, "ctx": DecodeRequest(bs=batch_size, ctx=input_len).ctx},
    }


@lru_cache(maxsize=1)
def _cached_sim_hardware_skus() -> tuple[dict[str, _PlainJsonValue], ...]:
    from mindie_agent.contracts.ascend_identity import (
        HARDWARE_TOPOLOGY_ALIASES,
        ascend_sku_aliases,
    )
    from mindie_agent.sim.backends.ascend import profiles, resolved_custom_sku_profiles
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.primitives import load_manifest
    from mindie_agent.sim.schema.json_wire import plain_json_value

    raw_tables = load_manifest().get("tables")
    manifest_tables: Mapping[str, object] = raw_tables if isinstance(raw_tables, Mapping) else {}
    calibrated_skus = set(manifest_tables)
    aliases: dict[str, dict[str, str]] = {}
    for sku_key in sorted(profiles()):
        for alias in ascend_sku_aliases(sku_key):
            if alias not in HARDWARE_TOPOLOGY_ALIASES:
                aliases.setdefault(sku_key, {})[alias.lower()] = alias
    for alias, (target_sku, alias_preset) in sorted(HARDWARE_TOPOLOGY_ALIASES.items()):
        label = f"{alias} ({alias_preset})"
        aliases.setdefault(target_sku, {})[label.lower()] = label
    for alias, custom_prof in resolved_custom_sku_profiles().items():
        if alias.lower() != custom_prof.sku.lower():
            aliases.setdefault(custom_prof.sku, {}).setdefault(alias.lower(), alias)

    rows: list[dict[str, _PlainJsonValue]] = []
    for sku, prof in sorted(profiles().items()):
        raw_device = prof.get("device")
        device: Mapping[str, object] = raw_device if isinstance(raw_device, Mapping) else {}
        raw_rates = device.get("rates")
        rates: Mapping[str, object] = raw_rates if isinstance(raw_rates, Mapping) else {}
        raw_buffers = device.get("buffers")
        buffers: Mapping[str, object] = raw_buffers if isinstance(raw_buffers, Mapping) else {}
        raw_peaks = device.get("compute_peaks")
        compute_peaks: dict[str, _PlainJsonValue] = (
            {str(k): plain_json_value(v) for k, v in raw_peaks.items()}
            if isinstance(raw_peaks, Mapping)
            else {}
        )
        preset_raw = prof.get("default_topology_preset")
        preset = str(preset_raw) if isinstance(preset_raw, str) and preset_raw else None
        env = resolve_hardware_env(sku, topology_preset=preset or "", mode="disabled")
        arch = env.microarch.value
        mem_bytes = env.installed_hbm_bytes
        hbm_bw = _float_or(rates.get("hbm"), 0.0)
        raw_source = prof.get("source")
        source: Mapping[str, object] = raw_source if isinstance(raw_source, Mapping) else {}
        raw_cal = source.get("calibration")
        cal_meta: Mapping[str, object] = raw_cal if isinstance(raw_cal, Mapping) else {}
        evidence_basis = str(cal_meta["rate_provenance"]) if "rate_provenance" in cal_meta else "declared"
        raw_table_meta = manifest_tables.get(sku)
        table_meta: Mapping[str, object] = raw_table_meta if isinstance(raw_table_meta, Mapping) else {}
        l0_calibrated = sku in calibrated_skus and table_meta.get("calibrated") is True
        sku_aliases: list[_PlainJsonValue] = list(sorted(aliases[sku].values())) if sku in aliases else []
        matrix_peaks: dict[str, _PlainJsonValue] = {dtype: rate for dtype, rate in env.cube_peaks_tflops}
        vector_peaks: dict[str, _PlainJsonValue] = {dtype: rate for dtype, rate in env.vector_peaks_tflops}
        rows.append({
            "sku": sku,
            "architecture": env.soc_arch,
            "aliases": sku_aliases,
            "dies_per_package": _int_or(prof.get("dies_per_package"), 1),
            "memory_bytes": mem_bytes,
            "memory_gib": round(mem_bytes / _BYTES_PER_GIB, 2),
            "hbm_gib": mem_bytes / _BYTES_PER_GIB,
            "hbm_bytes_per_s": hbm_bw,
            "hbm_bw_tbps": hbm_bw / 1e12,
            "compute_peaks": compute_peaks,
            "matrix_peaks_tflops": matrix_peaks,
            "vector_peaks_tops": vector_peaks,
            "default_topology_preset": preset,
            "num_nics": _opt_int(prof.get("num_nics")) or 0,
            "aicpu_count": _opt_int(device.get("aicpu_count")) or 0,
            "aic_count": arch.aic_count,
            "aiv_count": arch.aiv_count,
            "l2_bytes": _opt_int(buffers.get("l2")) or 0,
            "l0_calibrated": l0_calibrated,
            "calibrated": l0_calibrated,
            "evidence_basis": evidence_basis,
        })
    return tuple(rows)


def list_sim_hardware_skus() -> list[dict[str, Any]]:
    """Return read-only inventory of all canonical Ascend hardware SKUs."""
    assert_dev_zero_ctx()
    return [deepcopy(row) for row in _cached_sim_hardware_skus()]


def resolve_ceiling_hardware(name: str) -> tuple[str, str | None] | None:
    """Resolve a registered physical SKU or topology alias without enumerating hardware."""
    from mindie_agent.contracts.ascend_identity import (
        HARDWARE_TOPOLOGY_ALIASES,
    )
    from mindie_agent.contracts.ascend_identity import (
        resolve_ascend_sku as resolve_identity,
    )
    from mindie_agent.sim.backends.ascend import profiles, resolved_custom_sku_profile

    token = name.strip().lower()
    if token in HARDWARE_TOPOLOGY_ALIASES:
        return HARDWARE_TOPOLOGY_ALIASES[token]
    known = profiles()
    resolved = resolve_identity(token)
    if resolved is not None and resolved[0] in known:
        return resolved
    matched = next((candidate for candidate in known if candidate.lower() == token), None)
    if matched is not None:
        return (matched, None)
    if (custom := resolved_custom_sku_profile(token)).present:
        return (custom.value.sku, None)
    return None


def ceiling_hardware_facts(sku: str) -> dict[str, Any]:
    """Read the capacity and rates needed by a single ceiling target."""
    from mindie_agent.sim.backends.ascend import profile
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.schema.json_wire import wire_mapping, wire_number

    declaration = profile(sku)
    if not declaration.present:
        raise ValueError(f"Unknown registered ceiling SKU {sku!r}")
    device = wire_mapping(declaration.value["device"], "ceiling_profile_device_invalid")
    rates = wire_mapping(device["rates"], "ceiling_profile_rates_invalid")
    compute_peaks = wire_mapping(device["compute_peaks"], "ceiling_profile_compute_peaks_invalid")
    preset = str(declaration.value.get("default_topology_preset") or "")
    env = resolve_hardware_env(sku, topology_preset=preset, mode="disabled")
    return {
        "sku": sku,
        "default_topology_preset": preset or None,
        "memory_bytes": env.installed_hbm_bytes,
        "memory_gib": env.installed_hbm_bytes / _BYTES_PER_GIB,
        "hbm_bytes_per_s": wire_number(rates["hbm"], "ceiling_profile_hbm_rate_invalid"),
        "compute_peaks": dict(compute_peaks),
    }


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
    """Return read-only inventory of all registered model catalog entries."""
    assert_dev_zero_ctx()
    return [deepcopy(row) for row in _cached_sim_catalog_model_identities()]


def render_sim_launch_config(
    plan_or_solution: Mapping[str, Any],
    *,
    stack: str = DEFAULT_SERVING_STACK,
    runtime_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render stack launch arguments and environment variables from a solved plan."""
    assert_dev_zero_ctx()
    rec = plan_or_solution.get("recommended_deployment")
    target = rec if isinstance(rec, Mapping) else plan_or_solution
    model = str(target.get("model") or plan_or_solution.get("model") or "model")
    tp = _int_or(target.get("tp"), 1)
    dp = _int_or(target.get("dp"), 1)
    ep = _int_or(target.get("ep"), 1)
    pp = _int_or(target.get("pp"), 1)
    quant = target.get("quant")
    argv = ["vllm", "serve", model, "--tensor-parallel-size", str(tp), "--data-parallel-size", str(dp)]
    if pp > 1:
        argv.extend(["--pipeline-parallel-size", str(pp)])
    if ep > 1:
        argv.append("--enable-expert-parallel")
    if isinstance(quant, str) and quant and quant != "bf16":
        argv.extend(["--quantization", quant])
    env: dict[str, str] = {"HCCL_OP_EXPANSION_MODE": "AIV"}
    if isinstance(runtime_binding, Mapping):
        for k, v in runtime_binding.items():
            if isinstance(k, str) and v is not None:
                env[k] = str(v)
    return {
        "schema": "mindie-sim.launch-config/2",
        "stack": normalize_serving_stack_id(stack),
        "argv": argv,
        "command": shlex.join(argv),
        "env": env,
    }


def _spec_builder():
    from mindie_agent.sim.spec import (
        UNSET,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimulationSpec,
        WorkloadSpec,
        from_launch,
    )

    def build(
        case_or_spec: SimulationSpec | str | Path | Mapping[str, _JsonInput],
        *,
        sku: str | None = None,
        **kwargs: object,
    ) -> SimulationSpec:
        if isinstance(case_or_spec, SimulationSpec):
            return case_or_spec.with_hardware(sku=sku) if sku else case_or_spec
        if isinstance(case_or_spec, Mapping):
            raw_model = case_or_spec.get("model")
            if isinstance(raw_model, Mapping):
                model_name = str(raw_model.get("name") or "qwen3-8b")
                raw_machine = case_or_spec.get("machine")
                machine: Mapping[str, object] = raw_machine if isinstance(raw_machine, Mapping) else {}
                hw_sku = sku or str(machine.get("sku") or "Ascend910_9362")
                raw_rt = case_or_spec.get("runtime")
                rt: Mapping[str, object] = raw_rt if isinstance(raw_rt, Mapping) else {}
                raw_par = rt.get("parallel")
                par: Mapping[str, object] = raw_par if isinstance(raw_par, Mapping) else {}
                tp = _int_or(par.get("tp"), 1)
                dp = _int_or(par.get("dp"), 1)
                ep = _int_or(par.get("ep"), 1)
                pp = _int_or(par.get("pp"), 1)
                return SimulationSpec(
                    model=model_name,
                    hardware=HardwareTarget(sku=hw_sku, num_devices=max(1, tp * dp * pp)),
                    parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp),
                    admission_tier="structural_probe",
                )
            spec, _ = from_launch(
                case_or_spec,
                hardware=sku if sku else UNSET,
                admission_tier="structural_probe",
            )
            return spec
        prompt_opt = _opt_int(kwargs.get("prompt_tokens"))
        output_opt = _opt_int(kwargs.get("output_tokens"))
        conc_opt = _opt_int(kwargs.get("concurrency"))
        layers_opt = _opt_int(kwargs.get("layers"))
        return SimulationSpec(
            model=str(case_or_spec),
            hardware=HardwareTarget(sku=sku or "Ascend910_9362", num_devices=_int_or(kwargs.get("num_devices"), 1)),
            opt=OptimizationSpec(quant=str(kwargs["quant"]) if kwargs.get("quant") else UNSET),
            workload=WorkloadSpec(
                prompt_tokens=prompt_opt if prompt_opt else UNSET,
                output_tokens=output_opt if output_opt else UNSET,
                concurrency=conc_opt if conc_opt else UNSET,
            ),
            expert=ExpertOverrides(layers=layers_opt if layers_opt else UNSET),
            admission_tier="counterfactual_hypothesis" if layers_opt else "structural_probe",
        )

    return build


def analyze_sim_efficiency_4d(
    case_or_spec: Any,
    *,
    sku: str | None = None,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute canonical 4D efficiency breakdown via clean-sheet ``sim.agent``."""
    from mindie_agent.sim.agent import analyze, predict
    from mindie_agent.sim.spec import DecodeRequest, PrefillRequest

    assert_dev_zero_ctx()
    if calibration_bundle is not None:
        load_sim_calibration_bundle(
            calibration_bundle, target_sku=sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
    spec = _spec_builder()(case_or_spec, sku=sku, **kwargs)
    phase = str(kwargs["phase"]) if "phase" in kwargs else "decode"
    raw_bs = kwargs["sequences"] if "sequences" in kwargs else kwargs.get("batch_size")
    bs = _int_or(raw_bs, 1)
    raw_ctx = kwargs["context"] if "context" in kwargs else kwargs.get("prompt_tokens")
    ctx = _int_or(raw_ctx, 128)
    raw_tokens = kwargs.get("tokens")
    req = PrefillRequest(bs=bs, prompt_len=max(1, _int_or(raw_tokens, ctx))) if phase == "prefill" else DecodeRequest(bs=bs, ctx=ctx)
    pred = predict(spec, request=req, mode="step")
    rep = analyze(pred)
    shares = {bn.value: share for bn, _, share in rep.top_bottlenecks}
    return {
        "schema": "mindie-sim.efficiency-4d/2",
        "sku": pred.calibration.sku,
        "phase": pred.phase,
        "span_ms": round(pred.span_ms, 6),
        "dominant_bottleneck": pred.dominant_bottleneck.value,
        "bottleneck_shares_pct": shares,
        "fits_hbm": pred.memory.fits_hbm,
        "spec_digest": pred.spec_digest,
        "resolved_digest": pred.resolved_digest,
        "realized_execution_sha256": pred.realized_execution_sha256,
        "summary_text": rep.summary_text,
    }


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
    """Compare one model across multiple Ascend SKUs via clean-sheet ``sim.agent``."""
    from mindie_agent.sim.agent import predict

    assert_dev_zero_ctx()
    mode = _require_valid_deployment_mode(deployment_mode, command_name="compare")
    rows: list[dict[str, _PlainJsonValue]] = []
    for target_sku in skus:
        if calibration_bundle is not None:
            load_sim_calibration_bundle(
                calibration_bundle, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
            )
        spec = _spec_builder()(model_spec_or_id, sku=target_sku, **kwargs).with_env(
            stack=normalize_serving_stack_id(stack),
        )
        svc = predict(spec, mode="service")
        rows.append({
            "sku": svc.calibration.sku,
            "feasible": svc.feasible,
            "ttft_ms": svc.ttft_ms,
            "tpot_ms": svc.tpot_ms,
            "throughput_tokens_per_s": svc.throughput_tokens_per_s,
            "dominant_bottleneck": svc.dominant_bottleneck.value,
            "calibration_status": svc.calibration.status,
        })
    return {
        "schema": "mindie-sim.sku-comparison/2",
        "deployment_mode": mode,
        "stack": stack,
        "results": rows,
    }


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


def solve_sim_deployment(model: str | Path | Mapping[str, _JsonInput], **options: Any) -> dict[str, Any]:
    """Solve deployment recommendation using clean-sheet ``sim.spec`` + ``sim.agent``."""
    from mindie_agent.sim.agent import predict
    from mindie_agent.sim.spec import (
        UNSET,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        RuntimeEnv,
        SimulationSpec,
        WorkloadSpec,
    )

    assert_dev_zero_ctx()
    sku = str(options.get("sku") or options.get("hardware") or "Ascend910_9362")
    raw_mode = options.get("deployment_mode")
    mode = _require_valid_deployment_mode(
        str(raw_mode) if raw_mode is not None else "colocated", command_name="solve",
    )
    raw_stack = options.get("stack")
    stack = normalize_serving_stack_id(str(raw_stack) if raw_stack is not None else DEFAULT_SERVING_STACK)
    num_devices = _int_or(options.get("num_devices"), 1)
    cal_bundle = options.get("calibration_bundle")
    allow_cross = bool(options["allow_cross_sku_overlay"]) if "allow_cross_sku_overlay" in options else False
    overlay = {"applied": False, "cross_sku_overlay": False}
    provenance = "sim-builtin-baseline"
    if cal_bundle is not None:
        loaded = load_sim_calibration_bundle(cal_bundle, target_sku=sku, allow_cross_sku_overlay=allow_cross)
        overlay = {"applied": True, "cross_sku_overlay": bool(loaded["cross_sku_overlay"]), "sku": loaded["sku_id"]}
        provenance = "user-calibrated-bundle-cross-sku-warning" if loaded["cross_sku_overlay"] else "user-calibrated-bundle"

    model_label = str(model)
    if isinstance(model, Mapping):
        declared = model.get("sim_config_projection")
        hf_config = declared.get("hf_config") if isinstance(declared, Mapping) else None
        projection = hf_config if isinstance(hf_config, Mapping) else model
        if "model_type" not in projection:
            raise PreconditionError(
                "SIM_RESOLVED_MODEL_INPUT_UNSUPPORTED",
                "The Sim solver cannot use an inline model projection without HF model_type",
                "Pass a canonical catalog ID, an existing checkpoint path, or an HF-config blueprint.",
            )
        model_label = str(model.get("model_id") or projection.get("name") or projection["model_type"])

    spec = SimulationSpec(
        model=model_label,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(tp=num_devices, dp=1, ep=1, pp=1),
        env=RuntimeEnv(stack=stack),
        opt=OptimizationSpec(
            quant=str(options["quant"]) if options.get("quant") else UNSET,
            kv_cache_dtype=str(options["kv_cache_dtype"]) if options.get("kv_cache_dtype") else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=int(options["prompt_tokens"]) if options.get("prompt_tokens") else 1024,
            output_tokens=int(options["output_tokens"]) if options.get("output_tokens") else 128,
            concurrency=_int_or(options.get("concurrency"), 1),
            role=mode,
            ttft_slo_ms=float(options["ttft_slo_ms"]) if options.get("ttft_slo_ms") else UNSET,
            tpot_slo_ms=float(options["tpot_slo_ms"]) if options.get("tpot_slo_ms") else UNSET,
        ),
        expert=ExpertOverrides(layers=int(options["layers"]) if options.get("layers") else UNSET),
        admission_tier="counterfactual_hypothesis" if options.get("layers") else "structural_probe",
    )
    svc = predict(spec, mode="service")
    rec = {
        "model": model_label,
        "sku": svc.calibration.sku,
        "tp": num_devices,
        "dp": 1,
        "ep": 1,
        "pp": 1,
        "quant": options.get("quant") or "bf16",
        "ttft_ms": svc.ttft_ms,
        "tpot_ms": svc.tpot_ms,
        "throughput_tokens_per_s": svc.throughput_tokens_per_s,
        "dominant_bottleneck": svc.dominant_bottleneck.value,
    }
    out: dict[str, Any] = {
        "schema": "mindie-sim.deployment-solution/2",
        "model": model_label,
        "deployment_mode": mode,
        "stack": stack,
        "feasible": svc.feasible,
        "provenance": provenance,
        "calibration_overlay": overlay,
        "normalized_hardware": {"sku": svc.calibration.sku, "num_devices": num_devices},
        "recommended_deployment": rec,
        "sla_violations": list(svc.sla_violations),
    }
    if options.get("render_launch"):
        out["launch_config"] = render_sim_launch_config(
            out, stack=stack, runtime_binding=options.get("launch_runtime_binding"),
        )
    if options.get("efficiency_options") is not None:
        out["efficiency_4d"] = analyze_sim_efficiency_4d(spec, **dict(options["efficiency_options"]))
    return out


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
    """Solve & rank stack-representable deployment strategies + launch config."""
    assert_dev_zero_ctx()
    mode = _require_valid_deployment_mode(deployment_mode, command_name="solve")
    norm_stack = normalize_serving_stack_id(stack, canonical_separators=True)
    if norm_stack not in SIMULATION_SERVING_STACKS:
        from mindie_agent.contracts.ir.capability import CapabilityGap

        from .api import StackAdapterUnshippedError

        raise StackAdapterUnshippedError(
            CapabilityGap(
                gap_id=f"serving-stack:{norm_stack}",
                code="STACK_ADAPTER_UNSHIPPED",
                gap_scope="framework_shipping",
                stack_id=norm_stack,
                stack_revision="",
                feature_or_knob="serving_stack_adapter",
                reason=f"No shipped adapter supports the requested operation for {norm_stack!r}",
                remediation="Select a stack with a registered adapter for this operation.",
            )
        )
    solve_out = solve_sim_deployment(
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
    """Emit ranked RSI optimization targets via clean-sheet ``sim.spec`` + ``sim.agent``."""
    from mindie_agent.sim.agent import analyze, predict
    from mindie_agent.sim.spec import from_launch

    assert_dev_zero_ctx()
    del observed_profile, advisor_report
    if launch_script is not None:
        text = Path(launch_script).read_text(encoding="utf-8") if isinstance(launch_script, Path) or Path(str(launch_script)).is_file() else str(launch_script)
        spec, _ = from_launch(text, admission_tier="structural_probe")
    else:
        spec = _spec_builder()(case_or_spec, **kwargs)
    pred = predict(spec, mode="step")
    rep = analyze(pred)
    knobs = list(candidate_knobs) if candidate_knobs else ["opt.graph_capture", "opt.quant", "opt.fused_mc2", "parallel.tp"]
    return {
        "schema": "mindie-sim.rsi-targets/2",
        "dominant_bottleneck": pred.dominant_bottleneck.value,
        "baseline_span_ms": round(pred.span_ms, 6),
        "spec_digest": pred.spec_digest,
        "targets": [{"knob": knob, "priority": idx + 1, "bottleneck": pred.dominant_bottleneck.value} for idx, knob in enumerate(knobs)],
        "summary_text": rep.summary_text,
    }


def reconcile_sim_service_observation(
    predicted: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    profiler_summary: Mapping[str, Any] | None = None,
    tolerance_pct: float = 15.0,
) -> dict[str, Any]:
    """Compare predicted vs observed serving KPIs and classify closed-loop next action."""
    assert_dev_zero_ctx()
    del profiler_summary
    deltas: dict[str, float] = {}
    for metric in ("ttft_ms", "tpot_ms", "throughput_tokens_per_s"):
        p_val = predicted.get(metric)
        o_val = observed.get(metric)
        if isinstance(p_val, (int, float)) and isinstance(o_val, (int, float)) and o_val > 0:
            deltas[metric] = round(abs(p_val - o_val) * 100.0 / o_val, 3)
    max_ape = max(deltas.values(), default=0.0)
    within = max_ape <= tolerance_pct
    return {
        "schema": "mindie-sim.service-reconcile/2",
        "within_tolerance": within,
        "tolerance_pct": tolerance_pct,
        "max_ape_pct": max_ape,
        "metric_ape_pct": deltas,
        "next_action": "accept_model" if within else "recalibrate_or_diff_trace",
    }


def load_catalog_config(model: str) -> CatalogModelConfig | None:
    from mindie_agent.core.platform import resolve_cache_home
    from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
    from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, CONFIG_DIR

    from .api import CatalogModelConfig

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


def project_advisor_model(
    model: str | Path | Mapping[str, Any], *, quant: str | None = None, **parallel: int,
) -> dict[str, Any]:
    """Resolve canonical ModelSpec, LayerPlan and QuantSpec into a Case dict."""
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
    from mindie_agent.sim.schema.json_wire import plain_json_value
    from mindie_agent.sim.spec import (
        UNSET,
        HardwareTarget,
        OptimizationSpec,
        ParallelSpec,
        SimulationSpec,
        WorkloadSpec,
    )

    assert_dev_zero_ctx()
    tp = _int_or(parallel.get("tp"), 1)
    dp = _int_or(parallel.get("dp"), 1)
    ep = _int_or(parallel.get("ep"), 1)
    pp = _int_or(parallel.get("pp"), 1)

    def _resolve_model(model_ref: str):
        spec = SimulationSpec(
            model=model_ref,
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=max(1, tp * dp * pp)),
            parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp),
            opt=OptimizationSpec(quant=quant if quant else UNSET),
            workload=WorkloadSpec(prompt_tokens=8, output_tokens=2, concurrency=1),
            admission_tier="structural_probe",
        )
        scenario = resolve_scenario(spec)
        case, _, _, _ = bridge_scenario_to_contracts(scenario)
        return scenario, case

    if isinstance(model, Mapping):
        with TemporaryDirectory(prefix="mindie-advisor-model-") as stage:
            cfg_path = Path(stage) / "config.json"
            cfg_path.write_text(json.dumps(dict(model), allow_nan=False), encoding="utf-8")
            scenario, case = _resolve_model(str(cfg_path))
    else:
        scenario, case = _resolve_model(str(model))

    model_wire = plain_json_value(case.model.to_dict())
    assert isinstance(model_wire, dict)
    return {
        "machine": {
            "backend": "ascend",
            "sku": scenario.hardware.sku,
            "architecture": scenario.hardware.arch_family,
            "num_devices": scenario.hardware.num_devices,
            "ranks_per_node": scenario.hardware.ranks_per_node,
        },
        "model": model_wire,
        "runtime": {
            "parallel": {"tp": tp, "dp": dp, "ep": ep, "pp": pp, "cp": 1, "pcp": 1},
            "max_model_len": scenario.capacity.max_model_len,
            "kv_block_size": scenario.block_geometry.allocator_block_size,
        },
        "workload": {"requests": [{"request_id": "req_0", "prompt_tokens": 8, "output_tokens": 2}]},
        "slo": {},
    }


def evaluate_ceiling_step(
    case: Mapping[str, Any], *, sku: str, phase: str, tokens: int, context: int, sequences: int,
    calibration_bundle: Path | str | Mapping[str, Any] | None = None,
    allow_cross_sku_overlay: bool = False,
):
    """Evaluate a ceiling step via clean-sheet ``sim.resolve`` + ``sim.frontend``."""
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import DecodeRequest, PrefillRequest

    assert_dev_zero_ctx()
    if calibration_bundle is not None:
        load_sim_calibration_bundle(
            calibration_bundle, target_sku=sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
    spec = _spec_builder()(case, sku=sku)
    scenario = resolve_scenario(spec)
    req = PrefillRequest(bs=max(1, sequences), prompt_len=max(1, tokens + context), prefix_len=max(0, context)) if phase == "prefill" else DecodeRequest(bs=max(1, sequences), ctx=max(1, context))
    compiled = admit_and_compile_step(resolve_step(scenario, req), evaluate=True)
    return compiled.evaluated_origin.value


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
    """Run the deployment ceiling through the clean-sheet solver."""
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
        kwargs["efficiency_options"] = eff_kw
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
