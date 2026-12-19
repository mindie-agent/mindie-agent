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
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeVar, overload

from mindie_agent.contracts.sim_outcome import DomainOutcome as DomainOutcome
from mindie_agent.contracts.sim_outcome import SimDomainError
from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, PreconditionError

if TYPE_CHECKING:
    from mindie_agent.contracts.calibration_custody import CalibrationBundleCustody
    from mindie_agent.contracts.ir.spine import Mode
    from mindie_agent.contracts.ir.types import Phase, RooflineVerdict
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.result import InputRepairHint

    from .api import (
        AdvisorHardware,
        CatalogModelConfig,
        DeploymentMode,
        IntegrationBudget,
        IntegrationOutcome,
        IntegrationRequest,
        IntegrationTarget,
        JsonScalar,
        NormalizedLaunchInput,
        PlainJsonValue,
    )

    _T = TypeVar('_T')

    class _BoundCheckpoint(Protocol):
        @property
        def name(self) -> str: ...

        @property
        def layers(self) -> int: ...

    class _BoundCase(Protocol):
        @property
        def model(self) -> _BoundCheckpoint: ...

    class _PreflightAdmission(Protocol):
        @property
        def ok(self) -> bool: ...

        @property
        def estimated_local_eta_s(self) -> float: ...

        @property
        def recommended_actions(self) -> tuple[str, ...]: ...

    class _EvaluatedOrigin(Protocol):
        @property
        def scope_sha256(self) -> str: ...

        @property
        def ledger_sha256(self) -> str: ...

    class _Scenario(Protocol):
        @property
        def spec_digest(self) -> str: ...

    class _PrimitiveTable(Protocol):
        @property
        def envelope_sha256(self) -> str: ...

    _JsonInput: TypeAlias = JsonScalar | Mapping[str, "_JsonInput"] | Sequence["_JsonInput"]
    class _BudgetController(Protocol):
        def can_spend_eval(self) -> bool: ...

    _ModelInput: TypeAlias = str | Path | Mapping[str, _JsonInput]
    _SolveInput: TypeAlias = _JsonInput | Path | Deadline | _PrimitiveTable | _BudgetController
    _CheckpointInput: TypeAlias = _BoundCheckpoint | _ModelInput

DEFAULT_SERVING_STACK = "vllm-ascend"
SUPPORTED_SERVING_STACKS = (DEFAULT_SERVING_STACK, "mindie-llm", "sglang", "ideal-target")

SIMULATION_SERVING_STACKS = frozenset({DEFAULT_SERVING_STACK, "raw-eager", "ideal-target", "diffusion-native"})
_CANONICAL_STACK_ALIASES = {"ideal": "ideal-target"}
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


class _TargetSelector(StrEnum):
    LOCAL_ONLY = "local"
    AUTO = "auto"
    DEFAULT = "default"


class _EfficiencyScope(StrEnum):
    MODEL = "model"
    BODY = "body"


class _Provenance(StrEnum):
    BASELINE = "sim-builtin-baseline"
    CALIBRATED = "user-calibrated-bundle"
    CROSS_SKU = "user-calibrated-bundle-cross-sku-warning"


class _WorkerFailure(StrEnum):
    FAILED = "failed"
    ERROR = "error"


def normalize_serving_stack_id(stack: str, *, canonical_separators: bool = False) -> str:
    """Resolve workflow stack aliases and retain unregistered extension IDs."""
    if not isinstance(stack, str):
        raise ValueError("serving_stack_must_be_a_string")
    cleaned = stack.strip().lower()
    if canonical_separators:
        cleaned = cleaned.replace("_", "-")
        if cleaned in _CANONICAL_STACK_ALIASES:
            return _CANONICAL_STACK_ALIASES[cleaned]
    if cleaned in _SERVING_STACK_ALIASES:
        return _SERVING_STACK_ALIASES[cleaned]
    return cleaned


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
) -> _PreflightAdmission:
    from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission as evaluate

    return evaluate(
        command, candidate_count=candidate_count, safe_workers=safe_workers, c11_active=c11_active,
        allow_slow_local=allow_slow_local, budget_s=budget_s,
    )


def install_parent_death_watchdog() -> None:
    import os

    from mindie_agent.sim.sweep.mapreduce import install_parent_death_watchdog as install

    install(os.getppid())


def active_body_parameter_count(case: Mapping[str, _JsonInput], total_params: int) -> int:
    from mindie_agent.sim.agent import decode_advisor_checkpoint
    from mindie_agent.sim.catalog.weights import active_body_parameter_count as count_active

    return count_active(decode_advisor_checkpoint(case).model, total_params)


def advisor_checkpoint_weight_bytes(case: Mapping[str, _JsonInput]) -> tuple[int, int]:
    """Project one stage's checkpoint and scale bytes without allocating runtime cache."""
    from mindie_agent.sim.agent import decode_advisor_checkpoint

    return decode_advisor_checkpoint(case).weight_bytes()


def _sim_placement(argv: Sequence[str]) -> tuple[tuple[str, ...], str, bool] | None:
    """Consume only integration flags, preserving positional arguments and the literal tail."""
    from mindie_agent.core.cli_kit import InputPayloadError
    from mindie_agent.core.task_target import resolve_task_target, task_target
    from mindie_agent.sim.cli.parser import SIM_SUBCOMMANDS, SimCommand

    limit = argv.index("--") if "--" in argv else len(argv)
    head = argv[:limit]
    is_meta = any(flag in head for flag in ("-h", "--help", "--schema"))
    has_explicit_flag = any(
        token in {"--target", "--force-local"} or token.startswith("--target=") for token in head
    )
    bound_host = task_target()
    if not has_explicit_flag and (is_meta or not bound_host):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--force-local", action="store_true")
    parser.add_argument("--json", action="store_true")
    try:
        options, rest = parser.parse_known_args(head)
    except argparse.ArgumentError as exc:
        raise InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS") from exc
    if len(options.target) > 1 or not rest or rest[0] not in SIM_SUBCOMMANDS:
        if not has_explicit_flag and not options.target:
            return None
        raise InputPayloadError("Expected one target and a Sim command", error_code="INVALID_ARGUMENTS")
    cmd = SimCommand(rest[0])
    if is_meta:
        return (*rest, *argv[limit:]), options.target[0] if options.target else _TargetSelector.LOCAL_ONLY.value, options.force_local
    raw_target = options.target[0] if options.target else None
    if not has_explicit_flag and cmd is SimCommand.CATALOG:
        return None
    resolved_target = raw_target
    if cmd is not SimCommand.CATALOG or raw_target not in (None, _TargetSelector.LOCAL_ONLY) or options.force_local:
        resolved_target = resolve_task_target(raw_target, force_local=options.force_local) or raw_target
    return (*rest, *argv[limit:]), resolved_target or _TargetSelector.LOCAL_ONLY.value, options.force_local


def run_cli(
    argv: Sequence[str], *, on_dispatch: Callable[[], None] | None = None, standalone: bool = False,
) -> int:
    from contextlib import ExitStack, redirect_stderr
    from io import StringIO

    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result
    from mindie_agent.sim.cli import _main
    from mindie_agent.sim.cli.parser import SIM_SUBCOMMANDS

    head = argv[:argv.index("--")] if "--" in argv else argv
    as_json = "--json" in head
    try:
        placed = _sim_placement(argv)
        if placed is not None:
            args, host, force_local = placed
            if any(flag in head for flag in ("-h", "--help", "--schema")):
                return _main(args)
            if on_dispatch is not None:
                on_dispatch()
            return run_placed_cli(args, host, force_local=force_local, as_json=as_json)
        if not argv or any(flag in head for flag in ("-h", "--help", "--schema")):
            first_pos = next((tok for tok in head if not tok.startswith("-")), None)
            if first_pos is not None and first_pos not in SIM_SUBCOMMANDS:
                err = InputPayloadError(
                    f"Unknown mindie sim subcommand {first_pos!r}.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie sim --help' to list valid subcommands.",
                )
                return emit_error_result(err, as_json=True, read_only=True, stdout=sys.stdout if as_json else sys.stderr)
            return _main(argv)
        # argparse exits before preflight on syntax errors. Restore stderr before DFX or execution.
        errors = StringIO()
        with ExitStack() as parsing:
            if as_json:
                parsing.enter_context(redirect_stderr(errors))

            def parsed() -> None:
                parsing.close()
                if on_dispatch is not None:
                    on_dispatch()

            code = _cli_executor(argv, finish_parsing=parsed, standalone=standalone)
        if code == ExitCode.USAGE_ERROR and errors.getvalue():
            raise InputPayloadError(errors.getvalue().strip().splitlines()[-1], error_code="INVALID_ARGUMENTS")
        if errors.getvalue():
            sys.stderr.write(errors.getvalue())
        return code
    except _SimDomainFailure as exc:
        return _emit_sim_domain_failure(exc.receipt, as_json=as_json)
    except InputPayloadError as exc:
        return emit_error_result(exc, as_json=as_json, read_only=True)


@dataclass(frozen=True, slots=True)
class _DomainReceipt:
    code: str
    outcome: DomainOutcome | RooflineVerdict
    reason: str
    remediation: str | None
    payload: dict[str, PlainJsonValue]


def _decode_domain_receipt(raw: Mapping[str, PlainJsonValue]) -> _DomainReceipt | None:
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    if "domain_outcome" not in raw:
        return None
    value = raw["domain_outcome"]
    if not isinstance(value, str):
        raise ValueError(f"invalid_sim_domain_outcome:{value!r}")
    try:
        outcome = DomainOutcome(value)
    except ValueError as exc:
        raise ValueError(f"invalid_sim_domain_outcome:{raw['domain_outcome']}") from exc
    if outcome is DomainOutcome.OK:
        return None
    field = "infeasible_receipt" if outcome is DomainOutcome.INFEASIBLE else "coverage_receipt"
    if field not in raw:
        raise ValueError(f"missing_sim_domain_receipt:{field}")
    try:
        witness = plain_json_object(normalize_json_object(raw[field], path=field))
    except ValueError as exc:
        raise ValueError(f"missing_sim_domain_receipt:{field}") from exc
    if "error_code" not in raw or not isinstance(code := raw["error_code"], str) or not code:
        raise ValueError("missing_sim_domain_error_code")
    reason = next((witness[key] for key in ("reason", "status") if key in witness), outcome)
    remediation = None
    if "suggested_cmd" in witness:
        remediation = witness["suggested_cmd"]
    if not isinstance(reason, str) or (remediation is not None and not isinstance(remediation, str)):
        raise ValueError("invalid_sim_domain_receipt")
    payload = dict(raw) if outcome is DomainOutcome.PARTIAL else {
        key: raw[key] for key in ("domain_outcome", field, "artifact_availability") if key in raw
    }
    return _DomainReceipt(code, outcome, reason, remediation, payload)


class _SimDomainFailure(Exception):
    def __init__(self, receipt: _DomainReceipt) -> None:
        super().__init__(receipt.reason)
        self.receipt = receipt


def _emit_sim_domain_failure(receipt: _DomainReceipt, *, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import SubmissionState
    from mindie_agent.core.result import ToolResult

    return emit_tool_result(ToolResult(
        outcome=OutcomeState.FAILED, op_id=generate_op_id(), submission=SubmissionState.NOT_SENT,
        payload=receipt.payload, is_error=True, exit_code=ExitCode.DOMAIN_GATE_3, error_code=receipt.code,
        message=f"Simulation {receipt.outcome} ({receipt.reason}).",
        remediation=receipt.remediation, reportable=False,
    ), as_json=as_json, read_only=True)


class _CatalogSchema(StrEnum):
    INDEX = "mindie-sim.catalog/2"
    ENTRY = "mindie-sim.catalog-entry/2"


def _catalog_document(payload: Mapping[str, PlainJsonValue]) -> dict[str, PlainJsonValue]:
    """Publish the engine's quant names under the product CLI's quant.presets field."""
    if "quant" not in payload or "schema" not in payload or payload["schema"] != _CatalogSchema.INDEX:
        return dict(payload)
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    raw = payload["quant"]
    if isinstance(raw, list):
        presets = raw
        quant: dict[str, PlainJsonValue] = {"presets": presets}
    else:
        try:
            quant = plain_json_object(normalize_json_object(raw, path="quant"))
        except ValueError as exc:
            raise ValueError("invalid_sim_quant_catalog") from exc
        if "presets" not in quant or not isinstance(quant["presets"], list):
            raise ValueError("invalid_sim_quant_catalog")
        presets = quant["presets"]
    if any(not isinstance(item, str) or not item.strip() for item in presets):
        raise ValueError("invalid_sim_quant_preset")
    return {**payload, "quant": quant}


@dataclass(frozen=True, slots=True)
class _ServiceCapacity:
    feasible: bool
    fits_hbm: bool
    deployment_mode: Mode

    @property
    def role_copies(self) -> int:
        from mindie_agent.contracts.ir.spine import Mode

        return 2 if self.deployment_mode is Mode.PD else 1


def _decode_service_capacity(payload: Mapping[str, PlainJsonValue]) -> _ServiceCapacity:
    from mindie_agent.contracts.ir.spine import Mode
    from mindie_agent.sim.schema.json_wire import normalize_json_object

    match normalize_json_object(payload):
        case {"feasible": bool() as feasible, "memory": {"fits_hbm": bool() as fits}, "deployment_mode": str() as role}:
            return _ServiceCapacity(feasible, fits, Mode(role))
    raise ValueError("invalid_service_capacity_document")


def _cli_executor(argv: Sequence[str], *, finish_parsing: Callable[[], None], standalone: bool) -> int:
    """Keep the concrete Sim command and result types inside the lazy integration."""
    from mindie_agent.sim.cli import _main
    if TYPE_CHECKING:
        from mindie_agent.sim.cli.commands import CliCommandOutput
    from mindie_agent.sim.cli.parser import CliAdmissionTier, OutputFormat, SimCliArgs, SimCommand

    def preflight(parsed: SimCliArgs) -> None:
        from .context import guard_resource_write

        finish_parsing()
        assert_dev_zero_ctx()
        for path in (parsed.out, parsed.agent_brief_out):
            if path is not None:
                guard_resource_write(path)
        if parsed.command == SimCommand.RECONCILE:
            from .reconciliation_bridge import install_reconciliation_runtime

            install_reconciliation_runtime()

    def execute_output(args: SimCliArgs) -> CliCommandOutput:
        from mindie_agent.contracts.ir.spine import Mode
        from mindie_agent.sim.cli.commands import CliCommandOutput, execute_command

        if TYPE_CHECKING:
            from mindie_agent.sim.agent import BoundProfilerCaseIngress
            from mindie_agent.sim.resolve import ResolvedStep

        def check_service_capacity(args: SimCliArgs, capacity: _ServiceCapacity) -> None:
            """Publish the solver witness only when the checkpoint alone excludes the whole fleet."""
            from mindie_agent.sim.cli.inputs import build_spec_and_receipt
            from mindie_agent.sim.prediction.capacity import Memory
            from mindie_agent.sim.resolve import resolve_scenario
            from mindie_agent.sim.resolve.deployment import resolve_deployment

            role = capacity.deployment_mode
            if (
                capacity.feasible or capacity.fits_hbm
                or args.from_script or args.overrides or not args.model or not args.hardware
                or args.prompt_tokens is None or args.output_tokens is None
                or (role is not Mode.PREFILL and args.output_tokens != 1 and args.tpot_slo_ms is None)
            ):
                return
            spec, _ = build_spec_and_receipt(args)
            scenario = resolve_scenario(spec)
            floor = Memory.fleet_weight_capacity(
                resolve_deployment(scenario).as_case(), allocated_dies=scenario.hardware.num_devices,
                role_copies=capacity.role_copies,
            )
            if floor is None or not floor.excludes_fleet:
                return
            result = solve_sim_deployment(
                args.model, sku=args.hardware, deployment_mode=role.value, stack=args.stack or DEFAULT_SERVING_STACK,
                num_devices=scenario.hardware.num_devices, ranks_per_node=args.ranks_per_node,
                topology_preset=args.topology_preset, prompt_tokens=args.prompt_tokens, output_tokens=args.output_tokens,
                tpot_slo_ms=args.tpot_slo_ms, ttft_slo_ms=args.ttft_slo_ms, max_sequences_per_dp=args.max_num_seqs,
                layers=args.layers, quant=args.quant, kv_cache_dtype=args.kv_cache_dtype,
                indexer_kv_dtype=args.indexer_kv_dtype, mode="simulation", granted_workers=1,
            )
            receipt = _decode_domain_receipt(result)
            if receipt is None or receipt.code != SimDomainError.HBM_OOM:
                raise ValueError("service_fleet_capacity_witness_mismatch")
            raise _SimDomainFailure(receipt)

        def bind_profiler_step(args: SimCliArgs, ingress: BoundProfilerCaseIngress) -> ResolvedStep:
            """Reject undeclared overrides before binding the typed replay step."""
            from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
            from mindie_agent.sim.agent import resolve_profiler_step

            allowed = {
                "command", "step", "from_script", "phase", "admission_tier", "output_format", "out",
                "stdout_only", "as_json", "schema", "kv_pool_num_blocks",
            }
            unexpected = [
                key for key, value in vars(args).items()
                if key not in allowed and value is not None and value != [] and not (key == "service" and value is False)
            ]
            if unexpected:
                raise ValueError("profiler_step_incompatible_options:" + ",".join(sorted(unexpected)))
            match args.admission_tier:
                case None | CliAdmissionTier.CERTIFIED:
                    mode = SimulationAdmissionMode.CERTIFIED_SHIPPING
                case CliAdmissionTier.STRUCTURAL:
                    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
                case _:
                    raise ValueError(f"profiler_step_invalid_admission_tier:{args.admission_tier}")
            case, request = ingress.case, ingress.request
            head = argv[:argv.index("--")] if "--" in argv else argv
            phase_explicit = any(token.partition("=")[0] == "--phase" for token in head)
            if phase_explicit and args.phase != request.phase:
                raise ValueError("profiler_step_phase_mismatch")
            return resolve_profiler_step(case, replace(request, admission_mode=mode))

        def predict_profiler_step(args: SimCliArgs, step: ResolvedStep) -> CliCommandOutput:
            from mindie_agent.sim.agent import predict_step_summary
            from mindie_agent.sim.cli.commands import _render_fmt
            from mindie_agent.sim.cli.render import render_step_prediction

            prediction = predict_step_summary(step, request=None, kv_pool_num_blocks=args.kv_pool_num_blocks)
            payload, rendered = render_step_prediction(prediction, fmt=_render_fmt(args))
            return CliCommandOutput(command="predict", payload=payload, rendered=rendered)

        def execute(typed: SimCliArgs) -> CliCommandOutput:
            if typed.command == SimCommand.PREDICT and typed.from_script and Path(typed.from_script).suffix.lower() == ".json":
                from mindie_agent.sim.agent import decode_profiler_ingress
                from mindie_agent.sim.cli.inputs import load_cli_json

                ingress = decode_profiler_ingress(load_cli_json(typed.from_script))
                if ingress.present:
                    return predict_profiler_step(typed, bind_profiler_step(typed, ingress.value))
            output = execute_command(typed)
            if typed.command == SimCommand.PREDICT and typed.service:
                check_service_capacity(typed, _decode_service_capacity(output.payload))
            if typed.command == SimCommand.CATALOG:
                from mindie_agent.sim.cli.render import format_json_document

                document = _catalog_document(output.payload)
                rendered = format_json_document(document) if typed.output_format == OutputFormat.JSON else output.rendered
                return replace(output, payload=document, rendered=rendered)
            return output

        if args.from_script == "-":
            from copy import copy
            from tempfile import TemporaryDirectory

            launch = _read_launch_stdin()
            with TemporaryDirectory(prefix="mindie-launch-input-") as directory:
                staged = copy(args)
                staged.from_script = str(_stage_launch_input(launch, Path(directory)))
                output = execute(staged)
        else:
            output = execute(args)
        receipt = _decode_domain_receipt(output.payload)
        if receipt is not None:
            if receipt.outcome is DomainOutcome.PARTIAL:
                # Keep the rendered document and the full payload together until --out is published.
                if output.exit_code != ExitCode.DOMAIN_GATE_3 or output.domain_error_code != receipt.code:
                    raise ValueError("inconsistent_sim_partial_receipt")
            else:
                raise _SimDomainFailure(receipt)
        return output

    return _main(argv, preflight=preflight, execute=execute_output, standalone=standalone)


def canonical_sim_weight_preset(recipe: str) -> str:
    """Resolve the same weight recipe aliases and presets used by Sim."""
    from mindie_agent.sim.spec.validation import canonical_weight_preset

    return canonical_weight_preset(recipe)


def sim_accel_status_readonly() -> dict[str, PlainJsonValue]:
    """Probe cached C11 _engine_accel readiness read-only without importing the full Sim engine."""
    from mindie_agent.sim.prediction.runtime import accel_build
    from mindie_agent.sim.schema.json_wire import plain_json_object

    return plain_json_object(accel_build.build_accel(check_only=True, read_only=True))


def ceiling_host_readiness(*, compile_accel: bool) -> dict[str, PlainJsonValue]:
    """Publish evidence from the native step completed by the Sim doctor."""
    from mindie_agent.sim.prediction.runtime.accel_tables import ABI_VERSION
    from mindie_agent.sim.runtime_advisor import doctor_report

    report = doctor_report(compile_accel=compile_accel)
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    if "runtime_environment" not in report:
        raise ValueError("doctor_runtime_environment_required")
    env = plain_json_object(normalize_json_object(report["runtime_environment"], path="runtime_environment"))
    if "native_step_verified" not in env or type(env["native_step_verified"]) is not bool:
        raise ValueError("doctor_native_step_verified_required")
    if env["native_step_verified"]:
        env.update(c11_accel_active=True, c11_abi_version=ABI_VERSION, native_steps=1)
    report["runtime_environment"] = env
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
    from tempfile import TemporaryDirectory

    launch = _read_launch_stdin()
    with TemporaryDirectory(prefix="mindie-launch-input-") as directory:
        path = _stage_launch_input(launch, Path(directory))
        if target.host == _TargetSelector.LOCAL_ONLY:
            return run_typed(_replace_placed_launch_option(request, index, str(path)), target, budget)
        return _run_remote_launch_input(request, target, budget, index, path, launch)


def _replace_placed_launch_option(request: IntegrationRequest, index: int, path: str) -> IntegrationRequest:
    prefix = "--from-script=" if request.argv[index] == "--from-script=-" else ""
    return replace(request, argv=(*request.argv[:index], prefix + path, *request.argv[index + 1:]))


def _run_remote_launch_input(
    request: IntegrationRequest, target: IntegrationTarget, budget: IntegrationBudget,
    index: int, path: Path, launch: NormalizedLaunchInput,
) -> IntegrationOutcome:
    import posixpath
    import shlex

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
            if (cleanup.is_error or cleanup.payload is None or "exit_code" not in cleanup.payload
                    or cleanup.payload["exit_code"] != ExitCode.OK):
                record_degraded("SIM_LAUNCH_INPUT_CLEANUP_FAILED", staged_path, component="integrations.sim")


_PLACED_SIM_SCHEMAS = {
    "explain": {"mindie-sim.explain/2"},
    "predict": {"mindie-sim.predict-step/2", "mindie-sim.predict-service/2"},
    "compare": {"mindie-sim.compare/2"},
    "reconcile": {"mindie-sim.reconcile/2", "mindie-profiler.reconciliation-report/3"},
    "sweep": {"mindie-sim.sweep/2"},
    "catalog": {_CatalogSchema.INDEX.value, _CatalogSchema.ENTRY.value},
    "calibrate": {"mindie-sim.calibrate-status/2", "mindie-sim.calibrate-bundle/2", "mindie-sim.calibrate-fit/2"},
    "ceiling": {"mindie-sim.ceiling/2"},
    "formula-score": {"mindie-sim.formula-score/1"},
}


def _valid_placed_sim_document(command: str, payload: Mapping[str, PlainJsonValue]) -> bool:
    if command not in _PLACED_SIM_SCHEMAS:
        return False
    if "is_error" in payload and payload["is_error"] is not False:
        return False
    from mindie_agent.sim.cli.parser import SimCommand

    if command == SimCommand.FORMULA_SCORE:
        from mindie_agent.contracts.ir.types import RooflineVerdict

        if "verdict" not in payload or not isinstance(payload["verdict"], str):
            return False
        if payload["verdict"] not in tuple(RooflineVerdict) or RooflineVerdict(payload["verdict"]).failed:
            return False
    if "status" in payload and (
        not isinstance(payload["status"], str) or not payload["status"] or payload["status"] in tuple(_WorkerFailure)
    ):
        return False
    if "outcome" in payload and payload["outcome"] != OutcomeState.SUCCEEDED:
        return False
    if "schema" in payload and "schema_version" in payload and payload["schema"] != payload["schema_version"]:
        return False
    key = "schema" if "schema" in payload else "schema_version"
    if key not in payload or not isinstance(schema := payload[key], str) or schema not in _PLACED_SIM_SCHEMAS[command]:
        return False
    if command == SimCommand.CATALOG:
        if _CatalogSchema(schema) is _CatalogSchema.INDEX:
            return any(section in payload for section in ("models", "hardware", "presets", "quant"))
        return "kind" in payload and ("name" in payload or "sku" in payload)
    return True


@dataclass(frozen=True, slots=True)
class _WorkerDocument:
    payload: dict[str, PlainJsonValue]
    envelope: dict[str, PlainJsonValue] | None
    failure: _DomainReceipt | None


def _decode_worker_document(command: str, result: IntegrationOutcome) -> _WorkerDocument | None:
    """Accept a success only if the transport, envelope and command payload all agree."""
    if result.exit_code not in (ExitCode.OK, ExitCode.DOMAIN_GATE_3):
        # A usage or runtime error has no command payload to normalize.
        return None
    raw = result.parsed_json
    if raw is None:
        return None
    envelope: dict[str, PlainJsonValue] | None = None
    document: dict[str, PlainJsonValue] = dict(raw)
    if "schema" in document and document["schema"] == "mindie.result/1":
        envelope = document
        if "exit_code" in envelope and (
            type(envelope["exit_code"]) is not int or envelope["exit_code"] != result.exit_code
        ):
            return None
        from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

        if "payload" not in envelope:
            return None
        inner = plain_json_object(normalize_json_object(envelope["payload"], path="payload"))
        if result.exit_code == ExitCode.DOMAIN_GATE_3:
            if (
                "error_code" not in envelope
                or ("outcome" in envelope and envelope["outcome"] != OutcomeState.FAILED)
                or ("is_error" in envelope and envelope["is_error"] is not True)
                or ("error_code" in inner and inner["error_code"] != envelope["error_code"])
            ):
                return None
            from mindie_agent.sim.cli.parser import SimCommand

            if command == SimCommand.FORMULA_SCORE:
                from mindie_agent.contracts.ir.types import RooflineVerdict

                match inner:
                    case {"schema": "mindie-sim.formula-score/1", "diagnosis": str() as reason,
                          "verdict": str() as value}:
                        try:
                            verdict = RooflineVerdict(value)
                        except ValueError as exc:
                            raise ValueError(f"invalid_formula_verdict:{value}") from exc
                        code = f"SIM_FORMULA_{verdict.value.upper()}"
                        if verdict.failed and envelope["error_code"] == code:
                            return _WorkerDocument(inner, envelope, _DomainReceipt(code, verdict, reason, None, inner))
                return None
            domain = _decode_domain_receipt({**inner, "error_code": envelope["error_code"]})
            return _WorkerDocument(inner, envelope, domain) if domain is not None else None
        if "outcome" in envelope and envelope["outcome"] != OutcomeState.SUCCEEDED:
            return None
        if "is_error" in envelope and envelope["is_error"] is not False:
            return None
        document = inner
    if result.outcome is not OutcomeState.SUCCEEDED or result.exit_code != ExitCode.OK:
        return None
    if not _valid_placed_sim_document(command, document):
        return None
    from mindie_agent.sim.cli.parser import SimCommand

    if command == SimCommand.CATALOG:
        document = _catalog_document(document)
        if envelope is not None:
            envelope = {**envelope, "payload": document}
    return _WorkerDocument(document, envelope, _decode_domain_receipt(document))


def _sim_worker_error(result: IntegrationOutcome) -> Exception:
    """Recover worker diagnostics only when the failure agrees with the transport."""
    from mindie_agent.core.result import rehydrate_worker_error

    code = result.exit_code
    if code == ExitCode.OK:
        code = ExitCode.UNCERTAIN if result.outcome is OutcomeState.UNKNOWN else ExitCode.RUNTIME_ERROR
    error: dict[str, int | str | None] = {
        "error_type": "MindieCoreError", "exit_code": code, "error_code": result.error_code,
    }
    if (result.outcome is OutcomeState.FAILED and result.parsed_json is not None
            and not result.error_code and not result.error_message):
        match result.parsed_json:
            case {
                "schema": "mindie.result/1", "outcome": "failed", "is_error": True, "exit_code": status,
                "error_code": str() as name, "message": str() as message,
            } as envelope if type(status) is int and status == result.exit_code != 0 and name and message:
                error.update(error_code=name, message=message)
                if isinstance(remediation := envelope.get("remediation"), str):
                    error["remediation"] = remediation
    return rehydrate_worker_error(
        error, default_message=result.error_message or result.stderr_tail or "Simulation failed",
        default_error_code="SIM_EXECUTION_FAILED",
    )


def _sim_worker_acceleration_env() -> tuple[tuple[str, str], ...]:
    """Propagate the caller's execution policy, leaving paths and toolchains on the worker."""
    import os

    from mindie_agent.sim.prediction.runtime.accel_sync import accel_disabled, resolve_mode

    env: list[tuple[str, str]] = []
    if "MINDIE_SIM_ACCEL" in os.environ or "MINDIE_SIM_ENGINE_BACKEND" in os.environ:
        env.append(("MINDIE_SIM_ACCEL", resolve_mode()))
    if accel_disabled():
        env.append(("MINDIE_SIM_DISABLE_ACCEL", "1"))
    for name in ("MINDIE_SIM_ACCEL_READ_ONLY", "MINDIE_SIM_NO_AUTO_BUILD"):
        if os.environ.get(name) == "1":
            env.append((name, "1"))
    if os.environ.get("MINDIE_SIM_ACCEL_EPOCH") == "0":
        env.append(("MINDIE_SIM_ACCEL_EPOCH", "0"))
    return tuple(env)


def run_placed_cli(argv: tuple[str, ...], host: str, *, force_local: bool, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import Deadline, SubmissionState
    from mindie_agent.core.result import ToolResult
    from mindie_agent.sim.cli.parser import SimCommand
    from mindie_agent.sim.cli.runner import _ACCEL_COMPUTE_COMMANDS

    from .api import IntegrationBudget, IntegrationRequest
    from .context import placement_target

    command, *options = argv
    heavy = command in {SimCommand.SWEEP, SimCommand.COMPARE, SimCommand.CEILING}
    tier: Literal["T0", "T1", "T2"] = (
        "T0" if (force_local and command == SimCommand.CATALOG) else ("T2" if heavy else "T1")
    )
    target = placement_target(host, force_local=force_local, tier=tier)
    if command in _ACCEL_COMPUTE_COMMANDS and target.host != _TargetSelector.LOCAL_ONLY:
        target = replace(target, env=_sim_worker_acceleration_env())
    try:
        result = _run_placed_sim(
            IntegrationRequest("sim", (command, "--json", *options), 8 if heavy else 1),
            target,
            IntegrationBudget(Deadline.from_timeout(280)),
        )
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, read_only=True)
    try:
        document = _decode_worker_document(command, result)
    except ValueError as exc:
        return emit_error_result(MindieCoreError(
            f"Invalid Sim {command} worker response: {exc}", error_code="SIM_RESULT_MISSING",
            exit_code=ExitCode.RUNTIME_ERROR, reportable=False,
        ), as_json=as_json)
    if document is not None and document.failure is not None:
        if as_json and document.envelope is not None and result.exit_code == ExitCode.DOMAIN_GATE_3:
            print(json.dumps(document.envelope, ensure_ascii=False, allow_nan=False))
            return result.exit_code
        if command == SimCommand.FORMULA_SCORE and not as_json:
            # Placed commands print the bare worker payload. A rejected kernel
            # still has complete, useful floor and efficiency measurements.
            print(json.dumps(document.payload, ensure_ascii=False, allow_nan=False))
            return int(ExitCode.DOMAIN_GATE_3)
        return _emit_sim_domain_failure(document.failure, as_json=as_json)
    if result.outcome is not OutcomeState.SUCCEEDED or result.exit_code != 0:
        return emit_error_result(_sim_worker_error(result), as_json=as_json)
    if document is not None:
        if as_json and document.envelope is not None:
            print(json.dumps(document.envelope, ensure_ascii=False, allow_nan=False))
            return 0
        if as_json:
            return emit_tool_result(
                ToolResult(
                    outcome=OutcomeState.SUCCEEDED,
                    op_id=generate_op_id(),
                    submission=SubmissionState.NOT_SENT,
                    payload=document.payload,
                ),
                as_json=True,
            )
        print(json.dumps(document.payload, ensure_ascii=False, allow_nan=False))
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
    from mindie_agent.contracts.ir.spine import Mode
    from mindie_agent.core.result import InputRepairHint

    try:
        return Mode(raw.strip().lower() if raw is not None else "").value, None
    except ValueError:
        choices = ", ".join(Mode)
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
    bundle_path_or_dict: Path | str | Mapping[str, _JsonInput],
    *,
    target_sku: str | None = None,
    allow_cross_sku_overlay: bool = False,
) -> dict[str, PlainJsonValue]:
    """Validate and load a sealed calibration bundle read-only via custody contracts."""
    from mindie_agent.sim.calibration import load_calibration_bundle

    assert_dev_zero_ctx()
    info = load_calibration_bundle(
        bundle_path_or_dict, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
    )
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    return plain_json_object(normalize_json_object({
        **info, "sku": info["bundle_sku"], "sku_id": info["bundle_sku"], "soc_arch": info["bundle_arch"],
    }))


def reconcile_sim_calibration_bundle(
    bundle_path_or_dict: Path | str | Mapping[str, _JsonInput],
    *,
    model_spec_or_id: str | Path | Mapping[str, _JsonInput] | None = None,
    sku: str | None = None,
    observed_subgraphs: Mapping[str, _JsonInput] | Sequence[Mapping[str, _JsonInput]] | None = None,
) -> dict[str, PlainJsonValue]:
    """Reconcile a calibration bundle against bundled primitives on CPU."""
    from mindie_agent.sim.agent import reconcile_calibration
    from mindie_agent.sim.calibration import load_calibration_bundle

    assert_dev_zero_ctx()
    bundle = load_calibration_bundle(bundle_path_or_dict, target_sku=sku)
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    if observed_subgraphs is None:
        observations: Sequence[Mapping[str, _JsonInput]] = ()
    elif isinstance(observed_subgraphs, Sequence):
        observations = tuple(plain_json_object(normalize_json_object(row)) for row in observed_subgraphs)
    else:
        observations = (plain_json_object(normalize_json_object(observed_subgraphs)),)
    result = reconcile_calibration(bundle, model=model_spec_or_id, observations=observations)
    return plain_json_object(normalize_json_object(result))


def export_sim_one_layer_probe_plan(
    model_spec_or_id: str | Path | Mapping[str, _JsonInput],
    *,
    sku: str,
    stack: str = DEFAULT_SERVING_STACK,
    batch_size: int = 1,
    input_len: int = 2048,
    output_len: int = 128,
) -> dict[str, PlainJsonValue]:
    """Export a timing-free one-layer structural probe plan via clean-sheet ``sim.agent``."""
    from mindie_agent.sim.agent import one_layer_probe_plan
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    assert_dev_zero_ctx()
    plan = one_layer_probe_plan(
        model_spec_or_id, sku=sku, stack=normalize_serving_stack_id(stack),
        batch_size=batch_size, input_len=input_len, output_len=output_len,
    )
    return plain_json_object(normalize_json_object(plan))


@lru_cache(maxsize=1)
def _cached_sim_hardware_skus() -> tuple[dict[str, PlainJsonValue], ...]:
    from mindie_agent.contracts.ascend_identity import (
        HARDWARE_TOPOLOGY_ALIASES,
        ascend_sku_aliases,
    )
    from mindie_agent.sim.agent import decode_calibrated_skus, decode_hardware_profile
    from mindie_agent.sim.backends.ascend import profiles, resolved_custom_sku_profiles
    from mindie_agent.sim.primitives import load_manifest

    calibrated_skus = decode_calibrated_skus(load_manifest())
    catalog = profiles()
    aliases: dict[str, dict[str, str]] = {}
    for sku_key in sorted(catalog):
        for alias in ascend_sku_aliases(sku_key):
            if alias not in HARDWARE_TOPOLOGY_ALIASES:
                aliases.setdefault(sku_key, {})[alias.lower()] = alias
    for alias, (target_sku, alias_preset) in sorted(HARDWARE_TOPOLOGY_ALIASES.items()):
        label = f"{alias} ({alias_preset})"
        aliases.setdefault(target_sku, {})[label.lower()] = label
    for alias, custom_prof in resolved_custom_sku_profiles().items():
        if alias.lower() != custom_prof.sku.lower():
            aliases.setdefault(custom_prof.sku, {}).setdefault(alias.lower(), alias)

    rows: list[dict[str, PlainJsonValue]] = []
    for sku, declaration in sorted(catalog.items()):
        profile = decode_hardware_profile(sku, declaration, calibrated=sku in calibrated_skus)
        env = profile.env
        arch = env.microarch.value
        mem_bytes = env.installed_hbm_bytes
        hbm_bw = profile.hbm_bytes_per_s
        sku_aliases: list[PlainJsonValue] = list(sorted(aliases[sku].values())) if sku in aliases else []
        matrix_peaks: dict[str, PlainJsonValue] = {dtype: rate for dtype, rate in env.cube_peaks_tflops}
        vector_peaks: dict[str, PlainJsonValue] = {dtype: rate for dtype, rate in env.vector_peaks_tflops}
        rows.append({
            "sku": sku,
            "architecture": env.soc_arch,
            "aliases": sku_aliases,
            "dies_per_package": profile.dies_per_package,
            "memory_bytes": mem_bytes,
            "memory_gib": round(mem_bytes / _BYTES_PER_GIB, 2),
            "hbm_gib": mem_bytes / _BYTES_PER_GIB,
            "hbm_bytes_per_s": hbm_bw,
            "hbm_bw_tbps": hbm_bw / 1e12,
            "compute_peaks": dict(profile.peaks),
            "matrix_peaks_tflops": matrix_peaks,
            "vector_peaks_tops": vector_peaks,
            "default_topology_preset": profile.preset.value if profile.preset.present else None,
            "num_nics": profile.num_nics,
            "aicpu_count": profile.aicpu_count,
            "aic_count": arch.aic_count,
            "aiv_count": arch.aiv_count,
            "l2_bytes": profile.l2_bytes,
            "l0_calibrated": profile.calibrated,
            "calibrated": profile.calibrated,
            "evidence_basis": profile.evidence_basis,
        })
    return tuple(rows)


def list_sim_hardware_skus() -> list[dict[str, PlainJsonValue]]:
    """Return read-only inventory of all canonical Ascend hardware SKUs."""
    assert_dev_zero_ctx()
    from copy import deepcopy

    return [deepcopy(row) for row in _cached_sim_hardware_skus()]


def resolve_advisor_machine(sku: str, *, topology_preset: str | None) -> AdvisorHardware:
    """Materialize the registered device and links without constructing a model or a capture."""
    from mindie_agent.sim.backends.ascend import normalize_ascend_machine
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.structure import WireFields

    from .api import AdvisorHardware

    assert_dev_zero_ctx()
    declaration: dict[str, JsonValue] = {"sku": sku, "backend": "ascend", "num_devices": 1}
    if topology_preset is not None:
        declaration["topology_preset"] = topology_preset
    machine = WireFields(normalize_ascend_machine(declaration), "machine")
    device = WireFields(machine.section("device"), "device")
    rates = WireFields(device.section("rates"), "rates")
    peaks = WireFields(device.section("compute_peaks"), "compute_peaks")
    buffers = WireFields(device.section("buffers"), "buffers")
    channels = WireFields(machine.section("transfer_channels"), "channels")

    def transfer_rate(channel: str) -> float:
        record = WireFields(channels.section(channel), channel)
        if "effective_uni_bw_gbps" not in record.data:
            raise ValueError(f"advisor_channel_bandwidth_invalid:{channel}")
        return record.number("effective_uni_bw_gbps") * 1e9

    if not peaks.data or not {"hbm", "vector"} <= rates.data.keys() or "l2" not in buffers.data:
        raise ValueError("advisor_device_rates_invalid")
    return AdvisorHardware(
        architecture=machine.text("architecture"),
        memory_bytes=device.integer("memory_bytes", minimum=1),
        hbm_bytes_per_s=rates.number("hbm"),
        vector_ops_per_s=rates.number("vector"),
        l2_bytes_per_die=buffers.integer("l2"),
        dies_per_package=machine.integer("dies_per_package", minimum=1),
        compute_peaks=MappingProxyType({key: peaks.number(key) for key in peaks.data}),
        intra_node_bytes_per_s=transfer_rate("d2d_intra_node"),
        inter_node_bytes_per_s=transfer_rate("d2d_inter_node"),
        physical_ranks_per_node=machine.integer("physical_ranks_per_node", minimum=1),
    )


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


@dataclass(frozen=True, slots=True)
class _CeilingProfile:
    payload: dict[str, PlainJsonValue]
    default_preset: str | None


def ceiling_hardware_facts(sku: str) -> dict[str, PlainJsonValue]:
    """Read the capacity and rates needed by a single ceiling target."""
    return _ceiling_profile(sku).payload


def _ceiling_profile(sku: str) -> _CeilingProfile:
    """Read the capacity and rates needed by a single ceiling target."""
    from mindie_agent.sim.agent import decode_hardware_profile
    from mindie_agent.sim.backends.ascend import profile

    declaration = profile(sku)
    if not declaration.present:
        raise ValueError(f"Unknown registered ceiling SKU {sku!r}")
    facts = decode_hardware_profile(sku, declaration.value)
    preset = facts.preset.value if facts.preset.present else None
    return _CeilingProfile({
        "sku": sku,
        "architecture": facts.env.soc_arch,
        "default_topology_preset": preset,
        "memory_bytes": facts.env.installed_hbm_bytes,
        "memory_gib": facts.env.installed_hbm_bytes / _BYTES_PER_GIB,
        "hbm_bytes_per_s": facts.hbm_bytes_per_s,
        "compute_peaks": dict(facts.peaks),
    }, preset)


@dataclass(frozen=True, slots=True)
class _CatalogIdentity:
    key: str
    aliases: tuple[str, ...]

    def to_wire(self) -> dict[str, str | tuple[str, ...]]:
        return {"key": self.key, "name": self.key, "aliases": self.aliases}


@lru_cache(maxsize=1)
def _cached_sim_catalog_model_identities() -> tuple[_CatalogIdentity, ...]:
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
    return tuple(
        _CatalogIdentity(key, tuple(sorted(alias_map[key])) if key in alias_map else ())
        for key in {**CATALOG, **ARCHITECTURE_PRESET_CATALOG, **CHECKPOINT_MODELS}
    )


def list_sim_catalog_model_identities() -> list[dict[str, str | tuple[str, ...]]]:
    """Return lightweight catalog keys/aliases without heavy per-model tensor accounting."""
    assert_dev_zero_ctx()
    return [row.to_wire() for row in _cached_sim_catalog_model_identities()]


def list_sim_catalog_models() -> list[dict[str, str | tuple[str, ...]]]:
    """Return read-only inventory of all registered model catalog entries."""
    assert_dev_zero_ctx()
    return list_sim_catalog_model_identities()


def render_sim_launch_config(
    plan_or_solution: Mapping[str, _JsonInput],
    *,
    stack: str = DEFAULT_SERVING_STACK,
    runtime_binding: Mapping[str, _JsonInput] | None = None,
) -> dict[str, PlainJsonValue]:
    """Render stack launch arguments and environment variables from a solved plan."""
    from .sim_launch import render_winner

    assert_dev_zero_ctx()
    return render_winner(plan_or_solution, stack=normalize_serving_stack_id(stack), runtime=runtime_binding if runtime_binding is not None else {})


def analyze_sim_efficiency_4d(
    case_or_spec: _BoundCase | _Scenario | _CheckpointInput,
    *,
    sku: str | None = None,
    calibration_bundle: Path | str | Mapping[str, _JsonInput] | None = None,
    allow_cross_sku_overlay: bool = False,
    phase: Phase = "decode",
    scope: Literal["model", "body"] = "model",
    tokens: int | None = None,
    context: int | None = None,
    sequences: int | tuple[int, ...] | None = None,
    admission_mode: str | None = None,
    **kwargs: _JsonInput | _PrimitiveTable,
) -> dict[str, PlainJsonValue]:
    """Resolve declarations once. Already bound cases retain their model, hardware and runtime."""
    from typing import get_args

    from mindie_agent.contracts.ir.spine import Phase as TextPhase
    from mindie_agent.contracts.ir.types import Phase
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.agent import (
        decode_efficiency_target,
        decode_simulation_options,
        evaluate_efficiency,
        predict_step_summary,
        summarize_prediction,
    )
    from mindie_agent.sim.calibration import load_bound_primitives, load_calibration_bundle
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import StepRequest
    from mindie_agent.sim.spec import DecodeRequest, PrefillRequest, SimulationSpec
    from mindie_agent.sim.spec.overrides import resolve_or

    assert_dev_zero_ctx()
    if phase not in get_args(Phase) or scope not in tuple(_EfficiencyScope):
        raise ValueError(f"invalid_efficiency_phase_or_scope:{phase}:{scope}")
    if tokens is not None and (type(tokens) is not int or tokens < 1):
        raise ValueError("invalid_efficiency_tokens")
    if context is not None and (type(context) is not int or context < 0):
        raise ValueError("invalid_efficiency_context")
    if sequences is not None:
        counts = sequences if isinstance(sequences, tuple) else (sequences,)
        if not counts or any(type(n) is not int or n < 0 for n in counts) or sum(counts) == 0:
            raise ValueError("invalid_efficiency_sequences")
    table = kwargs.pop("primitive_table", None)
    if table is not None and not isinstance(table, PrimitiveTable):
        raise TypeError("invalid_efficiency_primitive_table")
    if table is not None and calibration_bundle is not None:
        raise ValueError("conflicting_primitive_sources")

    options = decode_simulation_options(kwargs)
    if options.batch.present and sequences is not None and options.batch.value != sequences:
        raise ValueError("conflicting_efficiency_sequences")
    if options.batch.present:
        sequences = options.batch.value
    target = decode_efficiency_target(case_or_spec, sku, options)

    if isinstance(target, SimulationSpec) and (
        table is not None or calibration_bundle is not None or admission_mode is not None
        or scope != _EfficiencyScope.MODEL.value or isinstance(sequences, tuple) or phase not in tuple(TextPhase)
        or (phase == TextPhase.DECODE.value and tokens not in (1, None))
    ):
        target = resolve_deployment(resolve_scenario(target)).as_case()
    if isinstance(target, Case):
        if sku is not None and sku != target.machine.sku:
            identity = resolve_ceiling_hardware(sku)
            if identity is None or identity[0] != target.machine.sku:
                raise ValueError("bound_case_hardware_sku_mismatch")
        if calibration_bundle is not None:
            table = load_bound_primitives(load_calibration_bundle(
                calibration_bundle, target_sku=target.machine.sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
            ))
        declared = target.runtime.admission.stage_e_admission_mode
        mode = admission_mode if admission_mode is not None else (
            SimulationAdmissionMode(declared) if declared else SimulationAdmissionMode.CERTIFIED_SHIPPING
        )
        request = StepRequest(
            phase, tokens=1 if tokens is None else tokens, context=0 if context is None else context,
            sequences=1 if sequences is None else sequences, scope=scope, admission_mode=SimulationAdmissionMode(mode),
        )
        return plain_json_object(normalize_json_object(evaluate_efficiency(target, request, table)))

    bs = 1 if sequences is None else sequences
    ctx = resolve_or(options.workload.prompt_tokens, 128) if context is None else context
    if type(bs) is not int or bs <= 0:
        raise ValueError("invalid_efficiency_sequences")
    req = (
        PrefillRequest(bs=bs, prompt_len=ctx if tokens is None else tokens)
        if phase == TextPhase.PREFILL.value else DecodeRequest(bs=bs, ctx=ctx)
    )
    pred = predict_step_summary(target, request=req, kv_pool_num_blocks=None)
    rep = summarize_prediction(pred)
    shares: dict[str, PlainJsonValue] = {bn.value: share for bn, _, share in rep.top_bottlenecks}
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
    model_spec_or_id: str | Path | Mapping[str, _JsonInput],
    *,
    skus: Sequence[str],
    deployment_mode: str = "colocated",
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: Path | str | Mapping[str, _JsonInput] | None = None,
    allow_cross_sku_overlay: bool = False,
    **kwargs: _JsonInput,
) -> dict[str, PlainJsonValue]:
    """Compare one model across multiple Ascend SKUs via clean-sheet ``sim.agent``."""
    from mindie_agent.sim.agent import (
        decode_simulation_options,
        decode_simulation_spec,
        predict_service_summary,
    )

    assert_dev_zero_ctx()
    mode = _require_valid_deployment_mode(deployment_mode, command_name="compare")
    if isinstance(skus, str) or not skus or any(not isinstance(sku, str) or not sku.strip() for sku in skus):
        raise ValueError("nonempty_sku_sequence_required")
    rows: list[PlainJsonValue] = []
    template = decode_simulation_spec(model_spec_or_id, skus[0], decode_simulation_options(kwargs))
    for target_sku in skus:
        if calibration_bundle is not None:
            load_sim_calibration_bundle(
                calibration_bundle, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
            )
        spec = template.with_hardware(sku=target_sku).with_env(stack=normalize_serving_stack_id(stack))
        svc = predict_service_summary(spec, kv_pool_num_blocks=None)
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


def _honest_solve_provenance(solve_out: Mapping[str, _JsonInput]) -> str:
    from mindie_agent.sim.schema.json_wire import normalize_json_object

    match normalize_json_object(solve_out):
        case {"provenance": _Provenance.BASELINE as value, "calibration_overlay": {"applied": False}}:
            return value
        case {"provenance": _Provenance.BASELINE as value} if "calibration_overlay" not in solve_out:
            return value
        case {
            "provenance": _Provenance.CALIBRATED as value,
            "calibration_overlay": {"applied": True, "cross_sku_overlay": False},
        }:
            return value
        case {
            "provenance": _Provenance.CROSS_SKU as value,
            "calibration_overlay": {"applied": True, "cross_sku_overlay": True},
        }:
            return value
    raise MindieCoreError(
        "Simulation solver provenance is missing or conflicts with its calibration overlay",
        error_code="SIM_SOLVE_PROVENANCE_INVALID",
        exit_code=ExitCode.RUNTIME_ERROR,
    )


@dataclass(frozen=True, slots=True)
class _SolverReport:
    feasible: bool
    efficiency: dict[str, PlainJsonValue] | None
    winner: dict[str, PlainJsonValue] | None
    roof: dict[str, PlainJsonValue] | None


def _decode_solver_report(document: dict[str, PlainJsonValue]) -> _SolverReport:
    def section(name: str) -> dict[str, PlainJsonValue] | None:
        if name not in document or document[name] is None:
            return None
        from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

        try:
            return plain_json_object(normalize_json_object(document[name], path=name))
        except ValueError as exc:
            raise ValueError(f"invalid_solve_section:{name}") from exc

    if "feasible" not in document or type(feasible := document["feasible"]) is not bool:
        raise ValueError("invalid_solve_feasibility")
    efficiency = section("efficiency_4d")
    winner = section("recommended_deployment")
    roof = section("bottleneck_roofline")
    if efficiency is not None:
        if "geometry" not in efficiency or "dominant_bottleneck" not in efficiency:
            raise ValueError("invalid_solve_efficiency_report")
        if roof is not None and "geometry" not in roof:
            raise ValueError("invalid_solve_roofline")
    return _SolverReport(feasible, efficiency, winner, roof)


@dataclass(frozen=True, slots=True)
class _SolvedDeployment:
    document: dict[str, PlainJsonValue]
    provenance: str
    hardware: dict[str, PlainJsonValue]
    overlay: dict[str, PlainJsonValue] | None
    launch: dict[str, PlainJsonValue] | None
    efficiency: dict[str, PlainJsonValue] | None


def solve_sim_deployment(
    model: str | Path | Mapping[str, _JsonInput], **options: _SolveInput,
) -> dict[str, PlainJsonValue]:
    """Solve the declared deployment through the shared sweep and replay its winner."""
    return _solve(model, **options).document


def _solve(model: _ModelInput, **options: _SolveInput) -> _SolvedDeployment:
    from mindie_agent.sim.agent import decode_deployment_request, project_efficiency
    from mindie_agent.sim.calibration import (
        calibrated_solver_hardware,
        load_bound_primitives,
        load_calibration_bundle,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.json_wire import (
        JsonTree,
        normalize_json_object,
        plain_json_object,
        plain_json_value,
    )
    from mindie_agent.sim.schema.runtime_contracts import Case
    from mindie_agent.sim.schema.step import CaseInput, Scope
    from mindie_agent.sim.solve import solve_deployment

    def _argument(value: Slot[_T]) -> _T | None:
        """Convert optional domain fields to the public solver's nullable keyword contract."""
        return value.value if value.present else None

    def analyze_winner(
        case: CaseInput, /, *, primitive_table: PrimitiveTable | None, phase: Phase, scope: Scope,
        tokens: int, context: int, sequences: int | tuple[int, ...],
    ) -> dict[str, PlainJsonValue]:
        from mindie_agent.sim.prediction.structure import parse_case

        return analyze_sim_efficiency_4d(
            case if isinstance(case, Case) else parse_case(case), primitive_table=primitive_table,
            phase=phase, scope=scope, tokens=tokens, context=context, sequences=sequences,
        )

    assert_dev_zero_ctx()
    req = decode_deployment_request(model, options, default_stack=DEFAULT_SERVING_STACK)
    identity = resolve_ceiling_hardware(req.sku)
    if identity is None:
        raise ValueError(f"Unknown registered deployment SKU {req.sku!r}")
    sku, preset = identity
    facts = _ceiling_profile(sku)
    if req.topology_preset.present:
        preset = req.topology_preset.value
    elif preset is None:
        preset = facts.default_preset
    mode = _require_valid_deployment_mode(req.deployment_mode, command_name="solve")
    stack = normalize_serving_stack_id(req.stack)
    hardware: str | Mapping[str, JsonTree] = sku
    provenance = "sim-builtin-baseline"
    overlay: dict[str, PlainJsonValue] | None = None
    transfer = _argument(req.kv_transfer_bw_gbps)
    primitives = _argument(req.primitive_table)
    if req.calibration_bundle.present:
        info = load_calibration_bundle(
            req.calibration_bundle.value, target_sku=sku, allow_cross_sku_overlay=req.allow_cross_sku_overlay,
        )
        machine, bandwidth, applied_keys, warnings = calibrated_solver_hardware(
            sku, info, deployment_mode=mode, caller_kv_bw_gbps=transfer,
        )
        if machine is not None:
            hardware = machine
        if bandwidth is not None:
            transfer = bandwidth
        table = load_bound_primitives(info)
        if table is not None:
            primitives = table
        applied = machine is not None or table is not None
        if applied:
            provenance = info["provenance"]
        overlay = plain_json_object(normalize_json_object({
            "applied": applied,
            "reason": None if applied else "no_applicable_overlay_parameters",
            "applied_overrides": applied_keys,
            "bundle_path": info["bundle_path"],
            "bundle_sha256": info["bundle_sha256"],
            "stack_fingerprint": info["stack_fingerprint"],
            "covered_families": info["covered_families"],
            "baseline_fallback_families": info["baseline_fallback_families"],
            "cross_sku_overlay": info["cross_sku_overlay"],
            "warnings": [*info["warnings"], *warnings],
        }))

    efficiency = req.efficiency_options
    solution = solve_deployment(
        req.model if isinstance(req.model, str) else req.model.to_dict(), hardware,
        deployment_mode=mode, runtime_stack=stack, topology_preset=preset,
        admission_mode=req.admission_mode, mode=req.mode, primitive_table=primitives,
        kv_transfer_bw_gbps=transfer,
        pinned_parallel=dict(req.pinned_parallel.value.entries) if req.pinned_parallel.present else None,
        pinned_prefill_parallel=(
            dict(req.pinned_prefill_parallel.value.entries) if req.pinned_prefill_parallel.present else None
        ),
        pinned_decode_parallel=(
            dict(req.pinned_decode_parallel.value.entries) if req.pinned_decode_parallel.present else None
        ),
        efficiency_options=efficiency.value.to_wire() if efficiency.present else None,
        efficiency_analyzer=analyze_winner if efficiency.present else None,
        winner_efficiency_projector=project_efficiency if efficiency.present else None,
        num_devices=_argument(req.num_devices),
        prompt_tokens=_argument(req.prompt_tokens),
        output_tokens=_argument(req.output_tokens),
        tpot_slo_ms=_argument(req.tpot_slo_ms),
        ttft_slo_ms=_argument(req.ttft_slo_ms),
        itl_slo_ms=_argument(req.itl_slo_ms),
        mtp_tokens=_argument(req.mtp_tokens),
        mtp_accept=_argument(req.mtp_accept),
        kv_pooling=_argument(req.kv_pooling),
        quant=_argument(req.quant),
        kv_cache_dtype=_argument(req.kv_cache_dtype),
        indexer_kv_dtype=_argument(req.indexer_kv_dtype),
        ranks_per_node=_argument(req.ranks_per_node),
        layers=_argument(req.layers),
        max_sequences_per_dp=_argument(req.max_sequences_per_dp),
        ablate_prs=req.ablate_prs,
        pool_dram_ratio=_argument(req.pool_dram_ratio),
        pool_ssd_ratio=req.pool_ssd_ratio,
        pool_prefix_hit_ratio=req.pool_prefix_hit_ratio,
        ddr_bw_gbps=_argument(req.ddr_bw_gbps),
        ssd_bw_gbps=_argument(req.ssd_bw_gbps),
        kv_transfer_bytes_per_s=_argument(req.kv_transfer_bytes_per_s),
        max_concurrency=_argument(req.max_concurrency),
        arrival_rps=_argument(req.arrival_rps),
        first_token_boundary=req.first_token_boundary,
        budget_s=_argument(req.budget_s),
        deadline_monotonic=_argument(req.deadline_monotonic),
        raw_eager=req.raw_eager,
        optimizations=req.optimizations,
        exclude_optimizations=req.exclude_optimizations,
        compare_track=_argument(req.compare_track),
        target_track=_argument(req.target_track),
        allow_unbound_formula=_argument(req.allow_unbound_formula),
        granted_workers=_argument(req.granted_workers),
        jobs=_argument(req.jobs),
        budget_controller=_argument(req.budget_controller),
        launch_runtime_binding=_argument(req.launch_runtime_binding),
    )
    out = plain_json_object(normalize_json_object(solution))
    report = _decode_solver_report(out)
    normalized = {**facts.payload, "topology_preset": preset}
    out.update({
        "schema": "mindie-sim.deployment-solution/2", "provenance": provenance,
        "dev_zero_ctx_verified": True, "normalized_hardware": normalized,
    })
    if overlay is not None:
        out["calibration_overlay"] = overlay
    if report.efficiency is not None:
        report.efficiency["provenance"] = provenance
        out["efficiency_4d"] = report.efficiency
        if (
            report.winner is not None and report.roof is not None
            and report.efficiency["geometry"] == report.roof["geometry"]
        ):
            report.winner["dominant_bottleneck"] = report.efficiency["dominant_bottleneck"]
            out["recommended_deployment"] = report.winner
    launch = None
    if req.render_launch and report.feasible:
        launch_options: dict[str, PlainJsonValue] = {}
        if req.quant.present:
            launch_options["quant"] = plain_json_value(req.quant.value)
        if req.kv_cache_dtype.present:
            launch_options["kv_cache_dtype"] = req.kv_cache_dtype.value
        out["launch_options"] = launch_options
        launch = render_sim_launch_config(
            out, stack=stack, runtime_binding=(
                plain_json_object(req.launch_runtime_binding.value) if req.launch_runtime_binding.present else None
            ),
        )
        out["launch_config"] = launch
    return _SolvedDeployment(out, _honest_solve_provenance(out), normalized, overlay, launch, report.efficiency)


def rank_sim_advisor_strategies(
    model_spec_or_id: str | Path | Mapping[str, _JsonInput],
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: Path | str | Mapping[str, _JsonInput] | None = None,
    allow_cross_sku_overlay: bool = False,
    stack_representable_only: bool = True,
    render_launch: bool = True,
    runtime_binding: Mapping[str, _JsonInput] | None = None,
    **kwargs: _SolveInput,
) -> dict[str, PlainJsonValue]:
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
    solved = _solve(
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
    return {
        "schema": "mindie-bridge.advisor-strategies/1",
        "deployment_mode": mode,
        "stack": norm_stack,
        "stack_representable_only": stack_representable_only,
        "provenance": solved.provenance,
        "dev_zero_ctx_verified": True,
        "normalized_hardware": solved.hardware,
        "calibration_overlay": solved.overlay,
        "solve": solved.document,
        "launch_config": solved.launch,
    }


def formulate_sim_rsi_targets(
    case_or_spec: _ModelInput | _Scenario,
    *,
    sku: str | None = None,
    observed_profile: Mapping[str, _JsonInput] | None = None,
    advisor_report: Mapping[str, _JsonInput] | None = None,
    launch_script: str | Path | None = None,
    candidate_knobs: Sequence[str] | None = None,
    **kwargs: _JsonInput,
) -> dict[str, PlainJsonValue]:
    """Emit ranked RSI optimization targets via clean-sheet ``sim.spec`` + ``sim.agent``."""
    from mindie_agent.sim.agent import (
        decode_simulation_options,
        decode_simulation_spec,
        predict_step_summary,
        summarize_prediction,
    )
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object
    from mindie_agent.sim.spec import SimulationSpec, from_launch

    assert_dev_zero_ctx()
    del observed_profile, advisor_report
    if launch_script is not None:
        text = Path(launch_script).read_text(encoding="utf-8") if isinstance(launch_script, Path) or Path(str(launch_script)).is_file() else str(launch_script)
        spec, _ = from_launch(text, admission_tier="structural_probe")
    else:
        declaration = (
            case_or_spec if isinstance(case_or_spec, (str, Path, SimulationSpec))
            else plain_json_object(normalize_json_object(case_or_spec))
        )
        spec = decode_simulation_spec(declaration, sku, decode_simulation_options(kwargs))
    pred = predict_step_summary(spec, request=None, kv_pool_num_blocks=None)
    rep = summarize_prediction(pred)
    if isinstance(candidate_knobs, str):
        raise ValueError("candidate_knobs_must_be_a_sequence")
    knobs = list(candidate_knobs) if candidate_knobs is not None else ["opt.graph_capture", "opt.quant", "opt.fused_mc2", "parallel.tp"]
    return {
        "schema": "mindie-sim.rsi-targets/2",
        "dominant_bottleneck": pred.dominant_bottleneck.value,
        "baseline_span_ms": round(pred.span_ms, 6),
        "spec_digest": pred.spec_digest,
        "targets": [{"knob": knob, "priority": idx + 1, "bottleneck": pred.dominant_bottleneck.value} for idx, knob in enumerate(knobs)],
        "summary_text": rep.summary_text,
    }


def reconcile_sim_service_observation(
    predicted: Mapping[str, _JsonInput],
    observed: Mapping[str, _JsonInput],
    *,
    profiler_summary: Mapping[str, _JsonInput] | None = None,
    tolerance_pct: float = 15.0,
) -> dict[str, PlainJsonValue]:
    """Compare predicted vs observed serving KPIs and classify closed-loop next action."""
    assert_dev_zero_ctx()
    from math import isfinite

    from mindie_agent.sim.agent import decode_service_metrics

    del profiler_summary
    if type(tolerance_pct) not in (int, float) or not isfinite(tolerance_pct) or tolerance_pct < 0:
        raise ValueError("invalid_service_tolerance_pct")
    predicted_values = decode_service_metrics(predicted, "predicted")
    observed_values = decode_service_metrics(observed, "observed")
    deltas: dict[str, float] = {}
    for metric, estimate, reference in (
        ("ttft_ms", predicted_values.ttft_ms, observed_values.ttft_ms),
        ("tpot_ms", predicted_values.tpot_ms, observed_values.tpot_ms),
        ("throughput_tokens_per_s", predicted_values.throughput_tokens_per_s, observed_values.throughput_tokens_per_s),
    ):
        if estimate.present and reference.present:
            if reference.value == 0:
                raise ValueError(f"service_ape_requires_nonzero_observation:{metric}")
            deltas[metric] = round(abs(estimate.value - reference.value) * 100.0 / reference.value, 3)
    if not deltas:
        raise ValueError("no_comparable_service_metrics")
    max_ape = max(deltas.values())
    within = max_ape <= tolerance_pct
    return {
        "schema": "mindie-sim.service-reconcile/2",
        "within_tolerance": within,
        "tolerance_pct": tolerance_pct,
        "max_ape_pct": max_ape,
        "metric_ape_pct": dict(deltas),
        "next_action": "accept_model" if within else "recalibrate_or_diff_trace",
    }


def load_catalog_config(model: str) -> CatalogModelConfig | None:
    import atexit
    from tempfile import TemporaryDirectory

    from mindie_agent.core.platform import resolve_cache_home
    from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
    from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG, CONFIG_DIR

    from .api import CatalogModelConfig

    assert_dev_zero_ctx()
    token = _compact_model_name(model.rstrip("/").rsplit("/", 1)[-1])
    for row in _cached_sim_catalog_model_identities():
        key = row.key
        if token not in {_compact_model_name(name) for name in (key, *row.aliases)}:
            continue
        if key in CHECKPOINT_MODELS:
            cache_home = resolve_cache_home().resolve()
            cache_key = (cache_home, key)
            with _CHECKPOINT_CONFIG_LOCK:
                if cache_key in _CHECKPOINT_CONFIGS and _CHECKPOINT_CONFIGS[cache_key].path.is_file():
                    return _CHECKPOINT_CONFIGS[cache_key]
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


def advisor_roofline_inputs(
    model: _CheckpointInput, quant: str | None,
) -> tuple[int, int, float]:
    """Read total and active body parameters and resident bytes from one bound model."""
    from mindie_agent.sim.agent import inspect_checkpoint
    from mindie_agent.sim.catalog.weights import active_body_parameter_count as count_active
    from mindie_agent.sim.schema.json_wire import wire_integer, wire_number
    from mindie_agent.sim.schema.model import ModelSpec

    assert_dev_zero_ctx()
    if not isinstance(model, (ModelSpec, str, Path)):
        from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

        try:
            model = plain_json_object(normalize_json_object(model))
        except ValueError as exc:
            raise TypeError(f"unsupported_checkpoint_input:{type(model).__name__}") from exc
    resolved = inspect_checkpoint(model, quant)
    facts = dict(resolved.catalog_facts)
    total = wire_integer(facts["parameter_count_body"], "advisor_body_parameters_invalid")
    resident = wire_number(facts["resident_weight_bytes_body"], "advisor_resident_weight_bytes_invalid")
    return total, count_active(resolved, total), resident


def project_advisor_model(
    model: _CheckpointInput, *, quant: str | None = None, **parallel: int,
) -> dict[str, PlainJsonValue]:
    """Project only the model and sharding declaration needed for checkpoint inspection."""
    from mindie_agent.sim.agent import inspect_checkpoint
    from mindie_agent.sim.prediction.structure import decode_parallel
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object
    from mindie_agent.sim.schema.model import ModelSpec

    assert_dev_zero_ctx()
    if not isinstance(model, (ModelSpec, str, Path)):
        from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

        try:
            model = plain_json_object(normalize_json_object(model))
        except ValueError as exc:
            raise TypeError(f"unsupported_checkpoint_input:{type(model).__name__}") from exc
    axes = decode_parallel(normalize_json_object(parallel))
    resolved = inspect_checkpoint(model, quant)
    return {
        "model": plain_json_object(resolved.to_dict()),
        "runtime": {"parallel": plain_json_object(axes.to_dict())},
    }


def evaluate_ceiling_step(
    case: Mapping[str, _JsonInput], *, sku: str, phase: str, tokens: int, context: int, sequences: int,
    calibration_bundle: Path | str | Mapping[str, _JsonInput] | None = None,
    allow_cross_sku_overlay: bool = False,
) -> _EvaluatedOrigin:
    """Evaluate a ceiling step via clean-sheet ``sim.resolve`` + ``sim.frontend``."""
    from mindie_agent.contracts.ir.spine import Phase as TextPhase
    from mindie_agent.sim.agent import decode_simulation_options, decode_simulation_spec
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import DecodeRequest, PrefillRequest

    assert_dev_zero_ctx()
    if calibration_bundle is not None:
        load_sim_calibration_bundle(
            calibration_bundle, target_sku=sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
        )
    spec = decode_simulation_spec(case, sku, decode_simulation_options({}))
    scenario = resolve_scenario(spec)
    if phase not in tuple(TextPhase):
        raise ValueError(f"invalid_ceiling_phase:{phase}")
    if type(tokens) is not int or tokens <= 0 or type(context) is not int or context < 0:
        raise ValueError("invalid_ceiling_step_geometry")
    req = (
        PrefillRequest(bs=sequences, prompt_len=tokens + context, prefix_len=context)
        if phase == TextPhase.PREFILL else DecodeRequest(bs=sequences, ctx=context)
    )
    compiled = admit_and_compile_step(resolve_step(scenario, req), evaluate=True)
    return compiled.evaluated_origin.value


def bind_profiler_abi_occurrence(row: Mapping[str, _JsonInput], *, soc_arch: str, cann_version: str) -> dict[str, PlainJsonValue]:
    """Pair Profiler's captured signature with Sim's release qualification."""
    from mindie_agent.profiler.abi.op_abi_binding import bind_resolved_occurrence, operator_name
    from mindie_agent.profiler.abi.op_api_registry import catalog_operator

    from .abi_catalog import resolve_abi_eligibility

    name = operator_name(row)
    match row:
        case {"abi_id": str() as identifier} if identifier.strip():
            abi: str | None = identifier
        case {"abi_id": None}:
            abi = None
        case {"abi_id": _}:
            raise ValueError("invalid_occurrence_abi_id")
        case _:
            abi = None
    match = catalog_operator(name, cann_version=cann_version, abi_id=abi)
    eligibility = resolve_abi_eligibility(match["name"] if match is not None else name, soc_arch, cann_version)
    return bind_resolved_occurrence(row, match, cann_version=cann_version, eligibility=eligibility)


@overload
def stage_primitive_fit(
    captures: Sequence[Mapping[str, _JsonInput]], output: Path, *, campaign_id: str,
) -> CalibrationBundleCustody: ...


@overload
def stage_primitive_fit(
    captures: Sequence[Mapping[str, _JsonInput]], output: None, *, campaign_id: str,
) -> None: ...


def stage_primitive_fit(
    captures: Sequence[Mapping[str, _JsonInput]], output: Path | None, *, campaign_id: str,
) -> CalibrationBundleCustody | None:
    """Validate primitive captures and seal their fit when given a destination."""
    from mindie_agent.sim.calibration.primitive_fitter import (
        decode_fit_capture,
        fit_primitives,
        seal_calibration_bundle,
    )
    from mindie_agent.sim.schema.json_wire import normalize_json_object

    assert_dev_zero_ctx()
    fit = fit_primitives(
        tuple(decode_fit_capture(normalize_json_object(capture)) for capture in captures), campaign_id=campaign_id,
    )
    return seal_calibration_bundle(fit, output) if output is not None else None


def run_sim_model_ceiling(
    model_spec_or_id: str | Path | Mapping[str, _JsonInput],
    *,
    sku: str,
    deployment_mode: str = "colocated",
    stack: str = DEFAULT_SERVING_STACK,
    calibration_bundle: Path | str | Mapping[str, _JsonInput] | None = None,
    allow_cross_sku_overlay: bool = False,
    include_efficiency_4d: bool = True,
    efficiency_kwargs: Mapping[str, _JsonInput] | None = None,
    **kwargs: _SolveInput,
) -> dict[str, PlainJsonValue]:
    """Run the deployment ceiling through the clean-sheet solver."""
    from mindie_agent.contracts.ir.spine import Mode
    from mindie_agent.contracts.ir.spine import Phase as TextPhase

    mode = _require_valid_deployment_mode(deployment_mode, command_name="solve")
    if type(include_efficiency_4d) is not bool:
        raise ValueError("invalid_include_efficiency_4d")
    if "efficiency_options" in kwargs or (efficiency_kwargs is not None and not include_efficiency_4d):
        raise ValueError("conflicting_ceiling_efficiency_options")
    from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object

    try:
        eff_kw = plain_json_object(normalize_json_object(efficiency_kwargs)) if efficiency_kwargs is not None else {}
    except ValueError as exc:
        raise ValueError("invalid_efficiency_kwargs") from exc
    eff_phase = eff_kw.setdefault("phase", TextPhase.PREFILL.value if mode == Mode.PREFILL.value else TextPhase.DECODE.value)
    if include_efficiency_4d and (
        eff_phase not in tuple(TextPhase)
        or (mode == Mode.PREFILL.value and eff_phase != TextPhase.PREFILL)
        or (mode == Mode.DECODE.value and eff_phase != TextPhase.DECODE)
        or bool(eff_kw.keys() - {"phase", "tokens", "context", "sequences", "scope"})
    ):
        raise PreconditionError(
            "SIM_CEILING_PHASE_PLAN_CONFLICT",
            f"Invalid efficiency phase or overrides for {mode}",
            "Request a phase provided by the deployment and specify only efficiency workload inputs.",
        )
    if include_efficiency_4d:
        kwargs["efficiency_options"] = eff_kw
    solved = _solve(
        model_spec_or_id,
        sku=sku, deployment_mode=mode, stack=stack, calibration_bundle=calibration_bundle,
        allow_cross_sku_overlay=allow_cross_sku_overlay, **kwargs,
    )
    return {
        "schema": "mindie-bridge.model-ceiling/1",
        "deployment_mode": mode,
        "stack": stack,
        "provenance": solved.provenance,
        "dev_zero_ctx_verified": True,
        "normalized_hardware": solved.hardware,
        "calibration_overlay": solved.overlay,
        "solve": solved.document,
        "efficiency_4d": solved.efficiency if include_efficiency_4d else None,
    }
