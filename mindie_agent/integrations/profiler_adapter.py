# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Route profiler CLI and workflow requests using the bundled profiler APIs."""

from __future__ import annotations

import importlib
import json
import sys
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Literal, Protocol, Required, TextIO, TypeAlias, TypedDict, Unpack

from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError

if TYPE_CHECKING:
    from mindie_agent.contracts.capture_evidence import CaptureModeProvenance, DvfsEvidence
    from mindie_agent.core.result import CancellationToken
    from mindie_agent.offload.executor import RemoteRunnerFn
    from mindie_agent.offload.router import RemoteHostCandidate

    from .api import (
        HttpCaptureReceipt,
        PlainJsonValue,
        ProfilerHardware,
    )

    class _CaptureOptions(TypedDict, total=False):
        output_dir: Required[str | Path]
        command: Sequence[str] | str | None
        endpoint: str | None
        framework: str
        cards: int
        devices: Sequence[int] | str | None
        msprof_options: Mapping[str, PlainJsonValue] | None
        native_cann9_options: Mapping[str, PlainJsonValue] | None
        framework_options: Mapping[str, PlainJsonValue] | None
        http_options: Mapping[str, PlainJsonValue] | None
        timeouts: Mapping[str, float] | None
        python_executable: str
        local: bool

    class _ProfileOptions(TypedDict, total=False):
        host: str | None
        auto_step: bool | None
        full_range: bool
        step_window: str | None
        steps_file: str | Path | None
        source: str
        top_n: int
        group_by: str
        request_wall_ms: float | None
        timeout_s: float
        max_return_bytes: int
        machines: Sequence[RemoteHostCandidate] | Mapping[str, PlainJsonValue] | None
        remote_runner: RemoteRunnerFn | None

    _WindowValue: TypeAlias = HttpCaptureReceipt | PlainJsonValue

    class _WindowIdentity(Protocol):
        @property
        def profile_dir(self) -> str: ...

    class _WindowController(Protocol):
        timeout: float

        @property
        def window(self) -> _WindowIdentity: ...
        def __init__(
            self, injection: _WindowIdentity, *, timeout: float, receipt_path: Path | None, persist: bool,
        ) -> None: ...
        def reconcile(self, resolved_state: str, *, evidence: str) -> Mapping[str, PlainJsonValue]: ...
        def start(self, **limits: int) -> Mapping[str, PlainJsonValue]: ...
        def stop(self) -> Mapping[str, PlainJsonValue]: ...


def resolve_hardware_sku(sku: str) -> str | None:
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.profiler.abi.hardware_presets import resolve_hardware_sku as resolve
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    try:
        return resolve(sku)
    except ProfilerUsageError as exc:
        record_degraded("profiler_hardware_sku_unresolved", str(exc), component="integrations.profiler")
        return None


def _optional_text(record: Mapping[str, PlainJsonValue], name: str) -> str | None:
    if name not in record or record[name] is None:
        return None
    value = record[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"nonempty_string_required:{name}")
    return value


def describe_hardware(sku: str) -> ProfilerHardware:
    from mindie_agent.profiler.abi.hardware_presets import (
        _profiles,
        resolve_chip_topology,
        resolve_hardware_peaks,
    )

    from .api import ProfilerHardware

    topology = resolve_chip_topology(sku)
    peaks = resolve_hardware_peaks(sku)
    config = _profiles()[topology.sku]
    memory: int | None = None
    if "memory_bytes" in config and config["memory_bytes"] is not None:
        declared = config["memory_bytes"]
        if type(declared) is not int or declared < 1:
            raise ValueError("invalid_profiler_memory_bytes")
        memory = declared
    return ProfilerHardware(
        sku=topology.sku,
        architecture=topology.arch,
        memory_bytes=memory,
        hbm_bytes_per_s=peaks["hbm_peak_bytes_per_s"],
        vector_ops_per_s=peaks["vector_peak_ops_per_s"],
        l2_bytes_per_die=topology.l2_bytes_per_die,
        dies_per_package=topology.dies_per_package,
        compute_peaks=peaks["compute_peaks"],
        topology_preset=_optional_text(config, "topology_preset"),
    )


def run_cli(argv: Sequence[str]) -> int:
    from mindie_agent.profiler.cli.main import run_cli as profiler_cli

    args = list(argv)
    if not args or args[0] in {"-h", "--help", "-V", "--version", "--schema"}:
        return profiler_cli(args)

    head = args[:args.index("--")] if "--" in args else args
    product = [token for token in head if token != "--json"] + args[len(head):]
    if product[:1] == ["export-sim-case"] and not {"-h", "--help", "--schema"}.intersection(head):
        return _export_handoff(product[1:])

    from contextlib import AbstractContextManager, nullcontext

    from mindie_agent.profiler.cli.reconcile import use_sim_reconcile_bridge
    from mindie_agent.profiler.sim_export import use_sim_export_services

    from .context import guard_resource_write
    from .profile_analysis import run_analysis_cli

    bridge: AbstractContextManager[None]
    if product[:1] == ["reconcile"]:
        from .reconciliation_bridge import reconcile_case_from_cli_args

        bridge = use_sim_reconcile_bridge(reconcile_case_from_cli_args)
    else:
        bridge = nullcontext()
    with use_sim_export_services(_sim_export_services()), bridge:
        return profiler_cli(
            args, guard_write=guard_resource_write, run_remote=run_remote_fabric_probe, run_analysis=run_analysis_cli,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExportArguments:
    """Values parsed by the profiler's own export-sim-case argument parser."""

    input_path: str | None
    input_option: str | None
    chip: str | None
    model: str | None
    tp: int | None
    dp: int | None
    ep: int | None
    pp: int | None
    cp: int | None
    pcp: int | None
    sp: bool | None
    batch_size: int | None
    seq_len: int | None
    prefix_len: int | None
    decode_steps: int | None
    phase: str | None
    quant: str | None
    graph_mode: str | None
    hccl_expansion_mode: str | None
    rank: str
    observation_csv: Path | None
    model_config: str | None
    output: str | None
    diagnostic: bool
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    max_model_len: int | None
    kv_block_size: int | None
    enable_chunked_prefill: bool | None
    async_scheduling: bool | None
    kv_cache_dtype: str | None
    draft_max_model_len: int | None

    def source(self) -> str:
        if self.input_path is not None and self.input_option is not None and self.input_path != self.input_option:
            raise ValueError("conflicting_capture_paths")
        path = self.input_path if self.input_option is None else self.input_option
        if path is None or not path.strip():
            raise ValueError("an input path or --capture-dir is required")
        return path

    def runtime_overrides(self) -> dict[str, PlainJsonValue]:
        return {
            "max_num_seqs": self.max_num_seqs, "max_num_batched_tokens": self.max_num_batched_tokens,
            "max_model_len": self.max_model_len, "kv_block_size": self.kv_block_size,
            "enable_chunked_prefill": self.enable_chunked_prefill, "async_scheduling": self.async_scheduling,
            "kv_cache_dtype": self.kv_cache_dtype, "draft_max_model_len": self.draft_max_model_len,
        }


def _export_handoff(argv: list[str]) -> int:
    """Deliver the validated C7 admission decision using the product Sim CLI's tier vocabulary."""
    from dataclasses import replace

    from mindie_agent.profiler.sim_export import use_sim_export_services
    from mindie_agent.profiler.sim_export.sim_bridge import (
        BRIDGE_SCHEMA,
        _case_json,
        _IncompleteExport,
        _parser,
        export_sim_case,
    )
    from mindie_agent.profiler.sources import _dfx_trace
    from mindie_agent.profiler.sources.events import ProfilerError, remote_guide_hint
    from mindie_agent.sim.agent import ProfilerExportReceipt, decode_profiler_export

    receipt: ProfilerExportReceipt | None = None

    def validate(document: dict[str, PlainJsonValue]) -> None:
        nonlocal receipt
        receipt = decode_profiler_export(document)

    code = 2
    _dfx_trace.reset()
    try:
        args = _ExportArguments(**vars(_parser().parse_args(argv)))
        # argparse stores both flags in cp. Reject a conflicting earlier spelling before it can be lost.
        for index, token in enumerate(argv):
            if token == "--":
                break
            flag, equals, literal = token.partition("=")
            if flag in {"--cp", "--dcp"} and int(literal if equals else argv[index + 1]) != args.cp:
                raise ValueError("capture.cp_dcp_conflict")
        with use_sim_export_services(replace(_sim_export_services(), validate_case=validate)):
            case = export_sim_case(
                args.source(), chip=args.chip, model=args.model, tp=args.tp, dp=args.dp, ep=args.ep, pp=args.pp,
                cp=args.cp, pcp=args.pcp, sp=args.sp, batch_size=args.batch_size, seq_len=args.seq_len,
                prefix_len=args.prefix_len, decode_steps=args.decode_steps, phase=args.phase, quant=args.quant,
                graph_mode=args.graph_mode, hccl_expansion_mode=args.hccl_expansion_mode, rank=args.rank,
                observation_csv=args.observation_csv, runtime_overrides=args.runtime_overrides(),
                model_config=args.model_config, output=args.output, diagnostic=args.diagnostic,
            )
        if receipt is None:
            raise ValueError("missing_profiler_export_validation")
        if args.output is None:
            sys.stdout.write(_case_json(case))
        else:
            print(json.dumps(receipt.to_wire(args.output, BRIDGE_SCHEMA), ensure_ascii=False, sort_keys=True))
        code = 0
        return code
    except _IncompleteExport as exc:
        print(json.dumps(exc.as_dict(), sort_keys=True), file=sys.stderr)
        return code
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie-profiler export-sim-case: {remote_guide_hint(str(exc))}", file=sys.stderr)
        return code
    finally:
        _dfx_trace.emit_sentinel(stream=sys.stderr, command="export-sim-case", exit_code=code)


def run_remote_fabric_probe(
    argv: tuple[str, ...], host: str, timeout_s: float | None, *, as_json: bool, stdout: TextIO | None
) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, normalize_exit_code
    from mindie_agent.core.outcome import ExitCode, MindieCoreError
    from mindie_agent.profiler.cli.main import _emit_readonly_result

    from .api import IntegrationBudget, IntegrationRequest, IntegrationTarget
    from .runner import run_typed

    result = run_typed(
        IntegrationRequest("profiler", ("fabric-probe", *argv)),
        IntegrationTarget(host=host, tier="T3"),
        IntegrationBudget(Deadline.from_timeout(280.0 if timeout_s is None else timeout_s)),
    )
    if result.outcome is not OutcomeState.SUCCEEDED or result.exit_code != 0:
        code = ExitCode(normalize_exit_code(result.exit_code)) if result.exit_code else ExitCode.RUNTIME_ERROR
        error = MindieCoreError(
            result.error_message or "Profiler fabric probe failed",
            error_code=result.error_code or "FABRIC_PROBE_FAILED",
            exit_code=code,
        )
        return emit_error_result(error, as_json=as_json, stdout=stdout)
    payload = result.parsed_json
    if isinstance(payload, Mapping) and _valid_fabric_probe_result(argv, payload):
        try:
            rendered = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            rendered = None
        if rendered is not None:
            if as_json:
                return _emit_readonly_result(payload, stdout)
            print(rendered, file=stdout)
            return 0
    return emit_error_result(MindieCoreError(
        "Fabric probe worker exited successfully without a valid result",
        error_code="FABRIC_PROBE_RESULT_MISSING",
        exit_code=ExitCode.RUNTIME_ERROR,
        reportable=False,
    ), as_json=as_json, stdout=stdout)


def _valid_fabric_probe_result(argv: Sequence[str], payload: Mapping[str, PlainJsonValue]) -> bool:
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.profiler.bench.campaign_store import CAMPAIGN_SCHEMA, verify_seal
    from mindie_agent.profiler.bench.fabric_probe import PLAN_SCHEMA, PROFILE_SCHEMA
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    flags = {token.partition("=")[0] for token in argv if token.startswith("--")}
    match payload:
        case {"schema": str() as schema}:
            pass
        case _:
            return False
    if "--samples" in flags:
        match payload:
            case {"status": "calibrated", "tiers": Mapping()}:
                return schema == PROFILE_SCHEMA
        return False
    if "--script" in flags:
        match payload:
            case {"status": "ok", "syntax_ok": True, "script": str() as script}:
                return schema == "mindie-fabric-probe-script/2" and bool(script.strip())
        return False
    if "--campaign-dir" in flags:
        if schema != CAMPAIGN_SCHEMA or "cases" not in payload or not isinstance(payload["cases"], list):
            return False
        try:
            return verify_seal(payload, "campaign_sha256")
        except ProfilerUsageError as exc:
            record_degraded("fabric_probe_seal_invalid", str(exc), component="integrations.profiler")
            return False
    match payload:
        case {"status": "admitted" | "unmeasured", "plan_id": str() as identifier, "world_size": size}:
            return schema == PLAN_SCHEMA and bool(identifier.strip()) and type(size) is int and size > 0
    return False


def build_capture_command(mode: str, **options: Unpack[_CaptureOptions]) -> dict[str, PlainJsonValue]:
    from mindie_agent.profiler.cli.capture import build_capture_command as build

    if "cards" in options and type(options["cards"]) is not int:
        raise ValueError("capture_cards_must_be_an_integer")
    if "local" in options and type(options["local"]) is not bool:
        raise ValueError("capture_local_must_be_a_boolean")
    if (
        "devices" in options and (devices := options["devices"]) is not None and not isinstance(devices, str)
        and any(type(device) is not int or device < 0 for device in devices)
    ):
        raise ValueError("capture_invalid_devices")
    if (
        "command" in options and (command := options["command"]) is not None and not isinstance(command, str)
        and any(not isinstance(token, str) or not token for token in command)
    ):
        raise ValueError("capture_invalid_command_token")
    return build(mode, **options)


def run_inplace_profile_analysis(trace_dir: str | Path, **options: Unpack[_ProfileOptions]) -> dict[str, PlainJsonValue]:
    from .profile_analysis import run_inplace_profile_analysis as analyze

    if "full_range" in options and type(options["full_range"]) is not bool:
        raise ValueError("invalid_profile_full_range")
    if "auto_step" in options and options["auto_step"] is not None and type(options["auto_step"]) is not bool:
        raise ValueError("invalid_profile_auto_step")
    if "top_n" in options and (type(options["top_n"]) is not int or options["top_n"] < 1):
        raise ValueError("invalid_profile_top_n")
    return analyze(trace_dir, **options)


def build_remote_capture_argv(argv: Sequence[str]) -> tuple[str, ...]:
    return ("python3", "-m", "mindie_agent.profiler", "capture", *argv)


def capture_native(
    argv: Sequence[str], *, timeout_s: float, env_overrides: tuple[tuple[str, str], ...]
):
    from .api import IntegrationBudget, IntegrationRequest, IntegrationTarget
    from .runner import run_typed

    return run_typed(
        IntegrationRequest("profiler", ("capture", *argv)),
        IntegrationTarget(tier="T0", env=env_overrides),
        IntegrationBudget(Deadline.from_timeout(timeout_s)),
    )


def compute_workflow_env_fingerprint(
    *,
    sku: str | None = None,
    soc_arch: str | None = None,
    cann_version: str | None = None,
    driver_version: str | None = None,
    framework_name: str | None = None,
    framework_version: str | None = None,
    timing_protocol_id: str | None = None,
    cache_partition: str = "shared",
    overrides: Mapping[str, PlainJsonValue] | None = None,
) -> dict[str, PlainJsonValue]:
    """Compute canonical `S-ENV-1` `env-<sku>-cann<ver>-<sha16>` fingerprint lazily via `mindie_profiler`."""
    from mindie_agent.profiler.bench import env_fingerprint as prof_env

    base: dict[str, PlainJsonValue] = {
        "sku": sku if sku is not None else "unknown",
        "soc_arch": soc_arch if soc_arch is not None else prof_env.infer_soc_arch(sku),
        "cann_version": cann_version if cann_version is not None else "unknown",
        "driver_version": driver_version if driver_version is not None else "unknown",
        "cache_partition": cache_partition,
    }
    if timing_protocol_id is not None:
        base["timing_protocol_id"] = timing_protocol_id
    if framework_name is not None:
        base["framework_name"] = framework_name
    if framework_version is not None:
        base["framework_version"] = framework_version
    if overrides is not None:
        base.update(overrides)
    for key in ("sku", "soc_arch", "cann_version", "driver_version", "cache_partition"):
        if _optional_text(base, key) is None:
            raise ValueError(f"missing_workflow_identity:{key}")
    bucket = prof_env.static_bucket_key(base)
    fp_id = prof_env.compute_env_fingerprint_id(bucket)
    return {
        "env_fingerprint_id": fp_id,
        "static_bucket": bucket,
    }


def _normalize_http_base_endpoint(endpoint: str) -> str:
    """Strip trailing `/start_profile` or `/stop_profile` suffix to get base URL for `collect`."""
    clean = endpoint.strip()
    for suffix in ("/start_profile", "/stop_profile"):
        if clean.endswith(suffix) and len(clean) > len(suffix):
            return clean[: -len(suffix)].rstrip("/")
    return clean.rstrip("/")


def _resolve_http_capture_endpoint(endpoint: str, action: Literal["start", "stop"]) -> str:
    """Resolve bare base URLs to upstream `/start_profile` or `/stop_profile` paths."""
    clean = endpoint.strip()
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme in ("http", "https") and parsed.hostname and parsed.path in ("", "/"):
        suffix = f"/{action}_profile"
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, suffix, parsed.query, ""))
    return clean


@dataclass(frozen=True, slots=True)
class _CollectAction:
    receipt: HttpCaptureReceipt
    code: str | None
    warning: str | None
    reconcile: dict[str, PlainJsonValue] | None
    wire: dict[str, PlainJsonValue]


def _decode_collect_action(
    action: Literal["start", "stop"], endpoint: str, execution_id: str, raw: Mapping[str, PlainJsonValue],
) -> _CollectAction:
    """Validate one controller reply without inferring dispatch from a truthy status."""
    from .api import HttpCaptureReceipt

    match raw:
        case {
            "status": ("ok" | "failed" | "unknown") as status,
            "sent": bool() as dispatched, "http_status": http_status, "body": str() as body,
        }:
            pass
        case _:
            raise ValueError(f"invalid_profile_control_response:{action}")
    if "action" in raw and raw["action"] != f"{action}_profile":
        raise ValueError("profile_control_action_mismatch")
    if "execution_id" in raw and raw["execution_id"] != execution_id:
        raise ValueError("profile_control_execution_id_mismatch")
    if http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599):
        raise ValueError("invalid_profile_http_status")
    warning: str | None = None
    if "receipt_warning" in raw:
        text = raw["receipt_warning"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("invalid_profile_receipt_warning")
        warning = text
    reconcile: dict[str, PlainJsonValue] | None = None
    if "reconcile" in raw:
        hint = raw["reconcile"]
        if hint is not None and not isinstance(hint, dict):
            raise ValueError("invalid_profile_reconcile_hint")
        reconcile = hint
    code = reason = None
    if status == "ok":
        if (
            not dispatched or http_status is None or not 200 <= http_status < 300
            or ("error" in raw and raw["error"] is not None) or reconcile is not None
        ):
            raise ValueError("conflicting_profile_success_receipt")
        outcome = OutcomeState.SUCCEEDED
    else:
        if status == "unknown" and (not dispatched or reconcile is None):
            raise ValueError("profile_unknown_requires_dispatch_and_reconciliation")
        outcome = OutcomeState.UNKNOWN if status == "unknown" else OutcomeState.FAILED
        match raw:
            case {"error": {"code": str() as err, "message": str() as message}} if err.strip():
                code = err.strip()
                reason = f"{code}:{message.strip()}" if message.strip() else code
                if code == "http_rejected" and http_status is not None:
                    reason = f"http_status_{http_status}"
            case _:
                raise ValueError("invalid_profile_control_error")
    receipt = HttpCaptureReceipt(
        action=action, endpoint=_resolve_http_capture_endpoint(endpoint, action), execution_id=execution_id,
        outcome=outcome, http_status=http_status, request_dispatched=dispatched, retry_forbidden=True,
        body_excerpt=body[:512], error_reason=reason,
    )
    return _CollectAction(receipt, code, warning, reconcile, dict(raw))


def _window_result(
    profile_dir: str, endpoint: str, receipt_path: Path | None, start: _CollectAction,
    stop: _CollectAction | None = None, *, elapsed_ms: float = 0.0,
    workload: Mapping[str, PlainJsonValue] | None = None, error: str | None = None,
) -> dict[str, _WindowValue]:
    """Keep transport evidence separate from the workload result, including an uncertain stop."""
    execution_id = start.receipt.execution_id
    path = str(receipt_path) if receipt_path is not None else None
    action = start if stop is None else stop
    warnings = tuple(item.warning for item in (start, stop) if item is not None and item.warning is not None)
    state = action.receipt.outcome
    unknown = state is OutcomeState.UNKNOWN
    phase = f"{action.receipt.action}_profile"
    result: dict[str, _WindowValue] = {
        "execution_id": execution_id, "endpoint": endpoint, "profile_dir": profile_dir, "receipt_path": path,
        "start_receipt": start.receipt, "stop_receipt": stop.receipt if stop is not None else None,
        "start_raw": start.wire, "stop_raw": stop.wire if stop is not None else None,
        "outcome": state.value, "unknown_external": unknown, "phase": phase,
        "receipt_warning": "; ".join(warnings) if warnings else None,
        "reconcile_required": unknown or action.code == "needs_reconciliation",
    }
    if stop is not None:
        result["request_wall_ms"] = elapsed_ms
        if state is not OutcomeState.SUCCEEDED or error is None:
            result["workload_result"] = dict(workload) if workload is not None else None
    if unknown:
        hint: dict[str, PlainJsonValue] = {
            "phase": phase, "endpoint": endpoint, "execution_id": execution_id,
            "receipt_path": path, "reconcile": action.reconcile,
        }
        if stop is not None:
            hint["profile_dir"] = profile_dir
        result.update({
            "status": "unknown", "reconcile_hint": hint,
            "error_code": f"HTTP_{action.receipt.action.upper()}_UNKNOWN_EXTERNAL",
            "error_reason": action.receipt.error_reason,
        })
    elif state is OutcomeState.FAILED:
        if action.code is None:
            raise ValueError("profile_failure_requires_error_code")
        result.update({
            "status": "failed", "error_code": action.code.upper(), "error_reason": action.receipt.error_reason,
        })
        if stop is None or action.reconcile is not None:
            result["reconcile_hint"] = action.reconcile
    elif error is not None:
        result.update({
            "status": "failed", "outcome": OutcomeState.FAILED.value, "phase": "workload",
            "error_code": "HTTP_WORKLOAD_FAILED", "error_reason": error,
        })
    else:
        result.update({"status": "completed", "phase": "completed"})
    return result


def run_http_profile_window(
    endpoint: str,
    *,
    profile_dir: str | Path,
    execution_id: str | None = None,
    framework: str = "vllm",
    profiler: str = "torch",
    profiler_config_json: str | None = None,
    serve_args: Sequence[str] | None = None,
    receipt_path: str | Path | None = None,
    timeout_s: float = 60.0,
    export_timeout_s: float | None = None,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
    workload_fn: Callable[[dict[str, str]], Mapping[str, PlainJsonValue] | None] | None = None,
    controller_cls: type[_WindowController] | None = None,
    reconcile_state: Literal["open", "closed", "failed"] | None = None,
    reconcile_evidence: str | None = None,
) -> dict[str, _WindowValue]:
    """[Cohesive-Pipeline] Execute one honest start -> workload -> stop HTTP profile window via lazy `ProfileController`."""
    from math import isfinite

    from mindie_agent.profiler.capture import collect as prof_collect

    base_endpoint = _normalize_http_base_endpoint(endpoint)
    exec_id = (execution_id if execution_id is not None else f"prof-{uuid.uuid4().hex[:12]}").strip()
    if not exec_id or not str(profile_dir).strip():
        raise ValueError("profile_identity_required")
    if serve_args is not None and profiler_config_json is not None:
        raise ValueError("conflicting_profile_injection")
    if (reconcile_state is None) != (reconcile_evidence is None):
        raise ValueError("profile_reconciliation_requires_state_and_evidence")
    if reconcile_evidence is not None and not reconcile_evidence.strip():
        raise ValueError("profile_reconciliation_requires_evidence")
    if type(timeout_s) not in (int, float) or not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("invalid_profile_timeout")
    if export_timeout_s is not None and (
        type(export_timeout_s) not in (int, float) or not isfinite(export_timeout_s) or export_timeout_s <= 0
    ):
        raise ValueError("invalid_profile_export_timeout")
    limits = prof_collect.profile_iteration_options("start_profile", delay_iterations, max_iterations)
    rec_path = Path(receipt_path) if receipt_path is not None else None
    if profiler_config_json is not None:
        serve_args = ("--profiler-config", profiler_config_json)
    if serve_args is not None:
        if isinstance(serve_args, str) or any(not isinstance(item, str) for item in serve_args):
            raise ValueError("invalid_profile_serve_args")
        injection = prof_collect.profile_window_from_serve_args(
            list(serve_args), endpoint=base_endpoint, execution_id=exec_id, environ={},
        )
    else:
        injection = prof_collect.ProfileWindowInjection(
            enabled=True, framework=framework, profiler=profiler, profile_dir=str(profile_dir),
            endpoint=base_endpoint, execution_id=exec_id, source="bridge",
        )

    controller: _WindowController | prof_collect.ProfileController
    if rec_path is not None and rec_path.is_file() and controller_cls is None:
        controller = prof_collect.ProfileController.from_receipt(rec_path, timeout=timeout_s)
        restored = controller.window
        mismatched = [
            key for key, current, declared in (
                ("endpoint", restored.endpoint, injection.endpoint),
                ("profile_dir", restored.profile_dir, injection.profile_dir),
                ("framework", restored.framework, injection.framework),
                ("profiler", restored.profiler, injection.profiler),
            ) if current != declared
        ]
        if execution_id is not None and restored.execution_id != exec_id:
            mismatched.append("execution_id")
        if mismatched:
            raise ValueError("profile receipt identity mismatch: " + ", ".join(mismatched))
        exec_id = restored.execution_id
    else:
        if controller_cls is None:
            controller = prof_collect.ProfileController(
                injection, timeout=timeout_s, receipt_path=rec_path, persist=rec_path is not None,
            )
        else:
            controller = controller_cls(
                injection, timeout=timeout_s, receipt_path=rec_path, persist=rec_path is not None,
            )

    if reconcile_state is not None and reconcile_evidence is not None:
        reconciled = controller.reconcile(reconcile_state, evidence=reconcile_evidence)
        expected = "failed" if reconcile_state == "failed" else "ok"
        if (
            "resolved_state" not in reconciled or reconciled["resolved_state"] != reconcile_state
            or "status" not in reconciled or reconciled["status"] != expected
        ):
            raise ValueError("profile_reconciliation_not_confirmed")
    directory = controller.window.profile_dir
    start = _decode_collect_action("start", endpoint, exec_id, controller.start(**limits))
    if start.receipt.outcome is not OutcomeState.SUCCEEDED:
        return _window_result(directory, base_endpoint, rec_path, start)
    workload_result: Mapping[str, PlainJsonValue] | None = None
    workload_error: str | None = None
    t0 = time.monotonic()
    try:
        if workload_fn is not None:
            workload_result = workload_fn({
                "endpoint": base_endpoint, "execution_id": exec_id, "profile_dir": directory,
            })
    except TimeoutError as exc:
        workload_error = f"TimeoutError: {exc}"
    except (OSError, RuntimeError, ValueError) as exc:
        workload_error = f"{type(exc).__name__}: {exc}"
    finally:
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 4)
        if export_timeout_s is not None:
            controller.timeout = min(max(0.01, export_timeout_s), 3600.0)
        stop = _decode_collect_action("stop", endpoint, exec_id, controller.stop())
    return _window_result(
        directory, base_endpoint, rec_path, start, stop,
        elapsed_ms=elapsed_ms, workload=workload_result, error=workload_error,
    )


def load_env_fingerprint() -> ModuleType:
    return importlib.import_module('mindie_agent.profiler.bench.env_fingerprint')


def load_profile_plans() -> ModuleType:
    return importlib.import_module('mindie_agent.profiler.bench.profile_plans')


def load_abi_portable() -> ModuleType:
    return importlib.import_module('mindie_agent.profiler.bench.abi_portable')


def load_fabric_probe_fit() -> ModuleType:
    return importlib.import_module('mindie_agent.profiler.bench.fabric_probe_fit')


@dataclass(frozen=True, slots=True)
class _StackQuery:
    framework: str
    cann: str | None
    sku: str | None
    allow_npu_smi: bool

    @classmethod
    def decode(cls, payload: Mapping[str, PlainJsonValue]) -> _StackQuery:
        unexpected = payload.keys() - {"framework", "cann", "sku", "allow_npu_smi"}
        if unexpected:
            raise ValueError("unexpected_stack_fields:" + ",".join(sorted(unexpected)))
        framework = _optional_text(payload, "framework")
        if framework is None:
            raise ValueError("stack_framework_required")
        enabled = True
        if "allow_npu_smi" in payload:
            flag = payload["allow_npu_smi"]
            if type(flag) is not bool:
                raise ValueError("invalid_allow_npu_smi")
            enabled = flag
        return cls(framework, _optional_text(payload, "cann"), _optional_text(payload, "sku"), enabled)


@dataclass(frozen=True, slots=True)
class _StackTopology:
    sku: str
    soc_arch: str
    dies_per_package: int

    @classmethod
    def decode(cls, record: Mapping[str, PlainJsonValue]) -> _StackTopology:
        sku, arch = _optional_text(record, "sku"), _optional_text(record, "soc_arch")
        if sku is None or arch is None:
            raise ValueError("stack_topology_identity_required")
        if "dies_per_package" not in record or type(count := record["dies_per_package"]) is not int or count <= 0:
            raise ValueError("invalid_stack_dies_per_package")
        return cls(sku, arch, count)


def collect_stack_fingerprint_and_abi(payload: Mapping[str, PlainJsonValue]) -> dict[str, PlainJsonValue]:
    from mindie_agent.profiler.bench import env_fingerprint as ef
    from mindie_agent.profiler.bench.abi import collect_abi_summary

    query = _StackQuery.decode(payload)
    env_doc = ef.collect_stack_fingerprint(
        framework=query.framework, cann=query.cann, sku=query.sku, allow_npu_smi=query.allow_npu_smi,
    )
    topology = _StackTopology.decode(env_doc)
    return {
        "env": env_doc,
        "abi_summary": collect_abi_summary(topology.soc_arch),
        "topology": {
            "sku": topology.sku, "soc_arch": topology.soc_arch, "dies_per_package": topology.dies_per_package,
        },
    }


def local_npu_runtime_available() -> bool:
    from mindie_agent.profiler.bench.operators_common import npu_runtime_available

    return npu_runtime_available()


def run_calibration_bench(argv: list[str], *, timeout_s: float | None = None) -> int:
    import os
    import sys

    from mindie_agent.core.process import SpawnSpec, spawn_owned

    command = (
        sys.executable, "-c",
        "import sys; from mindie_agent.profiler.bench.campaign_runner import main; "
        "raise SystemExit(main(sys.argv[1:]))",
        *argv,
    )
    # Single-die calibration launcher exports LOCAL_RANK=0 only when absent; preserve explicit (including invalid/blank) values to fail closed.
    env_overrides: tuple[tuple[str, str], ...] = (("LOCAL_RANK", "0"),) if "LOCAL_RANK" not in os.environ else ()
    with spawn_owned(SpawnSpec(argv=command, env_overrides=env_overrides,
                               stdin_pipe=False, stdout_pipe=False, stderr_pipe=False)) as child:
        try:
            return child.wait(timeout=timeout_s)
        except BaseException:
            child.terminate_tree()
            raise


def load_fabric_probe() -> ModuleType:
    from mindie_agent.profiler.bench import fabric_probe

    return fabric_probe


def detect_visible_npu_count() -> int:
    import os
    import re
    import sys

    from mindie_agent.core.ascend_env import parse_visible_devices
    from mindie_agent.core.process import ProcessSpec, run_owned

    def unavailable(reason: str) -> PreconditionError:
        return PreconditionError(
            "NPU_DEVICE_COUNT_UNAVAILABLE", reason,
            "Provide a valid Ascend device mask or run the probe in a working torch_npu environment.",
        )

    visible = None
    if "ASCEND_RT_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    if visible is not None:
        try:
            return len(parse_visible_devices(visible))
        except ValueError as exc:
            raise unavailable(f"Invalid ASCEND_RT_VISIBLE_DEVICES: {exc}") from exc

    deadline = Deadline.from_timeout(15.0)
    try:
        result = run_owned(ProcessSpec(
            argv=(sys.executable, "-c", "import torch, torch_npu; print(torch.npu.device_count())"),
            deadline=deadline,
            max_capture_bytes=4096,
        ))
    except TimeoutError as exc:
        raise unavailable("NPU device count probe exceeded its deadline") from exc
    except OSError as exc:
        raise unavailable(f"NPU device count probe could not start: {type(exc).__name__}") from exc
    if (
        result.outcome is not OutcomeState.SUCCEEDED or result.exit_code != 0
        or result.cancelled or result.timed_out or deadline.is_expired()
        or result.stdout_truncated
    ):
        raise unavailable("NPU device count probe did not complete successfully")
    lines = result.stdout.splitlines()
    if not lines or re.fullmatch(rb"[0-9]{1,4}", lines[-1].strip()) is None:
        raise unavailable("NPU device count probe returned no valid nonnegative integer")
    return int(lines[-1])


def _allocate_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def launch_single_host_hccl_probe(
    *,
    script_path: Path,
    samples_prefix: Path,
    abort_file: Path,
    world_size: int,
    budget_s: float,
    cancel_token: CancellationToken | None,
) -> tuple[int, str]:
    """Launch ranks through the managed torch.distributed.run process."""
    import sys

    from mindie_agent.core.process import ProcessSpec, run_owned

    if world_size < 1:
        raise ValueError("HCCL probe world_size must be positive")
    deadline = Deadline.from_timeout(float(budget_s))
    prerequisite = run_owned(ProcessSpec(
        argv=(sys.executable, "-c", "import torch.distributed.run, torch_npu"),
        deadline=deadline,
        cancel_token=cancel_token,
        max_capture_bytes=4096,
    ))
    if prerequisite.cancelled:
        return 130, "HCCL fabric probe cancelled"
    if prerequisite.timed_out or deadline.is_expired():
        return 124, f"HCCL fabric probe timed out after {budget_s:.1f}s"
    if prerequisite.outcome is not OutcomeState.SUCCEEDED or prerequisite.exit_code != 0:
        raise PreconditionError(
            "HCCL_RANK_LAUNCHER_UNAVAILABLE",
            "HCCL capture requires torch.distributed.run and an importable torch_npu runtime",
            "Install the supported distributed Ascend runtime in the launcher environment.",
        )
    proc = run_owned(ProcessSpec(
        argv=(
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc_per_node={world_size}", str(script_path),
            "--output", str(samples_prefix), "--abort-file", str(abort_file),
        ),
        deadline=deadline,
        cancel_token=cancel_token,
    ))
    if proc.cancelled:
        return 130, "HCCL fabric probe cancelled"
    if proc.timed_out:
        return 124, f"HCCL fabric probe timed out after {budget_s:.1f}s"
    err_tail = proc.stderr.decode("utf-8", errors="replace")[-1024:]
    if proc.outcome is not OutcomeState.SUCCEEDED or proc.exit_code != 0:
        return proc.exit_code or 1, err_tail or "HCCL rank launcher failed"
    return 0, err_tail


def extract_capture_provenance(
    capture_root: str | Path,
    *,
    trace_paths: Sequence[Path] = (),
    db_paths: Sequence[Path] = (),
    csv_paths: Sequence[Path] = (),
) -> tuple[DvfsEvidence, CaptureModeProvenance, bool]:
    """Lazily resolve typed DVFS, capture-mode, and PipeUtilization provenance for a capture."""
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.profiler.analyze.dvfs_provenance import (
        detect_pipe_utilization_present,
        extract_capture_mode_provenance,
        extract_dvfs_evidence,
    )
    from mindie_agent.profiler.sources.capture_bundle import read_capture_evidence
    from mindie_agent.profiler.sources.errors import ProfilerSchemaError

    root = Path(capture_root).expanduser().resolve()
    directory = root.parent if root.is_file() else root
    evidence = None
    if root.exists():
        try:
            evidence = read_capture_evidence(root)
        except TimeoutError:
            raise
        except (ProfilerSchemaError, OSError) as exc:
            record_degraded("adapter_capture_evidence_unreadable", str(exc), component="integrations.profiler")
    resolved_db_paths = list(db_paths)
    if not resolved_db_paths:
        for parent in (directory, directory / "ASCEND_PROFILER_OUTPUT"):
            if (db_candidate := parent / "ascend_pytorch_profiler.db").is_file():
                resolved_db_paths.append(db_candidate)
    dvfs = extract_dvfs_evidence(
        directory, evidence=evidence, trace_paths=trace_paths, db_paths=resolved_db_paths,
    )
    mode = extract_capture_mode_provenance(directory, evidence=evidence)
    return dvfs, mode, detect_pipe_utilization_present(csv_paths)


def report_capture_provenance(
    report: Mapping[str, PlainJsonValue],
) -> tuple[DvfsEvidence, CaptureModeProvenance, bool | None]:
    """Project typed DVFS and capture-mode contracts from a C7 profile summary report."""
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _report_capture_provenance

    return _report_capture_provenance(report)


def analyze_trace_for_calibration(
    trace_target: str | Path,
    *,
    timeout_s: float,
    selection: Literal["auto_step", "full_range"] = "auto_step",
) -> dict[str, PlainJsonValue]:
    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.dvfs_provenance import capture_mode_to_dict, dvfs_to_dict
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    if selection not in ("auto_step", "full_range"):
        raise ProfilerUsageError(f"Unsupported calibration window selection: {selection!r}")
    report = analyze_profile(
        str(trace_target),
        auto_step=selection == "auto_step",
        full_range=selection == "full_range",
        source="auto",
        top_n=32,
        group_by="variant",
        query_timeout_s=min(20.0, max(1.0, float(timeout_s))),
    )
    if "aggregate_only" in report:
        if type(report["aggregate_only"]) is not bool:
            raise ProfilerUsageError("Invalid aggregate_only flag")
        if selection == "auto_step" and report["aggregate_only"]:
            raise ProfilerUsageError("Aggregate captures require explicit full-range calibration")
    dvfs, mode, pipe = report_capture_provenance(report)
    report["dvfs"] = dvfs_to_dict(dvfs)
    report["observed_aicore_freq_mhz"] = dvfs.observed_aicore_freq_mhz
    report["capture_mode"] = capture_mode_to_dict(mode)
    if pipe is not None:
        report["pipe_utilization_present"] = pipe
    report["calibration_window_selection"] = selection
    return report


def calibration_chip_topology(sku: str):
    from mindie_agent.profiler.abi.hardware_presets import resolve_chip_topology
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    try:
        return resolve_chip_topology(sku)
    except ProfilerUsageError as exc:
        raise ValueError(str(exc)) from exc


def model_catalog() -> dict[str, PlainJsonValue]:
    """Return canonical Sim model and preset keys with their aliases."""
    from mindie_agent.sim.model_catalog import (
        ARCHITECTURE_PRESET_ALIASES,
        ARCHITECTURE_PRESET_CATALOG,
        CATALOG_MODEL_KEYS,
        MODEL_ALIASES,
    )

    return {
        "catalog_keys": list(sorted(CATALOG_MODEL_KEYS)),
        "preset_keys": list(sorted(ARCHITECTURE_PRESET_CATALOG)),
        "aliases": {**ARCHITECTURE_PRESET_ALIASES, **MODEL_ALIASES},
    }


def canonical_profiler_case(document: Mapping[str, PlainJsonValue]) -> dict[str, PlainJsonValue]:
    """Return the isolated engine's detached canonical C7 wire representation."""
    from mindie_agent.sim.agent import canonical_profiler_case as canonical

    return canonical(document)


def _sim_export_services():
    from mindie_agent.profiler.sim_export import SimExportServices

    if TYPE_CHECKING:
        from mindie_agent.sim.agent import CaptureReplayRequest
        from mindie_agent.sim.ir import ResolvedHardwareEnv
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
        from mindie_agent.sim.ir.total_values import JsonValue
        from mindie_agent.sim.schema.hardware import Hardware
        from mindie_agent.sim.schema.json_wire import JsonTree
        from mindie_agent.sim.schema.model import ModelSpec
        from mindie_agent.sim.schema.runtime_contracts import Case, Software
        from mindie_agent.sim.spec import CompositionReceipt, SimulationSpec

    @dataclass(frozen=True, slots=True)
    class _ParallelView:
        tp: int
        dp: int
        ep: int
        pp: int
        pcp: int
        dcp: int

        def to_dict(self) -> dict[str, int]:
            return {
                "tp": self.tp,
                "dp": self.dp,
                "ep": self.ep,
                "pp": self.pp,
                "pcp": self.pcp,
                "dcp": self.dcp,
            }

    @dataclass(frozen=True, slots=True)
    class _ParsedLaunch:
        parallel: _ParallelView
        field_origins: dict[str, str]
        raw_stack_flags: dict[str, Mapping[str, JsonTree]]
        spec: SimulationSpec
        receipt: CompositionReceipt

    def parse_launch(script_text: str) -> _ParsedLaunch:
        """Zero-execution launch parser injected into profiler via ``sim.spec.from_launch``."""
        from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
        from mindie_agent.sim.spec.launch import from_launch
        from mindie_agent.sim.spec.overrides import is_set, resolve_or

        try:
            spec, receipt = from_launch(script_text, admission_tier="structural_probe")
        except SimDiagnosticError as exc:
            if exc.code == "SIM_LAUNCH_MISSING_MODEL":
                spec, receipt = from_launch(
                    f"{script_text.rstrip()} --model __launch_probe__",
                    admission_tier="structural_probe",
                )
            else:
                raise
        origins: dict[str, str] = {}
        env_vars: dict[str, str] = {}
        additional_config: dict[str, JsonTree] = {}
        compilation_config: dict[str, JsonTree] = {}
        speculative_config: dict[str, JsonTree] = {}
        for entry in receipt.resolved_fields:
            origins[entry.field_path] = entry.source_ref if entry.source_ref != "" else entry.source
            raw_value = entry.raw_value if entry.raw_value != "" else entry.value
            if entry.source == "launch_env" and entry.source_ref:
                env_vars[entry.source_ref] = raw_value
            if entry.field_path == "opt.graph_capture" and entry.source_ref == "--enforce-eager":
                origins["enforce_eager"] = "--enforce-eager"
            if entry.source_ref.startswith("compilation_config."):
                compilation_config[entry.source_ref.removeprefix("compilation_config.")] = raw_value
            if entry.source_ref.startswith("speculative_config."):
                speculative_config[entry.source_ref.removeprefix("speculative_config.")] = raw_value
        if is_set(spec.opt.flashcomm1):
            additional_config["enable_flashcomm1"] = spec.opt.flashcomm1
        if is_set(spec.opt.fused_mc2):
            additional_config["enable_fused_mc2"] = spec.opt.fused_mc2
        if is_set(spec.opt.multistream_shared_expert):
            additional_config["multistream_overlap_shared_expert"] = spec.opt.multistream_shared_expert
        if is_set(spec.opt.force_eplb):
            additional_config["enable_force_eplb"] = spec.opt.force_eplb
        if is_set(spec.opt.npugraph_ex):
            additional_config["npugraph_ex"] = spec.opt.npugraph_ex
        if is_set(spec.opt.graph_capture) and "cudagraph_mode" not in compilation_config:
            compilation_config["cudagraph_mode"] = spec.opt.graph_capture
        if is_set(spec.opt.cudagraph_capture_sizes):
            compilation_config["cudagraph_capture_sizes"] = list(spec.opt.cudagraph_capture_sizes)
        if is_set(spec.speculation.method):
            speculative_config["method"] = spec.speculation.method
        if is_set(spec.speculation.proposal_tokens):
            speculative_config["num_speculative_tokens"] = spec.speculation.proposal_tokens
        # The launch receipt stores unconsumed flags as text. Only the declared
        # capture-size alias is a structured value needed by the Profiler.
        for item in receipt.unconsumed_flags:
            if item.flag.startswith("compilation_config."):
                key = item.flag.removeprefix("compilation_config.")
                if key == "decode_cudagraph_capture_request_sizes":
                    from mindie_agent.sim.spec.launch_flags import parse_capture_sizes_token

                    raw_sizes = item.raw_value.strip()
                    sizes = parse_capture_sizes_token(
                        json.loads(raw_sizes) if raw_sizes.startswith("[") else raw_sizes, item.flag,
                    )
                    if is_set(spec.opt.cudagraph_capture_sizes) and spec.opt.cudagraph_capture_sizes != sizes:
                        raise ValueError("conflicting_cudagraph_capture_sizes")
                    compilation_config[key] = list(sizes)
                else:
                    compilation_config[key] = item.raw_value
            elif item.flag.startswith("additional_config."):
                key = item.flag.removeprefix("additional_config.")
                additional_config.setdefault(key, item.raw_value)
            elif item.source_kind == "env":
                env_vars.setdefault(item.flag, item.raw_value)
        par = _ParallelView(
            tp=resolve_or(spec.parallel.tp, 1),
            dp=resolve_or(spec.parallel.dp, 1),
            ep=resolve_or(spec.parallel.ep, 1),
            pp=resolve_or(spec.parallel.pp, 1),
            pcp=resolve_or(spec.parallel.pcp, 1),
            dcp=resolve_or(spec.parallel.dcp, 1),
        )
        return _ParsedLaunch(
            parallel=par,
            field_origins=origins,
            raw_stack_flags={
                "env_vars": env_vars,
                "additional_config": additional_config,
                "compilation_config": compilation_config,
                "speculative_config": speculative_config,
            },
            spec=spec,
            receipt=receipt,
        )

    def compose_case(
        model_arg: str | Path | ModelSpec | Mapping[str, JsonTree],
        hardware: str | None = None,
        **kwargs: JsonTree,
    ) -> dict[str, PlainJsonValue]:
        """Bind external options before entering the C7 serializer."""
        from mindie_agent.sim.agent import decode_capture_request

        request = decode_capture_request(
            model_arg, "Ascend910_9362" if hardware is None else hardware, kwargs, export=True,
        )
        return encode_case(request)

    def encode_case(request: CaptureReplayRequest) -> dict[str, PlainJsonValue]:
        from dataclasses import replace as _dc_replace

        from mindie_agent.sim.backends.ascend import normalize_ascend_machine
        from mindie_agent.sim.catalog.hf_config import lookup_exact_quant_preset
        from mindie_agent.sim.ir.total_values import Slot
        from mindie_agent.sim.prediction.structure import WireFields
        from mindie_agent.sim.resolve.contracts import AscendProfileFields
        from mindie_agent.sim.resolve.scenario import DEFAULT_GPU_MEMORY_UTILIZATION
        from mindie_agent.sim.resolve.stack_rules import (
            DEFAULT_STACK_ID,
            DEFAULT_STACK_PIN,
            resolve_stack_profile,
        )
        from mindie_agent.sim.resolve.stack_rules_matrix import ArchFamilyId
        from mindie_agent.sim.resolve.stack_solvers import (
            DEFAULT_MAX_NUM_BATCHED_TOKENS,
            DEFAULT_MAX_NUM_SEQS,
            extract_model_traits,
            solve_block_geometry,
            solve_capture_plan,
            solve_parallel_topology,
            solve_quant_binding,
            solve_speculation_geometry,
        )
        from mindie_agent.sim.schema.json_wire import (
            plain_json_object,
            plain_json_value,
            project_json,
            wire_mapping,
        )
        from mindie_agent.sim.schema.model_types import QuantSpec
        from mindie_agent.sim.spec.overrides import is_set, resolve_or

        model_spec, spec = request.model, request.spec
        par_spec, opt_spec = spec.parallel, spec.opt
        spec_spec, wl_spec = spec.speculation, spec.workload
        world = spec.hardware.num_devices
        machine_decl: dict[str, JsonValue] = {
            "backend": "ascend", "sku": spec.hardware.sku, "num_devices": world,
        }
        if is_set(spec.hardware.topology_preset):
            machine_decl["topology_preset"] = spec.hardware.topology_preset
        machine = WireFields(normalize_ascend_machine(machine_decl), "machine")
        arch_family: ArchFamilyId = AscendProfileFields.decode(machine.data, machine.text("sku")).architecture.value
        # The receiver materializes rates from the same SKU. Export just its declaration.
        machine_wire: dict[str, PlainJsonValue] = {
            key: plain_json_value(machine.data[key])
            for key in ("backend", "sku", "architecture", "num_devices", "topology_preset", "ranks_per_node",
                        "physical_ranks_per_node", "ranks_per_node_explicit")
            if key in machine.data
        }
        traits = extract_model_traits(model_spec)
        stack_profile = resolve_stack_profile(DEFAULT_STACK_ID, DEFAULT_STACK_PIN)
        solved_par, _, _ = solve_parallel_topology(par_spec, world, model_spec)
        solved_spec, _, _ = solve_speculation_geometry(traits, spec_spec, stack_profile)
        solved_blk, _, _ = solve_block_geometry(traits, wl_spec, stack_profile, solved_spec.proposal_tokens)
        solved_quant, _, _ = solve_quant_binding(model_spec, opt_spec, arch_family)
        solved_cap, _, _ = solve_capture_plan(opt_spec, wl_spec, stack_profile, solved_spec.verify_width)

        cur_quant = model_spec.quant.value if model_spec.quant.present else QuantSpec(name="bf16")
        updated_quant = cur_quant
        if is_set(opt_spec.quant):
            preset = lookup_exact_quant_preset(solved_quant.quant_method, cur_quant)
            if preset.found:
                updated_quant = preset.value
            elif solved_quant.quant_method in {"bf16", "fp16"}:
                updated_quant = _dc_replace(
                    cur_quant,
                    name=solved_quant.quant_method,
                    weight_format=solved_quant.quant_method,
                    activation_format=solved_quant.quant_method,
                    expert_weight_format=solved_quant.quant_method,
                )
        if is_set(opt_spec.kv_cache_dtype) and solved_quant.kv_cache_dtype != updated_quant.kv_dtype:
            updated_quant = _dc_replace(updated_quant, kv_dtype=solved_quant.kv_cache_dtype)
        if not model_spec.quant.present or updated_quant != cur_quant:
            model_spec = _dc_replace(model_spec, quant=Slot.of(updated_quant))

        model_wire = plain_json_object(wire_mapping(project_json(model_spec), "invalid_bound_model"))
        effective_sp = solved_par.sp or opt_spec.flashcomm1 is True
        cann_by_arch = {"A2": "8.3", "A3": "9.3", "A5": "9.3"}
        mtp_acc, draft_len = spec_spec.acceptance_length, spec_spec.draft_max_model_len
        admission: dict[str, PlainJsonValue] = {"production_prediction": True, "diagnostic_mode": False}
        if request.admission.present:
            admission["stage_e_admission_mode"] = request.admission.value.value
        limit = model_spec.max_position_embeddings
        runtime_dict: dict[str, PlainJsonValue] = {
            "max_num_seqs": resolve_or(wl_spec.max_num_seqs, DEFAULT_MAX_NUM_SEQS),
            "max_num_batched_tokens": resolve_or(wl_spec.max_num_batched_tokens, DEFAULT_MAX_NUM_BATCHED_TOKENS),
            "max_model_len": resolve_or(wl_spec.max_model_len, limit if limit > 0 else 32768),
            "kv_block_size": solved_blk.allocator_block_size,
            "enable_chunked_prefill": resolve_or(wl_spec.chunked_prefill, True),
            "async_scheduling": resolve_or(wl_spec.async_scheduling, False),
            "gpu_memory_utilization": DEFAULT_GPU_MEMORY_UTILIZATION,
            "graph_capture_mode": request.graph_capture_mode,
            "graph_capture_keys": list(solved_cap.decode_capture_buckets),
            "piecewise_capture_keys": list(solved_cap.piecewise_capture_buckets),
            "parallel": {
                "tp": solved_par.tp, "dp": solved_par.dp, "ep": solved_par.ep, "pp": solved_par.pp,
                "cp": solved_par.dcp, "pcp": solved_par.pcp,
            },
            **({"pp_layer_partition": list(par_spec.pp_layer_partition)} if is_set(par_spec.pp_layer_partition) else {}),
            "admission": admission,
            **({"mtp_acceptance_length": mtp_acc} if is_set(mtp_acc) else {}),
            **({"resolved_moe_comm": {"enable_fused_mc2": opt_spec.fused_mc2}} if is_set(opt_spec.fused_mc2) else {}),
            "environment": {
                "cann_version": cann_by_arch[arch_family],
            },
            "speculative_input": {
                "num_speculative_tokens": solved_spec.proposal_tokens,
                "num_speculative_tokens_declared": is_set(spec_spec.proposal_tokens) or solved_spec.proposal_tokens > 0,
                "spec_method": solved_spec.method,
                "draft_mode": solved_spec.method if solved_spec.method != "none" else "",
                **({"draft_max_model_len": draft_len} if is_set(draft_len) else {}),
            },
            "kernels": (
                {"sequence_parallel": {"implementation": "stack_sequence_parallel"}}
                if effective_sp
                else {}
            ),
            "metadata": {
                "sp": effective_sp,
                **({"draft_max_model_len": draft_len} if is_set(draft_len) else {}),
                "execution_policy": {"automatic_optional_fusions": False},
                "single_spine": {
                    "contract_inputs": {
                        "requested_options": {
                            "enable_prefix_caching": wl_spec.prefix_cache is True,
                        },
                        "field_origins": {},
                    },
                },
            },
        }
        prompt_t, output_t, conc = wl_spec.prompt_tokens, wl_spec.output_tokens, wl_spec.concurrency
        if not is_set(prompt_t) or not is_set(output_t) or not is_set(conc):
            raise ValueError("profiler_export_workload_required")
        prefix_t = resolve_or(wl_spec.prefix_tokens, 0)
        requests_wire: list[PlainJsonValue] = [
            {
                "request_id": f"req_{idx}",
                "prompt_tokens": prompt_t,
                "output_tokens": output_t,
                "prefix_tokens": prefix_t,
            }
            for idx in range(conc)
        ]
        return {
            "machine": machine_wire,
            "model": model_wire,
            "workload": {
                "requests": requests_wire,
            },
            "runtime": runtime_dict,
            "slo": {},
        }

    def validated_case(case: Mapping[str, JsonTree]) -> Case:
        from mindie_agent.sim.agent import read_profiler_case

        return read_profiler_case(case)

    def validate_case(case: Mapping[str, JsonTree]) -> None:
        validated_case(case)

    def export_structure(case: Mapping[str, JsonTree], **kwargs: JsonTree) -> dict[str, PlainJsonValue]:
        from mindie_agent.profiler.analyze.structure_native_calls import _seal_digest
        from mindie_agent.sim.agent import project_profile_structure

        return project_profile_structure(validated_case(case), kwargs, seal=_seal_digest)

    def compare_cohorts(
        case: Mapping[str, JsonTree], mapping: Mapping[str, JsonTree],
    ) -> dict[str, PlainJsonValue]:
        from mindie_agent.profiler.analyze.structure_native_calls import _seal_digest
        from mindie_agent.sim.agent import compare_profile_cohorts

        return compare_profile_cohorts(validated_case(case), mapping, seal=_seal_digest)

    @dataclass(frozen=True, slots=True)
    class _CleanExecutionEnvironment:
        machine: Hardware
        runtime: Software
        hardware_env: ResolvedHardwareEnv

        @classmethod
        def from_hardware(
            cls, hardware: str | Hardware | Mapping[str, JsonTree], *,
            runtime: Software | Mapping[str, JsonTree] | None = None,
        ) -> _CleanExecutionEnvironment:
            from mindie_agent.sim.backends import parse_hardware
            from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
            from mindie_agent.sim.prediction.structure import decode_software
            from mindie_agent.sim.schema.hardware import Hardware
            from mindie_agent.sim.schema.json_wire import normalize_json_object
            from mindie_agent.sim.schema.runtime_contracts import Software

            if isinstance(hardware, str):
                hardware = {"backend": "ascend", "sku": hardware}
            machine = hardware if isinstance(hardware, Hardware) else parse_hardware(normalize_json_object(hardware))
            if runtime is None:
                runtime = Software()
            elif not isinstance(runtime, Software):
                runtime = decode_software(normalize_json_object(runtime))
            return cls(machine, runtime, resolve_hardware_env(machine, mode="disabled"))

    def execution_environment() -> type[_CleanExecutionEnvironment]:
        return _CleanExecutionEnvironment

    def op_spec() -> type:
        from math import isfinite
        from typing import get_args

        from mindie_agent.sim.agent import decode_native_metadata
        from mindie_agent.sim.ir.bindings import ModelingError, parse_dtype_code
        from mindie_agent.sim.ir.domain_types import OpFamilyId
        from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
        from mindie_agent.sim.ir.op_contracts import OpQuantContract
        from mindie_agent.sim.ir.op_domain_contracts import (
            EMPTY_LOGICAL_OP_ATTRIBUTES,
            LogicalMatrixGeometry,
            LogicalOpAttributes,
        )
        from mindie_agent.sim.ir.op_enums import KernelFamily, parse_kernel_family
        from mindie_agent.sim.ir.op_execution_contracts import (
            OpExecutionContract,
            OpLoweringContract,
        )
        from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
        from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

        matrix_rank = 3
        kernel_families = frozenset(get_args(KernelFamily))
        roles: dict[str, LogicalRole] = {
            "prefill": "prefill", "decode": "decode", "mixed": "mixed", "denoise": "denoise",
            "denoise_step": "denoise", "text_encode": "text_encode", "vae_decode": "vae_decode",
            "vision_encode": "vision_encode", "draft": "draft", "draft_prefill": "draft",
            "verify": "verify", "primitive": "decode",
        }
        precisions: dict[str, ComputePrecision] = {
            "bf16": "bf16", "fp16": "fp16", "fp32": "fp32", "hf32": "hf32",
            "int8": "int8", "int4": "int4", "fp8_e4m3": "fp8_e4m3", "fp8_e5m2": "fp8_e5m2",
            "hifloat8": "hifloat8", "mxfp8": "mxfp8", "mxfp4": "mxfp4", "fp4_e2m1": "fp4_e2m1",
        }

        def quantity(value: float, field: str) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ModelingError(f"invalid_native_work:{field}")
            try:
                number = float(value)
            except OverflowError as exc:
                raise ModelingError(f"invalid_native_work:{field}") from exc
            if not isfinite(number):
                raise ModelingError(f"invalid_native_work:{field}")
            return number

        def precision(token: str) -> ComputePrecision:
            code = parse_dtype_code(token)
            if code not in precisions:
                raise ModelingError(f"unsupported_native_matrix_precision:{code}")
            return precisions[code]

        class _LogicalOpMeta(type):
            """Metaclass factory returning pure-SSA ``LogicalOpNode`` from ``NativeOpSpec`` fields."""

            def __call__(
                cls,
                *,
                op_id: str, family: str, phase: str, stage: int, layer: int,
                requests: Sequence[str | int], semantic_shape: Sequence[int], local_shape: Sequence[int],
                padded_shape: Sequence[int], launch_shape: Sequence[int], flops: float, hbm_bytes: float,
                mte2_bytes: float, mte3_bytes: float, vector_ops: float, dtype: str,
                matrix_flops: Sequence[tuple[str, float]], metadata: Sequence[tuple[str, JsonTree]],
            ) -> LogicalOpNode:
                if not isinstance(op_id, str) or not op_id or not isinstance(family, str) or not family:
                    raise ModelingError("invalid_native_op_identity")
                if type(stage) is not int or type(layer) is not int or min(stage, layer) < 0:
                    raise ModelingError("invalid_native_op_position")
                if isinstance(requests, str) or any(type(req) not in {int, str} for req in requests):
                    raise ModelingError("invalid_native_op_requests")
                for dims in (semantic_shape, local_shape, padded_shape, launch_shape):
                    if isinstance(dims, str) or any(type(dim) is not int or dim < 0 for dim in dims):
                        raise ModelingError("invalid_native_shape")
                native = decode_native_metadata(metadata)
                semantic_family_slot: Slot[OpFamilyId] = EMPTY_SLOT
                if family in kernel_families:
                    semantic_kind: KernelFamily = parse_kernel_family(family)
                else:
                    semantic_kind, semantic_family_slot = "custom", Slot.of(OpFamilyId(family))
                if phase not in roles:
                    raise ModelingError(f"unsupported_ssa_logical_role:{phase}")
                dtype_code = parse_dtype_code(dtype)
                shape = tuple(local_shape)
                flops = quantity(flops, "flops")
                hbm_bytes = quantity(hbm_bytes, "hbm_bytes")
                mte2_bytes = quantity(mte2_bytes, "mte2_bytes")
                mte3_bytes = quantity(mte3_bytes, "mte3_bytes")
                aic_entries = tuple((precision(dt), quantity(fl, "matrix_flops")) for dt, fl in matrix_flops)
                if not aic_entries and flops > 0:
                    aic_entries = ((precision(dtype), flops),)
                hbm_read = mte2_bytes if mte2_bytes > 0 or mte3_bytes > 0 else hbm_bytes
                resource_work = ResourceWorkTerms(
                    aic_flops=aic_entries, aiv_ops=quantity(vector_ops, "vector_ops"),
                    mte2_aic_bytes=mte2_bytes if flops > 0 else 0.0,
                    mte2_aiv_bytes=0.0 if flops > 0 else mte2_bytes,
                    mte3_bytes=mte3_bytes, hbm_read_bytes=hbm_read, hbm_write_bytes=mte3_bytes,
                )
                is_mat = len(shape) == matrix_rank
                return LogicalOpNode(
                    op_id=op_id, semantic_kind=semantic_kind, layer_idx=layer, role=roles[phase],
                    logical_inputs=(TensorSpec("input", shape, dtype_code, round(mte2_bytes)),) if mte2_bytes > 0.0 else (),
                    logical_outputs=(TensorSpec("output", shape, dtype_code, round(mte3_bytes)),),
                    data_deps=(), control_deps=(), quant_role=semantic_kind,
                    logical_attrs=(
                        LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m=shape[0], n=shape[1], k=shape[2])))
                        if is_mat else EMPTY_LOGICAL_OP_ATTRIBUTES
                    ),
                    quant=OpQuantContract(
                        compute_dtype=Slot.of(dtype_code), output_dtype=Slot.of(dtype_code),
                        packed_weight_bytes=native.packed_weight_bytes, matrix_epilogue=native.matrix_epilogue,
                    ),
                    execution=OpExecutionContract(
                        lowering=OpLoweringContract(
                            semantic_family=semantic_family_slot,
                            resource_work=Slot.of(resource_work),
                            matrix_groups=native.matrix_groups,
                        ),
                        matrix=Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of(shape))) if is_mat else EMPTY_SLOT,
                    ),
                    stage=stage, requests=tuple(str(req) for req in requests),
                )

        class _LogicalOpFactory(metaclass=_LogicalOpMeta):
            """Type handle passed via ``SimExportServices.op_spec`` to construct ``LogicalOpNode``."""

        return _LogicalOpFactory

    def simulate_native_call(
        first: LogicalOpNode | _CleanExecutionEnvironment,
        second: _CleanExecutionEnvironment | LogicalOpNode | Sequence[LogicalOpNode],
    ) -> dict[str, PlainJsonValue]:
        from mindie_agent.sim.agent.expert import (
            OperatorFormulaOperand,
            OperatorFormulaSpec,
            evaluate_operator_formula,
        )
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
        from mindie_agent.sim.primitives import load_primitives

        def _extract_ops(
            target: _CleanExecutionEnvironment | LogicalOpNode | Sequence[LogicalOpNode],
        ) -> tuple[LogicalOpNode, ...]:
            if isinstance(target, LogicalOpNode):
                return (target,)
            if isinstance(target, Sequence) and all(isinstance(op, LogicalOpNode) for op in target):
                return tuple(target)
            raise ValueError("simulate_native_call_requires_logical_op")

        if isinstance(first, _CleanExecutionEnvironment):
            hw = first.machine
            ops = _extract_ops(second)
        elif isinstance(second, _CleanExecutionEnvironment):
            hw = second.machine
            ops = _extract_ops(first)
        else:
            raise ValueError("simulate_native_call_requires_execution_environment")
        if not ops:
            raise ValueError("simulate_native_call_requires_logical_op")
        table = load_primitives(hw.sku)
        reports = []
        for op in ops:
            work = op.execution.lowering.resource_work.value if op.execution.lowering.resource_work.present else None
            inputs = tuple(
                OperatorFormulaOperand(t.name, t.shape, t.dtype)
                for t in op.logical_inputs
                if t.shape
            )
            outputs = tuple(
                OperatorFormulaOperand(t.name, t.shape, t.dtype)
                for t in op.logical_outputs
                if t.shape
            )
            formula = OperatorFormulaSpec(
                name=op.op_id,
                equations=(f"{op.semantic_kind}({op.op_id})",),
                inputs=inputs,
                outputs=outputs,
                matrix_flops=work.aic_flops if work is not None else (),
                vector_ops_fp32=work.aiv_ops if work is not None else 0.0,
            )
            reports.append(evaluate_operator_formula(formula, hw, primitive_table=table))
        total_us = sum(report.resource_limit_us for report in reports)
        est = reports[-1]
        return {
            "op_id": ops[0].op_id,
            "duration_us": total_us,
            "duration_ms": total_us / 1_000.0,
            "dominant_pipe": est.dominant_pipe,
            "binding_state": est.binding_state,
            "admission_tier": est.admission_tier,
        }

    return SimExportServices(
        list_model_catalog=model_catalog,
        compose_case=compose_case,
        export_structure=export_structure,
        compare_cohorts=compare_cohorts,
        execution_environment=execution_environment,
        op_spec=op_spec,
        simulate_native_call=simulate_native_call,
        parse_launch=parse_launch,
        validate_case=validate_case,
    )


def launch_bench_ranks(
    commands: tuple[tuple[str, ...], ...], env: Mapping[str, str], workspace: Path, timeout_s: int,
) -> None:
    """Start all participating ranks under one deadline and collect bounded diagnostics."""
    import sys
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from mindie_agent.core.process import ProcessSpec, new_cancellation_token, run_owned
    from mindie_agent.sim.schema.common import ModelingError

    deadline = Deadline.from_timeout(timeout_s)
    cancellation = new_cancellation_token()
    world = len(commands)
    distributed = {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(_allocate_loopback_port())} if world > 1 else {}

    def launch(rank: int, command: tuple[str, ...]) -> None:
        rank_env = {**env, **distributed, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world)}
        try:
            result = run_owned(ProcessSpec(
                (sys.executable, "-B", "-m", "mindie_agent.profiler", *command), deadline,
                env_overrides=tuple(rank_env.items()), cancel_token=cancellation,
            ))
        except TimeoutError:
            raise
        except OSError as exc:
            raise ModelingError(f"profiler_bench_os_error:{exc}") from exc
        (workspace / f"rk{rank}.out.log").write_bytes(result.stdout)
        (workspace / f"rk{rank}.err.log").write_bytes(result.stderr)
        if result.timed_out:
            raise TimeoutError(f"profiler_bench_timeout:{timeout_s}s:rank={rank}")
        if result.exit_code not in (0, 2):  # Partial ABI rejection still writes a receipt.
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ModelingError(f"profiler_bench_failed:rank={rank}:rc={result.exit_code}:{detail}")

    with ThreadPoolExecutor(max_workers=world) as ranks:
        futures = [ranks.submit(launch, rank, command) for rank, command in enumerate(commands)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            cancellation.cancel()
