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
import time
import urllib.parse
import uuid
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError

if TYPE_CHECKING:
    from mindie_agent.contracts.capture_evidence import CaptureModeProvenance, DvfsEvidence

    from .api import (
        HttpCaptureReceipt,
        ProfilerHardware,
    )

_JsonScalar: TypeAlias = None | bool | int | float | str
_PlainJsonValue: TypeAlias = _JsonScalar | list["_PlainJsonValue"] | dict[str, "_PlainJsonValue"]


def resolve_hardware_sku(sku: str) -> str | None:
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.profiler.abi.hardware_presets import resolve_hardware_sku as resolve
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    try:
        return resolve(sku)
    except ProfilerUsageError as exc:
        record_degraded("profiler_hardware_sku_unresolved", str(exc), component="integrations.profiler")
        return None


def describe_hardware(sku: str) -> ProfilerHardware:
    from mindie_agent.profiler.abi.hardware_presets import (
        resolve_chip_topology,
        resolve_hardware_peaks,
    )
    from mindie_agent.profiler.sources.assets import data_file

    from .api import ProfilerHardware

    topology = resolve_chip_topology(sku)
    peaks = resolve_hardware_peaks(sku)
    configs = json.loads(data_file("ascend_hardware_presets.json").read_text(encoding="utf-8"))
    config = configs["skus"][topology.sku]
    return ProfilerHardware(
        sku=topology.sku,
        architecture=topology.arch,
        memory_bytes=config.get("memory_bytes"),
        hbm_bytes_per_s=peaks["hbm_peak_bytes_per_s"],
        vector_ops_per_s=peaks["vector_peak_ops_per_s"],
        l2_bytes_per_die=topology.l2_bytes_per_die,
        dies_per_package=topology.dies_per_package,
        compute_peaks=peaks["compute_peaks"],
        topology_preset=config.get("topology_preset"),
    )


def run_cli(argv: Sequence[str]) -> int:
    from mindie_agent.profiler.cli.main import run_cli as profiler_cli

    args = list(argv)
    if not args or args[0] in {"-h", "--help", "-V", "--version", "--schema"}:
        return profiler_cli(args)

    from mindie_agent.profiler.cli.reconcile import use_sim_reconcile_bridge
    from mindie_agent.profiler.sim_export import use_sim_export_services

    from .context import guard_resource_write
    from .profile_analysis import run_analysis_cli

    def reconcile(args: Namespace) -> dict[str, object]:
        from .reconciliation_bridge import reconcile_case_from_cli_args

        return reconcile_case_from_cli_args(args)

    with use_sim_export_services(_sim_export_services()), use_sim_reconcile_bridge(reconcile):
        return profiler_cli(
            args, guard_write=guard_resource_write, run_remote=run_remote_fabric_probe, run_analysis=run_analysis_cli,
        )


def run_remote_fabric_probe(
    argv: tuple[str, ...], host: str, timeout_s: float | None, *, as_json: bool, stdout: Any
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


def _valid_fabric_probe_result(argv: Sequence[str], payload: Mapping[str, Any]) -> bool:
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.profiler.bench.campaign_store import CAMPAIGN_SCHEMA, verify_seal
    from mindie_agent.profiler.bench.fabric_probe import PLAN_SCHEMA, PROFILE_SCHEMA
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    flags = {token.partition("=")[0] for token in argv if token.startswith("--")}
    schema = payload.get("schema")
    if "--samples" in flags:
        return (
            schema == PROFILE_SCHEMA and payload.get("status") == "calibrated"
            and isinstance(payload.get("tiers"), Mapping)
        )
    if "--script" in flags:
        return (
            schema == "mindie-fabric-probe-script/2" and payload.get("status") == "ok"
            and payload.get("syntax_ok") is True and isinstance(payload.get("script"), str)
            and bool(payload["script"].strip())
        )
    if "--campaign-dir" in flags:
        if schema != CAMPAIGN_SCHEMA or not isinstance(payload.get("cases"), list):
            return False
        try:
            return verify_seal(payload, "campaign_sha256")
        except ProfilerUsageError as exc:
            record_degraded("fabric_probe_seal_invalid", str(exc), component="integrations.profiler")
            return False
    return (
        schema == PLAN_SCHEMA and payload.get("status") in ("admitted", "unmeasured")
        and isinstance(payload.get("plan_id"), str) and bool(payload["plan_id"])
        and type(payload.get("world_size")) is int and payload["world_size"] > 0
    )


def build_capture_command(mode: str, **options: Any) -> dict[str, Any]:
    from mindie_agent.profiler.cli.capture import build_capture_command as build

    return build(mode, **options)


def run_inplace_profile_analysis(trace_dir: str | Path, **options: Any) -> dict[str, Any]:
    from .profile_analysis import run_inplace_profile_analysis as analyze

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
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute canonical `S-ENV-1` `env-<sku>-cann<ver>-<sha16>` fingerprint lazily via `mindie_profiler`."""
    from mindie_agent.profiler.bench import env_fingerprint as prof_env

    base: dict[str, Any] = {
        "sku": sku or "unknown",
        "soc_arch": soc_arch or prof_env.infer_soc_arch(sku),
        "cann_version": cann_version or "unknown",
        "driver_version": driver_version or "unknown",
        "cache_partition": cache_partition,
    }
    if timing_protocol_id:
        base["timing_protocol_id"] = timing_protocol_id
    if framework_name:
        base["framework_name"] = framework_name
    if framework_version:
        base["framework_version"] = framework_version
    if overrides:
        base.update(overrides)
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


def _http_error_reason_from_collect(raw_result: Mapping[str, Any]) -> str | None:
    http_status = raw_result.get("http_status")
    err = raw_result.get("error")
    if isinstance(err, Mapping):
        code = str(err.get("code") or "").strip()
        msg = str(err.get("message") or "").strip()
        if code == "http_rejected" and http_status is not None:
            return f"http_status_{http_status}"
        if code and msg:
            return f"{code}:{msg}"
        return code or msg or None
    if err:
        return str(err)
    return None


def _http_receipt_from_collect_result(
    action: Literal["start", "stop"],
    resolved_endpoint: str,
    execution_id: str,
    raw_result: Mapping[str, Any],
) -> HttpCaptureReceipt:
    "Project `mindie_agent.profiler.capture.collect` action result into frozen `HttpCaptureReceipt`."
    from .api import HttpCaptureReceipt

    raw_status = str(raw_result.get("status") or "failed")
    raw_http_status = raw_result.get("http_status")
    http_status = int(raw_http_status) if isinstance(raw_http_status, int) else None
    sent = bool(raw_result.get("sent"))
    body_excerpt = str(raw_result.get("body") or "")[:512]
    if raw_status == "ok":
        return HttpCaptureReceipt(
            action=action,
            endpoint=resolved_endpoint,
            execution_id=execution_id,
            outcome=OutcomeState.SUCCEEDED,
            http_status=http_status,
            request_dispatched=True,
            retry_forbidden=True,
            body_excerpt=body_excerpt,
            error_reason=None,
        )
    if raw_status == "unknown":
        return HttpCaptureReceipt(
            action=action,
            endpoint=resolved_endpoint,
            execution_id=execution_id,
            outcome=OutcomeState.UNKNOWN,
            http_status=http_status,
            request_dispatched=True,
            retry_forbidden=True,
            body_excerpt=body_excerpt,
            error_reason=_http_error_reason_from_collect(raw_result) or "uncertain_after_dispatch",
        )
    return HttpCaptureReceipt(
        action=action,
        endpoint=resolved_endpoint,
        execution_id=execution_id,
        outcome=OutcomeState.FAILED,
        http_status=http_status,
        request_dispatched=sent,
        retry_forbidden=True,
        body_excerpt=body_excerpt,
        error_reason=_http_error_reason_from_collect(raw_result) or "pre_dispatch_failed",
    )


def _build_collect_window_injection(
    collect_mod: Any,
    *,
    base_endpoint: str,
    execution_id: str,
    profile_dir: str | Path,
    framework: str,
    profiler: str,
    profiler_config_json: str | None,
    serve_args: Sequence[str] | None,
) -> Any:
    if serve_args is not None:
        return collect_mod.profile_window_from_serve_args(
            list(serve_args),
            endpoint=base_endpoint,
            execution_id=execution_id,
            environ={},
        )
    if profiler_config_json is not None:
        return collect_mod.profile_window_from_serve_args(
            ["--profiler-config", profiler_config_json],
            endpoint=base_endpoint,
            execution_id=execution_id,
            environ={},
        )
    return collect_mod.ProfileWindowInjection(
        enabled=True,
        framework=framework,
        profiler=profiler,
        profile_dir=str(profile_dir or "./profile"),
        endpoint=base_endpoint,
        execution_id=execution_id,
        source="bridge",
    )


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
    workload_fn: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
    controller_cls: type[Any] | None = None,
    reconcile_state: Literal["open", "closed", "failed"] | None = None,
    reconcile_evidence: str | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Execute one honest start -> workload -> stop HTTP profile window via lazy `ProfileController`."""
    from mindie_agent.profiler.capture import collect as prof_collect

    base_endpoint = _normalize_http_base_endpoint(endpoint)
    exec_id = (execution_id or f"prof-{uuid.uuid4().hex[:12]}").strip()
    rec_path = Path(receipt_path) if receipt_path is not None else None
    cls = controller_cls or prof_collect.ProfileController

    injection = _build_collect_window_injection(
        prof_collect,
        base_endpoint=base_endpoint,
        execution_id=exec_id,
        profile_dir=profile_dir,
        framework=framework,
        profiler=profiler,
        profiler_config_json=profiler_config_json,
        serve_args=serve_args,
    )
    if rec_path is not None and rec_path.is_file() and controller_cls is None:
        controller = cls.from_receipt(rec_path, timeout=timeout_s)
        restored = controller.window
        mismatched = [
            key for key in ("endpoint", "profile_dir", "framework", "profiler")
            if getattr(restored, key) != getattr(injection, key)
        ]
        if execution_id is not None and restored.execution_id != exec_id:
            mismatched.append("execution_id")
        if mismatched:
            raise ValueError("profile receipt identity mismatch: " + ", ".join(mismatched))
        exec_id = restored.execution_id
    else:
        controller = cls(
            injection,
            timeout=timeout_s,
            receipt_path=rec_path,
            persist=rec_path is not None,
        )

    if reconcile_state is not None and reconcile_evidence:
        controller.reconcile(reconcile_state, evidence=reconcile_evidence)

    limits = prof_collect.profile_iteration_options("start_profile", delay_iterations, max_iterations)
    start_raw = controller.start(**limits)
    start_receipt = _http_receipt_from_collect_result(
        "start",
        _resolve_http_capture_endpoint(endpoint, "start"),
        exec_id,
        start_raw,
    )
    if start_raw.get("status") == "unknown":
        reconcile_hint = {
            "phase": "start_profile",
            "endpoint": base_endpoint,
            "execution_id": exec_id,
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "reconcile": start_raw.get("reconcile"),
        }
        return {
            "status": "unknown",
            "outcome": OutcomeState.UNKNOWN.value,
            "unknown_external": True,
            "reconcile_required": True,
            "phase": "start_profile",
            "execution_id": exec_id,
            "endpoint": base_endpoint,
            "profile_dir": str(controller.window.profile_dir),
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "start_receipt": start_receipt,
            "stop_receipt": None,
            "start_raw": start_raw,
            "stop_raw": None,
            "reconcile_hint": reconcile_hint,
            "error_code": "HTTP_START_UNKNOWN_EXTERNAL",
            "error_reason": start_receipt.error_reason,
            "receipt_warning": start_raw.get("receipt_warning"),
        }

    if start_raw.get("status") != "ok":
        err_obj = start_raw.get("error") if isinstance(start_raw.get("error"), Mapping) else {}
        raw_code = str(err_obj.get("code") or "http_start_failed").upper()
        return {
            "status": "failed",
            "outcome": OutcomeState.FAILED.value,
            "unknown_external": False,
            "reconcile_required": raw_code == "NEEDS_RECONCILIATION",
            "phase": "start_profile",
            "execution_id": exec_id,
            "endpoint": base_endpoint,
            "profile_dir": str(controller.window.profile_dir),
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "start_receipt": start_receipt,
            "stop_receipt": None,
            "start_raw": start_raw,
            "stop_raw": None,
            "reconcile_hint": start_raw.get("reconcile"),
            "error_code": raw_code,
            "error_reason": start_receipt.error_reason,
            "receipt_warning": start_raw.get("receipt_warning"),
        }

    workload_result: Mapping[str, Any] | None = None
    workload_error: str | None = None
    t0 = time.monotonic()
    if workload_fn is not None:
        try:
            workload_result = workload_fn(
                {
                    "endpoint": base_endpoint,
                    "execution_id": exec_id,
                    "profile_dir": str(controller.window.profile_dir),
                }
            )
        except TimeoutError as exc:
            workload_error = f"TimeoutError: {exc}"
        except (OSError, RuntimeError, ValueError) as exc:
            workload_error = f"{type(exc).__name__}: {exc}"
    request_wall_ms = round((time.monotonic() - t0) * 1000.0, 4)

    if export_timeout_s is not None:
        controller.timeout = min(max(0.01, float(export_timeout_s)), 3600.0)
    stop_raw = controller.stop()
    stop_receipt = _http_receipt_from_collect_result(
        "stop",
        _resolve_http_capture_endpoint(endpoint, "stop"),
        exec_id,
        stop_raw,
    )
    warnings = [w for w in (start_raw.get("receipt_warning"), stop_raw.get("receipt_warning")) if w]
    receipt_warning = "; ".join(str(w) for w in warnings) if warnings else None

    if stop_raw.get("status") == "unknown":
        reconcile_hint = {
            "phase": "stop_profile",
            "endpoint": base_endpoint,
            "execution_id": exec_id,
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "profile_dir": str(controller.window.profile_dir),
            "reconcile": stop_raw.get("reconcile"),
        }
        return {
            "status": "unknown",
            "outcome": OutcomeState.UNKNOWN.value,
            "unknown_external": True,
            "reconcile_required": True,
            "phase": "stop_profile",
            "execution_id": exec_id,
            "endpoint": base_endpoint,
            "profile_dir": str(controller.window.profile_dir),
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "start_receipt": start_receipt,
            "stop_receipt": stop_receipt,
            "start_raw": start_raw,
            "stop_raw": stop_raw,
            "workload_result": workload_result,
            "request_wall_ms": request_wall_ms,
            "reconcile_hint": reconcile_hint,
            "error_code": "HTTP_STOP_UNKNOWN_EXTERNAL",
            "error_reason": stop_receipt.error_reason,
            "receipt_warning": receipt_warning,
        }

    if stop_raw.get("status") != "ok":
        err_obj = stop_raw.get("error") if isinstance(stop_raw.get("error"), Mapping) else {}
        raw_code = str(err_obj.get("code") or "http_stop_failed").upper()
        return {
            "status": "failed",
            "outcome": OutcomeState.FAILED.value,
            "unknown_external": False,
            "reconcile_required": False,
            "phase": "stop_profile",
            "execution_id": exec_id,
            "endpoint": base_endpoint,
            "profile_dir": str(controller.window.profile_dir),
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "start_receipt": start_receipt,
            "stop_receipt": stop_receipt,
            "start_raw": start_raw,
            "stop_raw": stop_raw,
            "workload_result": workload_result,
            "request_wall_ms": request_wall_ms,
            "error_code": raw_code,
            "error_reason": stop_receipt.error_reason,
            "receipt_warning": receipt_warning,
        }

    if workload_error is not None:
        return {
            "status": "failed",
            "outcome": OutcomeState.FAILED.value,
            "unknown_external": False,
            "reconcile_required": False,
            "phase": "workload",
            "execution_id": exec_id,
            "endpoint": base_endpoint,
            "profile_dir": str(controller.window.profile_dir),
            "receipt_path": str(rec_path) if rec_path is not None else None,
            "start_receipt": start_receipt,
            "stop_receipt": stop_receipt,
            "start_raw": start_raw,
            "stop_raw": stop_raw,
            "request_wall_ms": request_wall_ms,
            "error_code": "HTTP_WORKLOAD_FAILED",
            "error_reason": workload_error,
            "receipt_warning": receipt_warning,
        }

    return {
        "status": "completed",
        "outcome": OutcomeState.SUCCEEDED.value,
        "unknown_external": False,
        "reconcile_required": False,
        "phase": "completed",
        "execution_id": exec_id,
        "endpoint": base_endpoint,
        "profile_dir": str(controller.window.profile_dir),
        "receipt_path": str(rec_path) if rec_path is not None else None,
        "start_receipt": start_receipt,
        "stop_receipt": stop_receipt,
        "start_raw": start_raw,
        "stop_raw": stop_raw,
        "workload_result": workload_result,
        "request_wall_ms": request_wall_ms,
        "receipt_warning": receipt_warning,
    }


def load_env_fingerprint() -> Any:
    return importlib.import_module('mindie_agent.profiler.bench.env_fingerprint')


def load_profile_plans() -> Any:
    return importlib.import_module('mindie_agent.profiler.bench.profile_plans')


def load_abi_portable() -> Any:
    return importlib.import_module('mindie_agent.profiler.bench.abi_portable')


def load_fabric_probe_fit() -> Any:
    return importlib.import_module('mindie_agent.profiler.bench.fabric_probe_fit')


def collect_stack_fingerprint_and_abi(payload: Mapping[str, Any]) -> dict[str, Any]:
    from mindie_agent.profiler.bench import env_fingerprint as ef
    from mindie_agent.profiler.bench.abi import collect_abi_summary

    env_doc = ef.collect_stack_fingerprint(
        framework=str(payload["framework"]),
        cann=payload.get("cann"),
        sku=payload.get("sku"),
        allow_npu_smi=bool(payload.get("allow_npu_smi", True)),
    )
    return {
        "env": env_doc,
        "abi_summary": collect_abi_summary(env_doc.get("soc_arch")),
        "topology": {
            "sku": env_doc.get("sku"),
            "soc_arch": env_doc.get("soc_arch"),
            "dies_per_package": env_doc.get("dies_per_package", 1),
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


def load_fabric_probe():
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

    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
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
    cancel_token: Any | None,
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
    report: Mapping[str, Any],
) -> tuple[DvfsEvidence, CaptureModeProvenance, bool | None]:
    """Project typed DVFS and capture-mode contracts from a C7 profile summary report."""
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _report_capture_provenance

    return _report_capture_provenance(report)


def analyze_trace_for_calibration(
    trace_target: str | Path,
    *,
    timeout_s: float,
    selection: Literal["auto_step", "full_range"] = "auto_step",
) -> dict[str, Any]:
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
    if selection == "auto_step" and report.get("aggregate_only") is True:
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


def model_catalog() -> dict[str, Any]:
    """Return canonical Sim model and preset keys with their aliases."""
    from mindie_agent.sim.model_catalog import (
        ARCHITECTURE_PRESET_ALIASES,
        ARCHITECTURE_PRESET_CATALOG,
        CATALOG_MODEL_KEYS,
        MODEL_ALIASES,
    )

    return {
        "catalog_keys": sorted(CATALOG_MODEL_KEYS),
        "preset_keys": sorted(ARCHITECTURE_PRESET_CATALOG),
        "aliases": {**ARCHITECTURE_PRESET_ALIASES, **MODEL_ALIASES},
    }


def _json_int_or(value: object, default: int) -> int:
    if isinstance(value, (int, float)):
        return int(value) or default
    if isinstance(value, str) and value.strip():
        return int(value) or default
    return default


def _json_opt_int(value: object) -> int | None:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip():
        return int(value)
    return None


def _json_opt_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        return float(value)
    return None


def _sim_export_services():
    from dataclasses import dataclass

    from mindie_agent.profiler.sim_export import SimExportServices

    if TYPE_CHECKING:
        from mindie_agent.sim.ir import ResolvedHardwareEnv
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
        from mindie_agent.sim.ir.total_values import JsonValue
        from mindie_agent.sim.schema.json_wire import JsonTree, PlainJsonValue
        from mindie_agent.sim.spec import CompositionReceipt, GraphCaptureMode, SimulationSpec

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
            origins[entry.field_path] = entry.source_ref or entry.source
            if entry.source == "launch_env" and entry.source_ref:
                env_vars[entry.source_ref] = entry.raw_value or entry.value
            if entry.field_path == "opt.graph_capture" and entry.source_ref == "--enforce-eager":
                origins["enforce_eager"] = "--enforce-eager"
            if entry.source_ref.startswith("compilation_config."):
                compilation_config[entry.source_ref.removeprefix("compilation_config.")] = entry.raw_value or entry.value
            if entry.source_ref.startswith("speculative_config."):
                speculative_config[entry.source_ref.removeprefix("speculative_config.")] = entry.raw_value or entry.value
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
        if is_set(spec.speculation.method):
            speculative_config.setdefault("method", spec.speculation.method)
        if is_set(spec.speculation.proposal_tokens):
            speculative_config.setdefault("num_speculative_tokens", spec.speculation.proposal_tokens)
        # Re-read raw JSON flag values such as cudagraph_capture_sizes recorded in unconsumed_flags.
        for item in receipt.unconsumed_flags:
            if item.flag.startswith("compilation_config."):
                key = item.flag.removeprefix("compilation_config.")
                try:
                    parsed_val: JsonTree = json.loads(item.raw_value)
                    compilation_config[key] = parsed_val
                except ValueError:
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
        model_arg: str | Path | Mapping[str, JsonTree],
        hardware: str | None = None,
        **kwargs: JsonTree,
    ) -> dict[str, PlainJsonValue]:
        """Compose a canonical 5-section Case dict via clean-sheet ``sim.spec`` + ``sim.resolve``."""
        from dataclasses import replace as _dc_replace
        from tempfile import TemporaryDirectory

        from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
        from mindie_agent.sim.backends import ascend_profiles, resolve_ascend_sku
        from mindie_agent.sim.catalog.hf_config import lookup_exact_quant_preset
        from mindie_agent.sim.catalog.loading import load_model
        from mindie_agent.sim.ir.total_values import Slot
        from mindie_agent.sim.resolve.scenario import (
            DEFAULT_GPU_MEMORY_UTILIZATION,
            _apply_expert_model_overrides,
            _default_ranks_per_node,
            _narrow_arch,
        )
        from mindie_agent.sim.resolve.stack_rules import (
            DEFAULT_STACK_ID,
            DEFAULT_STACK_PIN,
            resolve_stack_profile,
        )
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
        from mindie_agent.sim.schema.json_wire import plain_json_value, project_json
        from mindie_agent.sim.schema.model_types import QuantSpec
        from mindie_agent.sim.spec import (
            UNSET,
            ExpertOverrides,
            OptimizationSpec,
            ParallelSpec,
            SpeculationSpec,
            WorkloadSpec,
        )
        from mindie_agent.sim.spec.override_codec import parse_spec_method

        hardware = str(hardware or kwargs.get("hardware") or "Ascend910_9362")
        canonical_sku, _ = resolve_ascend_sku(hardware)
        hw_profile = ascend_profiles().get(canonical_sku)
        if hw_profile is None:
            raise ValueError(f"unknown_hardware_sku:{hardware}")
        arch_family = _narrow_arch(str(hw_profile.get("architecture") or ""), canonical_sku)
        ranks_per_node = _default_ranks_per_node(arch_family)

        tp = _json_int_or(kwargs.get("tp"), 1)
        dp = _json_int_or(kwargs.get("dp"), 1)
        ep = _json_int_or(kwargs.get("ep"), 1)
        pp = _json_int_or(kwargs.get("pp"), 1)
        pcp = _json_int_or(kwargs.get("pcp"), 1)
        dcp = _json_int_or(kwargs.get("dcp"), 1)
        sp_arg = kwargs.get("sp")
        flashcomm1_arg = kwargs.get("enable_flashcomm1")
        world = max(1, tp * dp * pp * pcp)
        raw_gm = str(kwargs.get("graph_capture_mode") or "none").lower()
        cap_mode: GraphCaptureMode = (
            "eager"
            if raw_gm in {"none", "eager"}
            else ("piecewise" if raw_gm in {"piecewise", "full_and_piecewise"} else "full")
        )
        layers = _json_opt_int(kwargs.get("layers"))
        n_routed = _json_opt_int(kwargs.get("n_routed_experts"))
        top_k = _json_opt_int(kwargs.get("num_experts_per_tok"))
        promote = kwargs.get("promote_dense_to_moe")

        def _load_model_spec(model_ref: str):
            loaded = load_model(model_ref)
            expert = ExpertOverrides(
                layers=layers if layers is not None else UNSET,
                n_routed_experts=n_routed if n_routed is not None else UNSET,
                num_experts_per_tok=top_k if top_k is not None else UNSET,
                promote_dense_to_moe=bool(promote) if promote is not None else UNSET,
            )
            return _apply_expert_model_overrides(loaded, expert, [])

        if isinstance(model_arg, Mapping):
            with TemporaryDirectory(prefix="mindie-prof-model-") as stage:
                cfg = Path(stage) / "config.json"
                cfg.write_text(json.dumps(dict(model_arg), allow_nan=False), encoding="utf-8")
                model_spec = _load_model_spec(str(cfg))
        else:
            model_spec = _load_model_spec(str(model_arg))

        par_spec = ParallelSpec(
            tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp,
            sp=bool(sp_arg) if sp_arg is not None else UNSET,
        )
        opt_spec = OptimizationSpec(
            quant=str(kwargs["quant"]) if kwargs.get("quant") else UNSET,
            kv_cache_dtype=str(kwargs["kv_cache_dtype"]) if kwargs.get("kv_cache_dtype") else UNSET,
            graph_capture=cap_mode,
            flashcomm1=bool(flashcomm1_arg) if flashcomm1_arg is not None else UNSET,
        )
        mtp_prop = _json_opt_int(kwargs.get("mtp_proposal_tokens"))
        mtp_acc = _json_opt_float(kwargs.get("mtp_acceptance_length"))
        draft_len = _json_opt_int(kwargs.get("draft_max_model_len"))
        spec_spec = SpeculationSpec(
            method=(
                parse_spec_method(str(kwargs["spec_method"]), "speculation.method")
                if kwargs.get("spec_method")
                else UNSET
            ),
            proposal_tokens=mtp_prop if mtp_prop else UNSET,
            acceptance_length=mtp_acc if mtp_acc else UNSET,
            draft_max_model_len=draft_len if draft_len else UNSET,
        )
        prompt_opt = _json_opt_int(kwargs.get("prompt_tokens"))
        output_opt = _json_opt_int(kwargs.get("output_tokens"))
        conc_opt = _json_opt_int(kwargs.get("concurrency"))
        prefix_opt = _json_opt_int(kwargs.get("prefix_tokens"))
        block_opt = _json_opt_int(kwargs.get("block_size"))
        max_len_opt = _json_opt_int(kwargs.get("max_model_len"))
        max_seqs_opt = _json_opt_int(kwargs.get("max_num_seqs"))
        max_batched_opt = _json_opt_int(kwargs.get("max_num_batched_tokens"))
        wl_spec = WorkloadSpec(
            prompt_tokens=prompt_opt if prompt_opt else 128,
            output_tokens=output_opt if output_opt else 8,
            concurrency=conc_opt if conc_opt else 1,
            prefix_tokens=prefix_opt if prefix_opt is not None else UNSET,
            block_size=block_opt if block_opt else UNSET,
            max_model_len=max_len_opt if max_len_opt else UNSET,
            max_num_seqs=max_seqs_opt if max_seqs_opt else UNSET,
            max_num_batched_tokens=max_batched_opt if max_batched_opt else UNSET,
            chunked_prefill=bool(kwargs["enable_chunked_prefill"]) if kwargs.get("enable_chunked_prefill") is not None else UNSET,
            async_scheduling=bool(kwargs["async_scheduling"]) if kwargs.get("async_scheduling") is not None else UNSET,
            prefix_cache=True if kwargs.get("prefix_cache_mode") == "shared" else UNSET,
        )
        traits = extract_model_traits(model_spec)
        stack_profile = resolve_stack_profile(DEFAULT_STACK_ID, DEFAULT_STACK_PIN)
        solved_par, _, _ = solve_parallel_topology(par_spec, world, model_spec)
        solved_spec, _, _ = solve_speculation_geometry(traits, spec_spec, stack_profile)
        solved_blk, _, _ = solve_block_geometry(traits, wl_spec, stack_profile, solved_spec.proposal_tokens)
        solved_quant, _, _ = solve_quant_binding(model_spec, opt_spec, arch_family)
        solved_cap, _, _ = solve_capture_plan(opt_spec, wl_spec, stack_profile, solved_spec.verify_width)

        cur_quant = model_spec.quant.value if model_spec.quant.present else QuantSpec(name="bf16")
        updated_quant = cur_quant
        if kwargs.get("quant"):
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
        if kwargs.get("kv_cache_dtype") and solved_quant.kv_cache_dtype != updated_quant.kv_dtype:
            updated_quant = _dc_replace(updated_quant, kv_dtype=solved_quant.kv_cache_dtype)
        if not model_spec.quant.present or updated_quant != cur_quant:
            model_spec = _dc_replace(model_spec, quant=Slot.of(updated_quant))

        model_wire = plain_json_value(project_json(model_spec))
        assert isinstance(model_wire, dict)
        effective_sp = bool(solved_par.sp or flashcomm1_arg is True)
        cann_by_arch = {"A2": "8.3", "A3": "9.3", "A5": "9.3"}
        cann_version = cann_by_arch.get(arch_family)
        decode_buckets: list[PlainJsonValue] = list(solved_cap.decode_capture_buckets)
        piecewise_buckets: list[PlainJsonValue] = list(solved_cap.piecewise_capture_buckets)
        runtime_dict: dict[str, PlainJsonValue] = {
            "max_num_seqs": max_seqs_opt if max_seqs_opt else DEFAULT_MAX_NUM_SEQS,
            "max_num_batched_tokens": (
                max_batched_opt if max_batched_opt else DEFAULT_MAX_NUM_BATCHED_TOKENS
            ),
            "max_model_len": max_len_opt if max_len_opt else (model_spec.max_position_embeddings or 32768),
            "kv_block_size": solved_blk.allocator_block_size,
            "enable_chunked_prefill": bool(kwargs["enable_chunked_prefill"]) if "enable_chunked_prefill" in kwargs else True,
            "async_scheduling": bool(kwargs["async_scheduling"]) if "async_scheduling" in kwargs else False,
            "gpu_memory_utilization": DEFAULT_GPU_MEMORY_UTILIZATION,
            "graph_capture_mode": raw_gm,
            "graph_capture_keys": decode_buckets,
            "piecewise_capture_keys": piecewise_buckets,
            "parallel": {"tp": tp, "dp": dp, "ep": ep, "pp": pp, "cp": dcp, "pcp": pcp},
            "admission": {
                "stage_e_admission_mode": SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value,
                "production_prediction": True,
                "diagnostic_mode": False,
            },
            "environment": {
                "cann_version": cann_version if cann_version is not None else "9.3",
            },
            "speculative_input": {
                "num_speculative_tokens": solved_spec.proposal_tokens,
                "num_speculative_tokens_declared": solved_spec.proposal_tokens > 0,
                "draft_mode": solved_spec.method if solved_spec.method != "none" else "",
            },
            "kernels": (
                {"sequence_parallel": {"implementation": "stack_sequence_parallel"}}
                if effective_sp
                else {}
            ),
            "metadata": {
                "sp": effective_sp,
                "execution_policy": {"automatic_optional_fusions": False},
                "single_spine": {
                    "contract_inputs": {
                        "requested_options": {
                            "enable_prefix_caching": kwargs.get("prefix_cache_mode") == "shared",
                        },
                        "field_origins": {},
                    },
                },
            },
        }
        from mindie_agent.sim.backends.ascend import normalize_ascend_machine

        machine_decl: dict[str, JsonValue] = {
            "backend": "ascend",
            "sku": canonical_sku,
            "num_devices": world,
        }
        topo_preset = kwargs.get("topology_preset")
        if isinstance(topo_preset, str) and topo_preset.strip():
            machine_decl["topology_preset"] = topo_preset.strip()
        normalized_machine = plain_json_value(normalize_ascend_machine(machine_decl))
        machine_wire: dict[str, PlainJsonValue] = (
            dict(normalized_machine)
            if isinstance(normalized_machine, dict)
            else {
                "backend": "ascend",
                "sku": canonical_sku,
                "architecture": arch_family,
                "num_devices": world,
                "ranks_per_node": ranks_per_node,
            }
        )
        machine_wire.setdefault("architecture", arch_family)
        machine_wire.setdefault("ranks_per_node", ranks_per_node)
        prompt_t = prompt_opt if prompt_opt else 128
        output_t = output_opt if output_opt else 8
        prefix_t = prefix_opt if prefix_opt else 0
        conc = conc_opt if conc_opt else 1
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

    _ALLOWED_CASE_RUNTIME_KEYS: frozenset[str] = frozenset({
        "max_num_seqs", "max_num_batched_tokens", "max_model_len", "kv_block_size",
        "enable_chunked_prefill", "async_scheduling", "gpu_memory_utilization",
        "graph_capture_mode", "graph_mode", "graph_capture_keys", "piecewise_capture_keys",
        "compilation_config", "parallel", "admission", "environment", "speculative_input",
        "kernels", "metadata", "profiler_provenance", "kv_cache_dtype", "draft_max_model_len",
        "mtp_acceptance_length", "stack_context", "execution_overrides", "sharding_overrides",
        "spine_contract", "sequence_parallel", "enable_prefix_caching",
    })

    def validate_case(case: Mapping[str, JsonTree]) -> None:
        from mindie_agent.sim.backends.ascend import resolve_ascend_sku

        runtime = case.get("runtime")
        if not isinstance(runtime, Mapping):
            raise ValueError("missing_runtime_section")
        unknown = sorted(set(runtime) - _ALLOWED_CASE_RUNTIME_KEYS)
        if unknown:
            raise ValueError(f"unexpected_runtime_fields:{','.join(unknown)}")
        machine = case.get("machine")
        if isinstance(machine, Mapping):
            sku_raw = machine.get("sku")
            if isinstance(sku_raw, str):
                resolve_ascend_sku(sku_raw)

    def export_structure(case: Mapping[str, JsonTree], **kwargs: JsonTree) -> dict[str, PlainJsonValue]:
        from mindie_agent.sim.frontend import admit_and_compile_step, build_logical_graph
        from mindie_agent.sim.resolve import resolve_scenario, resolve_step
        from mindie_agent.sim.spec import (
            DecodeRequest,
            HardwareTarget,
            ParallelSpec,
            PrefillRequest,
            SimulationSpec,
        )
        from mindie_agent.sim.structure.export import project_structure

        validate_case(case)
        raw_machine = case.get("machine")
        machine: Mapping[str, JsonTree] = raw_machine if isinstance(raw_machine, Mapping) else {}
        raw_model = case.get("model")
        model_map: Mapping[str, JsonTree] = raw_model if isinstance(raw_model, Mapping) else {}
        raw_runtime = case.get("runtime")
        runtime: Mapping[str, JsonTree] = raw_runtime if isinstance(raw_runtime, Mapping) else {}
        raw_par = runtime.get("parallel")
        par: Mapping[str, JsonTree] = raw_par if isinstance(raw_par, Mapping) else {}
        tp = _json_int_or(par.get("tp"), 1)
        dp = _json_int_or(par.get("dp"), 1)
        ep = _json_int_or(par.get("ep"), 1)
        pp = _json_int_or(par.get("pp"), 1)
        spec = SimulationSpec(
            model=str(model_map.get("name") or "qwen3-8b"),
            hardware=HardwareTarget(sku=str(machine.get("sku") or "Ascend910_9362"), num_devices=max(1, tp * dp * pp)),
            parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp),
            admission_tier="structural_probe",
        )
        scenario = resolve_scenario(spec)
        phase = str(kwargs["phase"]) if "phase" in kwargs else "prefill"
        tokens = _json_int_or(kwargs.get("tokens"), 1)
        ctx_len = max(1, _json_int_or(kwargs.get("context"), 128))
        req = PrefillRequest(bs=1, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=1, ctx=ctx_len)
        resolved_step = resolve_step(scenario, req)
        if "expand_calls" in kwargs and kwargs["expand_calls"] is False:
            built = build_logical_graph(resolved_step)
            logical_nodes: list[JsonValue] = [
                {
                    "op_id": op.op_id,
                    "family": op.semantic_kind,
                    "symbol": op.semantic_kind,
                    "stream_id": "main",
                }
                for _, rank_ops in built.nodes_by_rank
                for op in rank_ops
            ]
            return project_structure({
                "schema_version": "mindie-model-structure/1",
                "model": scenario.model_spec.name,
                "sku": scenario.hardware.sku,
                "nodes": logical_nodes,
                "spec_digest": resolved_step.spec_digest,
            })
        compiled = admit_and_compile_step(resolved_step, evaluate=False)
        physical_nodes: list[JsonValue] = [
            {
                "op_id": op.occurrence_key[3],
                "family": op.family,
                "symbol": op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id,
                "stream_id": op.stream_id,
            }
            for _, rank_ops in compiled.physical_plan.kernels_by_rank
            for op in rank_ops
        ]
        return project_structure({
            "schema_version": "mindie-model-structure/1",
            "model": scenario.model_spec.name,
            "sku": scenario.hardware.sku,
            "nodes": physical_nodes,
            "spec_digest": compiled.build_result.step.spec_digest,
            "realized_execution_sha256": compiled.realized_execution_sha256,
        })

    def compare_cohorts(*args, **kwargs):
        from mindie_agent.sim.cohort_accuracy import compare_cohorts

        return compare_cohorts(*args, **kwargs)

    class _CleanExecutionEnvironment:
        def __init__(self, sku: str, env: ResolvedHardwareEnv) -> None:
            self.sku = sku
            self.hardware_env = env

        @classmethod
        def from_hardware(cls, hardware: str, **_kw: object) -> _CleanExecutionEnvironment:
            from mindie_agent.sim.hub.hardware_env import resolve_hardware_env

            return cls(hardware, resolve_hardware_env(hardware, mode="disabled"))

    def execution_environment() -> type[_CleanExecutionEnvironment]:
        return _CleanExecutionEnvironment

    def op_spec() -> type:
        from typing import get_args

        from mindie_agent.sim.ir.bindings import ModelingError, parse_dtype_code
        from mindie_agent.sim.ir.domain_types import OpFamilyId
        from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
        from mindie_agent.sim.ir.op_contracts import OpQuantContract
        from mindie_agent.sim.ir.op_domain_contracts import (
            EMPTY_LOGICAL_OP_ATTRIBUTES,
            LogicalMatrixGeometry,
            LogicalOpAttributes,
            MatrixEpilogueContract,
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

        class _LogicalOpMeta(type):
            """Metaclass factory returning pure-SSA ``LogicalOpNode`` from ``NativeOpSpec`` fields."""

            def __call__(
                cls,
                *,
                op_id: str, family: str, phase: str, stage: int, layer: int,
                requests: Sequence[object], semantic_shape: Sequence[int], local_shape: Sequence[int],
                padded_shape: Sequence[int], launch_shape: Sequence[int], flops: float, hbm_bytes: float,
                mte2_bytes: float, mte3_bytes: float, vector_ops: float, dtype: str,
                matrix_flops: Sequence[tuple[str, float]], metadata: Sequence[tuple[str, object]],
            ) -> LogicalOpNode:
                del semantic_shape, padded_shape, launch_shape
                semantic_family_slot: Slot[OpFamilyId] = EMPTY_SLOT
                if family in kernel_families:
                    semantic_kind: KernelFamily = parse_kernel_family(family)
                else:
                    semantic_kind, semantic_family_slot = "custom", Slot.of(OpFamilyId(family))
                if phase not in roles:
                    raise ModelingError(f"unsupported_ssa_logical_role:{phase}")
                dtype_code = parse_dtype_code(dtype)
                shape = tuple(int(dim) for dim in local_shape)
                aic_entries = [(precisions[dt], float(fl)) for dt, fl in matrix_flops if fl > 0.0 and dt in precisions]
                if not aic_entries and flops > 0.0 and dtype in precisions:
                    aic_entries.append((precisions[dtype], float(flops)))
                hbm_read = float(mte2_bytes) if (mte2_bytes > 0.0 or mte3_bytes > 0.0) else float(hbm_bytes)
                resource_work = ResourceWorkTerms(
                    aic_flops=tuple(aic_entries), aiv_ops=float(vector_ops),
                    mte2_aic_bytes=float(mte2_bytes) if flops > 0.0 else 0.0,
                    mte2_aiv_bytes=0.0 if flops > 0.0 else float(mte2_bytes),
                    mte3_bytes=float(mte3_bytes), hbm_read_bytes=hbm_read, hbm_write_bytes=float(mte3_bytes),
                )
                packed_weight: Slot[int] = EMPTY_SLOT
                matrix_groups: Slot[int] = EMPTY_SLOT
                matrix_epilogue: Slot[MatrixEpilogueContract] = EMPTY_SLOT
                for key, val in metadata:
                    if key == "packed_weight_bytes" and type(val) is int:
                        packed_weight = Slot.of(val)
                    elif key == "matrix_groups" and type(val) is int:
                        matrix_groups = Slot.of(val)
                    elif key == "matrix_epilogue" and isinstance(val, Mapping):
                        matrix_epilogue = Slot.of(MatrixEpilogueContract(
                            row_scale_bytes=float(val["row_scale_bytes"]) if "row_scale_bytes" in val else 0.0,
                            column_scale_bytes=float(val["column_scale_bytes"]) if "column_scale_bytes" in val else 0.0,
                            operations_per_output=float(val["operations_per_output"]) if "operations_per_output" in val else 0.0,
                        ))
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
                        packed_weight_bytes=packed_weight, matrix_epilogue=matrix_epilogue,
                    ),
                    execution=OpExecutionContract(
                        lowering=OpLoweringContract(
                            semantic_family=semantic_family_slot,
                            resource_work=Slot.of(resource_work),
                            matrix_groups=matrix_groups,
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
        **_kwargs: object,
    ) -> dict[str, PlainJsonValue]:
        from mindie_agent.sim.agent.expert import (
            OperatorFormulaOperand,
            OperatorFormulaSpec,
            evaluate_operator_formula,
        )
        from mindie_agent.sim.backends import parse_hardware
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
        from mindie_agent.sim.primitives import load_primitives

        def _extract_ops(
            target: _CleanExecutionEnvironment | LogicalOpNode | Sequence[LogicalOpNode],
        ) -> tuple[LogicalOpNode, ...]:
            if isinstance(target, LogicalOpNode):
                return (target,)
            if isinstance(target, Sequence):
                return tuple(target)
            return ()

        if isinstance(first, _CleanExecutionEnvironment):
            sku = first.sku
            ops = _extract_ops(second)
        else:
            sku = second.sku if isinstance(second, _CleanExecutionEnvironment) else "Ascend910_9362"
            ops = (first,)
        if not ops:
            raise ValueError("simulate_native_call_requires_logical_op")
        hw = parse_hardware({"backend": "ascend", "sku": sku, "num_devices": 1})
        table = load_primitives(sku)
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
