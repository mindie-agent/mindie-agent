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
from typing import Any, Literal

from mindie_agent.contracts.capture_evidence import CaptureModeProvenance, DvfsEvidence
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError

from .api import (
    HttpCaptureReceipt,
    IntegrationBudget,
    IntegrationRequest,
    IntegrationTarget,
    ProfilerHardware,
)


def resolve_hardware_sku(sku: str) -> str | None:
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
    from mindie_agent.profiler.cli.reconcile import use_sim_reconcile_bridge
    from mindie_agent.profiler.sim_export import use_sim_export_services

    from .context import guard_resource_write
    from .profile_analysis import run_analysis_cli

    def reconcile(args: Namespace) -> dict[str, object]:
        from .reconciliation_bridge import reconcile_case_from_cli_args

        return reconcile_case_from_cli_args(args)

    with use_sim_export_services(_sim_export_services()), use_sim_reconcile_bridge(reconcile):
        return profiler_cli(
            argv, guard_write=guard_resource_write, run_remote=run_remote_fabric_probe, run_analysis=run_analysis_cli,
        )


def run_remote_fabric_probe(
    argv: tuple[str, ...], host: str, timeout_s: float | None, *, as_json: bool, stdout: Any
) -> int:
    from mindie_agent.core.cli_kit import emit_error_result, normalize_exit_code
    from mindie_agent.core.outcome import ExitCode, MindieCoreError
    from mindie_agent.profiler.cli.main import _emit_readonly_result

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


def _sim_export_services():
    from mindie_agent.profiler.sim_export import SimExportServices

    from .context import parse_launch_script

    def compose_case(*args, **kwargs):
        from mindie_agent.sim.compose import compose_case

        return compose_case(*args, **kwargs)

    def validate_case(case: Mapping[str, Any]) -> None:
        from mindie_agent.sim.prediction.structure import parse_case

        parse_case(case)

    def export_structure(case, **kwargs):
        from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
        from mindie_agent.sim.prediction.structure import parse_case
        from mindie_agent.sim.public import api as _api  # noqa: F401 - initialize Sim SDK
        from mindie_agent.sim.public.structure import export_structure

        # The profiler exports its declaration in the case. Regeneration must
        # preserve an explicit structural probe without overriding a caller's mode.
        parsed = parse_case(case)
        probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
        if parsed.runtime.admission.stage_e_admission_mode == probe and "admission_mode" not in kwargs:
            kwargs["admission_mode"] = probe
        return export_structure(parsed, **kwargs)

    def compare_cohorts(*args, **kwargs):
        from mindie_agent.sim.cohort_accuracy import compare_cohorts
        from mindie_agent.sim.public import api as _api  # noqa: F401 - initialize Sim SDK

        return compare_cohorts(*args, **kwargs)

    def execution_environment():
        from mindie_agent.sim.public import ExecutionEnvironment

        return ExecutionEnvironment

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

    def simulate_native_call(*args, **kwargs):
        from mindie_agent.sim.public import simulate_native_call

        return simulate_native_call(*args, **kwargs)

    return SimExportServices(
        list_model_catalog=model_catalog,
        compose_case=compose_case,
        export_structure=export_structure,
        compare_cohorts=compare_cohorts,
        execution_environment=execution_environment,
        op_spec=op_spec,
        simulate_native_call=simulate_native_call,
        parse_launch=parse_launch_script,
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
