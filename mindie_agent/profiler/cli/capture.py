# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI entry point for ``mindie-profiler capture`` (CANN 9.x native & HTTP control).

[Role]
  Parse CLI options for launch, standby-prepare, live-attach steady-state
  NPU captures (``mindie-native-capture/1``) and single-shot online HTTP
  capture window control (``capture http {start|stop}``, schema
  ``mindie-profiler-http-capture/1``).

[Invariants]
  * Native capture returns exit code 0 only when ``status`` is ``completed`` or
    ``standby_ready``; returns 1 on runtime capture failure and 2 on usage
    errors.
  * ``capture http {start|stop}`` is strictly single-shot (zero blind retries):
    2xx acknowledgement -> status=completed (exit 0), rejection -> status=failed
    (exit 1), post-dispatch timeout/drop -> status=unknown with
    ``request_dispatched=True, retry_forbidden=True`` (exit 11).
  * Target command arguments after ``--`` are passed verbatim without shell
    interpolation.

[Timeouts & Locks]
  Delegates strict ``outer >= sum(inner) + grace`` budgets to ``native_capture``
  and bounded single-shot HTTP deadlines to ``collect``.

[Side-Effect Policy]
  Writes session outputs under ``--output-dir`` and optional ``--output`` /
  ``--receipt`` JSON files.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import AgentArgumentParser, emit_raw_json
from mindie_agent.core.net import sanitize_url
from mindie_agent.core.outcome import Deadline, ExitCode, LockContentionError, normalize_exit_code

from ..capture.cann_abi import SHIM_CACHE_MAX_ENTRIES, validate_shim_lru_max
from ..capture.collect import (
    _REDACTED_CREDENTIAL,
    CAPTURE_CREDENTIAL_NAME,
    ProfileController,
    ProfileWindowInjection,
    _endpoint_parts,
    check_profile_window,
    post_profile_action,
    profile_iteration_options,
    profile_window_from_serve_args,
    redact_capture_text,
)
from ..capture.framework_capture import (
    SERVING_CAPTURE_MODES,
    run_serving_mode_matrix,
)
from ..capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    apply_lease_env,
    emit_release_receipt,
    lease_receipt_metadata,
    observe_capture_dies,
    parse_phy_id_list,
    resolve_lease_overlay,
    validate_capture_lease,
    verify_idle_dies,
)
from ..capture.native_capture import (
    capture_preflight,
    capture_profile,
    prepare_standby_session,
    summarize_mspti_artifacts,
    validate_capture_destination,
)
from ..capture.native_capture_shm import AICORE_METRICS_MAP
from ..sources.events import ProfilerUsageError
from .main import emit_report, load_cli_contracts, write_json_report

_HTTP_ACTION_TO_WIRE = {
    "start": "start_profile",
    "stop": "stop_profile",
    "start_profile": "start_profile",
    "stop_profile": "stop_profile",
}
_WIRE_TO_HTTP_ACTION = {
    "start_profile": "start",
    "stop_profile": "stop",
}
_WORKLOAD_CREDENTIAL_ARG = re.compile(
    rf"(--{CAPTURE_CREDENTIAL_NAME}|authorization|bearer|basic)(?:([:=]\s*|\s+)(.*))?",
    re.IGNORECASE | re.DOTALL,
)


def _redact_workload_command(command: Sequence[str]) -> list[str]:
    public = []
    redact_next = False
    for arg in command:
        credential = _WORKLOAD_CREDENTIAL_ARG.fullmatch(arg)
        if redact_next:
            public.append(_REDACTED_CREDENTIAL)
            redact_next = arg.casefold() in {"bearer", "basic"}
        elif credential is None:
            public.append(redact_capture_text(arg))
        else:
            name, separator, value = credential.groups()
            if separator is None or (
                name.lower().endswith("authorization") and value.lower() in {"", "bearer", "basic"}
            ):
                public.append(arg)
                redact_next = True
            else:
                public.append(f"{name}{separator}{_REDACTED_CREDENTIAL}")
    return public


def _http_cfg() -> Mapping[str, Any]:
    return load_cli_contracts()["http_capture"]


def _normalize_http_endpoint(endpoint: str, wire_action: str) -> str:
    stripped = endpoint.strip()
    suffix = "/" + wire_action
    if stripped.endswith(suffix) and len(stripped) > len(suffix):
        return stripped[: -len(suffix)]
    return stripped


def _build_http_capture_parser() -> argparse.ArgumentParser:
    cfg = _http_cfg()
    parser = AgentArgumentParser(
        prog="mindie profiler capture http",
        description=(
            "Single-shot HTTP profiler control (start/stop) with honest three-state "
            "receipts (exit 0=completed, 1=failed, 11=unknown; retry forbidden)."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "action",
        choices=("start", "stop", "start_profile", "stop_profile"),
        help="online profile control action ('start' or 'stop')",
    )
    parser.add_argument("--endpoint", required=True, help="HTTP(S) serving endpoint URL")
    parser.add_argument("--delay-iterations", type=int, help="vLLM start only, delay tracing by worker iterations")
    parser.add_argument("--max-iterations", type=int, help="vLLM start only, request a positive iteration cap")
    parser.add_argument("--execution-id", default=None, help="stable execution reconciliation identifier")
    parser.add_argument(
        "--timeout-s", "--timeout", dest="timeout_s", type=float,
        default=float(cfg["default_timeout_s"]),
        help="single-shot HTTP request timeout in seconds",
    )
    parser.add_argument("--profile-dir", default=None, help="profile output directory (for stateful --receipt mode)")
    parser.add_argument("--dry-run", action="store_true", help="validate the request without dispatching it")
    parser.add_argument("--receipt", default=None, help="optional stateful ProfileController receipt JSON path")
    parser.add_argument("--profiler-config", default=None, help="optional framework --profiler-config JSON")
    parser.add_argument("--output", "-o", default=None, help="write JSON receipt here (atomic)")
    return parser


def _http_error_reason(raw_result: Mapping[str, Any]) -> str | None:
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


def _dispatch_receipt_action(
    args: argparse.Namespace, receipt: Path, endpoint: str, execution_id: str, action: str,
    options: dict[str, int],
) -> tuple[str, dict[str, Any]]:
    try:
        if receipt.exists():
            controller = ProfileController.from_receipt(receipt, timeout=args.timeout_s)
            if controller.window.endpoint != endpoint:
                raise ValueError("receipt does not match the CLI endpoint")
            if args.execution_id is not None and controller.window.execution_id != execution_id:
                raise ValueError("receipt does not match the CLI execution_id")
        else:
            if args.profiler_config is None:
                injection = ProfileWindowInjection(
                    enabled=True, framework="vllm", profiler="torch",
                    profile_dir=str(args.profile_dir or "./profile"), endpoint=endpoint,
                    execution_id=execution_id, source="cli",
                )
            else:
                injection = profile_window_from_serve_args(
                    ["--profiler-config", args.profiler_config],
                    endpoint=endpoint, execution_id=execution_id, environ={},
                )
            controller = ProfileController(injection, timeout=args.timeout_s, receipt_path=receipt)
        result = controller.start(**options) if action == "start_profile" else controller.stop()
        return controller.window.execution_id, result
    except LockContentionError as exc:
        return execution_id, {
            "status": "failed", "sent": False, "request_id": uuid.uuid4().hex,
            "retry_forbidden": False,
            "error": {"code": exc.error_code, "message": exc.remediation},
        }
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ProfilerUsageError(f"cannot use receipt {receipt}: {exc}") from exc


def build_http_reconcile_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(prog="mindie profiler capture http reconcile", allow_abbrev=False)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--state", "--resolved-state", choices=("open", "closed", "failed"), required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--timeout-s", type=float, default=float(_http_cfg()["default_timeout_s"]))
    parser.add_argument("--output", "-o")
    return parser


def _http_reconcile_main(argv: Sequence[str]) -> int:
    args = build_http_reconcile_parser().parse_args(list(argv))
    _validate_http_timeout(args.timeout_s)
    if args.output and Path(args.output).resolve() == args.receipt.resolve():
        raise ProfilerUsageError("--receipt and --output must refer to distinct files")
    try:
        controller = ProfileController.from_receipt(args.receipt, timeout=args.timeout_s)
        result = controller.reconcile(args.state, evidence=args.evidence)
    except LockContentionError as exc:
        raise ProfilerUsageError(f"cannot lock receipt {args.receipt}: {exc.remediation}") from exc
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ProfilerUsageError(f"cannot reconcile receipt {args.receipt}: {exc}") from exc
    emit_report(result, args.output, summary={"status": result["status"], "output": args.output})
    return normalize_exit_code({"ok": ExitCode.OK, "unknown": ExitCode.UNCERTAIN}.get(
        result["status"], ExitCode.RUNTIME_ERROR,
    ))


def _validate_http_timeout(timeout_s: float) -> None:
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ProfilerUsageError("--timeout-s must be positive and finite")


def _http_capture_main(argv: Sequence[str]) -> int:
    if argv and argv[0] == "reconcile":
        return _http_reconcile_main(argv[1:])
    cfg = _http_cfg()
    args = _build_http_capture_parser().parse_args(list(argv))
    _validate_http_timeout(args.timeout_s)
    if args.execution_id is not None and not args.execution_id.strip():
        raise ProfilerUsageError("--execution-id must be non-empty")

    wire_action = _HTTP_ACTION_TO_WIRE[args.action]
    try:
        options = profile_iteration_options(wire_action, args.delay_iterations, args.max_iterations)
    except ValueError as exc:
        raise ProfilerUsageError(str(exc)) from exc
    short_action = _WIRE_TO_HTTP_ACTION[wire_action]
    exec_len = int(cfg["exec_id_hex_len"])
    execution_id = (args.execution_id or f"prof-{uuid.uuid4().hex[:exec_len]}").strip()
    raw_endpoint = args.endpoint.strip()
    base_endpoint = _normalize_http_endpoint(raw_endpoint, wire_action)
    _, endpoint_issues = _endpoint_parts(base_endpoint)

    receipt_path = Path(args.receipt).expanduser() if args.receipt else None
    if (
        receipt_path is not None
        and args.output
        and receipt_path.resolve() == Path(args.output).expanduser().resolve()
    ):
        raise ProfilerUsageError("--receipt and --output must refer to distinct files")
    if args.dry_run:
        if endpoint_issues:
            raise ProfilerUsageError(endpoint_issues[0]["message"])
        if args.profiler_config is not None:
            injection = profile_window_from_serve_args(
                ["--profiler-config", args.profiler_config],
                endpoint=base_endpoint, execution_id=execution_id, environ={},
            )
            window_check = check_profile_window(injection)
            if not window_check["ok"]:
                raise ProfilerUsageError(f"invalid profiler window: {window_check['issues']}")
        return emit_report(
            {"status": "dry_run", "action": short_action, "endpoint": sanitize_url(raw_endpoint),
             **({"requested_iterations": options} if options else {}),
             "timeout_s": args.timeout_s, "executed": False,
             "deferred_checks": ["target connectivity", "serving profiler state"]}, args.output,
        )
    if endpoint_issues:
        raw_result = {
            "status": "failed", "sent": False, "request_id": uuid.uuid4().hex,
            "error": endpoint_issues[0],
        }
    elif receipt_path is not None:
        execution_id, raw_result = _dispatch_receipt_action(
            args, receipt_path, base_endpoint, execution_id, wire_action, options,
        )
    else:
        raw_result = None
        if args.profiler_config is not None:
            injection = profile_window_from_serve_args(
                ["--profiler-config", args.profiler_config],
                endpoint=base_endpoint,
                execution_id=execution_id,
                environ={},
            )
            window_check = check_profile_window(injection)
            if not window_check["ok"]:
                issue_codes = "; ".join(
                    str(item.get("code") or "") for item in window_check["issues"] if item.get("code")
                )
                raw_result = {
                    "status": "failed",
                    "sent": False,
                    "http_status": None,
                    "request_id": uuid.uuid4().hex,
                    "body": "",
                    "error": {
                        "code": "profile_window_unavailable",
                        "message": issue_codes or "invalid --profiler-config",
                    },
                    "reconcile": None,
                }
        if raw_result is None:
            raw_result = post_profile_action(
                base_endpoint,
                wire_action,
                execution_id=execution_id,
                timeout=args.timeout_s,
                delay_iterations=args.delay_iterations,
                max_iterations=args.max_iterations,
            )

    raw_status = str(raw_result.get("status") or "failed")
    if raw_status == "ok":
        cli_status, outcome, exit_code = "completed", "succeeded", int(ExitCode.OK)
    elif raw_status == "unknown":
        cli_status, outcome, exit_code = "unknown", "unknown", int(ExitCode.UNCERTAIN)
    else:
        cli_status, outcome, exit_code = "failed", "failed", int(ExitCode.RUNTIME_ERROR)

    excerpt_limit = int(cfg["body_excerpt_chars"])
    payload: dict[str, Any] = {
        "schema_version": str(cfg["schema_version"]),
        "action": short_action,
        "endpoint": None if endpoint_issues else sanitize_url(raw_endpoint),
        "execution_id": execution_id,
        "request_id": raw_result.get("request_id"),
        "status": cli_status,
        "outcome": outcome,
        "http_status": raw_result.get("http_status"),
        "request_dispatched": bool(raw_result.get("sent")),
        "retry_forbidden": raw_result.get("retry_forbidden", True),
        "body_excerpt": str(raw_result.get("body") or "")[:excerpt_limit],
        "error_reason": None if cli_status == "completed" else _http_error_reason(raw_result),
        "reconcile": raw_result.get("reconcile"),
    }
    if options:
        payload["requested_iterations"] = options
    if raw_result.get("receipt_unconfirmed"):
        payload["receipt_unconfirmed"] = True
        payload["receipt_warning"] = raw_result.get("receipt_warning")
    if args.output:
        write_json_report(payload, args.output)
    emit_raw_json(dict(sorted(payload.items())))
    return exit_code


def build_capture_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler capture",
        description=(
            "CANN 9.x framework-agnostic steady-state NPU collector "
            "('fast': MSPTI summary; 'deep': windowed aclprof + profiling summary JSON), "
            "plus single-shot 'capture http {start|stop}' online control."
        ),
        allow_abbrev=False,
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--attach",
        dest="attach_session_id",
        default=None,
        help="attach to an existing STANDBY /dev/shm session id",
    )
    mode_group.add_argument(
        "--prepare-session",
        dest="prepare_session_id",
        default=None,
        help="create a persistent STANDBY /dev/shm session and print preload env JSON",
    )
    parser.add_argument(
        "--gear",
        choices=("l0", "l1", "l2", "fast", "deep"),
        default="fast",
        help="l0 kernel-only, l1/fast MSPTI op and communication, l2/deep aclprof with PMU metrics",
    )
    parser.add_argument("--cann-root", default=None, help="explicit CANN toolkit root path")
    parser.add_argument("--output-dir", default=None, help="directory for worker/PROF artifacts")
    parser.add_argument("--framework", default="unknown", help="framework recorded in scene metadata")
    parser.add_argument("--lock-timeout-s", type=float, help="maximum wait for the shim cache lock")
    parser.add_argument("--output", "-o", default=None, help="write JSON receipt here (atomic)")
    parser.add_argument("--shm-dir", default=None, help="override /dev/shm directory")
    parser.add_argument("--cache-root", default=None, help="override compiled shim cache directory")
    parser.add_argument(
        "--shim-lru-max",
        type=int,
        default=SHIM_CACHE_MAX_ENTRIES,
        help="maximum cached CANN 9.x capture shim .so variants retained by LRU",
    )
    parser.add_argument("--min-warmup-steps", type=int, default=5, help="minimum warmup steps before gate")
    parser.add_argument("--steady-window-steps", type=int, default=5, help="consecutive steps in CV gate window")
    parser.add_argument("--steps", dest="target_capture_steps", type=int, default=10, help="steady steps to capture")
    parser.add_argument("--max-cv-pct", type=float, default=15.0, help="maximum step-duration CV%% for gate lock")
    parser.add_argument("--replays-per-step", type=int, default=1, help="NPUGraph replays per logical model step")
    parser.add_argument(
        "--allow-alloc-churn",
        dest="require_zero_alloc_steps",
        action="store_false",
        help="allow aclrtMalloc calls inside steady gate window",
    )
    parser.add_argument("--min-step-interval-us", type=float, default=50.0, help="minimum eager sync interval in us")
    parser.add_argument("--expected-workers", type=int, default=1, help="number of NPU workers to coordinate")
    parser.add_argument("--required-hbm-mib", type=int, default=0, help="required free HBM on each selected die")
    parser.add_argument("--coordinated", action="store_true", default=None, help="force coordinated /dev/shm barrier")
    parser.add_argument(
        "--aicore-metrics",
        choices=tuple(sorted(AICORE_METRICS_MAP)),
        default="pipe_utilization",
        help="Deep-mode AICore PMU metric group",
    )
    parser.add_argument(
        "--terminate-after-capture",
        action="store_true",
        help="send SIGTERM to launched command immediately once all workers finish capturing",
    )
    parser.add_argument(
        "--warmup-timeout-s", "--startup-wait-s", type=float, default=120.0,
        help="seconds for workload startup and worker readiness in launch or attach mode",
    )
    parser.add_argument("--capture-timeout-s", type=float, default=60.0)
    parser.add_argument("--export-timeout-s", type=float,
                        help="export budget in seconds (default: 90 for Deep, 0 for native Fast)")
    parser.add_argument("--cleanup-grace-s", type=float, default=10.0)
    parser.add_argument("--outer-timeout-s", type=float, default=None)
    parser.add_argument("--top", type=int, default=12, help="hotspot rows retained per worker")
    parser.add_argument(
        "--mode-matrix",
        default=None,
        help=(
            "comma-separated serving capture modes to run sequentially "
            f"(choices: {', '.join(SERVING_CAPTURE_MODES)}, full_decode_only)"
        ),
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="local model directory for --mode-matrix serving capture",
    )
    parser.add_argument(
        "--load-format",
        default="auto",
        help="model weight load format for --mode-matrix serving capture (e.g. auto, dummy)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="serving decode batch size per --mode-matrix cell (default: 4)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=256,
        help="serving prompt length in tokens per --mode-matrix cell (default: 256)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="decode tokens generated per profiled serving request (default: 64)",
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help="tensor parallel size for --mode-matrix (defaults to selected physical die count)",
    )
    parser.add_argument(
        "--port-base",
        type=int,
        default=28600,
        help="starting loopback TCP port for --mode-matrix serving cells (default: 28600)",
    )
    parser.add_argument(
        "--ready-timeout-s",
        type=float,
        default=300.0,
        help="serving startup readiness timeout in seconds for --mode-matrix (default: 300)",
    )
    parser.add_argument(
        "--require-idle-dies",
        action="store_true",
        help="verify npu-smi info reports no running processes on target dies before launch",
    )
    parser.add_argument(
        "--emit-release-receipt",
        action="store_true",
        help="write atomic npu_smi_release_receipt.json after capture confirming zero residual PIDs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate capture arguments, timeout budgets, and execution plan locally without SSH, remote Python checks, or NPU capture",
    )
    add_lease_arguments(parser)
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="target command after '--' (launch mode)",
    )
    return parser


def _build_capture_extra_env(
    args: argparse.Namespace,
    lease_overlay: Mapping[str, Any] | None,
) -> dict[str, str]:
    if lease_overlay is not None:
        return apply_lease_env({}, lease_overlay)
    extra: dict[str, str] = {}
    phy_raw = args.allowed_phy_ids if args.allowed_phy_ids is not None else args.devices
    if phy_raw is not None:
        phy_str = ",".join(str(x) for x in parse_phy_id_list(phy_raw))
        extra["ASCEND_RT_VISIBLE_DEVICES"] = phy_str
        extra["MINDIE_ALLOWED_PHY_IDS"] = phy_str
        extra["MINDIE_BENCH_ALLOWED_PHY_IDS"] = phy_str
    if args.fence_token is not None:
        extra["MINDIE_FENCE_TOKEN"] = str(args.fence_token)
    if args.master_addr:
        extra["MASTER_ADDR"] = str(args.master_addr).strip()
    if args.master_port is not None:
        extra["MASTER_PORT"] = str(args.master_port)
    if args.nnodes is not None:
        extra["NNODES"] = str(args.nnodes)
    if args.node_rank is not None:
        extra["NODE_RANK"] = str(args.node_rank)
    return extra


_WORKFLOW_CAPTURE_MODE_ALIASES: Mapping[str, str] = {
    "msprof": "msprof",
    "offline_msprof": "msprof",
    "framework_torch_npu": "framework_torch_npu",
    "torch_npu": "framework_torch_npu",
    "cann9_mspti_fast": "cann9_mspti_fast",
    "mspti": "cann9_mspti_fast",
    "cann9_aclprof_deep": "cann9_aclprof_deep",
    "aclprof": "cann9_aclprof_deep",
    "online_http": "online_http",
    "http": "online_http",
}


CAPTURE_DEFAULT_WARMUP_S: float = 120.0
CAPTURE_DEFAULT_CAPTURE_S: float = 60.0
CAPTURE_DEFAULT_EXPORT_S: float = 90.0
CAPTURE_DEFAULT_GRACE_S: float = 10.0
CAPTURE_DEFAULT_OUTER_S: float = 280.0
CAPTURE_MAX_CV_PCT_DEFAULT: float = 15.0
CAPTURE_SHIM_LRU_MAX: int = 8



def _capture_options(options: Mapping[str, Any] | None, allowed: set[str]) -> dict[str, Any]:
    values = dict(options or {})
    unknown = values.keys() - allowed
    if unknown:
        raise ProfilerUsageError(f"unknown capture options: {', '.join(sorted(unknown))}")
    return values


def _capture_toggle(options: Mapping[str, Any], name: str, *, default: bool) -> bool:
    value = options.get(name, default)
    if type(value) is not bool:
        raise ProfilerUsageError(f"{name} must be a boolean")
    return value


def _native_preflight(
    args: argparse.Namespace, command: list[str], env: Mapping[str, str], *, local: bool,
) -> tuple[float, float]:
    if args.prepare_session_id is not None and not args.output_dir:
        raise ProfilerUsageError("--prepare-session requires --output-dir")
    session_id = args.attach_session_id if args.attach_session_id is not None else args.prepare_session_id
    if not command and session_id is None:
        raise ProfilerUsageError("capture requires a launch command, --attach, or --prepare-session")
    if args.required_hbm_mib < 0:
        raise ProfilerUsageError("--required-hbm-mib must be nonnegative")
    if local:
        validate_capture_destination(args.shm_dir)
        validate_capture_destination(args.cache_root)
    return capture_preflight(
        command=command, session_id=session_id, output_dir=args.output_dir, gear=args.gear,
        cann_root=args.cann_root, expected_workers=args.expected_workers,
        steps=(args.min_warmup_steps, args.steady_window_steps, args.target_capture_steps,
               args.replays_per_step, args.top),
        max_cv_pct=args.max_cv_pct, min_step_interval_us=args.min_step_interval_us,
        lock_timeout_s=args.lock_timeout_s, warmup_timeout_s=args.warmup_timeout_s,
        capture_timeout_s=args.capture_timeout_s,
        export_timeout_s=90.0 if args.export_timeout_s is None else args.export_timeout_s,
        cleanup_grace_s=args.cleanup_grace_s, outer_timeout_s=args.outer_timeout_s, env=env, local=local,
        plan_backend=args.dry_run, reserve_fast_export=args.export_timeout_s is not None,
    )


def build_capture_command(
    mode: str,
    *,
    output_dir: str | Path,
    command: Sequence[str] | str | None = None,
    endpoint: str | None = None,
    framework: str = "torch_npu",
    cards: int = 1,
    devices: Sequence[int] | str | None = None,
    msprof_options: Mapping[str, Any] | None = None,
    native_cann9_options: Mapping[str, Any] | None = None,
    framework_options: Mapping[str, Any] | None = None,
    http_options: Mapping[str, Any] | None = None,
    timeouts: Mapping[str, float] | None = None,
    python_executable: str = "python3",
    local: bool = False,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Build validated capture command plan for all 5 workflow capture modes (ISO-03 lazy)."""
    raw_mode = str(mode or "").strip().lower()
    canonical = _WORKFLOW_CAPTURE_MODE_ALIASES.get(raw_mode)
    if canonical is None:
        raise ValueError(
            f"Unsupported capture mode {mode!r}; expected one of "
            "('msprof', 'framework_torch_npu', 'cann9_mspti_fast', 'cann9_aclprof_deep', 'online_http')"
        )
    if not 1 <= cards <= 32:
        raise ValueError(f"cards must be in 1..32, got {cards}")
    if local:
        validate_capture_destination(output_dir)

    out_str = str(output_dir)
    if isinstance(command, str):
        cmd_list = shlex.split(command) if command.strip() else []
    elif command is not None:
        cmd_list = [str(tok) for tok in command if str(tok)]
    else:
        cmd_list = []

    env: dict[str, str] = {}
    if devices is not None and not (isinstance(devices, (tuple, list)) and not devices):
        die_ids = parse_phy_id_list(devices, field_name="devices")
        if len(die_ids) < cards:
            raise ProfilerUsageError("cards exceeds the selected physical dies")
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(die_id) for die_id in die_ids)

    t_cfg = _capture_options(timeouts, {
        "prep_s", "warmup_s", "capture_s", "export_s", "analyze_s",
        "cleanup_grace_s", "grace_s", "outer_timeout_s",
    })
    warmup_s = float(t_cfg.get("warmup_s", CAPTURE_DEFAULT_WARMUP_S))
    capture_s = float(t_cfg.get("capture_s", CAPTURE_DEFAULT_CAPTURE_S))
    export_s = float(t_cfg.get("export_s", CAPTURE_DEFAULT_EXPORT_S))
    grace_s = float(t_cfg.get("cleanup_grace_s", t_cfg.get("grace_s", CAPTURE_DEFAULT_GRACE_S)))
    outer_s = t_cfg.get("outer_timeout_s")
    native = canonical in {"cann9_mspti_fast", "cann9_aclprof_deep"}
    effective_outer_s = None
    if not native:
        minimum = warmup_s + capture_s + export_s + grace_s
        effective_outer_s = minimum if outer_s is None else float(outer_s)
        Deadline.assert_budget_invariant(
            effective_outer_s, (warmup_s, capture_s, export_s), cleanup_grace_s=grace_s,
        )
    deferred_checks = ["target runtime and physical die admission"]
    if not local:
        deferred_checks.extend(("target executable", "target paths", "target environment"))

    if canonical == "msprof":
        if not cmd_list:
            raise ValueError("msprof capture mode requires a non-empty command")
        m_opts = _capture_options(msprof_options, {
            "aic_metrics", "task_time", "hccl", "aicpu", "export_db", "start_step", "end_step",
        })
        if local:
            from ..sources._host_exec import which_native

            for executable in ("msprof", cmd_list[0]):
                if which_native(executable) is None:
                    raise ProfilerUsageError(f"capture executable is unavailable: {executable!r}")
        aic_metrics = str(m_opts.get("aic_metrics") or "PipeUtilization")
        task_time = str(m_opts.get("task_time") or "l1")
        hccl_flag = "on" if _capture_toggle(m_opts, "hccl", default=True) else "off"
        aicpu_flag = "on" if _capture_toggle(m_opts, "aicpu", default=True) else "off"
        export_db = _capture_toggle(m_opts, "export_db", default=True)
        app_cmd = shlex.join(cmd_list)
        argv = [
            "msprof",
            f"--output={out_str}",
            f"--application={app_cmd}",
            f"--aic-metrics={aic_metrics}",
            f"--task-time={task_time}",
            f"--hccl={hccl_flag}",
            f"--aicpu={aicpu_flag}",
        ]
        plan: dict[str, Any] | None = None
        if str(framework or "").strip().lower() == "xllm":
            from mindie_agent.profiler.capture.framework_capture import build_xllm_capture_plan

            plan = build_xllm_capture_plan(
                int(m_opts.get("start_step", 2)),
                int(m_opts.get("end_step", 5)),
                command=cmd_list,
                output_dir=out_str,
            )
            env.setdefault("USE_MSPTI", "1")
        export_argv = ["msprof", "--export=on", f"--output={out_str}"] if export_db else None
        return {
            "mode": canonical,
            "transport": "subprocess",
            "argv": argv,
            "command_str": shlex.join(argv),
            "export_argv": export_argv,
            "env": env,
            "output_dir": out_str,
            "outer_timeout_s": effective_outer_s,
            "deferred_checks": deferred_checks,
            "plan": plan,
        }

    if canonical == "framework_torch_npu":
        from mindie_agent.profiler.capture.framework_capture import build_capture_plan

        f_opts = _capture_options(framework_options, {"start_step", "end_step"})
        start_step = f_opts.get("start_step", 2)
        end_step = f_opts.get("end_step", 5)
        fw_name = str(framework or "torch_npu").strip().lower()
        plan = build_capture_plan(
            start_step,
            end_step,
            framework=fw_name,
            command=cmd_list or None,
            output_dir=out_str,
        )
        env.update(
            {
                "MINDIE_PROFILE_OUTPUT_DIR": out_str,
                "MINDIE_PROFILE_START_STEP": str(start_step),
                "MINDIE_PROFILE_END_STEP": str(end_step),
                "MINDIE_PROFILE_SCHEDULE_JSON": json.dumps(plan["schedule"], separators=(",", ":")),
            }
        )
        if not cmd_list:
            raise ProfilerUsageError("framework capture mode requires a non-empty command")
        if local:
            from ..sources._host_exec import which_native

            if which_native(cmd_list[0]) is None:
                raise ProfilerUsageError(f"capture executable is unavailable: {cmd_list[0]!r}")
        argv = cmd_list
        return {
            "mode": canonical,
            "transport": "subprocess",
            "argv": argv,
            "command_str": shlex.join(argv),
            "export_argv": None,
            "env": env,
            "output_dir": out_str,
            "outer_timeout_s": effective_outer_s,
            "deferred_checks": deferred_checks,
            "plan": plan,
        }

    if canonical in ("cann9_mspti_fast", "cann9_aclprof_deep"):
        n_opts = _capture_options(native_cann9_options, {
            "gear", "attach_session_id", "prepare_session_id", "min_warmup_steps",
            "steady_window_steps", "target_capture_steps", "max_cv_pct", "expected_workers",
            "aicore_metrics", "shim_lru_max", "lock_timeout_s", "cann_root", "required_hbm_mib",
            "replays_per_step", "require_zero_alloc_steps", "min_step_interval_us",
            "terminate_after_capture", "coordinated",
        })
        gear = str(n_opts.get("gear") or ("fast" if canonical == "cann9_mspti_fast" else "deep"))
        if gear not in {"fast", "deep", "l0", "l1", "l2"}:
            raise ValueError(f"unsupported capture gear {gear!r}")
        attach_id = n_opts.get("attach_session_id")
        prepare_id = n_opts.get("prepare_session_id")
        if attach_id is not None and prepare_id is not None:
            raise ProfilerUsageError("capture modes --attach and --prepare-session conflict")
        argv = [
            python_executable,
            "-m",
            'mindie_agent.profiler',
            "capture",
            "--gear",
            gear,
            "--output-dir",
            out_str,
            "--framework",
            framework,
            "--min-warmup-steps",
            str(int(n_opts.get("min_warmup_steps", 5))),
            "--steady-window-steps",
            str(int(n_opts.get("steady_window_steps", 5))),
            "--steps",
            str(int(n_opts.get("target_capture_steps", 10))),
            "--max-cv-pct",
            str(float(n_opts.get("max_cv_pct", CAPTURE_MAX_CV_PCT_DEFAULT))),
            "--expected-workers",
            str(int(n_opts.get("expected_workers", cards))),
            "--aicore-metrics",
            str(n_opts.get("aicore_metrics", "pipe_utilization")),
            "--warmup-timeout-s",
            str(warmup_s),
            "--capture-timeout-s",
            str(capture_s),
            "--cleanup-grace-s",
            str(grace_s),
            "--shim-lru-max",
            str(int(n_opts.get("shim_lru_max", CAPTURE_SHIM_LRU_MAX))),
        ]
        if "export_s" in t_cfg:
            argv.extend(["--export-timeout-s", str(export_s)])
        if n_opts.get("lock_timeout_s") is not None:
            argv.extend(["--lock-timeout-s", str(n_opts["lock_timeout_s"])])
        if attach_id is not None:
            argv.extend(["--attach", str(attach_id)])
        if prepare_id is not None:
            argv.extend(["--prepare-session", str(prepare_id)])
        for key in ("cann_root", "required_hbm_mib", "replays_per_step", "min_step_interval_us"):
            if n_opts.get(key) is not None:
                argv.extend(["--" + key.replace("_", "-"), str(n_opts[key])])
        for key in ("coordinated", "terminate_after_capture"):
            if _capture_toggle(n_opts, key, default=False):
                argv.append("--" + key.replace("_", "-"))
        if not _capture_toggle(n_opts, "require_zero_alloc_steps", default=True):
            argv.append("--allow-alloc-churn")
        if outer_s is not None:
            argv.extend(["--outer-timeout-s", str(outer_s)])
        if cmd_list:
            argv.extend(["--", *cmd_list])
        parsed = build_capture_parser().parse_args(argv[4:])
        parsed.dry_run = True
        effective_outer_s, _ = _native_preflight(parsed, cmd_list, env, local=local)
        return {
            "mode": canonical,
            "transport": "subprocess",
            "gear": gear,
            "attach_session_id": attach_id,
            "argv": argv,
            "command_str": shlex.join(argv),
            "export_argv": None,
            "env": env,
            "output_dir": out_str,
            "outer_timeout_s": effective_outer_s,
            "deferred_checks": deferred_checks,
            "plan": None,
        }

    # online_http
    h_opts = _capture_options(http_options, {
        "duration_s", "window_s", "endpoint", "timeout_s", "profile_dir", "receipt",
        "execution_id", "profiler_config", "delay_iterations", "max_iterations",
    })
    duration = float(h_opts.get("duration_s", h_opts.get("window_s", capture_s)))
    if not math.isfinite(duration) or not 0 < duration <= capture_s:
        raise ValueError("online HTTP duration must be positive and within capture_s")
    h_opts["duration_s"] = duration
    resolved_endpoint = str(endpoint or h_opts.get("endpoint") or "").strip()
    _, endpoint_issues = _endpoint_parts(resolved_endpoint)
    if endpoint_issues:
        raise ValueError(
            f"online_http capture mode requires a valid http(s) endpoint URL, got {resolved_endpoint!r}"
        )
    base_ep = resolved_endpoint.rstrip("/")
    profile_dir = str(h_opts.get("profile_dir", out_str))
    start_argv = [
        python_executable,
        "-m",
        'mindie_agent.profiler',
        "capture",
        "http",
        "start",
        "--endpoint",
        base_ep,
        "--profile-dir",
        profile_dir,
    ]
    stop_argv = [
        python_executable,
        "-m",
        'mindie_agent.profiler',
        "capture",
        "http",
        "stop",
        "--endpoint",
        base_ep,
        "--profile-dir",
        profile_dir,
    ]
    limits = profile_iteration_options("start_profile", h_opts.get("delay_iterations"), h_opts.get("max_iterations"))
    for key, value in limits.items():
        start_argv.extend(("--" + key.replace("_", "-"), str(value)))
    for key in ("timeout_s", "receipt", "execution_id", "profiler_config"):
        if h_opts.get(key) is not None:
            option = ["--" + key.replace("_", "-"), str(h_opts[key])]
            start_argv.extend(option)
            stop_argv.extend(option)
    parsed_http = _build_http_capture_parser().parse_args(start_argv[5:])
    _validate_http_timeout(parsed_http.timeout_s)
    return {
        "mode": canonical,
        "transport": "http",
        "endpoint": base_ep,
        "argv": start_argv,
        "stop_argv": stop_argv,
        "command_str": shlex.join(start_argv),
        "export_argv": None,
        "env": env,
        "output_dir": out_str,
        "outer_timeout_s": effective_outer_s,
        "deferred_checks": deferred_checks,
        "http_options": h_opts,
        "plan": None,
    }


def build_capture_summary_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(prog="mindie profiler capture summarize", allow_abbrev=False)
    parser.add_argument("--root", required=True)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--output", "-o")
    return parser


def main(argv: Sequence[str]) -> int:
    raw = list(argv)
    if raw and raw[0] == "summarize":
        args = build_capture_summary_parser().parse_args(raw[1:])
        if args.top < 1:
            raise ProfilerUsageError("--top must be positive")
        report = summarize_mspti_artifacts(args.root, top_n=args.top)
        emit_report(report, args.output)
        return 0 if report.get("ok") is True else 1
    if raw and raw[0] == "http":
        return _http_capture_main(raw[1:])
    args = build_capture_parser().parse_args(raw)
    validate_shim_lru_max(args.shim_lru_max)
    try:
        lease_overlay = resolve_lease_overlay(args)
        if lease_overlay is None and args.allowed_phy_ids is not None:
            parse_phy_id_list(args.allowed_phy_ids)
        if lease_overlay is None and args.devices is not None:
            parse_phy_id_list(args.devices, field_name="--devices")
    except LeaseReceiptError as exc:
        print(f"mindie profiler capture: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    extra_env = _build_capture_extra_env(args, lease_overlay)
    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    if args.mode_matrix is not None:
        if not args.model_path:
            raise ProfilerUsageError("--mode-matrix requires --model-path")
        if not args.output_dir:
            raise ProfilerUsageError("--mode-matrix requires --output-dir")
        raw_dies = (
            extra_env.get("ASCEND_RT_VISIBLE_DEVICES")
            or args.allowed_phy_ids
            or args.devices
        )
        if not raw_dies:
            import os

            raw_dies = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if not raw_dies:
            raise ProfilerUsageError(
                "--mode-matrix requires explicit physical dies via --devices, --allowed-phy-ids, or ASCEND_RT_VISIBLE_DEVICES"
            )
        dies = parse_phy_id_list(raw_dies, field_name="--devices")
        tp = len(dies) if args.tp is None else int(args.tp)
        matrix_report = run_serving_mode_matrix(
            args.mode_matrix,
            model_path=args.model_path,
            output_dir=args.output_dir,
            devices=dies,
            tp=tp,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            max_tokens=args.max_tokens,
            load_format=args.load_format,
            require_idle_dies=bool(args.require_idle_dies),
            emit_release_receipt=bool(args.emit_release_receipt),
            ready_timeout_s=args.ready_timeout_s,
            capture_timeout_s=args.capture_timeout_s,
            dry_run=bool(args.dry_run),
            port_base=args.port_base,
        )
        if args.dry_run:
            matrix_report = {
                **matrix_report,
                "status": "dry_run",
                "dry_run": True,
                "executed": False,
                "require_idle_dies": bool(args.require_idle_dies),
                "emit_release_receipt": bool(args.emit_release_receipt),
            }
        emit_report(matrix_report, args.output)
        return 0 if matrix_report.get("status") in {"ok", "dry_run"} else 1

    outer_s, export_s = _native_preflight(args, cmd, extra_env, local=True)

    if args.dry_run:
        mode = (
            "prepare_session"
            if args.prepare_session_id
            else ("attach" if args.attach_session_id else "launch")
        )
        plan_payload: dict[str, Any] = {
            "ok": True,
            "status": "dry_run",
            "dry_run": True,
            "executed": False,
            "mode": mode,
            "gear": args.gear,
            "expected_workers": args.expected_workers,
            "shim_lru_max": args.shim_lru_max,
            "max_cv_pct": args.max_cv_pct,
            "min_warmup_steps": args.min_warmup_steps,
            "steady_window_steps": args.steady_window_steps,
            "target_capture_steps": args.target_capture_steps,
            "require_idle_dies": bool(args.require_idle_dies),
            "emit_release_receipt": bool(args.emit_release_receipt),
            "session_id": args.attach_session_id or args.prepare_session_id,
            "command": _redact_workload_command(cmd),
            "timeouts": {
                "warmup_timeout_s": args.warmup_timeout_s,
                "capture_timeout_s": args.capture_timeout_s,
                "export_timeout_s": export_s,
                "cleanup_grace_s": args.cleanup_grace_s,
                "outer_timeout_s": outer_s,
            },
            "deferred_checks": ["physical die admission", "capture runtime availability"],
        }
        if lease_overlay is not None:
            validate_capture_lease(lease_overlay, extra_env, args.expected_workers, planning=True)
            plan_payload["lease"] = lease_receipt_metadata(lease_overlay)
        return emit_report(plan_payload, args.output)

    if args.prepare_session_id:
        dies = validate_capture_lease(lease_overlay, extra_env, args.expected_workers)
        observe_capture_dies(dies, Deadline.from_timeout(outer_s, cleanup_grace_s=0.0),
                             required_hbm_mib=args.required_hbm_mib)
        payload = prepare_standby_session(
            args.prepare_session_id,
            output_dir=args.output_dir,
            gear=args.gear,
            cann_root=args.cann_root,
            shm_dir=args.shm_dir,
            cache_root=args.cache_root,
            shim_lru_max=args.shim_lru_max,
            lock_timeout_s=args.lock_timeout_s,
            extra_env=extra_env or None,
        )
        if lease_overlay is not None:
            payload["lease"] = lease_receipt_metadata(lease_overlay)
        if args.output:
            write_json_report(payload, args.output)
            prep_summary: dict[str, Any] = {
                "output": args.output,
                "status": payload["status"],
                "session_id": payload["session_id"],
            }
            if lease_overlay is not None:
                prep_summary["lease"] = payload["lease"]
            emit_raw_json(dict(sorted(prep_summary.items())))
        else:
            emit_raw_json(dict(sorted(payload.items())), indent=2)
        return 0

    guard_dies: tuple[int, ...] = ()
    if args.require_idle_dies or args.emit_release_receipt:
        import os

        raw_guard = (
            extra_env.get("ASCEND_RT_VISIBLE_DEVICES")
            or args.allowed_phy_ids
            or args.devices
            or os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        )
        if not raw_guard:
            raise ProfilerUsageError(
                "--require-idle-dies and --emit-release-receipt require physical die IDs "
                "via --devices, --allowed-phy-ids, or ASCEND_RT_VISIBLE_DEVICES"
            )
        guard_dies = parse_phy_id_list(raw_guard, field_name="--devices")
    if args.require_idle_dies:
        precheck_out = Path(args.output_dir) / "npu_smi_precheck.txt" if args.output_dir else None
        precheck_json = Path(args.output_dir) / "npu_smi_precheck_receipt.json" if args.output_dir else None
        verify_idle_dies(
            guard_dies,
            Deadline.from_timeout(min(45.0, outer_s), cleanup_grace_s=0.0),
            required_hbm_mib=args.required_hbm_mib,
            precheck_output=precheck_out,
            receipt_output=precheck_json,
        )

    release_receipt_dict: dict[str, Any] | None = None
    try:
        report = capture_profile(
            command=cmd if cmd else None,
            attach_session_id=args.attach_session_id,
            output_dir=args.output_dir,
            output=None if (lease_overlay is not None or args.emit_release_receipt) else args.output,
            gear=args.gear,
            cann_root=args.cann_root,
            shm_dir=args.shm_dir,
            cache_root=args.cache_root,
            shim_lru_max=args.shim_lru_max,
            lock_timeout_s=args.lock_timeout_s,
            framework=args.framework,
            min_warmup_steps=args.min_warmup_steps,
            steady_window_steps=args.steady_window_steps,
            target_capture_steps=args.target_capture_steps,
            max_cv_pct=args.max_cv_pct,
            replays_per_step=args.replays_per_step,
            require_zero_alloc_steps=bool(args.require_zero_alloc_steps),
            min_step_interval_us=args.min_step_interval_us,
            expected_workers=args.expected_workers,
            coordinated=args.coordinated,
            aicore_metrics=args.aicore_metrics,
            terminate_after_capture=bool(args.terminate_after_capture),
            warmup_timeout_s=args.warmup_timeout_s,
            capture_timeout_s=args.capture_timeout_s,
            export_timeout_s=90.0 if args.export_timeout_s is None else args.export_timeout_s,
            cleanup_grace_s=args.cleanup_grace_s,
            outer_timeout_s=args.outer_timeout_s,
            top_n=args.top,
            extra_env=extra_env or None,
            lease_overlay=lease_overlay,
            required_hbm_mib=args.required_hbm_mib,
            reserve_fast_export=args.export_timeout_s is not None,
        )
    finally:
        if args.emit_release_receipt:
            receipt_root = Path(args.output_dir) if args.output_dir else Path.cwd()
            receipt_root.mkdir(parents=True, exist_ok=True)
            release_receipt_dict = emit_release_receipt(
                guard_dies,
                Deadline.from_timeout(45.0, cleanup_grace_s=0.0),
                output_path=receipt_root / "npu_smi_release_receipt.json",
                raw_output_path=receipt_root / "npu_smi_after.txt",
            ).to_dict()
    if lease_overlay is not None:
        report["lease"] = lease_receipt_metadata(lease_overlay)
    if release_receipt_dict is not None:
        report["release_receipt"] = release_receipt_dict
    if (lease_overlay is not None or release_receipt_dict is not None) and args.output:
        write_json_report(report, args.output)
    if args.output:
        summary: dict[str, Any] = {
            "output": args.output,
            "schema_version": report["schema_version"],
            "status": report["status"],
            "failure_class": report.get("failure_class"),
            "gear": report["gear"],
            "worker_count": report["worker_count"],
            "transient_contaminated": report["transient_contaminated"],
        }
        if lease_overlay is not None:
            summary["lease"] = report["lease"]
        emit_raw_json(dict(sorted(summary.items())))
    else:
        emit_raw_json(dict(sorted(report.items())), indent=2)
    return 0 if report["status"] == "completed" else 1
