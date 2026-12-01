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
    2xx -> status=completed (exit 0), pre-dispatch or non-2xx -> status=failed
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
import shlex
import sys
import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import AgentArgumentParser, emit_raw_json
from mindie_agent.core.net import sanitize_url
from mindie_agent.core.outcome import Deadline, ExitCode, LockContentionError, normalize_exit_code

from ..capture.cann_abi import SHIM_CACHE_MAX_ENTRIES
from ..capture.collect import (
    ProfileController,
    ProfileWindowInjection,
    _endpoint_parts,
    check_profile_window,
    post_profile_action,
    profile_window_from_serve_args,
)
from ..capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    apply_lease_env,
    lease_receipt_metadata,
    parse_phy_id_list,
    resolve_lease_overlay,
)
from ..capture.native_capture import (
    capture_profile,
    prepare_standby_session,
    summarize_mspti_artifacts,
    validate_capture_timeouts,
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
    parser.add_argument("--execution-id", default=None, help="stable execution reconciliation identifier")
    parser.add_argument(
        "--timeout-s", "--timeout", dest="timeout_s", type=float,
        default=float(cfg["default_timeout_s"]),
        help="single-shot HTTP request timeout in seconds",
    )
    parser.add_argument("--profile-dir", default=None, help="profile output directory (for stateful --receipt mode)")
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
        result = controller.start() if action == "start_profile" else controller.stop()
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


def _http_reconcile_main(argv: Sequence[str]) -> int:
    parser = AgentArgumentParser(prog="mindie profiler capture http reconcile", allow_abbrev=False)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--state", "--resolved-state", choices=("open", "closed", "failed"), required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--timeout-s", type=float, default=float(_http_cfg()["default_timeout_s"]))
    parser.add_argument("--output", "-o")
    args = parser.parse_args(list(argv))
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


def _http_capture_main(argv: Sequence[str]) -> int:
    if argv and argv[0] == "reconcile":
        return _http_reconcile_main(argv[1:])
    cfg = _http_cfg()
    args = _build_http_capture_parser().parse_args(list(argv))
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        raise ProfilerUsageError("--timeout-s must be a positive number")
    if args.execution_id is not None and not args.execution_id.strip():
        raise ProfilerUsageError("--execution-id must be non-empty")

    wire_action = _HTTP_ACTION_TO_WIRE[args.action]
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
    if endpoint_issues:
        raw_result = {
            "status": "failed", "sent": False, "request_id": uuid.uuid4().hex,
            "error": endpoint_issues[0],
        }
    elif receipt_path is not None:
        execution_id, raw_result = _dispatch_receipt_action(
            args, receipt_path, base_endpoint, execution_id, wire_action,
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
    parser.add_argument("--export-timeout-s", type=float, default=90.0)
    parser.add_argument("--cleanup-grace-s", type=float, default=10.0)
    parser.add_argument("--outer-timeout-s", type=float, default=None)
    parser.add_argument("--top", type=int, default=12, help="hotspot rows retained per worker")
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



def build_capture_command(
    mode: str,
    *,
    output_dir: str | Path,
    command: Sequence[str] | str | None = None,
    endpoint: str | None = None,
    framework: str = "torch_npu",
    cards: int = 1,
    devices: Sequence[int] | None = None,
    msprof_options: Mapping[str, Any] | None = None,
    native_cann9_options: Mapping[str, Any] | None = None,
    framework_options: Mapping[str, Any] | None = None,
    http_options: Mapping[str, Any] | None = None,
    timeouts: Mapping[str, float] | None = None,
    python_executable: str = "python3",
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Build validated capture command plan for all 5 workflow capture modes (ISO-03 lazy)."""
    raw_mode = str(mode or "").strip().lower()
    canonical = _WORKFLOW_CAPTURE_MODE_ALIASES.get(raw_mode)
    if canonical is None:
        raise ValueError(
            f"Unsupported capture mode {mode!r}; expected one of "
            "('msprof', 'framework_torch_npu', 'cann9_mspti_fast', 'cann9_aclprof_deep', 'online_http')"
        )
    if cards < 1:
        raise ValueError(f"cards must be >= 1, got {cards}")

    out_str = str(output_dir)
    if isinstance(command, str):
        cmd_list = shlex.split(command) if command.strip() else []
    elif command is not None:
        cmd_list = [str(tok) for tok in command if str(tok)]
    else:
        cmd_list = []

    env: dict[str, str] = {}
    if devices:
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(int(d)) for d in devices)

    t_cfg = dict(timeouts or {})
    warmup_s = float(t_cfg.get("warmup_s", CAPTURE_DEFAULT_WARMUP_S))
    capture_s = float(t_cfg.get("capture_s", CAPTURE_DEFAULT_CAPTURE_S))
    export_s = float(t_cfg.get("export_s", CAPTURE_DEFAULT_EXPORT_S))
    grace_s = float(t_cfg.get("cleanup_grace_s", t_cfg.get("grace_s", CAPTURE_DEFAULT_GRACE_S)))
    outer_s = t_cfg.get("outer_timeout_s")
    if outer_s is not None:
        Deadline.assert_budget_invariant(
            float(outer_s),
            (warmup_s, capture_s, export_s),
            cleanup_grace_s=grace_s,
        )
        effective_outer_s = float(outer_s)
    else:
        effective_outer_s = warmup_s + capture_s + export_s + grace_s

    if canonical == "msprof":
        if not cmd_list:
            raise ValueError("msprof capture mode requires a non-empty command")
        m_opts = dict(msprof_options or {})
        aic_metrics = str(m_opts.get("aic_metrics") or "PipeUtilization")
        task_time = str(m_opts.get("task_time") or "l1")
        hccl_flag = "on" if bool(m_opts.get("hccl", True)) else "off"
        aicpu_flag = "on" if bool(m_opts.get("aicpu", True)) else "off"
        export_db = bool(m_opts.get("export_db", True))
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
            "plan": plan,
        }

    if canonical == "framework_torch_npu":
        from mindie_agent.profiler.capture.framework_capture import build_capture_plan

        f_opts = dict(framework_options or {})
        start_step = int(f_opts.get("start_step", 2))
        end_step = int(f_opts.get("end_step", 5))
        fw_name = str(framework or "torch_npu").strip().lower()
        if fw_name not in ("torch_npu", "vllm", "xllm", "mindie-sd"):
            fw_name = "torch_npu"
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
        argv = cmd_list if cmd_list else [python_executable, "-m", 'mindie_agent.profiler', "doctor"]
        return {
            "mode": canonical,
            "transport": "subprocess",
            "argv": argv,
            "command_str": shlex.join(argv),
            "export_argv": None,
            "env": env,
            "output_dir": out_str,
            "outer_timeout_s": effective_outer_s,
            "plan": plan,
        }

    if canonical in ("cann9_mspti_fast", "cann9_aclprof_deep"):
        n_opts = dict(native_cann9_options or {})
        gear = str(n_opts.get("gear") or ("fast" if canonical == "cann9_mspti_fast" else "deep"))
        if gear not in {"fast", "deep", "l0", "l1", "l2"}:
            raise ValueError(f"unsupported capture gear {gear!r}")
        attach_id = str(n_opts.get("attach_session_id") or "").strip() or None
        if cmd_list and attach_id is not None:
            raise ValueError(f"{canonical} accepts either a target command or attach_session_id")
        if not cmd_list and attach_id is None:
            raise ValueError(f"{canonical} requires either a target command or attach_session_id")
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
            "--export-timeout-s",
            str(export_s),
            "--cleanup-grace-s",
            str(grace_s),
            "--outer-timeout-s",
            str(effective_outer_s),
            "--shim-lru-max",
            str(int(n_opts.get("shim_lru_max", CAPTURE_SHIM_LRU_MAX))),
        ]
        if n_opts.get("lock_timeout_s") is not None:
            argv.extend(["--lock-timeout-s", str(n_opts["lock_timeout_s"])])
        if attach_id is not None:
            argv.extend(["--attach", attach_id])
        if cmd_list:
            argv.extend(["--", *cmd_list])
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
            "plan": None,
        }

    # online_http
    h_opts = dict(http_options or {})
    duration = float(h_opts.get("duration_s", h_opts.get("window_s", capture_s)))
    if not math.isfinite(duration) or not 0 < duration <= capture_s:
        raise ValueError("online HTTP duration must be positive and within capture_s")
    h_opts["duration_s"] = duration
    resolved_endpoint = str(endpoint or h_opts.get("endpoint") or "").strip()
    parsed = urllib.parse.urlsplit(resolved_endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"online_http capture mode requires a valid http(s) endpoint URL, got {resolved_endpoint!r}"
        )
    base_ep = resolved_endpoint.rstrip("/")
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
        out_str,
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
        out_str,
    ]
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
        "http_options": h_opts,
        "plan": None,
    }


def main(argv: Sequence[str]) -> int:
    raw = list(argv)
    if raw and raw[0] == "summarize":
        parser = AgentArgumentParser(prog="mindie profiler capture summarize", allow_abbrev=False)
        parser.add_argument("--root", required=True)
        parser.add_argument("--top", type=int, default=12)
        args = parser.parse_args(raw[1:])
        if args.top < 1:
            raise ProfilerUsageError("--top must be positive")
        return emit_report(summarize_mspti_artifacts(args.root, top_n=args.top), None)
    if raw and raw[0] == "http":
        return _http_capture_main(raw[1:])
    args = build_capture_parser().parse_args(raw)
    if args.shim_lru_max < 1:
        raise ProfilerUsageError("--shim-lru-max must be a positive integer")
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

    if args.dry_run:
        if args.prepare_session_id and cmd:
            raise ProfilerUsageError("--prepare-session does not accept a target command")
        if args.attach_session_id and cmd:
            raise ProfilerUsageError("--attach cannot be combined with a target command")
        outer_s, export_s = validate_capture_timeouts(
            gear=args.gear,
            warmup_timeout_s=args.warmup_timeout_s,
            capture_timeout_s=args.capture_timeout_s,
            export_timeout_s=args.export_timeout_s,
            cleanup_grace_s=args.cleanup_grace_s,
            outer_timeout_s=args.outer_timeout_s,
        )
        mode = (
            "prepare_session"
            if args.prepare_session_id
            else ("attach" if args.attach_session_id else ("launch" if cmd else "plan_only"))
        )
        plan_payload: dict[str, Any] = {
            "ok": True,
            "status": "dry_run",
            "dry_run": True,
            "executed": False,
            "mode": mode,
            "gear": args.gear,
            "expected_workers": args.expected_workers,
            "command": cmd,
            "timeouts": {
                "warmup_timeout_s": args.warmup_timeout_s,
                "capture_timeout_s": args.capture_timeout_s,
                "export_timeout_s": export_s,
                "cleanup_grace_s": args.cleanup_grace_s,
                "outer_timeout_s": outer_s,
            },
            "remote_python_check_skipped": True,
            "note": (
                "Dry-run validated locally without SSH, remote Python version checks, or NPU device capture."
            ),
        }
        if lease_overlay is not None:
            plan_payload["lease"] = lease_receipt_metadata(lease_overlay)
        emit_raw_json(dict(sorted(plan_payload.items())))
        return 0

    if args.prepare_session_id:
        if cmd:
            raise ProfilerUsageError("--prepare-session does not accept a target command")
        if not args.output_dir:
            raise ProfilerUsageError("--prepare-session requires --output-dir")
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

    if args.attach_session_id and cmd:
        raise ProfilerUsageError("--attach cannot be combined with a target command")
    if not args.attach_session_id and not cmd:
        raise ProfilerUsageError(
            "capture requires either '-- <command...>' (launch mode), '--attach <id>', or '--prepare-session <id>'"
        )

    report = capture_profile(
        command=cmd if cmd else None,
        attach_session_id=args.attach_session_id,
        output_dir=args.output_dir,
        output=None if lease_overlay is not None else args.output,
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
        export_timeout_s=args.export_timeout_s,
        cleanup_grace_s=args.cleanup_grace_s,
        outer_timeout_s=args.outer_timeout_s,
        top_n=args.top,
        extra_env=extra_env or None,
    )
    if lease_overlay is not None:
        report["lease"] = lease_receipt_metadata(lease_overlay)
        if args.output:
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
