# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit online profile-window control with honest outcome accounting.

[Role]
Send exactly one ``POST /start_profile`` or ``POST /stop_profile`` to a
framework-injected profile window.  This module never starts a service, never
runs a workload, never collects a trace, and never waits for a wall-clock
window.  ``stop_profile`` is the explicit export trigger; elapsed time is not
used to decide that a window opened, closed, or exported.

[Invariants]
- The window must first pass the framework-injection check.  A missing or
  invalid ``--profiler-config`` / ``VLLM_TORCH_PROFILER_DIR`` injection is a
  pre-request failure and is reported as ``failed``.
- An HTTP rejection (non-2xx or an explicit JSON failure) or a pre-request transport failure is
  ``failed``.  A timeout or a response lost after sending is ``unknown`` and
  keeps a reconciliation identity.  It is never retried blindly.
- A controller with an outstanding ``unknown`` action refuses further
  start/stop sends until ``reconcile()`` records explicit evidence.
- State transitions are driven only by acknowledgements and explicit
  reconciliation, never by timers.

[Timeouts & Locks]
One bounded ``http.client`` request per call (default 600s, hard cap 3600s)
with a 64 KiB response cap.  No retry loop, subprocess, or sleep.  A small
in-process state lock is non-reentrant and only held during transitions.

[Side-Effect Policy]
Network I/O happens only when a caller invokes ``start()`` or ``stop()``.
The optional receipt is written atomically to the caller-provided path; this
module never writes workspace state, reads ``.vaws-local``, or imports VAWS.
"""

from __future__ import annotations

import errno
import http.client
import json
import os
import re
import socket
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.redact import redact_text_local

from .collect_transport import (
    RECONCILE_SCHEMA,
    mark_unknown,
)
from .collect_transport import (
    reconcile_identity as _reconcile_identity,
)

SCHEMA_VERSION = "mindie-profiler-window/1"
CONTROL_SCHEMA = "mindie-profile-control/1"
ALLOWED_ACTIONS = ("start_profile", "stop_profile")
DEFAULT_TIMEOUT_SECONDS = 600.0
MAX_TIMEOUT_SECONDS = 3600.0
DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class ProfileWindowInjection:
    """Facts the serving framework injected before the endpoints can exist."""

    enabled: bool
    framework: str
    profiler: str
    profile_dir: str
    endpoint: str
    execution_id: str
    api_server_count: int | None = 1
    export_type: str | None = None
    source: str = "unknown"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "framework": self.framework,
            "profiler": self.profiler,
            "profile_dir": self.profile_dir,
            "endpoint": self.endpoint,
            "execution_id": self.execution_id,
            "api_server_count": self.api_server_count,
            "export_type": self.export_type,
            "source": self.source,
            "detail": self.detail,
        }


def _arg_value(argv: list[str], flag: str) -> str | None:
    value = None
    for index, item in enumerate(argv):
        if item == flag:
            if index + 1 < len(argv):
                value = argv[index + 1]
        elif item.startswith(flag + "="):
            value = item.split("=", 1)[1]
    return value


def profile_window_from_serve_args(
    serve_args: list[str] | tuple[str, ...],
    *,
    endpoint: str,
    execution_id: str,
    environ: Mapping[str, str] | None = None,
) -> ProfileWindowInjection:
    """Derive the injected window from a real ``vllm serve`` argv / environment.

    ``--profiler-config`` is the mechanism the referenced collection skill
    forwards.  ``VLLM_TORCH_PROFILER_DIR`` is the equivalent framework
    environment injection.  Absence of both means the endpoints must not be
    called.
    """
    argv = [str(item) for item in serve_args]
    config_text = _arg_value(argv, "--profiler-config")
    env = os.environ if environ is None else environ
    if config_text is not None:
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError as exc:
            return ProfileWindowInjection(
                enabled=False, framework="vllm", profiler="torch", profile_dir="",
                endpoint=endpoint, execution_id=execution_id, api_server_count=None,
                source="serve_args_invalid", detail=f"invalid --profiler-config JSON: {exc}",
            )
        if not isinstance(config, Mapping):
            return ProfileWindowInjection(
                enabled=False, framework="vllm", profiler="torch", profile_dir="",
                endpoint=endpoint, execution_id=execution_id, api_server_count=None,
                source="serve_args_invalid", detail="--profiler-config is not an object",
            )
        count = _arg_value(argv, "--api-server-count")
        try:
            api_server_count = int(count) if count is not None else 1
        except ValueError:
            api_server_count = None
        invalid_booleans = sorted(
            key for key in (
                "torch_profiler_record_shapes", "torch_profiler_use_gzip", "torch_profiler_with_flops",
                "torch_profiler_with_memory", "torch_profiler_with_stack",
            )
            if key in config and type(config[key]) is not bool
        )
        if invalid_booleans:
            return ProfileWindowInjection(
                enabled=False, framework="vllm", profiler="torch", profile_dir="",
                endpoint=endpoint, execution_id=execution_id, source="serve_args_invalid",
                detail=f"expected boolean options: {', '.join(invalid_booleans)}",
            )
        raw_export = config.get("export_type")
        export_type = (
            ",".join(str(item) for item in raw_export)
            if isinstance(raw_export, (list, tuple))
            else (str(raw_export) if raw_export is not None else None)
        )
        return ProfileWindowInjection(
            enabled=True, framework="vllm", profiler=str(config.get("profiler") or "torch"),
            profile_dir=str(config.get("torch_profiler_dir") or ""), endpoint=endpoint,
            execution_id=execution_id, api_server_count=api_server_count,
            export_type=export_type, source="serve_args",
        )
    cmd_head = os.path.basename(argv[0]) if argv else ""
    fw_flag = (_arg_value(argv, "--framework") or "").strip().lower()
    is_sd_cmd = (
        fw_flag in {"mindie-sd", "mindiesd", "mindie_sd"}
        or cmd_head in {"mindiesd", "mindie-sd", "mindie_sd", "mindie_bench.py", "xpu-perf-plugin"}
        or any(os.path.basename(tok) in {"mindie_bench.py", "xpu-perf-plugin"} or "mindiesd" in tok for tok in argv[:3])
    )
    sd_enable = str(env.get("MINDIE_SD_PROFILER_ENABLE") or "").strip().lower() in {"1", "true", "yes"}
    sd_env_dir = str(env.get("MINDIE_SD_PROFILE_DIR") or "").strip()
    if is_sd_cmd or sd_enable or sd_env_dir:
        sd_dir = str(_arg_value(argv, "--profile_dir") or sd_env_dir or "./mindie_sd_profile").strip()
        if isinstance(environ, dict):
            environ.setdefault("MINDIE_SD_PROFILER_ENABLE", "1")
            environ.setdefault("MINDIE_SD_PROFILER_WARMUP_STEPS", "2")
        warmup = str(env.get("MINDIE_SD_PROFILER_WARMUP_STEPS") or "2").strip()
        return ProfileWindowInjection(
            enabled=True, framework="mindie-sd", profiler="torch",
            profile_dir=sd_dir, endpoint=endpoint, execution_id=execution_id,
            api_server_count=1, export_type="db", source="mindie_sd_env_or_args",
            detail=f"MINDIE_SD_PROFILER_ENABLE=1,MINDIE_SD_PROFILER_WARMUP_STEPS={warmup}",
        )
    is_xllm_cmd = cmd_head in {"xllm", "xllm-service", "xllm_service"} or any(
        tok in {"--enable_mspti", "--mstx_range"} for tok in argv
    )
    use_mspti = str(env.get("USE_MSPTI") or "").strip().lower() in {"1", "true", "yes"}
    mstx_range = str(env.get("LLM_MSTX_RANGE") or _arg_value(argv, "--mstx_range") or "").strip()
    xllm_prof_dir = str(
        _arg_value(argv, "--profile_dir") or _arg_value(argv, "--profiler_dir")
        or env.get("XLLM_PROFILER_DIR") or env.get("MSPROF_OUTPUT_DIR") or ""
    ).strip()
    if is_xllm_cmd or use_mspti or mstx_range or xllm_prof_dir:
        enabled = bool(use_mspti or mstx_range or xllm_prof_dir or "--enable_mspti" in argv)
        return ProfileWindowInjection(
            enabled=enabled, framework="xllm",
            profiler="mspti" if (use_mspti or mstx_range or "--enable_mspti" in argv) else "msprof",
            profile_dir=xllm_prof_dir or ("./xllm_profile" if enabled else ""),
            endpoint=endpoint, execution_id=execution_id, api_server_count=1, export_type="db",
            source="xllm_env_or_args" if enabled else "absent",
            detail=f"LLM_MSTX_RANGE={mstx_range}" if mstx_range else "",
        )
    env_dir = str(env.get("VLLM_TORCH_PROFILER_DIR") or "")
    if env_dir:
        return ProfileWindowInjection(
            enabled=True, framework="vllm", profiler="torch", profile_dir=env_dir,
            endpoint=endpoint, execution_id=execution_id, api_server_count=None, source="environment",
        )
    return ProfileWindowInjection(
        enabled=False, framework="vllm", profiler="torch", profile_dir="",
        endpoint=endpoint, execution_id=execution_id, api_server_count=None, source="absent",
    )


def _as_injection(value: ProfileWindowInjection | Mapping[str, Any]) -> ProfileWindowInjection:
    if isinstance(value, ProfileWindowInjection):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("injection must be a ProfileWindowInjection or mapping")
    enabled = value.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("profile window enabled must be a boolean")
    return ProfileWindowInjection(
        enabled=enabled,
        framework=str(value.get("framework") or "vllm"),
        profiler=str(value.get("profiler") or "torch"),
        profile_dir=str(value.get("profile_dir") or ""),
        endpoint=str(value.get("endpoint") or ""),
        execution_id=str(value.get("execution_id") or ""),
        api_server_count=value.get("api_server_count"),
        export_type=(str(value["export_type"]) if value.get("export_type") is not None else None),
        source=str(value.get("source") or "mapping"),
        detail=str(value.get("detail") or ""),
    )


_DISALLOWED_URL_CHARS_RE = re.compile(r"[\x00-\x20\x7f]")
_STDLIB_HTTP_CONNECTION = http.client.HTTPConnection


def _has_disallowed_url_chars(value: str) -> bool:
    return bool(_DISALLOWED_URL_CHARS_RE.search(value)) or any(ch.isspace() for ch in value)


def _endpoint_parts(endpoint: str) -> tuple[Any, list[dict[str, str]]]:
    issues: list[dict[str, str]] = []
    if _has_disallowed_url_chars(endpoint):
        return None, [{
            "code": "endpoint_invalid",
            "message": "endpoint must not contain whitespace or control characters",
        }]
    try:
        parts = urlsplit(endpoint)
    except ValueError:
        return None, [{"code": "endpoint_invalid", "message": "endpoint is not a valid URL"}]
    if parts.scheme not in ("http", "https"):
        issues.append({"code": "endpoint_scheme", "message": "endpoint must be http or https"})
    if not parts.hostname:
        issues.append({"code": "endpoint_host", "message": "endpoint has no host"})
    elif _has_disallowed_url_chars(parts.hostname):
        issues.append({"code": "endpoint_host", "message": "endpoint host must not contain whitespace or control characters"})
    else:
        try:
            parts.hostname.encode("ascii")
        except UnicodeEncodeError:
            try:
                parts.hostname.encode("idna")
            except UnicodeError as exc:
                issues.append({"code": "endpoint_host", "message": f"invalid endpoint host: {exc}"})
    if parts.path and (_has_disallowed_url_chars(parts.path) or not parts.path.isascii()):
        issues.append({"code": "endpoint_path", "message": "endpoint path contains disallowed characters"})
    if parts.username is not None:
        issues.append({"code": "endpoint_userinfo", "message": "endpoint must not carry userinfo"})
    if parts.query or parts.fragment:
        issues.append({"code": "endpoint_query", "message": "endpoint must not carry query or fragment"})
    try:
        port = parts.port
    except ValueError:
        issues.append({"code": "endpoint_port", "message": "endpoint port must be in 1..65535"})
    else:
        if port is not None and port <= 0:
            issues.append({"code": "endpoint_port", "message": "endpoint port must be in 1..65535"})
    if issues:
        return None, issues
    return parts, []


def check_profile_window(injection: ProfileWindowInjection | Mapping[str, Any]) -> dict[str, Any]:
    """Check the framework injection before any endpoint is contacted."""
    try:
        window = _as_injection(injection)
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "issues": [{"code": "window_missing", "message": str(exc)}],
            "warnings": [],
            "injection": None,
        }
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    if not window.enabled:
        issues.append({"code": "window_not_enabled", "message": "no framework-injected profiler window is enabled"})
    if window.framework not in ("vllm", "xllm", "mindie-sd"):
        issues.append({"code": "framework_unsupported", "message": f"framework {window.framework!r} does not provide these endpoints"})
    allowed_profilers = ("torch", "mspti", "msprof") if window.framework in ("xllm", "mindie-sd") else ("torch",)
    if window.profiler not in allowed_profilers:
        issues.append({"code": "profiler_unsupported", "message": f"profiler {window.profiler!r} is not supported for {window.framework}"})
    if not window.profile_dir.strip() or "\n" in window.profile_dir or "\x00" in window.profile_dir:
        issues.append({"code": "profile_dir_missing", "message": "profile output directory is empty or invalid"})
    if not window.execution_id.strip():
        issues.append({"code": "execution_id_missing", "message": "execution identity is required for reconciliation"})
    parts, endpoint_issues = _endpoint_parts(window.endpoint)
    issues.extend(endpoint_issues)
    if window.api_server_count is not None and (
        not isinstance(window.api_server_count, int) or window.api_server_count < 1
    ):
        issues.append({"code": "api_server_count_invalid", "message": "api server count must be a positive integer"})
    elif window.api_server_count is not None and window.api_server_count > 1:
        warnings.append({
            "code": "multi_api_server_routing",
            "message": "multi-api-server mode can answer a control request on a server that does not drive workers",
        })
    if window.export_type is not None:
        export = window.export_type.strip().lower()
        if export not in ("db", "both"):
            warnings.append({
                "code": "db_export_not_declared",
                "message": f"declared export_type={window.export_type!r} does not include DB",
            })
    return {
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "injection": window.to_dict(),
        "endpoint_valid": parts is not None,
    }


def _action_url(endpoint: str, action: str) -> str:
    return endpoint.rstrip("/") + "/" + action


def _request_path(endpoint: str, action: str) -> str:
    parts = urlsplit(endpoint)
    base = parts.path.rstrip("/")
    return f"{base}/{action}" if base else f"/{action}"


CAPTURE_CREDENTIAL_NAME = (
    r"(?:[a-z0-9]+[-_])*(?:(?:access|auth|refresh|id|session|bearer|oauth|csrf|security|service|api)?token|"
    r"(?:client|api|app|consumer|shared|webhook)?secret|api[-_]?key|secret[-_]?key|password|passwd|passphrase|"
    r"pwd|credential[s]?|authorization|cookie)"
)
_CREDENTIAL_FIELD = re.compile(CAPTURE_CREDENTIAL_NAME, re.IGNORECASE)
_CREDENTIAL_TEXT = re.compile(
    rf"""(?i)(?<![\w-])((?P<quote>["']?){CAPTURE_CREDENTIAL_NAME}(?P=quote)"""
    r"""\s*[:=]\s*(?:(?:Bearer|Basic)\s+)?|\bBearer\s+)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;]+)"""
)
_REDACTED_CREDENTIAL = "[REDACTED:SECRET]"
_RESPONSE_FAILURE_MARKER = re.compile(
    r'(?<!\\)"(?:(?:ok|success)"\s*:\s*false\b|status"\s*:\s*"\s*(?:error|failed)\s*")',
    re.IGNORECASE,
)


def redact_capture_text(value: str) -> str:
    return redact_text_local(_CREDENTIAL_TEXT.sub(r"\1" + _REDACTED_CREDENTIAL, value))


def _redact_response_json(value: Any) -> Any:
    match value:
        case dict():
            return {
                redact_text_local(key): (
                    _REDACTED_CREDENTIAL if _CREDENTIAL_FIELD.fullmatch(key) else _redact_response_json(child)
                )
                for key, child in value.items()
            }
        case list():
            return [_redact_response_json(child) for child in value]
        case str():
            return redact_capture_text(value)
        case _:
            return value


def _response_evidence(raw: bytes, *, truncated: bool) -> tuple[str, bool]:
    body = raw.decode("utf-8", errors="replace")
    if truncated:
        # A bounded prefix can cut a credential in the middle of its syntax.
        return "", _RESPONSE_FAILURE_MARKER.search(body) is not None
    try:
        document = json.loads(body)
    except (json.JSONDecodeError, RecursionError):
        # Withhold malformed JSON that cannot be safely traversed.
        if body.lstrip().startswith(("{", "[")):
            return "", False
        return redact_capture_text(body), False
    failed = isinstance(document, dict) and (
        document.get("ok") is False
        or document.get("success") is False
        or str(document.get("status")).strip().lower() in {"error", "failed"}
    )
    try:
        return json.dumps(_redact_response_json(document), ensure_ascii=True), failed
    except RecursionError:
        return "", failed


def _base_result(
    *,
    action: str,
    endpoint: str,
    execution_id: str,
    request_id: str,
    started_at: str,
) -> dict[str, Any]:
    return {
        "schema_version": CONTROL_SCHEMA,
        "action": action,
        "endpoint": endpoint,
        "execution_id": execution_id,
        "request_id": request_id,
        "started_at": started_at,
        "finished_at": None,
        "status": "failed",
        "sent": False,
        "external_effect": "none",
        "http_status": None,
        "body": "",
        "body_truncated": False,
        "error": None,
        "reconcile": None,
    }


def _validate_timeout(timeout: float) -> float:
    if not _is_number(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number")
    return min(float(timeout), MAX_TIMEOUT_SECONDS)


def profile_iteration_options(
    action: str, delay_iterations: int | None, max_iterations: int | None,
) -> dict[str, int]:
    """Return only explicit vLLM start overrides. Zero max would enable unbounded collection."""
    options: dict[str, int] = {}
    if delay_iterations is not None:
        if type(delay_iterations) is not int or delay_iterations < 0:
            raise ValueError("delay_iterations must be a non-negative integer")
        options["delay_iterations"] = delay_iterations
    if max_iterations is not None:
        if type(max_iterations) is not int or max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")
        options["max_iterations"] = max_iterations
    if options and action != "start_profile":
        raise ValueError("iteration limits are only valid for start_profile")
    return options


def post_profile_action(
    endpoint: str,
    action: str,
    *,
    execution_id: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    request_id: str | None = None,
    delay_iterations: int | None = None,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    """Send one explicit control request and classify its external effect.

    A returned ``unknown`` means the request was sent but no acknowledgement
    was observed.  The caller must reconcile it; this function never retries.
    """
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"unsupported action {action!r}; allowed {ALLOWED_ACTIONS}")
    options = profile_iteration_options(action, delay_iterations, max_iterations)
    timeout = _validate_timeout(timeout)
    if not isinstance(max_response_bytes, int) or max_response_bytes <= 0:
        raise ValueError("max_response_bytes must be a positive integer")
    started_at = _utc_now()
    request_id = request_id or uuid.uuid4().hex
    result = _base_result(
        action=action,
        endpoint=endpoint,
        execution_id=execution_id,
        request_id=request_id,
        started_at=started_at,
    )
    if options:
        result["requested_iterations"] = options
    parts, issues = _endpoint_parts(endpoint)
    if issues or parts is None:
        result["error"] = {"code": "endpoint_invalid", "message": issues[0]["message"] if issues else "invalid endpoint"}
        result["finished_at"] = _utc_now()
        return result
    assert parts.hostname is not None
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = _request_path(endpoint, action)
    target = _action_url(endpoint, action)
    result["target"] = target
    connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection: Any = None
    try:
        connection = connection_class(parts.hostname, port, timeout=timeout)
        orig_send = (
            getattr(connection, "send", None)
            if isinstance(connection, _STDLIB_HTTP_CONNECTION)
            else None
        )
        if callable(orig_send):
            def _tracked_send(data: Any) -> Any:
                result["sent"] = True
                return orig_send(data)

            connection.send = _tracked_send  # type: ignore[method-assign]
        connection.connect()
        connection.request(
            "POST",
            path,
            body=json.dumps(options).encode("utf-8") if options else b"",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "mindie-profiler-window/1",
            },
        )
        result["sent"] = True
        response = connection.getresponse()
        raw = response.read(max_response_bytes + 1)
        truncated = len(raw) > max_response_bytes
        result.update({
            "http_status": response.status, "body_truncated": truncated,
        })
        if not truncated and response.length:
            raise http.client.IncompleteRead(raw, response.length)
        result["body"], body_failed = _response_evidence(raw[:max_response_bytes], truncated=truncated)
        if not 200 <= response.status < 300:
            result["external_effect"] = "rejected"
            result["error"] = {
                "code": "http_rejected",
                "message": f"{action} rejected with HTTP {response.status}",
            }
        elif body_failed:
            result["external_effect"] = "rejected"
            result["error"] = {
                "code": "http_body_failure",
                "message": f"{action} response declared failure",
            }
        else:
            result["status"] = "ok"
            result["external_effect"] = "acknowledged"
    except TimeoutError as exc:
        if "timed out" not in str(exc).lower() and exc.args:
            raise
        if not result["sent"]:
            result["error"] = {
                "code": "connect_timeout",
                "message": str(exc) or "connection timed out before the request was sent",
            }
        else:
            mark_unknown(
                result, code="request_timeout",
                message=str(exc) or "control request timed out",
                request_id=request_id, action=action, endpoint=endpoint,
                execution_id=execution_id, started_at=started_at,
            )
    except http.client.InvalidURL as exc:
        result["error"] = {
            "code": "endpoint_invalid",
            "message": f"{type(exc).__name__}: {exc}",
        }
    except (http.client.RemoteDisconnected, http.client.BadStatusLine, http.client.IncompleteRead, http.client.HTTPException) as exc:
        if result["sent"]:
            mark_unknown(
                result, code="response_lost",
                message=f"{type(exc).__name__}: {exc}",
                request_id=request_id, action=action, endpoint=endpoint,
                execution_id=execution_id, started_at=started_at,
            )
        else:
            result["error"] = {
                "code": "request_failed",
                "message": f"{type(exc).__name__}: {exc}",
            }
    except (ConnectionRefusedError, socket.gaierror) as exc:
        if result["sent"]:
            # ``getresponse()`` may refuse/close after the POST reached the
            # server; the external effect is unknown, never a clean failure.
            mark_unknown(
                result, code="response_lost", message=str(exc) or type(exc).__name__,
                request_id=request_id, action=action, endpoint=endpoint,
                execution_id=execution_id, started_at=started_at,
            )
        else:
            result["error"] = {"code": "connect_failed", "message": str(exc) or type(exc).__name__}
    except OSError as exc:
        if result["sent"]:
            # The request may have reached the server before the transport
            # failed (ConnectionAbortedError, SSLEOFError, ...).  Never claim
            # the external effect is known or permit a blind duplicate.
            mark_unknown(
                result, code="response_lost", message=str(exc),
                request_id=request_id, action=action, endpoint=endpoint,
                execution_id=execution_id, started_at=started_at,
            )
        elif exc.errno in (
            errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EADDRNOTAVAIL
        ):
            result["error"] = {"code": "connect_failed", "message": str(exc)}
        else:
            result["error"] = {"code": "transport_failed", "message": str(exc)}
    finally:
        if connection is not None:
            connection.close()
        result["finished_at"] = _utc_now()
    return result


def start_profile(endpoint: str, *, execution_id: str, **kwargs: Any) -> dict[str, Any]:
    return post_profile_action(endpoint, "start_profile", execution_id=execution_id, **kwargs)


def stop_profile(endpoint: str, *, execution_id: str, **kwargs: Any) -> dict[str, Any]:
    return post_profile_action(endpoint, "stop_profile", execution_id=execution_id, **kwargs)


def _failed_before_send(
    *, action: str, endpoint: str, execution_id: str, code: str, message: str
) -> dict[str, Any]:
    result = _base_result(
        action=action,
        endpoint=endpoint,
        execution_id=execution_id,
        request_id=uuid.uuid4().hex,
        started_at=_utc_now(),
    )
    result["error"] = {"code": code, "message": message}
    result["finished_at"] = _utc_now()
    return result


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n", mode=0o600)


class ProfileController:
    """State machine that refuses blind retries of an unknown control action."""

    def __init__(
        self,
        injection: ProfileWindowInjection | Mapping[str, Any],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        receipt_path: str | Path | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        persist: bool = True,
    ) -> None:
        self.window = _as_injection(injection)
        self.timeout = _validate_timeout(timeout)
        self.receipt_path = Path(receipt_path) if receipt_path is not None else None
        self.max_response_bytes = max_response_bytes
        self.window_check = check_profile_window(self.window)
        self.state = "closed" if self.window_check["ok"] else "unavailable"
        self.pending_unknown: dict[str, Any] | None = None
        self.actions: list[dict[str, Any]] = []
        self.last_error: dict[str, str] | None = None
        self._lock = threading.Lock()
        self._saved_receipt: Mapping[str, Any] | None = None
        self._receipt_unconfirmed = False
        if persist and self.receipt_path is not None:
            with self._receipt_transaction():
                self._persist()

    @classmethod
    def from_receipt(cls, path: str | Path, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> ProfileController:
        receipt_path = Path(path)
        with cls._receipt_lock(receipt_path, _validate_timeout(timeout)):
            data = load_receipt(receipt_path)
        raw_check = data.get("window_check")
        if raw_check is not None and not isinstance(raw_check, Mapping):
            raise ValueError("receipt window_check must be a JSON object")
        raw_injection = raw_check.get("injection") if isinstance(raw_check, Mapping) else {}
        if raw_injection is not None and not isinstance(raw_injection, Mapping):
            raise ValueError("receipt window_check.injection must be a JSON object")
        inj = raw_injection or {}
        injection = ProfileWindowInjection(
            enabled=bool(inj.get("enabled")),
            framework=str(inj.get("framework") or "vllm"),
            profiler=str(inj.get("profiler") or "torch"),
            profile_dir=str(data.get("profile_dir") or ""),
            endpoint=str(data.get("endpoint") or ""),
            execution_id=str(data.get("execution_id") or ""),
            api_server_count=inj.get("api_server_count"),
            export_type=inj.get("export_type"),
            source="receipt",
        )
        controller = cls(injection, timeout=timeout, receipt_path=receipt_path, persist=False)
        controller._restore(data)
        return controller

    def _restore(self, data: Mapping[str, Any]) -> None:
        raw_actions = data.get("actions")
        if raw_actions is not None and not isinstance(raw_actions, list):
            raise ValueError("receipt actions must be a JSON list")
        self.state = str(data.get("state") or self.state)
        self.pending_unknown = data.get("pending_unknown")
        self.actions = list(raw_actions or [])
        self.window_check = data.get("window_check") or self.window_check
        self.last_error = data.get("last_error")
        self._saved_receipt = data
        self._receipt_unconfirmed = False

    @staticmethod
    def _receipt_lock(path: Path, timeout: float) -> FileLock:
        resolved = path.resolve()
        return FileLock(resolved.with_name(resolved.name + ".lock"), deadline=Deadline.from_timeout(timeout))

    @contextmanager
    def _receipt_transaction(self) -> Iterator[None]:
        with self._lock:
            path = self.receipt_path
            if path is None:
                yield
                return
            with self._receipt_lock(path, self.timeout):
                if path.exists():
                    data = load_receipt(path)
                    if (
                        data.get("endpoint") != self.window.endpoint
                        or data.get("execution_id") != self.window.execution_id
                    ):
                        raise ValueError("receipt endpoint or execution ID does not match the controller")
                    if not self._receipt_unconfirmed or data != self._saved_receipt:
                        self._restore(data)
                yield

    @property
    def ready(self) -> bool:
        return bool(self.window_check["ok"])

    def _receipt(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION, "execution_id": self.window.execution_id,
            "endpoint": self.window.endpoint, "profile_dir": self.window.profile_dir,
            "window_check": self.window_check, "state": self.state,
            "pending_unknown": self.pending_unknown, "last_error": self.last_error,
            "actions": list(self.actions), "updated_at": _utc_now(),
        }

    def _persist(self) -> None:
        if self.receipt_path is not None:
            data = self._receipt()
            _write_json_atomic(self.receipt_path, data)
            self._saved_receipt = data
            self._receipt_unconfirmed = False

    def _persist_or_warn(self, result: dict[str, Any]) -> bool:
        try:
            self._persist()
        except TimeoutError:
            raise
        except OSError as exc:
            self._receipt_unconfirmed = True
            result["receipt_warning"] = f"receipt persistence failed: {exc}"
            result["receipt_unconfirmed"] = True
            return False
        return True

    def _remember(self, result: dict[str, Any]) -> None:
        self.actions.append(result)
        if result["status"] == "ok":
            self.state = "open" if result["action"] == "start_profile" else "closed"
            self.pending_unknown = None
            self.last_error = None
        elif result["status"] == "unknown":
            self.state = "unknown"
            self.pending_unknown = result.get("reconcile")
            self.last_error = result.get("error")
        else:
            self.last_error = result.get("error")
            if result["action"] == "start_profile" and self.state not in ("open", "unknown", "unavailable"):
                self.state = "closed"
        self._persist_or_warn(result)

    def _dispatch(self, action: str, **options: int) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        endpoint = self.window.endpoint
        execution_id = self.window.execution_id
        pending = _reconcile_identity(
            request_id=request_id, action=action, endpoint=endpoint,
            execution_id=execution_id, started_at=_utc_now(),
        )
        previous_state = self.state
        self.state, self.pending_unknown = "unknown", pending
        try:
            self._persist()
        except TimeoutError:
            self.state, self.pending_unknown = previous_state, None
            raise
        except OSError as exc:
            # A full disk must not prevent closing a known open window.
            if action != "stop_profile" or exc.errno != errno.ENOSPC:
                self.state, self.pending_unknown = previous_state, None
                return _failed_before_send(
                    action=action, endpoint=endpoint, execution_id=execution_id,
                    code="receipt_persistence_failed", message=str(exc),
                )
        result = post_profile_action(
            endpoint, action, execution_id=execution_id, timeout=self.timeout,
            max_response_bytes=self.max_response_bytes, request_id=request_id,
            **options,
        )
        if result["status"] != "unknown":
            self.state, self.pending_unknown = previous_state, None
        self._remember(result)
        return result

    def _blocked(self, action: str) -> dict[str, Any]:
        pending = self.pending_unknown or {}
        result = _failed_before_send(
            action=action,
            endpoint=self.window.endpoint,
            execution_id=self.window.execution_id,
            code="needs_reconciliation",
            message="an earlier control request has unknown external effect; reconcile before sending another",
        )
        result["pending_request_id"] = pending.get("request_id")
        result["reconcile"] = pending or None
        self._remember(result)
        return result

    def start(
        self, *, delay_iterations: int | None = None, max_iterations: int | None = None,
    ) -> dict[str, Any]:
        """Explicitly open a window; no timer and no internal retry."""
        options = profile_iteration_options("start_profile", delay_iterations, max_iterations)
        with self._receipt_transaction():
            if self.pending_unknown is not None or self.state == "unknown":
                return self._blocked("start_profile")
            if not self.ready:
                result = _failed_before_send(
                    action="start_profile", endpoint=self.window.endpoint,
                    execution_id=self.window.execution_id, code="profile_window_unavailable",
                    message="; ".join(issue["code"] for issue in self.window_check["issues"]),
                )
                self._remember(result)
                return result
            if self.state == "open":
                result = _failed_before_send(
                    action="start_profile", endpoint=self.window.endpoint,
                    execution_id=self.window.execution_id, code="window_already_open",
                    message="profile window is already open",
                )
                self._remember(result)
                return result
            return self._dispatch("start_profile", **options)

    def stop(self) -> dict[str, Any]:
        """Explicitly close the window and trigger export; no timer path."""
        with self._receipt_transaction():
            if self.pending_unknown is not None or self.state == "unknown":
                return self._blocked("stop_profile")
            if not self.ready:
                result = _failed_before_send(
                    action="stop_profile", endpoint=self.window.endpoint,
                    execution_id=self.window.execution_id, code="profile_window_unavailable",
                    message="; ".join(issue["code"] for issue in self.window_check["issues"]),
                )
                self._remember(result)
                return result
            if self.state != "open":
                result = _failed_before_send(
                    action="stop_profile", endpoint=self.window.endpoint,
                    execution_id=self.window.execution_id, code="window_not_open",
                    message="refusing to stop a window this controller did not open",
                )
                self._remember(result)
                return result
            return self._dispatch("stop_profile")

    def start_profile(
        self, *, delay_iterations: int | None = None, max_iterations: int | None = None,
    ) -> dict[str, Any]:
        return self.start(delay_iterations=delay_iterations, max_iterations=max_iterations)

    def stop_profile(self) -> dict[str, Any]:
        return self.stop()

    def reconcile(self, resolved_state: str, *, evidence: str) -> dict[str, Any]:
        """Resolve an outstanding unknown from explicit external evidence."""
        with self._receipt_transaction():
            if self.pending_unknown is None:
                return _failed_before_send(
                    action="reconcile",
                    endpoint=self.window.endpoint,
                    execution_id=self.window.execution_id,
                    code="no_pending_unknown",
                    message="no control action is awaiting reconciliation",
                )
            if resolved_state not in ("open", "closed", "failed"):
                raise ValueError("resolved_state must be open, closed, or failed")
            if not evidence.strip():
                raise ValueError("reconcile requires non-empty evidence")
            prev_state = self.state
            pending = self.pending_unknown
            self.state = resolved_state
            self.pending_unknown = None
            result = {
                "schema_version": RECONCILE_SCHEMA, "action": "reconcile",
                "endpoint": self.window.endpoint, "execution_id": self.window.execution_id,
                "request_id": pending.get("request_id"),
                "status": "ok" if resolved_state != "failed" else "failed",
                "resolved_state": resolved_state, "evidence": evidence,
                "external_effect": "none", "finished_at": _utc_now(),
            }
            self.actions.append(result)
            if not self._persist_or_warn(result):
                self.state, self.pending_unknown = prev_state, pending
                self.actions.pop()
                result.update({"status": "unknown", "reconcile": pending})
            return result


def load_receipt(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("receipt must be a JSON object")
    return value


__all__ = [
    "ALLOWED_ACTIONS", "CONTROL_SCHEMA", "ProfileController", "ProfileWindowInjection",
    "check_profile_window", "load_receipt", "post_profile_action",
    "profile_window_from_serve_args", "start_profile", "stop_profile",
]
