# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit on-demand diagnostic reporter (`diag report`), Triage Card v2,
20L enterprise proxy allowlist, bounded two-phase reconciliation, and Receipt Honesty.

[Role] Implements the sole remote diagnostic reporting entrypoint (`mindie-agent diag report`),
combining non-blocking single-flight locking, MAX_DRAIN_BATCH=8, Triage Card v2 rendering,
outbound redaction gating, bounded 8 MiB two-phase reconciliation, write-before-POST,
and P4.1 Receipt Honesty.
[Invariants]
- Zero background daemons, zero self-stored PAT/tokens, zero secrets in argv.
- `run_report_drain` ALWAYS binds self-log root (`diagnostics-self/`) to block recursion.
- `search/issues` miss NEVER proves absence; Phase 2 must cover `attempt_timestamp - 300s`
  within page and 8 MiB budgets or hard-stop with `reconciliation_window_exhausted` (+>=3600s).
- `outbox.begin_post()` MUST commit `state='uncertain'` + `attempt_timestamp` BEFORE any POST.
- Once remote POST succeeds, local SQLite recording errors preserve `is_error=False` / exit 0
  with `receipt_unconfirmed=True` and `receipt_warning`.
- Corrupt privacy.json (`ConsentState.UNAVAILABLE`) stops reporting without clearing Outbox.
[Timeouts & Locks] Non-blocking single-flight lock `state/report-drain.lock` (never unlinked);
monotonic Deadline shared across transport calls.
[Side-Effect Policy] Zero side effects on import; `--dry-run` performs 0 network calls and
0 Outbox state advances.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.consent import (
    SHARING_SCOPE_REQUIRED,
    ConsentRecord,
    ConsentState,
    evaluate_consent,
)
from mindie_agent.core.locks import try_singleflight_lock
from mindie_agent.core.net import (
    EnterpriseNetworkError,
    assert_network_allowed,
    build_outbound_opener,
    classify_network_failure,
    detect_html_interstitial,
    git_transport_environment,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, EffectState, ExitCode, OutcomeState, SubmissionState
from mindie_agent.core.platform import (
    resolve_config_home,
    resolve_diagnostics_root,
    resolve_reporter_db_path,
    which_native,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import redact_outbound
from mindie_agent.core.result import ToolResult, attach_receipt_warning
from mindie_agent.diagnostics.api import (
    IssueProvider,
    IssueTransport,
    OutboxEntry,
    ReportDrainReceipt,
    ReportItemReceipt,
)
from mindie_agent.diagnostics.bundle_doctor import (
    export_issue_event,
    prune_diagnostics,
)
from mindie_agent.diagnostics.context import bind_self_log_root, new_hex32
from mindie_agent.diagnostics.outbox import (
    PENDING_TTL_SECONDS,
    Outbox,
    QueueFullError,
    expire_stale_pending,
)
from mindie_agent.diagnostics.ring import active_consent_scope_key, has_diagnostic_leaks

__all__ = (
    "CARD_MAX_BYTES",
    "CLOCK_SKEW_SAFETY_S",
    "COMMENTS_MAX_PAGES",
    "COMMENTS_PER_PAGE",
    "DEFAULT_REPOSITORY",
    "LIST_MAX_PAGES",
    "LIST_PER_PAGE",
    "MAX_DRAIN_BATCH",
    "PROXY_TRANSPORT_ENV_ALLOWLIST",
    "RECONCILIATION_BACKOFF_S",
    "REPORT_SCHEMA",
    "RESPONSE_BYTES_BUDGET",
    "SEARCH_MAX_PAGES",
    "SEARCH_PER_PAGE",
    "TRANSPORT_MAX_BODY_BYTES",
    "BudgetExhaustedError",
    "GhIssueTransport",
    "GitCodeIssueTransport",
    "TransportError",
    "build_source_permalink",
    "build_transport_env",
    "compute_backoff_seconds",
    "compute_build_fingerprint",
    "compute_fault_signature",
    "compute_outbox_fingerprint",
    "drain_receipt_to_tool_result",
    "expire_stale_pending",
    "render_triage_card",
    "run_report_drain",
)

REPORT_SCHEMA: Literal["mindie-diag-report/2"] = "mindie-diag-report/2"
DEFAULT_REPOSITORY = "Ascend/MindIE-Agent"
MAX_DRAIN_BATCH = 8
RESPONSE_BYTES_BUDGET = 8 * 1024 * 1024
CARD_MAX_BYTES = 60 * 1024
TRANSPORT_MAX_BODY_BYTES = 256 * 1024
CLOCK_SKEW_SAFETY_S = 300.0
RECONCILIATION_BACKOFF_S = 3600.0
_CONFIRMED_REDACTION_LEAKS = ("redaction_scan_rejected", "gitleaks_detected")

SEARCH_PER_PAGE = 30
SEARCH_MAX_PAGES = 3
LIST_PER_PAGE = 30
LIST_MAX_PAGES = 5
COMMENTS_PER_PAGE = 25
COMMENTS_MAX_PAGES = 10

# ~20L enterprise proxy & transport environment allowlist (zero PAT/token inheritance)
PROXY_TRANSPORT_ENV_ALLOWLIST: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SSL_CLIENT_CERT",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "GH_CONFIG_DIR",
    "GH_HOST",
    "GITCODE_CONFIG_DIR",
    "GITCODE_HOST",
)
_BASE_RUNTIME_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
)
_FORBIDDEN_AUTH_ENV_KEYS: tuple[str, ...] = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITCODE_TOKEN",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
)


class TransportError(RuntimeError):
    """Structured IssueTransport error distinguishing retryable vs permanent failures."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "transport_error",
        retryable: bool = True,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class BudgetExhaustedError(TransportError):
    """Raised when cumulative Issue API response bytes exceed the 8 MiB cycle budget."""

    def __init__(self, used: int, budget: int) -> None:
        super().__init__(
            f"Issue API response byte budget exhausted ({used}/{budget} bytes)",
            error_code="response_budget_exhausted",
            retryable=True,
            retry_after_s=RECONCILIATION_BACKOFF_S,
        )


class _ConsentChangedError(RuntimeError):
    """Consent ceased to authorize publication during this drain."""


def build_transport_env(source_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build allowlisted child env preserving safe http.* GIT_CONFIG slots via core.net ([LOST-02])."""
    src = os.environ if source_env is None else source_env
    git_env = git_transport_environment(env=src)
    allowed = set(PROXY_TRANSPORT_ENV_ALLOWLIST) | set(_BASE_RUNTIME_ENV_KEYS)
    out = {k: v for k, v in git_env.items() if k in allowed and k not in _FORBIDDEN_AUTH_ENV_KEYS}

    for key, val in git_env.items():
        if key in _FORBIDDEN_AUTH_ENV_KEYS:
            continue
        if (
            key in ("GIT_CONFIG_COUNT", "GIT_SSL_CAINFO", "GIT_TERMINAL_PROMPT", "GCM_INTERACTIVE")
            or key.startswith("GIT_CONFIG_KEY_")
            or key.startswith("GIT_CONFIG_VALUE_")
        ):
            out[key] = val
    return out


def _transport_env_overrides(source_env: Mapping[str, str] | None = None) -> tuple[tuple[str, str], ...]:
    """Compute env_overrides blanking forbidden auth vars while preserving safe http.* git slots."""
    src = os.environ if source_env is None else source_env
    allowed_env = build_transport_env(src)
    overrides_map: dict[str, str] = {}
    for key in _FORBIDDEN_AUTH_ENV_KEYS:
        if key in src:
            overrides_map[key] = ""
    if "GIT_CONFIG_PARAMETERS" in src:
        overrides_map["GIT_CONFIG_PARAMETERS"] = ""
    # Clear any caller GIT_CONFIG_KEY_*/VALUE_* slots not projected into allowed_env
    for key in src:
        if (
            key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
            or key == "GIT_CONFIG_COUNT"
        ) and key not in allowed_env:
            overrides_map[key] = ""
    overrides_map.update(allowed_env)
    return tuple(overrides_map.items())


def compute_backoff_seconds(attempts: int) -> float:
    """Bounded exponential backoff: min(3600, 30 * 2^min(attempts, 7))."""
    exp = min(max(0, int(attempts)), 7)
    return min(RECONCILIATION_BACKOFF_S, 30.0 * (2**exp))


def _canonical_sha256(obj: object) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_build_fingerprint(event: Mapping[str, object]) -> str:
    """Build-scoped incident fingerprint embedded in `<!-- mindie-incident:<fp> -->`."""
    cls = event.get("classification") if isinstance(event.get("classification"), Mapping) else {}
    ev = event.get("evidence") if isinstance(event.get("evidence"), Mapping) else {}
    return _canonical_sha256(
        {
            "component": event.get("component", ""),
            "version": event.get("component_version", ""),
            "git_commit": event.get("git_commit", ""),
            "operation": event.get("operation", ""),
            "category": cls.get("category", "") if isinstance(cls, Mapping) else "",
            "reason_code": cls.get("reason_code", "") if isinstance(cls, Mapping) else "",
            "stack_fingerprint": ev.get("stack_fingerprint") if isinstance(ev, Mapping) else None,
        }
    )


def compute_fault_signature(event: Mapping[str, object]) -> str:
    """Cross-version root-cause signature (module+function pairs without line numbers)."""
    cls = event.get("classification") if isinstance(event.get("classification"), Mapping) else {}
    ev = event.get("evidence") if isinstance(event.get("evidence"), Mapping) else {}
    pairs: list[list[str]] = []
    if isinstance(ev, Mapping):
        raw_frames = ev.get("stack_frames")
        if isinstance(raw_frames, Sequence) and not isinstance(raw_frames, (str, bytes)):
            for f in raw_frames:
                if isinstance(f, Mapping):
                    pairs.append([str(f.get("module", "")), str(f.get("function", ""))])
    return _canonical_sha256(
        {
            "component": event.get("component", ""),
            "operation": event.get("operation", ""),
            "category": cls.get("category", "") if isinstance(cls, Mapping) else "",
            "reason_code": cls.get("reason_code", "") if isinstance(cls, Mapping) else "",
            "frames": pairs,
        }
    )


def compute_outbox_fingerprint(
    build_fingerprint: str,
    consent_scope_key: str,
    provider: IssueProvider,
    repository: str,
) -> str:
    """Primary key binding build_fingerprint with consent scope, provider, and repository."""
    return _canonical_sha256(
        {
            "build_fingerprint": build_fingerprint,
            "consent_scope_key": consent_scope_key,
            "provider": provider,
            "repository": repository,
        }
    )


def _resolve_build_commit(event: Mapping[str, object]) -> str:
    ev_commit = event.get("git_commit")
    if isinstance(ev_commit, str) and len(ev_commit) == 40:
        return ev_commit
    from mindie_agent.core.runtime import installed_build_commit

    return installed_build_commit()


def build_source_permalink(
    module: str,
    line: int,
    *,
    init: bool = False,
    provider: IssueProvider = "gitcode",
    repository: str = DEFAULT_REPOSITORY,
    git_commit: str = "",
) -> str | None:
    """Build dynamic source permalink from module path without hardcoding 17 repo maps."""
    if not module or not git_commit or len(git_commit) != 40 or line <= 0:
        return None
    rel_parts = module.split(".")
    rel_path = (
        f"{'/'.join(rel_parts)}/__init__.py" if init else f"{'/'.join(rel_parts)}.py"
    )
    host = "gitcode.com" if provider == "gitcode" else "github.com"
    return f"https://{host}/{repository}/blob/{git_commit}/{rel_path}#L{line}"


def _incident_marker(build_fingerprint: str) -> str:
    return f"<!-- mindie-incident:{build_fingerprint} -->"


def _fault_marker(fault_signature: str) -> str:
    return f"<!-- mindie-fault:{fault_signature} -->"


def render_triage_card(
    event: Mapping[str, object],
    *,
    build_fingerprint: str,
    fault_signature: str,
    provider: IssueProvider = "gitcode",
    repository: str = DEFAULT_REPOSITORY,
    comment_kind: Literal["additional_occurrence", "regression"] | None = None,
) -> tuple[str, str]:
    """Render <=60 KiB Triage Card v2 strictly from issue-stripped event fields."""
    safe_event = export_issue_event(event)
    if safe_event is None:
        raise ValueError("Cannot render Triage Card v2 from malformed diagnostic event")

    comp = str(safe_event.get("component", "unknown"))
    op = str(safe_event.get("operation", "unknown"))
    ver = str(safe_event.get("component_version", "")) or "unknown"
    commit = _resolve_build_commit(safe_event)
    cls = safe_event.get("classification") if isinstance(safe_event.get("classification"), Mapping) else {}
    cat = str(cls.get("category", "internal")) if isinstance(cls, Mapping) else "internal"
    reason = str(cls.get("reason_code", "unknown")) if isinstance(cls, Mapping) else "unknown"
    ev = safe_event.get("evidence") if isinstance(safe_event.get("evidence"), Mapping) else {}

    title = f"[diag][{comp}] {op}: {reason} ({fault_signature[:12]})"

    markers = [
        _incident_marker(build_fingerprint),
        _fault_marker(fault_signature),
    ]
    heading = (
        "### Regression"
        if comment_kind == "regression"
        else ("### Additional Occurrence" if comment_kind == "additional_occurrence" else "## MindIE-Agent Triage Card v2")
    )

    lines: list[str] = [
        *markers,
        "",
        heading,
        "",
        f"- **Component**: `{comp}` (`{ver}`)",
        f"- **Operation**: `{op}`",
        f"- **Classification**: `{cat}` / `{reason}`",
        f"- **Build Fingerprint**: `{build_fingerprint}`",
        f"- **Fault Signature**: `{fault_signature}`",
    ]
    if commit:
        lines.append(f"- **Commit**: `{commit}`")

    if isinstance(ev, Mapping):
        exc_chain = ev.get("exception_chain")
        if isinstance(exc_chain, Sequence) and not isinstance(exc_chain, (str, bytes)) and exc_chain:
            chain_str = " -> ".join(str(x) for x in exc_chain[:8])
            lines.append(f"- **Exception Chain**: `{chain_str}`")
        for extra_k in ("errno", "exit_code", "substage", "contract_name", "soc_generation"):
            val = ev.get(extra_k)
            if val is not None:
                lines.append(f"- **{extra_k}**: `{val}`")

        raw_frames = ev.get("stack_frames")
        if isinstance(raw_frames, Sequence) and not isinstance(raw_frames, (str, bytes)) and raw_frames:
            lines.extend(["", "### Owned Stack Frames", ""])
            for frame in raw_frames:
                if not isinstance(frame, Mapping):
                    continue
                mod = str(frame.get("module", ""))
                fn = str(frame.get("function", ""))
                ln = frame.get("line", 0)
                is_init = bool(frame.get("init", False))
                ln_int = int(ln) if type(ln) is int else 0
                link = build_source_permalink(
                    mod,
                    ln_int,
                    init=is_init,
                    provider=provider,
                    repository=repository,
                    git_commit=commit,
                )
                if link is not None:
                    lines.append(f"- [`{mod}:{fn}:L{ln_int}`]({link})")
                else:
                    lines.append(f"- `{mod}:{fn}:L{ln_int}`")

    body = "\n".join(lines) + "\n"
    encoded = body.encode("utf-8")
    if len(encoded) > CARD_MAX_BYTES:
        header_block = "\n".join(markers) + "\n\n"
        suffix = "\n\n_(truncated to 60 KiB Triage Card limit)_\n"
        budget = CARD_MAX_BYTES - len(header_block.encode("utf-8")) - len(suffix.encode("utf-8"))
        trimmed = body[len("\n".join(markers)) :].encode("utf-8")[: max(0, budget)].decode(
            "utf-8", errors="ignore"
        )
        body = header_block + trimmed + suffix

    return title, body


def _passes_outbound_redaction_gate(
    title: str,
    body: str,
    *,
    enable_gitleaks: bool = True,
    gitleaks_bin: Path | str | None = None,
    deadline: Deadline | None = None,
) -> tuple[bool, str | None]:
    combined = f"{title}\n{body}"
    if has_diagnostic_leaks(combined):
        return False, "redaction_scan_rejected"
    if enable_gitleaks or gitleaks_bin is not None:
        with tempfile.TemporaryDirectory(prefix="mindie-diag-card-") as tmp_dir:
            card_path = Path(tmp_dir) / "triage_card.md"
            card_path.write_text(combined, encoding="utf-8")
            results = redact_outbound(
                (card_path,),
                gitleaks_bin=gitleaks_bin,
                deadline=deadline,
            )
            if not results or results[0].blocked:
                reason = results[0].block_reason if results else "outbound_redaction_blocked"
                return False, (reason or "outbound_redaction_blocked").partition(":")[0]
    return True, None


class _CliIssueTransportBase:
    """Shared bounded CLI transport implementing 8 MiB response budget, stdin JSON, stderr discard."""

    def __init__(
        self,
        *,
        provider: IssueProvider,
        cli_name: str,
        repository: str = DEFAULT_REPOSITORY,
        max_response_bytes: int = RESPONSE_BYTES_BUDGET,
        cli_path: Path | str | None = None,
    ) -> None:
        self.provider: IssueProvider = provider
        self._cli_name = cli_name
        self.repository = repository
        self.response_bytes_used = 0
        self.max_response_bytes = max_response_bytes
        self._explicit_cli = Path(cli_path) if cli_path is not None else None
        self._resolved_bin: Path | None = None
        self._deadline: Deadline = Deadline.from_timeout(30.0, cleanup_grace_s=2.0)

    def begin_cycle(self, *, timeout_s: float = 30.0) -> None:
        self.response_bytes_used = 0
        self._deadline = Deadline.from_timeout(max(1.0, timeout_s), cleanup_grace_s=2.0)
        if self._explicit_cli is not None:
            self._resolved_bin = self._explicit_cli if self._explicit_cli.exists() else None
        else:
            self._resolved_bin = which_native(self._cli_name)
        if self._resolved_bin is None:
            raise TransportError(
                f"{self._cli_name} CLI not found via which_native",
                error_code=f"{self._cli_name}_not_installed",
                retryable=False,
            )

    def _account_bytes(self, count: int) -> None:
        self.response_bytes_used += max(0, count)
        if self.response_bytes_used > self.max_response_bytes:
            raise BudgetExhaustedError(self.response_bytes_used, self.max_response_bytes)

    def _run_api_json(
        self,
        args: Sequence[str],
        *,
        stdin_payload: Mapping[str, object] | None = None,
    ) -> object:
        try:
            assert_network_allowed("GitHub issue reporting", url="https://api.github.com")
        except EnterpriseNetworkError as exc:
            raise TransportError(str(exc), error_code=exc.error_code) from exc
        if self._resolved_bin is None:
            self.begin_cycle()
        assert self._resolved_bin is not None
        if self._deadline.is_expired():
            raise TransportError("Transport cycle deadline expired", error_code="cycle_timeout", retryable=True)

        stdin_bytes: bytes | None = None
        if stdin_payload is not None:
            stdin_bytes = json.dumps(stdin_payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            if len(stdin_bytes) > TRANSPORT_MAX_BODY_BYTES:
                raise TransportError(
                    "Serialized transport payload exceeds 256 KiB cap",
                    error_code="payload_too_large",
                    retryable=False,
                )

        remaining_budget = max(1, self.max_response_bytes - self.response_bytes_used + 1)
        out = run_owned(
            ProcessSpec(
                argv=(str(self._resolved_bin), *args),
                deadline=self._deadline,
                env_overrides=_transport_env_overrides(),
                stdin_bytes=stdin_bytes,
                max_capture_bytes=min(remaining_budget, self.max_response_bytes),
            )
        )
        # Account stdout + stderr toward 8 MiB budget and discard stderr completely
        self._account_bytes(len(out.stdout) + len(out.stderr))

        if out.timed_out:
            raise TransportError("Issue CLI timed out", error_code="cli_timeout", retryable=True)
        if out.cancelled:
            raise TransportError("Issue CLI cancelled", error_code="cli_cancelled", retryable=False)
        if out.outcome is not OutcomeState.SUCCEEDED:
            raise TransportError(
                f"{self._cli_name} exited with code {out.exit_code}",
                error_code=f"{self._cli_name}_exit_{out.exit_code}",
                retryable=True,
            )
        if not out.stdout.strip():
            return {}
        try:
            return json.loads(out.stdout.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise TransportError(
                "Malformed JSON response from Issue CLI",
                error_code="malformed_api_json",
                retryable=True,
            ) from exc


class GhIssueTransport(_CliIssueTransportBase):
    """GitHub `gh api` transport (stdin JSON, 20L proxy allowlist, 8 MiB budget, stderr discarded)."""

    def __init__(
        self,
        *,
        repository: str = DEFAULT_REPOSITORY,
        max_response_bytes: int = RESPONSE_BYTES_BUDGET,
        cli_path: Path | str | None = None,
    ) -> None:
        super().__init__(
            provider="github",
            cli_name="gh",
            repository=repository,
            max_response_bytes=max_response_bytes,
            cli_path=cli_path,
        )

    def search_issues(
        self, marker: str, *, page: int, per_page: int = SEARCH_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        query = f'repo:{self.repository} is:issue "{marker}"'
        data = self._run_api_json(
            (
                "api",
                "-X",
                "GET",
                "search/issues",
                "-f",
                f"q={query}",
                "-f",
                f"per_page={per_page}",
                "-f",
                f"page={page}",
            )
        )
        if not isinstance(data, Mapping):
            return (), False
        raw_items = data.get("items")
        items = [x for x in raw_items if isinstance(x, Mapping)] if isinstance(raw_items, list) else []
        total = data.get("total_count")
        has_more = (
            isinstance(total, int) and (page * per_page) < total
            if isinstance(total, int)
            else len(items) >= per_page
        )
        return tuple(items), has_more

    def list_recent_issues(
        self, *, since_iso: str, page: int, per_page: int = LIST_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        data = self._run_api_json(
            (
                "api",
                "-X",
                "GET",
                f"repos/{self.repository}/issues",
                "-f",
                "state=all",
                "-f",
                "sort=created",
                "-f",
                "direction=desc",
                "-f",
                f"since={since_iso}",
                "-f",
                f"per_page={per_page}",
                "-f",
                f"page={page}",
            )
        )
        items = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
        return tuple(items), len(items) >= per_page

    def list_issue_comments(
        self, issue_number: int, *, page: int, per_page: int = COMMENTS_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        data = self._run_api_json(
            (
                "api",
                "-X",
                "GET",
                f"repos/{self.repository}/issues/{issue_number}/comments",
                "-f",
                f"per_page={per_page}",
                "-f",
                f"page={page}",
            )
        )
        items = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
        return tuple(items), len(items) >= per_page

    def create_issue(
        self, *, title: str, body: str, labels: Sequence[str] = ()
    ) -> tuple[int, str]:
        payload: dict[str, object] = {"title": title, "body": body}
        if labels:
            payload["labels"] = list(labels)
        data = self._run_api_json(
            ("api", "-X", "POST", f"repos/{self.repository}/issues", "--input", "-"),
            stdin_payload=payload,
        )
        if not isinstance(data, Mapping) or type(data.get("number")) is not int:
            raise TransportError("Unexpected create_issue response", error_code="bad_create_response")
        return int(data["number"]), str(data.get("html_url") or "")

    def create_comment(self, issue_number: int, *, body: str) -> str:
        data = self._run_api_json(
            (
                "api",
                "-X",
                "POST",
                f"repos/{self.repository}/issues/{issue_number}/comments",
                "--input",
                "-",
            ),
            stdin_payload={"body": body},
        )
        if not isinstance(data, Mapping):
            raise TransportError("Unexpected create_comment response", error_code="bad_comment_response")
        return str(data.get("html_url") or "")


class GitCodeIssueTransport:
    """GitCode OpenAPI v5 HTTPS transport built on core.net (CA/proxy/interstitial/offline safe)."""

    def __init__(
        self,
        *,
        repository: str = DEFAULT_REPOSITORY,
        max_response_bytes: int = RESPONSE_BYTES_BUDGET,
        api_base: str = "https://api.gitcode.com/api/v5",
        token_env: str = "GITCODE_TOKEN",
        ca_bundle: Path | str | None = None,
        allow_loopback_http: bool = False,
        opener: Any = None,
    ) -> None:
        self.provider: IssueProvider = "gitcode"
        self.repository = repository
        self.max_response_bytes = max(1024, int(max_response_bytes))
        self.response_bytes_used = 0
        self._api_base = api_base.rstrip("/")
        self._token_env = token_env
        self._ca_bundle = ca_bundle
        self._allow_loopback_http = bool(allow_loopback_http)
        self._opener = opener
        self._deadline: Deadline | None = None

    def begin_cycle(self, *, timeout_s: float = 30.0) -> None:
        self.response_bytes_used = 0
        self._deadline = Deadline.from_timeout(max(1.0, float(timeout_s)), cleanup_grace_s=1.0)
        try:
            assert_network_allowed("GitCode issue reporting", url=self._api_base)
        except EnterpriseNetworkError as exc:
            raise TransportError(str(exc), error_code=exc.error_code, retryable=False) from exc
        if not os.environ.get(self._token_env, "").strip():
            raise TransportError(
                f"Missing GitCode credentials in env var {self._token_env}",
                error_code="gitcode_unauthenticated",
                retryable=False,
            )

    def _split_repo(self) -> tuple[str, str]:
        owner, sep, name = self.repository.strip("/").partition("/")
        if not sep or not owner or not name:
            raise TransportError(
                f"Invalid GitCode repository slug: {self.repository!r}",
                error_code="invalid_repository",
                retryable=False,
            )
        return owner, name

    def _request_json(
        self,
        method: str,
        rel_path: str,
        *,
        query: Mapping[str, object] | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> object:
        import urllib.error
        import urllib.parse
        import urllib.request

        if self.response_bytes_used >= self.max_response_bytes:
            raise BudgetExhaustedError(self.response_bytes_used, self.max_response_bytes)

        url = f"{self._api_base}/{rel_path.lstrip('/')}"
        if query:
            url = f"{url}?{urllib.parse.urlencode([(k, str(v)) for k, v in query.items()])}"

        try:
            assert_network_allowed("GitCode issue reporting", url=url)
        except EnterpriseNetworkError as exc:
            raise TransportError(str(exc), error_code=exc.error_code, retryable=False) from exc

        token = os.environ.get(self._token_env, "").strip()
        if not token:
            raise TransportError(
                f"Missing GitCode credentials in env var {self._token_env}",
                error_code="gitcode_unauthenticated",
                retryable=False,
            )

        headers: dict[str, str] = {
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "mindie-agent-diagnostics/0.2.0",
        }
        data_bytes: bytes | None = None
        if payload is not None:
            data_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        try:
            opener = (
                self._opener
                if self._opener is not None
                else build_outbound_opener(
                    url=url,
                    ca_bundle=self._ca_bundle,
                    https_only=True,
                    allow_loopback_http=self._allow_loopback_http,
                )
            )
        except EnterpriseNetworkError as exc:
            raise TransportError(str(exc), error_code=exc.error_code, retryable=False) from exc

        timeout_s = max(1.0, self._deadline.remaining_s()) if self._deadline is not None else 30.0
        remaining_budget = max(1, self.max_response_bytes - self.response_bytes_used)
        read_limit = min(TRANSPORT_MAX_BODY_BYTES, remaining_budget + 1)

        try:
            with opener.open(req, timeout=timeout_s) as resp:
                content_type = resp.headers.get("Content-Type") if resp.headers is not None else None
                raw_body = resp.read(read_limit)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                err_prefix = exc.read(512)
            except TimeoutError:
                raise
            except OSError:
                err_prefix = b""
            ct = exc.headers.get("Content-Type") if exc.headers is not None else None
            classified = classify_network_failure(
                exc,
                stage="issue_api",
                url=url,
                http_status=status,
                content_type=ct,
                body_prefix=err_prefix,
            )
            retryable = status in (408, 429) or status >= 500
            raise TransportError(
                classified.message,
                error_code=classified.error_code,
                retryable=retryable,
            ) from exc
        except TimeoutError:
            raise
        except (urllib.error.URLError, OSError) as exc:
            classified = classify_network_failure(exc, stage="issue_api", url=url)
            retryable = classified.error_code not in (
                "INCOMPLETE_AIRGAP_BUNDLE",
                "CORP_CA_UNTRUSTED",
                "PROXY_AUTH_REQUIRED",
            )
            raise TransportError(
                classified.message,
                error_code=classified.error_code,
                retryable=retryable,
            ) from exc

        self.response_bytes_used += len(raw_body)
        if self.response_bytes_used > self.max_response_bytes:
            raise BudgetExhaustedError(self.response_bytes_used, self.max_response_bytes)

        if detect_html_interstitial(raw_body, content_type=content_type):
            raise TransportError(
                "GitCode API returned an HTML SSO/interstitial page instead of JSON",
                error_code="GITCODE_RELEASE_BLOCKED",
                retryable=False,
            )

        if not raw_body.strip():
            return {}
        try:
            return json.loads(raw_body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise TransportError(
                f"Malformed JSON from GitCode API: {exc}",
                error_code="invalid_json_response",
                retryable=False,
            ) from exc

    def search_issues(
        self, marker: str, *, page: int, per_page: int = SEARCH_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        owner, repo = self._split_repo()
        data = self._request_json(
            "GET",
            f"repos/{owner}/{repo}/issues",
            query={"state": "all", "q": marker, "page": page, "per_page": per_page},
        )
        items = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
        return tuple(items), len(items) >= per_page

    def list_recent_issues(
        self, *, since_iso: str, page: int, per_page: int = LIST_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        owner, repo = self._split_repo()
        data = self._request_json(
            "GET",
            f"repos/{owner}/{repo}/issues",
            query={
                "state": "all",
                "sort": "created",
                "direction": "desc",
                "since": since_iso,
                "page": page,
                "per_page": per_page,
            },
        )
        items = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
        return tuple(items), len(items) >= per_page

    def list_issue_comments(
        self, issue_number: int, *, page: int, per_page: int = COMMENTS_PER_PAGE
    ) -> tuple[Sequence[Mapping[str, object]], bool]:
        owner, repo = self._split_repo()
        data = self._request_json(
            "GET",
            f"repos/{owner}/{repo}/issues/{issue_number}/comments",
            query={"page": page, "per_page": per_page},
        )
        items = [x for x in data if isinstance(x, Mapping)] if isinstance(data, list) else []
        return tuple(items), len(items) >= per_page

    def create_issue(
        self, *, title: str, body: str, labels: Sequence[str] = ()
    ) -> tuple[int, str]:
        owner, repo = self._split_repo()
        req_payload: dict[str, object] = {"title": title, "body": body}
        if labels:
            req_payload["labels"] = ",".join(str(lbl) for lbl in labels)
        data = self._request_json("POST", f"repos/{owner}/{repo}/issues", payload=req_payload)
        if not isinstance(data, Mapping):
            raise TransportError("Unexpected create_issue response", error_code="bad_create_response")
        raw_num = data.get("number")
        if type(raw_num) is not int:
            if isinstance(raw_num, str) and raw_num.isdigit():
                raw_num = int(raw_num)
            else:
                raise TransportError("Unexpected create_issue response", error_code="bad_create_response")
        return int(raw_num), str(data.get("html_url") or data.get("url") or "")

    def create_comment(self, issue_number: int, *, body: str) -> str:
        owner, repo = self._split_repo()
        data = self._request_json(
            "POST",
            f"repos/{owner}/{repo}/issues/{issue_number}/comments",
            payload={"body": body},
        )
        if not isinstance(data, Mapping):
            raise TransportError("Unexpected create_comment response", error_code="bad_comment_response")
        return str(data.get("html_url") or data.get("url") or "")


def _parse_iso_epoch(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _issue_matches_markers(
    issue: Mapping[str, object],
    fault_marker: str,
    build_marker: str,
) -> bool:
    body = str(issue.get("body") or "")
    return (fault_marker in body) or (build_marker in body)


def _scan_reportable_events(
    logs_root: Path,
    expected_scope_key: str,
) -> list[dict[str, object]]:
    """Read reportable-*.jsonl files matching current active consent_scope_key (anti-backfill)."""
    if not logs_root.exists():
        return []
    matched: list[dict[str, object]] = []
    dirs: list[Path] = [logs_root]
    visited = 0
    corrupt_lines = 0

    while dirs and visited < 512:
        cur = dirs.pop()
        visited += 1
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("reporter_log_scan_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue

        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(Path(entry.path))
                    continue
                if (
                    not entry.name.startswith("reportable-")
                    or not entry.name.endswith(".jsonl")
                    or entry.is_symlink()
                ):
                    continue
                flags = os.O_RDONLY | (os.O_CLOEXEC if hasattr(os, "O_CLOEXEC") else 0)
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                fd = os.open(entry.path, flags)
                try:
                    chunks: list[bytes] = []
                    total = 0
                    while total < 2 * 1024 * 1024:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                finally:
                    os.close(fd)

                for raw_line in b"".join(chunks).splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        corrupt_lines = corrupt_lines + 1
                        continue
                    if not isinstance(parsed, dict):
                        continue
                    # Strict anti-backfill check: event MUST carry active consent_scope_key
                    if parsed.get("consent_scope_key") != expected_scope_key:
                        continue
                    raw_cls = parsed.get("classification")
                    if not isinstance(raw_cls, Mapping) or raw_cls.get("reportable") is not True:
                        continue
                    matched.append(parsed)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("reporter_log_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue

    if corrupt_lines > 0:
        record_degraded("REPORTER_LOG_CORRUPT_JSONL", f"skipped={corrupt_lines}")

    return matched


def _reconcile_find_issue(
    transport: IssueTransport,
    entry: OutboxEntry,
    fault_marker: str,
    build_marker: str,
) -> tuple[Mapping[str, object] | None, bool]:
    """Two-phase bounded reconciliation. Returns (matched_issue, window_exhausted)."""
    # Phase 1: positive confirmation via search/issues (miss NEVER proves absence!)
    for page in range(1, SEARCH_MAX_PAGES + 1):
        items, has_more = transport.search_issues(fault_marker, page=page, per_page=SEARCH_PER_PAGE)
        for item in items:
            if _issue_matches_markers(item, fault_marker, build_marker):
                return item, False
        if not has_more:
            break

    # Phase 2: bounded time-window list covering (attempt_timestamp or first_seen) - 300s
    anchor_ts = entry.attempt_timestamp if entry.attempt_timestamp is not None else entry.first_seen
    lower_bound = max(0.0, anchor_ts - CLOCK_SKEW_SAFETY_S)
    since_iso = datetime.fromtimestamp(lower_bound, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    oldest_seen: float | None = None
    window_covered = False

    for page in range(1, LIST_MAX_PAGES + 1):
        items, has_more = transport.list_recent_issues(
            since_iso=since_iso,
            page=page,
            per_page=LIST_PER_PAGE,
        )
        for item in items:
            if _issue_matches_markers(item, fault_marker, build_marker):
                return item, False
            created_ts = _parse_iso_epoch(item.get("created_at"))
            if created_ts is not None and (oldest_seen is None or created_ts < oldest_seen):
                oldest_seen = created_ts

        if not has_more:
            window_covered = True
            break
        if oldest_seen is not None and oldest_seen <= lower_bound:
            window_covered = True
            break

    if not window_covered:
        return None, True
    return None, False


def _reconcile_scan_comments(
    transport: IssueTransport,
    issue: Mapping[str, object],
    issue_number: int,
    build_marker: str,
) -> tuple[bool, bool]:
    """Check if build_marker exists in issue body or <=10 comment pages. Returns (found, window_exhausted)."""
    if build_marker in str(issue.get("body") or ""):
        return True, False

    for page in range(1, COMMENTS_MAX_PAGES + 1):
        comments, has_more = transport.list_issue_comments(
            issue_number,
            page=page,
            per_page=COMMENTS_PER_PAGE,
        )
        for comment in comments:
            if build_marker in str(comment.get("body") or ""):
                return True, False
        if not has_more:
            return False, False

    return False, True


def _record_published_honestly(
    outbox: Outbox,
    entry: OutboxEntry,
    *,
    issue_number: int | None,
    issue_url: str | None,
    lease_token: str,
    success_outcome: Literal["published", "commented", "reconciled_existing"],
    now: float,
) -> ReportItemReceipt:
    """P4.1 Receipt Honesty: remote success stays non-error even if local SQLite write fails."""
    try:
        outbox.mark_published(
            entry.fingerprint,
            issue_number=issue_number,
            issue_url=issue_url,
            lease_token=lease_token,
            now=now,
        )
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome=success_outcome,
            issue_number=issue_number,
            issue_url=issue_url,
        )
    except TimeoutError:
        raise
    except (OSError, sqlite3.Error) as exc:
        warning = f"local_outbox_record_failed:{type(exc).__name__}"
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome="recording_failed",
            issue_number=issue_number,
            issue_url=issue_url,
            error_code="local_outbox_record_failed",
            receipt_warning=warning,
            receipt_unconfirmed=True,
        )


def _record_redaction_failure(
    outbox: Outbox,
    entry: OutboxEntry,
    *,
    error_code: str,
    lease_token: str,
    now: float,
) -> ReportItemReceipt:
    leak_found = error_code in _CONFIRMED_REDACTION_LEAKS
    if leak_found:
        outbox.mark_terminal(entry.fingerprint, state="blocked", last_error=error_code, now=now)
    else:
        outbox.release_lease(entry.fingerprint, lease_token=lease_token, now=now)
    return ReportItemReceipt(
        fingerprint=entry.fingerprint,
        fault_signature=entry.fault_signature,
        outcome="blocked_redaction" if leak_found else "retry_scheduled",
        error_code=error_code,
        next_attempt_epoch=None if leak_found else now,
    )


def _drain_single_entry(
    outbox: Outbox,
    entry: OutboxEntry,
    *,
    lease_token: str,
    transport: IssueTransport,
    check_consent: Callable[[], None],
    enable_gitleaks: bool,
    gitleaks_bin: Path | str | None,
    deadline: Deadline,
    now: float,
) -> ReportItemReceipt:
    """[Cohesive-Pipeline] Execute render -> redaction -> dry-run / reconcile -> write-before-POST -> record for 1 row."""
    try:
        raw_event = json.loads(entry.payload_json)
    except json.JSONDecodeError:
        outbox.mark_terminal(
            entry.fingerprint,
            state="permanent-failed",
            last_error="corrupt_outbox_payload_json",
            now=now,
        )
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome="permanent_failed",
            error_code="corrupt_outbox_payload_json",
        )

    if not isinstance(raw_event, Mapping):
        outbox.mark_terminal(
            entry.fingerprint,
            state="permanent-failed",
            last_error="invalid_outbox_payload_type",
            now=now,
        )
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome="permanent_failed",
            error_code="invalid_outbox_payload_type",
        )

    if has_diagnostic_leaks(raw_event):
        return _record_redaction_failure(
            outbox, entry, error_code="redaction_scan_rejected", lease_token=lease_token, now=now,
        )

    title, body = render_triage_card(
        raw_event,
        build_fingerprint=entry.build_fingerprint,
        fault_signature=entry.fault_signature,
        provider=entry.provider,
        repository=entry.repository,
    )

    clean, block_reason = _passes_outbound_redaction_gate(
        title,
        body,
        enable_gitleaks=enable_gitleaks,
        gitleaks_bin=gitleaks_bin,
        deadline=deadline,
    )
    if not clean:
        return _record_redaction_failure(
            outbox,
            entry,
            error_code=block_reason or "outbound_redaction_blocked",
            lease_token=lease_token,
            now=now,
        )

    fault_marker = _fault_marker(entry.fault_signature)
    build_marker = _incident_marker(entry.build_fingerprint)

    try:
        matched_issue, window_exhausted = _reconcile_find_issue(
            transport, entry, fault_marker, build_marker
        )
        if window_exhausted:
            next_ts = now + RECONCILIATION_BACKOFF_S
            outbox.mark_retry(
                entry.fingerprint,
                next_attempt=next_ts,
                last_error="reconciliation_window_exhausted",
                keep_uncertain=(entry.state == "uncertain"),
                now=now,
            )
            return ReportItemReceipt(
                fingerprint=entry.fingerprint,
                fault_signature=entry.fault_signature,
                outcome="reconciliation_window_exhausted",
                error_code="reconciliation_window_exhausted",
                next_attempt_epoch=next_ts,
            )

        if matched_issue is not None:
            issue_num_raw = matched_issue.get("number")
            if type(issue_num_raw) is not int:
                raise TransportError("Matched issue lacks integer number", error_code="invalid_issue_number")
            issue_num = issue_num_raw
            issue_url = str(matched_issue.get("html_url") or "")
            found_comment, comments_exhausted = _reconcile_scan_comments(
                transport, matched_issue, issue_num, build_marker
            )
            if comments_exhausted:
                next_ts = now + RECONCILIATION_BACKOFF_S
                outbox.mark_retry(
                    entry.fingerprint,
                    next_attempt=next_ts,
                    last_error="reconciliation_window_exhausted",
                    keep_uncertain=(entry.state == "uncertain"),
                    now=now,
                )
                return ReportItemReceipt(
                    fingerprint=entry.fingerprint,
                    fault_signature=entry.fault_signature,
                    outcome="reconciliation_window_exhausted",
                    error_code="reconciliation_window_exhausted",
                    next_attempt_epoch=next_ts,
                )
            if found_comment:
                return _record_published_honestly(
                    outbox,
                    entry,
                    issue_number=issue_num,
                    issue_url=issue_url,
                    lease_token=lease_token,
                    success_outcome="reconciled_existing",
                    now=now,
                )

            issue_state = str(matched_issue.get("state") or "open").lower()
            comment_kind: Literal["additional_occurrence", "regression"] = (
                "regression" if issue_state == "closed" else "additional_occurrence"
            )
            c_title, c_body = render_triage_card(
                raw_event,
                build_fingerprint=entry.build_fingerprint,
                fault_signature=entry.fault_signature,
                provider=entry.provider,
                repository=entry.repository,
                comment_kind=comment_kind,
            )
            c_clean, c_reason = _passes_outbound_redaction_gate(
                c_title,
                c_body,
                enable_gitleaks=enable_gitleaks,
                gitleaks_bin=gitleaks_bin,
                deadline=deadline,
            )
            if not c_clean:
                return _record_redaction_failure(
                    outbox,
                    entry,
                    error_code=c_reason or "outbound_redaction_blocked",
                    lease_token=lease_token,
                    now=now,
                )

            # Write-before-POST iron rule!
            updated = outbox.begin_post(
                entry.fingerprint, lease_token=lease_token, now=now, check_consent=check_consent
            )
            comment_url = transport.create_comment(issue_num, body=c_body)
            return _record_published_honestly(
                outbox,
                updated,
                issue_number=issue_num,
                issue_url=comment_url or issue_url,
                lease_token=lease_token,
                success_outcome="commented",
                now=now,
            )

        # Window completely covered and issue confirmed absent -> write-before-POST then create issue!
        updated = outbox.begin_post(
            entry.fingerprint, lease_token=lease_token, now=now, check_consent=check_consent
        )
        issue_num, issue_url = transport.create_issue(
            title=title,
            body=body,
            labels=("mindie-agent-diag",),
        )
        return _record_published_honestly(
            outbox,
            updated,
            issue_number=issue_num,
            issue_url=issue_url,
            lease_token=lease_token,
            success_outcome="published",
            now=now,
        )
    except BudgetExhaustedError:
        next_ts = now + RECONCILIATION_BACKOFF_S
        outbox.mark_retry(
            entry.fingerprint,
            next_attempt=next_ts,
            last_error="reconciliation_window_exhausted",
            keep_uncertain=True,
            now=now,
        )
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome="reconciliation_window_exhausted",
            error_code="reconciliation_window_exhausted",
            next_attempt_epoch=next_ts,
        )
    except TransportError as exc:
        if not exc.retryable:
            outbox.mark_terminal(
                entry.fingerprint,
                state="permanent-failed",
                last_error=exc.error_code,
                now=now,
            )
            return ReportItemReceipt(
                fingerprint=entry.fingerprint,
                fault_signature=entry.fault_signature,
                outcome="permanent_failed",
                error_code=exc.error_code,
            )
        cur = outbox.get_entry(entry.fingerprint)
        attempts = cur.attempts if cur is not None else entry.attempts + 1
        backoff = max(
            compute_backoff_seconds(attempts),
            exc.retry_after_s or 0.0,
        )
        next_ts = now + backoff
        outbox.mark_retry(
            entry.fingerprint,
            next_attempt=next_ts,
            last_error=exc.error_code,
            keep_uncertain=(cur is not None and cur.state == "uncertain"),
            now=now,
        )
        return ReportItemReceipt(
            fingerprint=entry.fingerprint,
            fault_signature=entry.fault_signature,
            outcome="retry_scheduled",
            error_code=exc.error_code,
            next_attempt_epoch=next_ts,
        )


def _make_default_transport(provider: IssueProvider, repository: str) -> IssueTransport:
    if provider == "gitcode":
        return GitCodeIssueTransport(repository=repository)
    return GhIssueTransport(repository=repository)


def _consent_snapshot_json(record: ConsentRecord) -> str:
    return json.dumps(
        {
            "tier": record.tier.value,
            "choice_revision": record.choice_revision,
            "scope_key": record.scope_key,
            "updated_at": record.updated_at,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )


def _safe_cwd() -> Path | None:
    try:
        return Path.cwd()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("reporter_cwd_unavailable", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None


def _run_dry_run_readonly(
    *,
    provider: IssueProvider,
    repository: str,
    effective_batch: int,
    expected_scope: str,
    consent_record: ConsentRecord,
    eligible_events: Sequence[Mapping[str, object]],
    outbox_db: Path,
    enable_gitleaks: bool,
    gitleaks_bin: Path | str | None,
    deadline: Deadline,
    cur_now: float,
) -> ReportDrainReceipt:
    """Strictly zero-write --dry-run preview with in-memory 7d expiry calculation (REQ-025)."""
    existing_entries = Outbox.read_entries_readonly(outbox_db, deadline=deadline)
    cutoff = cur_now - PENDING_TTL_SECONDS
    expired_count = 0
    seen_fps: set[str] = set()
    expired_entries: dict[str, OutboxEntry] = {}
    candidates: list[OutboxEntry] = []

    for entry in existing_entries:
        is_stale_pending = (
            entry.state == "pending"
            and entry.attempts == 0
            and entry.attempt_timestamp is None
            and entry.first_seen <= cutoff
            and entry.lease_until <= cur_now
        )
        if is_stale_pending:
            expired_count += 1
        if is_stale_pending or entry.state == "expired":
            expired_entries[entry.fingerprint] = entry
            continue
        seen_fps.add(entry.fingerprint)
        if (
            entry.state in ("pending", "retry", "uncertain")
            and entry.provider == provider
            and entry.repository == repository
            and entry.consent_revision == consent_record.choice_revision
            and entry.next_attempt <= cur_now
            and entry.lease_until <= cur_now
        ):
            candidates.append(entry)

    ingested_count = 0
    for raw_evt in eligible_events:
        captured_at = _parse_iso_epoch(raw_evt.get("timestamp_utc"))
        issue_evt = export_issue_event(raw_evt)
        if issue_evt is None or captured_at is None:
            continue
        if has_diagnostic_leaks(issue_evt):
            record_degraded("REPORTER_INCIDENT_REDACTION_BLOCKED", "Projected incident failed privacy verification")
            continue
        build_fp = compute_build_fingerprint(issue_evt)
        fault_sig = compute_fault_signature(issue_evt)
        outbox_fp = compute_outbox_fingerprint(build_fp, expected_scope, provider, repository)
        if outbox_fp in seen_fps:
            continue
        inc_id = str(raw_evt.get("incident_id", new_hex32()))
        expired = expired_entries.get(outbox_fp)
        if expired is not None and (
            captured_at <= expired.last_seen or inc_id in expired.incident_ids
        ):
            continue
        seen_fps.add(outbox_fp)
        ingested_count += 1
        payload_json = json.dumps(issue_evt, ensure_ascii=False, separators=(",", ":"))
        candidates.append(
            OutboxEntry(
                fingerprint=outbox_fp,
                build_fingerprint=build_fp,
                fault_signature=fault_sig,
                incident_id=inc_id,
                incident_ids=(inc_id,),
                component=str(issue_evt.get("component", "unknown")),
                operation=str(issue_evt.get("operation", "unknown")),
                repository=repository,
                provider=provider,
                consent_revision=consent_record.choice_revision,
                state="pending",
                attempts=0,
                occurrences=1,
                first_seen=cur_now,
                last_seen=cur_now,
                next_attempt=0.0,
                payload_json=payload_json,
            )
        )

    items: list[ReportItemReceipt] = []
    for entry in candidates[:effective_batch]:
        try:
            evt_obj = json.loads(entry.payload_json) if entry.payload_json else {}
        except json.JSONDecodeError as exc:
            record_degraded("REPORTER_OUTBOX_PAYLOAD_CORRUPT", f"{type(exc).__name__}: {exc}")
            evt_obj = {}
        if not isinstance(evt_obj, Mapping):
            items.append(
                ReportItemReceipt(
                    fingerprint=entry.fingerprint,
                    fault_signature=entry.fault_signature,
                    outcome="permanent_failed",
                    error_code="malformed_outbox_payload",
                )
            )
            continue
        try:
            title, body = render_triage_card(
                evt_obj,
                build_fingerprint=entry.build_fingerprint,
                fault_signature=entry.fault_signature,
                provider=entry.provider,
                repository=entry.repository,
            )
        except ValueError:
            items.append(
                ReportItemReceipt(
                    fingerprint=entry.fingerprint,
                    fault_signature=entry.fault_signature,
                    outcome="permanent_failed",
                    error_code="invalid_triage_event",
                )
            )
            continue

        ok_red, red_reason = _passes_outbound_redaction_gate(
            title,
            body,
            enable_gitleaks=enable_gitleaks,
            gitleaks_bin=gitleaks_bin,
            deadline=deadline,
        )
        if not ok_red:
            error_code = red_reason or "outbound_redaction_blocked"
            items.append(
                ReportItemReceipt(
                    fingerprint=entry.fingerprint,
                    fault_signature=entry.fault_signature,
                    outcome=(
                        "blocked_redaction"
                        if error_code in _CONFIRMED_REDACTION_LEAKS
                        else "retry_scheduled"
                    ),
                    error_code=error_code,
                )
            )
            continue

        items.append(
            ReportItemReceipt(
                fingerprint=entry.fingerprint,
                fault_signature=entry.fault_signature,
                outcome="dry_run_ready",
                dry_run_title=title,
                dry_run_body_preview=body[:1024],
            )
        )

    return ReportDrainReceipt(
        schema=REPORT_SCHEMA,
        status="dry_run",
        provider=provider,
        repository=repository,
        dry_run=True,
        ingested_count=ingested_count,
        expired_pending_count=0,
        would_expire_count=expired_count,
        attempted_count=len(items),
        items=tuple(items),
        response_bytes_used=0,
        response_bytes_budget=RESPONSE_BYTES_BUDGET,
        pruned_files=0,
    )


def run_report_drain(
    *,
    dry_run: bool = False,
    provider: IssueProvider = "gitcode",
    repository: str = DEFAULT_REPOSITORY,
    batch: int = MAX_DRAIN_BATCH,
    diagnostics_root: Path | str | None = None,
    config_home: Path | str | None = None,
    project_path: Path | str | None = None,
    transport: IssueTransport | None = None,
    enable_gitleaks: bool = True,
    gitleaks_bin: Path | str | None = None,
    run_prune: bool = False,
    timeout_s: float = 60.0,
    now: float | None = None,
) -> ReportDrainReceipt:
    """[Cohesive-Pipeline] Explicit single-flight bounded drain entrypoint backing `mindie-agent diag report`."""
    diag_root = Path(diagnostics_root) if diagnostics_root is not None else resolve_diagnostics_root()
    cfg_home = Path(config_home) if config_home is not None else resolve_config_home()
    resolved_project = Path(project_path) if project_path is not None else _safe_cwd()
    logs_root = diag_root / "logs"
    state_dir = diag_root / "state"
    lock_path = state_dir / "report-drain.lock"
    outbox_db = resolve_reporter_db_path(diag_root)
    self_log_dir = diag_root / "diagnostics-self"
    effective_batch = max(1, min(int(batch), MAX_DRAIN_BATCH))
    cur_now = time.time() if now is None else float(now)
    deadline = Deadline.from_timeout(max(5.0, timeout_s), cleanup_grace_s=2.0)

    # Physically isolate reporter self-logs so self-faults NEVER recurse into policy root
    with bind_self_log_root(self_log_dir):
        # 1. Three-state privacy gate (strictly read-only; runs before any state dir creation for dry-run)
        decision = evaluate_consent(
            "diag_report_public",
            project_path=resolved_project,
            config_home=cfg_home,
        )
        if decision.state is ConsentState.UNAVAILABLE:
            return ReportDrainReceipt(
                schema=REPORT_SCHEMA,
                status="error",
                provider=provider,
                repository=repository,
                dry_run=dry_run,
                ingested_count=0,
                expired_pending_count=0,
                attempted_count=0,
                receipt_warning=f"policy_unavailable:{decision.reason}",
            )
        if decision.state is ConsentState.WITHDRAWN or decision.record is None:
            return ReportDrainReceipt(
                schema=REPORT_SCHEMA,
                status="skipped_consent",
                provider=provider,
                repository=repository,
                dry_run=dry_run,
                ingested_count=0,
                expired_pending_count=0,
                attempted_count=0,
                receipt_warning=decision.reason,
            )

        expected_scope = active_consent_scope_key(decision.record)

        def check_consent() -> None:
            active = evaluate_consent(
                "diag_report_public", project_path=resolved_project, config_home=cfg_home
            )
            if active.state is not ConsentState.ALLOWED or active.record is None:
                raise _ConsentChangedError(active.reason)
            if active_consent_scope_key(active.record) != expected_scope:
                raise _ConsentChangedError("consent_scope_or_revision_changed")

        eligible_events = _scan_reportable_events(logs_root, expected_scope)

        # REQ-025: Strictly zero-write --dry-run (never creates state/, lock, or reporter.sqlite3)
        if dry_run:
            return _run_dry_run_readonly(
                provider=provider,
                repository=repository,
                effective_batch=effective_batch,
                expected_scope=expected_scope,
                consent_record=decision.record,
                eligible_events=eligible_events,
                outbox_db=outbox_db,
                enable_gitleaks=enable_gitleaks,
                gitleaks_bin=gitleaks_bin,
                deadline=deadline,
                cur_now=cur_now,
            )

        # 2. Non-blocking single-flight lock (never unlink)
        lock = try_singleflight_lock(lock_path)
        if lock is None:
            return ReportDrainReceipt(
                schema=REPORT_SCHEMA,
                status="coalesced",
                provider=provider,
                repository=repository,
                dry_run=dry_run,
                ingested_count=0,
                expired_pending_count=0,
                attempted_count=0,
                coalesced_reason="another_report_in_progress",
            )

        try:
            # Lazy init gate: only create/open reporter.sqlite3 if events exist or DB already exists
            if not eligible_events and not outbox_db.exists():
                pruned = (
                    prune_diagnostics(logs_root=logs_root, now=cur_now).files_removed
                    if run_prune
                    else 0
                )
                return ReportDrainReceipt(
                    schema=REPORT_SCHEMA,
                    status="completed",
                    provider=provider,
                    repository=repository,
                    dry_run=False,
                    ingested_count=0,
                    expired_pending_count=0,
                    attempted_count=0,
                    pruned_files=pruned,
                )

            ingested_count = 0
            expired_count = 0
            items: list[ReportItemReceipt] = []
            bytes_used = 0
            bytes_budget = RESPONSE_BYTES_BUDGET
            budget_hit = False
            consent_warning: str | None = None

            with Outbox.open_writable(outbox_db, deadline=deadline) as outbox:
                # PERF-023: Expire >7d untouched pending rows BEFORE enqueueing fresh incidents
                expired_count = outbox.expire_stale_pending(now=cur_now)

                consent_snap = _consent_snapshot_json(decision.record)
                for raw_evt in eligible_events:
                    captured_at = _parse_iso_epoch(raw_evt.get("timestamp_utc"))
                    issue_evt = export_issue_event(raw_evt)
                    if issue_evt is None or captured_at is None:
                        continue
                    if has_diagnostic_leaks(issue_evt):
                        record_degraded("REPORTER_INCIDENT_REDACTION_BLOCKED", "Projected incident failed privacy verification")
                        continue
                    build_fp = compute_build_fingerprint(issue_evt)
                    fault_sig = compute_fault_signature(issue_evt)
                    outbox_fp = compute_outbox_fingerprint(
                        build_fp, expected_scope, provider, repository
                    )
                    payload_json = json.dumps(issue_evt, ensure_ascii=False, separators=(",", ":"))
                    try:
                        added = outbox.enqueue(
                            fingerprint=outbox_fp,
                            build_fingerprint=build_fp,
                            fault_signature=fault_sig,
                            incident_id=str(raw_evt.get("incident_id", new_hex32())),
                            component=str(issue_evt.get("component", "unknown")),
                            operation=str(issue_evt.get("operation", "unknown")),
                            repository=repository,
                            provider=provider,
                            consent_revision=decision.record.choice_revision,
                            consent_json=consent_snap,
                            payload_json=payload_json,
                            seen_at=cur_now,
                            captured_at=captured_at,
                        )
                        if added:
                            ingested_count += 1
                    except QueueFullError:
                        break

                # REQ-012: Filter claimed batch strictly to active consent revision
                lease_token = new_hex32()
                claimed = outbox.claim_batch(
                    effective_batch,
                    lease_token=lease_token,
                    provider=provider,
                    repository=repository,
                    expected_consent_revision=decision.record.choice_revision,
                    now=cur_now,
                )

                active_transport: IssueTransport | None = None
                if claimed:
                    active_transport = (
                        transport
                        if transport is not None
                        else _make_default_transport(provider, repository)
                    )
                    bytes_budget = active_transport.max_response_bytes
                    try:
                        active_transport.begin_cycle(timeout_s=max(5.0, deadline.remaining_s()))
                    except TransportError as exc:
                        for entry in claimed:
                            outbox.release_lease(
                                entry.fingerprint, lease_token=lease_token, now=cur_now
                            )
                        return ReportDrainReceipt(
                            schema=REPORT_SCHEMA,
                            status="error",
                            provider=provider,
                            repository=repository,
                            dry_run=False,
                            ingested_count=ingested_count,
                            expired_pending_count=expired_count,
                            attempted_count=0,
                            response_bytes_used=active_transport.response_bytes_used,
                            response_bytes_budget=bytes_budget,
                            receipt_warning=exc.error_code,
                        )

                for entry in claimed:
                    assert active_transport is not None
                    if active_transport.response_bytes_used >= active_transport.max_response_bytes:
                        budget_hit = True
                        break

                    try:
                        check_consent()
                        receipt_item = _drain_single_entry(
                            outbox,
                            entry,
                            lease_token=lease_token,
                            transport=active_transport,
                            check_consent=check_consent,
                            enable_gitleaks=enable_gitleaks,
                            gitleaks_bin=gitleaks_bin,
                            deadline=deadline,
                            now=cur_now,
                        )
                    except _ConsentChangedError as exc:
                        consent_warning = str(exc)
                        break
                    items.append(receipt_item)
                    if active_transport.response_bytes_used >= active_transport.max_response_bytes:
                        budget_hit = True

                for unattempted in claimed[len(items):]:
                    outbox.release_lease(unattempted.fingerprint, lease_token=lease_token, now=cur_now)

                if active_transport is not None:
                    bytes_used = active_transport.response_bytes_used

            pruned = (
                prune_diagnostics(logs_root=logs_root, now=cur_now).files_removed
                if run_prune
                else 0
            )
            unconfirmed_warnings = [
                item.receipt_warning
                for item in items
                if item.receipt_unconfirmed and item.receipt_warning
            ]
            any_unconfirmed = any(item.receipt_unconfirmed for item in items)
            if consent_warning is not None:
                unconfirmed_warnings.append(consent_warning)
            top_warning = "; ".join(unconfirmed_warnings) if unconfirmed_warnings else None

            status: Literal[
                "completed", "coalesced", "dry_run", "skipped_consent", "budget_exhausted", "error"
            ] = "budget_exhausted" if budget_hit else "completed"
            if consent_warning is not None:
                status = "skipped_consent"

            return ReportDrainReceipt(
                schema=REPORT_SCHEMA,
                status=status,
                provider=provider,
                repository=repository,
                dry_run=False,
                ingested_count=ingested_count,
                expired_pending_count=expired_count,
                attempted_count=len(items),
                items=tuple(items),
                response_bytes_used=bytes_used,
                response_bytes_budget=bytes_budget,
                receipt_warning=top_warning,
                receipt_unconfirmed=any_unconfirmed,
                pruned_files=pruned,
            )
        finally:
            lock.close()


def drain_receipt_to_tool_result(
    receipt: ReportDrainReceipt,
    *,
    op_id: str | None = None,
) -> ToolResult[ReportDrainReceipt]:
    """Wrap ReportDrainReceipt into mindie.result/1 ToolResult enforcing P4.1 Receipt Honesty."""
    resolved_op = op_id or f"op_{new_hex32()[:16]}"
    if receipt.status == "skipped_consent":
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=resolved_op,
            payload=receipt,
            submission=SubmissionState.UNCERTAIN if receipt.attempted_count else SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code=SHARING_SCOPE_REQUIRED,
            message=f"Diagnostic reporting consent denied: {receipt.receipt_warning}",
            remediation="Review outbound sharing with 'mindie sharing status'.",
            reportable=False,
            effect_state=EffectState.FAILED if receipt.attempted_count else EffectState.NOT_APPLIED,
            retryable=False,
            receipt_unconfirmed=receipt.receipt_unconfirmed,
            receipt_warning=receipt.receipt_warning,
        )
    if receipt.status == "error":
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=resolved_op,
            payload=receipt,
            is_error=True,
            exit_code=ExitCode.RUNTIME_ERROR,
            error_code=receipt.receipt_warning or "report_drain_error",
            message=receipt.receipt_warning or "Diagnostic report drain failed",
            reportable=False,
        )

    base = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=resolved_op,
        payload=receipt,
        is_error=False,
        exit_code=ExitCode.OK,
    )
    if receipt.receipt_unconfirmed:
        return attach_receipt_warning(
            base,
            receipt.receipt_warning or "local_outbox_record_failed",
        )
    return base
