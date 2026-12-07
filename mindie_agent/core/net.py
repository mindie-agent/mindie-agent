# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strictly-lazy Tier-2 enterprise network transport, CA/proxy policy, and 9-code failure classifier.

[Role] Deterministic Layer-1 network safety primitives shared by installer, updater, channel,
corpora sync, and doctor --network (strict TLS by default, explicit intranet opt-in, zero credential leakage).
[Invariants]
- Strictly lazy Tier-2 L1 module: NEVER imported by core/__init__.py, core/api.py, or cli/main.py.
- Lazy-imports ssl/urllib/http/socket inside functions so module import stays minimal.
- Strict TLS >= 1.2 verified by default; skips TLS verification ONLY on explicit user opt-in
  (`MINDIE_INSECURE_TLS=1` / `insecure_tls=True`) with stderr `[WARN]` + DFX `INSECURE_TLS_OPT_IN`.
- Respects user-configured Git TLS overrides (`GIT_SSL_NO_VERIFY=1` / `http.sslVerify=false`)
  with stderr `[WARN]` + DFX `INTRANET_GIT_TLS_OVERRIDE`, and never forces `http.sslBackend=schannel`.
- Strips Authorization & Proxy-authorization headers on cross-origin HTTP redirects.
- Loopback clients always bypass proxies (ProxyHandler({})) and refuse redirects.
- All 9 mindie-enterprise-net-error/1 codes strictly set reportable=False.
- Always handles TimeoutError before OSError.
"""

from __future__ import annotations

import ipaddress
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError

if TYPE_CHECKING:
    import ssl as ssl_mod
    import urllib.request as urllib_request_mod

__all__ = (
    "CA_ENV_PRECEDENCE",
    "ENTERPRISE_NET_ERROR_CODES",
    "EnterpriseNetError",
    "EnterpriseNetworkError",
    "EnterpriseNetworkProbeReport",
    "NetPolicy",
    "NetworkProbeCheck",
    "ResolvedCaBundle",
    "assert_network_allowed",
    "build_loopback_opener",
    "build_outbound_opener",
    "build_ssl_context",
    "classify_network_failure",
    "collect_redacted_net_env",
    "detect_html_interstitial",
    "git_transport_environment",
    "is_insecure_tls_enabled",
    "is_loopback_host",
    "is_offline_mode",
    "matches_no_proxy",
    "probe_enterprise_network",
    "resolve_ca_bundle",
    "resolve_net_policy",
    "resolve_proxies_for_url",
    "sanitize_url",
)

CA_ENV_PRECEDENCE: tuple[str, ...] = (
    "MINDIE_CA_BUNDLE",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PIP_CERT",
)

ENTERPRISE_NET_ERROR_CODES: tuple[str, ...] = (
    "INCOMPLETE_AIRGAP_BUNDLE",
    "CHECKSUM_MISMATCH",
    "LONG_PATH_EXCEEDED",
    "PROXY_AUTH_REQUIRED",
    "CORP_CA_UNTRUSTED",
    "UV_DOWNLOAD_BLOCKED",
    "GITCODE_RELEASE_BLOCKED",
    "PYPI_INDEX_BLOCKED",
    "DNS_OR_FIREWALL_BLOCKED",
)

_NET_ENV_NAMES: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "MINDIE_CA_BUNDLE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SSL_CLIENT_CERT",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "PIP_CERT",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "UV_NATIVE_TLS",
    "UV_SYSTEM_CERTS",
    "UV_DEFAULT_INDEX",
    "UV_INDEX_URL",
    "UV_OFFLINE",
    "UV_PYTHON_DOWNLOADS",
    "UV_PYTHON_INSTALL_MIRROR",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "GIT_SSL_NO_VERIFY",
    "GIT_CONFIG_COUNT",
    "MINDIE_OFFLINE",
    "MINDIE_INSECURE_TLS",
    "MINDIE_CHANNEL_URL",
    "MINDIE_DISABLE_UPDATE_CHECK",
)

_FORBIDDEN_GIT_CONFIG_EXACT: frozenset[str] = frozenset(
    {
        "core.askpass",
        "core.sshcommand",
        "core.fsmonitor",
        "protocol.ext.allow",
    }
)
_FORBIDDEN_GIT_PARAM_RE = re.compile(
    r"(?:credential\.|core\.askpass|core\.sshcommand|core\.fsmonitor|protocol\.ext\.allow)",
    re.IGNORECASE,
)
_GIT_SSLVERIFY_FALSE_RE = re.compile(
    r"sslverify\s*=\s*(?:false|0|no|off)\b",
    re.IGNORECASE,
)
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"token", "access_token", "auth", "key", "api_key", "apikey", "secret", "password", "passwd", "sig", "signature"}
)
_SENSITIVE_QUERY_SUBSTRINGS: tuple[str, ...] = (
    "token",
    "sig",
    "secret",
    "pass",
    "auth",
    "key",
    "cred",
    "jwt",
    "bearer",
    "sas",
    "cookie",
    "session",
)
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"", "0", "false", "no", "off"})
_HTML_PREFIX_RE = re.compile(rb"^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b)", re.IGNORECASE)
_SUPPORTED_PROXY_SCHEMES = frozenset({"http", "https"})
_DOC_BASE = "docs/install/enterprise-network.md"


@dataclass(frozen=True, slots=True)
class ResolvedCaBundle:
    """Resolved TLS CA bundle source and validated PEM file path (None -> system trust store)."""

    source: str
    path: str | None


@dataclass(frozen=True, slots=True)
class NetPolicy:
    """Resolved Layer-1 enterprise network policy (offline, CA bundle, explicit insecure TLS opt-in)."""

    offline: bool
    ca_bundle: ResolvedCaBundle
    insecure_tls: bool
    detected_env: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EnterpriseNetError:
    """Frozen `mindie-enterprise-net-error/1` structured diagnostic envelope (always reportable=False)."""

    error_code: str
    exit_code: int
    message: str
    doc_ref: str
    next_action_for_agent: str
    native_escape_hint: str
    detected_env: tuple[str, ...] = ()
    original_error: str = ""
    schema: Literal["mindie-enterprise-net-error/1"] = "mindie-enterprise-net-error/1"
    reportable: Literal[False] = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "error_code": self.error_code,
            "exit_code": self.exit_code,
            "message": self.message,
            "doc_ref": self.doc_ref,
            "next_action_for_agent": self.next_action_for_agent,
            "native_escape_hint": self.native_escape_hint,
            "detected_env": list(self.detected_env),
            "original_error": self.original_error,
            "reportable": self.reportable,
        }


@dataclass(frozen=True, slots=True)
class NetworkProbeCheck:
    """Single read-only diagnostic check item produced by probe_enterprise_network()."""

    name: str
    status: Literal["ok", "warn", "fail", "skipped"]
    detail: str
    elapsed_ms: float = 0.0
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class EnterpriseNetworkProbeReport:
    """Zero-write Turn-1 enterprise network environment probe report."""

    offline: bool
    ca_source: str
    ca_path: str | None
    detected_env: tuple[str, ...]
    checks: tuple[NetworkProbeCheck, ...]
    error: EnterpriseNetError | None = None


class EnterpriseNetworkError(MindieCoreError):
    """Structured exception wrapping an EnterpriseNetError with reportable=False."""

    def __init__(self, structured: EnterpriseNetError) -> None:
        code_val = structured.exit_code
        try:
            exit_enum = ExitCode(code_val)
        except ValueError:
            exit_enum = ExitCode.RUNTIME_ERROR
        super().__init__(
            structured.message,
            error_code=structured.error_code,
            remediation=structured.next_action_for_agent,
            reportable=False,
            exit_code=exit_enum,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
            native_escape_hint=structured.native_escape_hint,
        )
        self.structured = structured


def _env_map(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def is_offline_mode(*, airgap: bool = False, env: Mapping[str, str] | None = None) -> bool:
    """Return True if airgap or MINDIE_OFFLINE is enabled."""
    if airgap:
        return True
    raw = _env_map(env).get("MINDIE_OFFLINE", "").strip().lower()
    return raw in _TRUTHY_ENV_VALUES


def is_insecure_tls_enabled(
    *,
    insecure_tls: bool = False,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True iff explicit user opt-in insecure_tls=True or MINDIE_INSECURE_TLS is truthy."""
    if insecure_tls:
        return True
    raw = _env_map(env).get("MINDIE_INSECURE_TLS", "").strip().lower()
    return raw in _TRUTHY_ENV_VALUES


def _emit_tls_warning(code: str, detail: str) -> None:
    """Emit a single concise stderr [WARN] and DFX record_degraded audit event."""
    record_degraded(code, detail)
    try:
        sys.stderr.write(f"[WARN] {code}: {detail}\n")
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("tls_warning_write_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def collect_redacted_net_env(*, env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Return sorted tuple of set network/CA/proxy env variable NAMES ONLY (zero secret values)."""
    active = _env_map(env)
    present: set[str] = set()
    for name in _NET_ENV_NAMES:
        val = active.get(name)
        if val is not None and val.strip():
            present.add(name)
    return tuple(sorted(present))


def _is_sensitive_query_key(key: str) -> bool:
    low = key.strip().lower()
    if low in _SENSITIVE_QUERY_KEYS:
        return True
    return any(tok in low for tok in _SENSITIVE_QUERY_SUBSTRINGS)


def sanitize_url(url: str) -> str:
    """Strip embedded userinfo credentials and sensitive query parameters from a URL."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    raw = str(url).strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return "[REDACTED:INVALID_URL]"
    netloc = parts.netloc
    if "@" in netloc:
        _, host_part = netloc.rsplit("@", 1)
        netloc = f"[REDACTED:URL_CREDS]@{host_part}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        scrubbed = [
            (k, "[REDACTED]" if _is_sensitive_query_key(k) else v)
            for k, v in pairs
        ]
        query = urlencode(scrubbed)
    cleaned = urlunsplit((parts.scheme, netloc, parts.path, query, ""))
    from mindie_agent.core.redact import redact_local

    res, _ = redact_local(cleaned)
    return res.redacted_text


def _redact_error_text(raw: str) -> str:
    from mindie_agent.core.redact import redact_local

    res, _ = redact_local(str(raw))
    return res.redacted_text.replace("\r", " ").replace("\n", " ").strip()[:512]


def _validate_pem_ca_file(path: Path, source: str, env: Mapping[str, str]) -> str:
    def _fail(detail: str) -> EnterpriseNetworkError:
        err = EnterpriseNetError(
            error_code="CA_BUNDLE_INVALID",
            exit_code=int(ExitCode.PRECONDITION_DENIED),
            message=f"Invalid CA bundle from {source} ({path}): {detail}",
            doc_ref=f"{_DOC_BASE}#profile-a-proxy-mitm-ca",
            next_action_for_agent=(
                f"Verify that {path} exists, is readable, and contains PEM-encoded "
                "-----BEGIN CERTIFICATE----- root CA entries, then retry with --ca-bundle."
            ),
            native_escape_hint="Export your corporate Root CA PEM and pass --ca-bundle /path/to/corp-ca.pem.",
            detected_env=collect_redacted_net_env(env=env),
            original_error=_redact_error_text(detail),
        )
        return EnterpriseNetworkError(err)

    try:
        if not path.is_file():
            raise _fail("file does not exist or is not a regular file")
        head = path.read_bytes()[: 1024 * 1024]
    except TimeoutError:
        raise
    except EnterpriseNetworkError:
        raise
    except OSError as exc:
        raise _fail(f"{type(exc).__name__}: {exc}") from exc
    if b"-----BEGIN CERTIFICATE-----" not in head:
        raise _fail("file does not contain a PEM CERTIFICATE block")
    return str(path)


def resolve_ca_bundle(
    *,
    ca_bundle: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedCaBundle:
    """Resolve TLS Root CA bundle using 6-level precedence; fail fast with CA_BUNDLE_INVALID."""
    active = _env_map(env)
    if ca_bundle is not None and str(ca_bundle).strip():
        validated = _validate_pem_ca_file(Path(str(ca_bundle).strip()).expanduser(), "cli:--ca-bundle", active)
        return ResolvedCaBundle(source="cli:--ca-bundle", path=validated)

    for env_key in CA_ENV_PRECEDENCE:
        raw = active.get(env_key, "").strip()
        if raw:
            validated = _validate_pem_ca_file(Path(raw).expanduser(), f"env:{env_key}", active)
            return ResolvedCaBundle(source=f"env:{env_key}", path=validated)

    return ResolvedCaBundle(source="system", path=None)


def resolve_net_policy(
    *,
    ca_bundle: str | Path | None = None,
    airgap: bool = False,
    insecure_tls: bool = False,
    env: Mapping[str, str] | None = None,
) -> NetPolicy:
    """Resolve effective network policy (offline, 6-level CA bundle, explicit insecure TLS opt-in)."""
    active = _env_map(env)
    offline = is_offline_mode(airgap=airgap, env=active)
    opt_in_insecure = is_insecure_tls_enabled(insecure_tls=insecure_tls, env=active)
    resolved_ca = (
        ResolvedCaBundle(source="insecure-opt-in", path=None)
        if (opt_in_insecure and ca_bundle is None)
        else resolve_ca_bundle(ca_bundle=ca_bundle, env=active)
    )
    return NetPolicy(
        offline=offline,
        ca_bundle=resolved_ca,
        insecure_tls=opt_in_insecure,
        detected_env=collect_redacted_net_env(env=active),
    )


def build_ssl_context(
    *,
    ca_bundle: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    insecure_tls: bool = False,
) -> ssl_mod.SSLContext:
    """Create a TLS >= 1.2 SSLContext honoring 6-level CA precedence and explicit MINDIE_INSECURE_TLS opt-in."""
    import ssl

    active = _env_map(env)
    if is_insecure_tls_enabled(insecure_tls=insecure_tls, env=active):
        ctx = ssl.create_default_context()
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        _emit_tls_warning(
            "INSECURE_TLS_OPT_IN",
            "TLS certificate verification disabled via explicit MINDIE_INSECURE_TLS/insecure_tls opt-in.",
        )
        return ctx

    resolved = resolve_ca_bundle(ca_bundle=ca_bundle, env=active)
    try:
        ctx = (
            ssl.create_default_context(cafile=resolved.path)
            if resolved.path is not None
            else ssl.create_default_context()
        )
    except TimeoutError:
        raise
    except (OSError, ssl.SSLError) as exc:
        err = EnterpriseNetError(
            error_code="CA_BUNDLE_INVALID",
            exit_code=int(ExitCode.PRECONDITION_DENIED),
            message=f"Failed to load CA bundle from {resolved.source}: {exc}",
            doc_ref=f"{_DOC_BASE}#profile-a-proxy-mitm-ca",
            next_action_for_agent="Replace the invalid PEM CA bundle and retry with --ca-bundle.",
            native_escape_hint="Check CA PEM formatting with `openssl x509 -in <ca.pem> -noout -subject`.",
            detected_env=collect_redacted_net_env(env=active),
            original_error=_redact_error_text(str(exc)),
        )
        raise EnterpriseNetworkError(err) from exc
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def is_loopback_host(host: str | None) -> bool:
    """Return True iff host is localhost, 127.0.0.0/8, or ::1."""
    if not host:
        return False
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def matches_no_proxy(host: str, no_proxy: str | None) -> bool:
    """Return True if host matches a NO_PROXY entry (supporting wildcards, domains, and CIDR)."""
    if not host or not no_proxy:
        return False
    cleaned_host = host.strip().lower().strip("[]")
    host_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        host_ip = ipaddress.ip_address(cleaned_host)
    except ValueError:
        host_ip = None

    for raw_entry in no_proxy.split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if "/" in entry:
            try:
                net_obj = ipaddress.ip_network(entry, strict=False)
            except ValueError:
                record_degraded("no_proxy_cidr_invalid", "Invalid CIDR in NO_PROXY")
                continue
            if host_ip is not None and host_ip in net_obj:
                return True
            continue
        # Strip optional :port on non-IPv6 entries
        if entry.startswith("[") and "]" in entry:
            entry_host = entry[1 : entry.index("]")]
        elif entry.count(":") == 1:
            entry_host = entry.split(":", 1)[0]
        else:
            entry_host = entry
        if entry_host == cleaned_host:
            return True
        if entry_host.startswith(".") and (
            cleaned_host.endswith(entry_host) or cleaned_host == entry_host[1:]
        ):
            return True
        if cleaned_host.endswith("." + entry_host):
            return True
    return False


def _get_env_ci(env: Mapping[str, str], key: str) -> str | None:
    for candidate in (key.upper(), key.lower()):
        val = env.get(candidate)
        if val is not None and val.strip():
            return val.strip()
    return None


def resolve_proxies_for_url(
    url: str,
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve validated HTTP/HTTPS proxy mapping for url, honoring CIDR NO_PROXY and ALL_PROXY."""
    from urllib.parse import urlsplit

    active = _env_map(env)
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    if is_loopback_host(host):
        return {}
    no_proxy = _get_env_ci(active, "NO_PROXY")
    if matches_no_proxy(host, no_proxy):
        return {}

    proxy_val = _get_env_ci(active, f"{scheme}_PROXY") or _get_env_ci(active, "ALL_PROXY")
    if not proxy_val:
        return {}
    proxy_parts = urlsplit(proxy_val if "://" in proxy_val else f"http://{proxy_val}")
    proxy_scheme = proxy_parts.scheme.lower()
    if proxy_scheme not in _SUPPORTED_PROXY_SCHEMES:
        err = EnterpriseNetError(
            error_code="DNS_OR_FIREWALL_BLOCKED",
            exit_code=int(ExitCode.RUNTIME_ERROR),
            message=f"Unsupported proxy scheme {proxy_scheme!r}; stdlib transport supports http/https proxies only.",
            doc_ref=f"{_DOC_BASE}#topology-decision-tree",
            next_action_for_agent=(
                "Configure an HTTP/HTTPS proxy forwarder or switch to Profile D air-gap bundle installation."
            ),
            native_escape_hint="Use an HTTP proxy (HTTP_PROXY/HTTPS_PROXY=http://...) or --airgap --bundle-dir.",
            detected_env=collect_redacted_net_env(env=active),
            original_error=f"unsupported_proxy_scheme:{proxy_scheme}",
        )
        raise EnterpriseNetworkError(err)
    return {scheme: proxy_val}


def assert_network_allowed(
    purpose: str = "outbound network request",
    *,
    airgap: bool = False,
    url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Fail fast with INCOMPLETE_AIRGAP_BUNDLE (exit 10) when offline/airgap mode forbids network I/O."""
    active = _env_map(env)
    if not is_offline_mode(airgap=airgap, env=active):
        return
    target_note = f" ({sanitize_url(url)})" if url else ""
    err = EnterpriseNetError(
        error_code="INCOMPLETE_AIRGAP_BUNDLE",
        exit_code=int(ExitCode.PRECONDITION_DENIED),
        message=f"Refusing {purpose}{target_note} while MINDIE_OFFLINE / --airgap mode is active.",
        doc_ref=f"{_DOC_BASE}#profile-d-airgap",
        next_action_for_agent=(
            "Provide all required local offline artifacts via --airgap --bundle-dir <dir> "
            "(wheelhouse, corpora, SHA256SUMS) or unset MINDIE_OFFLINE."
        ),
        native_escape_hint="Stage the 5-file release drop locally and run with --airgap --bundle-dir <dir>.",
        detected_env=collect_redacted_net_env(env=active),
        original_error="offline_mode_blocked_outbound",
    )
    raise EnterpriseNetworkError(err)


def _origin_tuple(url: str) -> tuple[str, str, int]:
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _https_proxy_failure_hint(proxy_url: str) -> str:
    safe_proxy = sanitize_url(proxy_url)
    return (
        f"Active proxy {safe_proxy} uses https:// scheme: "
        "for standard HTTP CONNECT proxies like :8080 use `HTTPS_PROXY=http://...`; "
        "for TLS-to-proxy use `curl` or `--airgap`."
    )


def _active_https_proxy_for_url(url: str | None, env: Mapping[str, str]) -> str | None:
    if url:
        try:
            proxies = resolve_proxies_for_url(url, env=env)
        except EnterpriseNetworkError as exc:
            record_degraded("proxy_hint_unavailable", exc.structured.error_code)
            return None
        for proxy_val in proxies.values():
            if proxy_val.strip().lower().startswith("https://"):
                return proxy_val.strip()
        return None
    for env_key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        proxy_val = _get_env_ci(env, env_key)
        if proxy_val and proxy_val.lower().startswith("https://"):
            return proxy_val
    return None


def _iter_exception_chain(exc: BaseException) -> tuple[BaseException, ...]:
    import urllib.error

    seen: set[int] = set()
    chain: list[BaseException] = []
    queue: list[BaseException] = [exc]
    while queue and len(chain) < 12:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        chain.append(cur)
        if isinstance(cur, urllib.error.URLError) and isinstance(cur.reason, BaseException):
            queue.append(cur.reason)
        if isinstance(cur.__cause__, BaseException):
            queue.append(cur.__cause__)
        if isinstance(cur.__context__, BaseException):
            queue.append(cur.__context__)
    return tuple(chain)


def _is_https_proxy_protocol_error(exc: BaseException | str) -> bool:
    import http.client
    import ssl
    import urllib.error

    if not isinstance(exc, BaseException):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return False
    low = str(exc).lower()
    if "407" in low or "proxy authentication required" in low:
        return False
    for node in _iter_exception_chain(exc):
        if isinstance(node, urllib.error.HTTPError):
            return False
        if isinstance(node, (ssl.SSLError, http.client.BadStatusLine, ConnectionResetError, EOFError)):
            return True
    return False


def _has_ssl_error(exc: BaseException | str) -> bool:
    import ssl

    if not isinstance(exc, BaseException):
        return False
    return any(isinstance(node, ssl.SSLError) for node in _iter_exception_chain(exc))


def build_outbound_opener(
    *,
    url: str | None = None,
    ca_bundle: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    https_only: bool = True,
    allow_loopback_http: bool = False,
    insecure_tls: bool = False,
) -> urllib_request_mod.OpenerDirector:
    """Build an OpenerDirector with 6-level CA, CIDR NO_PROXY, scheme guard, and redirect header scrubbing."""
    import base64
    import http.client
    import socket
    import ssl
    import urllib.error
    import urllib.request
    from urllib.parse import unquote, urlsplit

    active = dict(_env_map(env))
    if url is not None:
        assert_network_allowed("outbound request", url=url, env=active)
        resolve_proxies_for_url(url, env=active)

    ssl_ctx = build_ssl_context(ca_bundle=ca_bundle, env=active, insecure_tls=insecure_tls)

    class _PolicyHandler(urllib.request.BaseHandler):
        handler_order = 100

        def default_open(self, req: urllib.request.Request) -> Any:
            scheme = urlsplit(req.full_url).scheme.lower()
            if scheme not in ("http", "https"):
                raise urllib.error.URLError(f"Disallowed URL scheme: {scheme!r}")
            return None

        def http_request(self, req: urllib.request.Request) -> urllib.request.Request:
            host = urlsplit(req.full_url).hostname
            if https_only and not (allow_loopback_http and is_loopback_host(host)):
                raise urllib.error.URLError(
                    f"HTTPS-only policy rejected plaintext HTTP URL: {sanitize_url(req.full_url)}"
                )
            self._apply_proxy(req)
            return req

        def https_request(self, req: urllib.request.Request) -> urllib.request.Request:
            self._apply_proxy(req)
            return req

        def _apply_proxy(self, req: urllib.request.Request) -> None:
            proxies = resolve_proxies_for_url(req.full_url, env=active)
            scheme = urlsplit(req.full_url).scheme.lower()
            proxy_url = proxies.get(scheme)
            if proxy_url:
                parsed = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
                host_port = unquote(parsed.netloc.rsplit("@", 1)[-1])
                if not host_port:
                    raise urllib.error.URLError(
                        f"Invalid proxy URL missing host: {sanitize_url(proxy_url)}"
                    )
                if parsed.username or parsed.password:
                    user = unquote(parsed.username or "")
                    password = unquote(parsed.password or "")
                    creds = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
                    req.add_unredirected_header("Proxy-Authorization", f"Basic {creds}")
                req.set_proxy(host_port, parsed.scheme or "http")

    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> urllib.request.Request | None:
            new_parts = urlsplit(newurl)
            new_scheme = new_parts.scheme.lower()
            if new_scheme not in ("http", "https"):
                raise urllib.error.URLError(f"Blocked redirect to disallowed scheme: {new_scheme!r}")
            if https_only and new_scheme != "https" and not (
                allow_loopback_http and is_loopback_host(new_parts.hostname)
            ):
                raise urllib.error.URLError(
                    f"Blocked HTTPS->HTTP downgrade redirect to {sanitize_url(newurl)}"
                )
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is None:
                return None
            if _origin_tuple(req.full_url) != _origin_tuple(newurl):
                for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                    for key in list(hdr_dict.keys()):
                        if key.lower() in ("authorization", "proxy-authorization"):
                            del hdr_dict[key]
            return new_req

    base_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _PolicyHandler(),
        _SafeRedirectHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(context=ssl_ctx),
    )

    class _OutboundOpener(urllib.request.OpenerDirector):
        def open(
            self,
            fullurl: str | urllib.request.Request,
            data: Any = None,
            timeout: Any = socket._GLOBAL_DEFAULT_TIMEOUT,
        ) -> Any:
            req_url = fullurl.full_url if isinstance(fullurl, urllib.request.Request) else str(fullurl)
            try:
                return super().open(fullurl, data=data, timeout=timeout)
            except TimeoutError:
                raise
            except urllib.error.HTTPError:
                raise
            except (
                ssl.SSLError,
                http.client.BadStatusLine,
                ConnectionResetError,
                EOFError,
                urllib.error.URLError,
            ) as exc:
                proxy_url = _active_https_proxy_for_url(req_url, active)
                if proxy_url and _is_https_proxy_protocol_error(exc):
                    hint = _https_proxy_failure_hint(proxy_url)
                    reason_obj = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                    raise urllib.error.URLError(f"{_redact_error_text(str(reason_obj))} ({hint})") from exc
                raise

    disallowed_handlers = (
        urllib.request.FileHandler,
        urllib.request.DataHandler,
        urllib.request.FTPHandler,
    )
    opener = _OutboundOpener()
    for handler in base_opener.handlers:
        if isinstance(handler, disallowed_handlers):
            continue
        opener.add_handler(handler)
    return opener


def build_loopback_opener(
    *,
    ca_bundle: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    insecure_tls: bool = False,
) -> urllib_request_mod.OpenerDirector:
    """Build a strict loopback-only OpenerDirector bypassing all proxies and refusing redirects."""
    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    ssl_ctx = build_ssl_context(ca_bundle=ca_bundle, env=env, insecure_tls=insecure_tls)

    class _LoopbackOnlyHandler(urllib.request.BaseHandler):
        handler_order = 100

        def default_open(self, req: urllib.request.Request) -> Any:
            scheme = urlsplit(req.full_url).scheme.lower()
            if scheme not in ("http", "https"):
                raise urllib.error.URLError(f"Disallowed URL scheme: {scheme!r}")
            return None

        def _check(self, req: urllib.request.Request) -> urllib.request.Request:
            host = urlsplit(req.full_url).hostname
            if not is_loopback_host(host):
                raise urllib.error.URLError(
                    f"Loopback opener refused non-loopback host: {sanitize_url(req.full_url)}"
                )
            return req

        http_request = _check
        https_request = _check

    class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> urllib.request.Request | None:
            raise urllib.error.HTTPError(req.full_url, code, f"Loopback redirect blocked: {msg}", headers, fp)

    base_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _LoopbackOnlyHandler(),
        _NoRedirectHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(context=ssl_ctx),
    )
    disallowed_handlers = (
        urllib.request.FileHandler,
        urllib.request.DataHandler,
        urllib.request.FTPHandler,
    )
    opener = urllib.request.OpenerDirector()
    for handler in base_opener.handlers:
        if isinstance(handler, disallowed_handlers):
            continue
        opener.add_handler(handler)
    return opener


def _is_forbidden_git_config_entry(key: str, value: str) -> bool:
    low_k = key.strip().lower()
    if low_k.startswith("credential.") or low_k in _FORBIDDEN_GIT_CONFIG_EXACT:
        return True
    return low_k.endswith("sslbackend") and value.strip().lower() == "schannel"


def _detect_intranet_git_tls_override(env: Mapping[str, str]) -> str | None:
    raw_no_verify = env.get("GIT_SSL_NO_VERIFY", "").strip().lower()
    if raw_no_verify and raw_no_verify not in _FALSY_ENV_VALUES:
        return "GIT_SSL_NO_VERIFY"
    raw_count = env.get("GIT_CONFIG_COUNT", "").strip()
    if raw_count.isdigit():
        count = min(int(raw_count), 128)
        for idx in range(count):
            k = env.get(f"GIT_CONFIG_KEY_{idx}", "").strip()
            v = env.get(f"GIT_CONFIG_VALUE_{idx}", "").strip()
            if k.lower().endswith("sslverify") and v.lower() in _FALSY_ENV_VALUES - {""}:
                return f"{k}={v}"
    raw_params = env.get("GIT_CONFIG_PARAMETERS", "")
    if raw_params and _GIT_SSLVERIFY_FALSE_RE.search(raw_params):
        return "GIT_CONFIG_PARAMETERS:sslVerify=false"
    return None


def git_transport_environment(
    *,
    env: Mapping[str, str] | None = None,
    ca_bundle: str | Path | None = None,
    insecure_tls: bool = False,
) -> dict[str, str]:
    """Build git subprocess env honoring CA bundles, user intranet TLS overrides, and explicit insecure opt-in."""
    active = _env_map(env)
    out = dict(active)

    # Only strip dangerous credential/exec injection slots while preserving user http.* & sslVerify config.
    raw_count = active.get("GIT_CONFIG_COUNT", "").strip()
    if raw_count.isdigit():
        count = min(int(raw_count), 128)
        kept_pairs: list[tuple[str, str]] = []
        had_forbidden = False
        for idx in range(count):
            k = active.get(f"GIT_CONFIG_KEY_{idx}", "")
            v = active.get(f"GIT_CONFIG_VALUE_{idx}", "")
            if k and _is_forbidden_git_config_entry(k, v):
                had_forbidden = True
                continue
            if k:
                kept_pairs.append((k, v))
        if had_forbidden:
            for existing_key in list(out.keys()):
                if existing_key == "GIT_CONFIG_COUNT" or existing_key.startswith(
                    ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
                ):
                    del out[existing_key]
            if kept_pairs:
                out["GIT_CONFIG_COUNT"] = str(len(kept_pairs))
                for idx, (k, v) in enumerate(kept_pairs):
                    out[f"GIT_CONFIG_KEY_{idx}"] = k
                    out[f"GIT_CONFIG_VALUE_{idx}"] = v

    raw_params = out.get("GIT_CONFIG_PARAMETERS", "")
    if raw_params and _FORBIDDEN_GIT_PARAM_RE.search(raw_params):
        del out["GIT_CONFIG_PARAMETERS"]

    opt_in_insecure = is_insecure_tls_enabled(insecure_tls=insecure_tls, env=active)
    if opt_in_insecure:
        out["GIT_SSL_NO_VERIFY"] = "1"
        _emit_tls_warning(
            "INSECURE_TLS_OPT_IN",
            "Git TLS verification disabled via explicit MINDIE_INSECURE_TLS/insecure_tls opt-in.",
        )
    else:
        intranet_override = _detect_intranet_git_tls_override(out)
        if intranet_override is not None:
            _emit_tls_warning(
                "INTRANET_GIT_TLS_OVERRIDE",
                f"Respecting user-configured Git TLS override ({intranet_override}); "
                "prefer --ca-bundle/MINDIE_CA_BUNDLE when a corporate Root CA PEM is available.",
            )

    if not opt_in_insecure or ca_bundle is not None:
        resolved_ca = resolve_ca_bundle(ca_bundle=ca_bundle, env=active)
        if resolved_ca.path is not None:
            out["GIT_SSL_CAINFO"] = resolved_ca.path

    out["GIT_TERMINAL_PROMPT"] = "0"
    out["GCM_INTERACTIVE"] = "never"
    return out


def detect_html_interstitial(
    body_prefix: bytes | str,
    *,
    content_type: str | None = None,
) -> bool:
    """Return True if content_type or first 256 bytes indicate an HTML SSO/captive-portal page."""
    if content_type:
        low_ct = content_type.lower()
        if "text/html" in low_ct or "application/xhtml+xml" in low_ct:
            return True
    raw = body_prefix.encode("utf-8", errors="ignore") if isinstance(body_prefix, str) else bytes(body_prefix)
    head = raw[:256]
    if _HTML_PREFIX_RE.search(head):
        return True
    low_head = head.lower()
    return low_head.lstrip().startswith(b"<?xml") and b"<html" in low_head


def classify_network_failure(
    exc: BaseException | str,
    *,
    stage: str = "download",
    url: str | None = None,
    http_status: int | None = None,
    content_type: str | None = None,
    body_prefix: bytes | str = b"",
    env: Mapping[str, str] | None = None,
) -> EnterpriseNetError:
    """Priority-ordered 9-code classifier emitting `mindie-enterprise-net-error/1` (reportable=False)."""
    import errno as errno_mod
    import urllib.error

    active = _env_map(env)
    detected = collect_redacted_net_env(env=active)
    if isinstance(exc, EnterpriseNetworkError) and exc.structured.error_code in ENTERPRISE_NET_ERROR_CODES:
        return exc.structured

    text = str(exc)
    low = text.lower()
    stage_low = stage.lower()
    url_low = (url or "").lower()
    redacted_orig = _redact_error_text(text)

    status = http_status
    if status is None and isinstance(exc, urllib.error.HTTPError):
        status = int(exc.code)

    def _make(
        code: str,
        exit_code: int,
        msg: str,
        anchor: str,
        next_act: str,
        escape: str,
    ) -> EnterpriseNetError:
        return EnterpriseNetError(
            error_code=code,
            exit_code=exit_code,
            message=msg,
            doc_ref=f"{_DOC_BASE}#{anchor}",
            next_action_for_agent=next_act,
            native_escape_hint=escape,
            detected_env=detected,
            original_error=redacted_orig,
        )

    # 1. INCOMPLETE_AIRGAP_BUNDLE (priority 1)
    if is_offline_mode(env=active) or stage_low == "airgap" or "incomplete_airgap_bundle" in low or "mindie_offline" in low:
        return _make(
            "INCOMPLETE_AIRGAP_BUNDLE",
            int(ExitCode.PRECONDITION_DENIED),
            "Outbound network access is disabled or offline air-gap bundle is incomplete.",
            "profile-d-airgap",
            "Stage all 5 offline release artifacts (wheelhouse, corpora, SHA256SUMS, release-channel.json, install.py) and re-run with --airgap --bundle-dir.",
            "Transfer the offline release drop to a local directory and install with --airgap --bundle-dir <dir>.",
        )

    # 2. CHECKSUM_MISMATCH
    if "checksum" in low or "sha256" in low or "digest mismatch" in low:
        return _make(
            "CHECKSUM_MISMATCH",
            int(ExitCode.RUNTIME_ERROR),
            "Downloaded or staged artifact failed strict filename-bound SHA-256 verification.",
            "checksum-verification",
            "Re-download the artifact and matching SHA256SUMS from the trusted release source; do not bypass checksums.",
            "Verify hashes manually with `sha256sum -c SHA256SUMS` (or `Get-FileHash` on Windows).",
        )

    # 3. LONG_PATH_EXCEEDED
    winerr = getattr(exc, "winerror", None)
    err_no = getattr(exc, "errno", None)
    if (
        winerr in (3, 206)
        or err_no == getattr(errno_mod, "ENAMETOOLONG", 36)
        or "enametoolong" in low
        or "file name too long" in low
        or "long_path_exceeded" in low
    ):
        return _make(
            "LONG_PATH_EXCEEDED",
            int(ExitCode.PRECONDITION_DENIED),
            "Filesystem path exceeded Windows MAX_PATH=260 budget with LongPathsEnabled=0.",
            "windows-long-paths",
            "Set a short MINDIE_DATA_HOME (e.g. C:\\ma) or enable Windows LongPathsEnabled=1 and re-run.",
            "Run `$env:MINDIE_DATA_HOME='C:\\ma'` in PowerShell before installing.",
        )

    # 4. PROXY_AUTH_REQUIRED
    if status == 407 or "407" in low or "proxy authentication required" in low:
        return _make(
            "PROXY_AUTH_REQUIRED",
            int(ExitCode.RUNTIME_ERROR),
            "Corporate proxy rejected the connection with HTTP 407 Proxy Authentication Required.",
            "profile-b-auth-proxy",
            "Guide the user to configure a local authenticated proxy forwarder (e.g. CNTLM/Px) locally without pasting credentials in chat, or switch to Profile D offline bundle.",
            "Configure local terminal proxy credentials outside chat or download the 5-file bundle via browser.",
        )

    # 5. CORP_CA_UNTRUSTED
    active_https_proxy = _active_https_proxy_for_url(url, active)
    proxy_proto_hint = (
        _https_proxy_failure_hint(active_https_proxy)
        if (active_https_proxy is not None and _is_https_proxy_protocol_error(exc))
        else ""
    )
    is_ssl_err = _has_ssl_error(exc)
    if (
        is_ssl_err
        or (isinstance(exc, EnterpriseNetworkError) and exc.structured.error_code == "CA_BUNDLE_INVALID")
        or any(tok in low for tok in ("certificate_verify_failed", "certificate verify failed", "unknownissuer", "crypt_e_no_revocation_check", "ca_bundle_invalid", "self-signed"))
    ):
        is_invalid_explicit = "ca_bundle_invalid" in low or (
            isinstance(exc, EnterpriseNetworkError) and exc.structured.error_code == "CA_BUNDLE_INVALID"
        )
        msg = "TLS verification failed against corporate Root CA or explicit --ca-bundle is invalid."
        next_act = "Export the IT-sanctioned corporate Root CA PEM (e.g. ~/.mindie/corp-ca.pem) and re-run with --ca-bundle / MINDIE_CA_BUNDLE."
        if proxy_proto_hint:
            msg = f"{msg} {proxy_proto_hint}"
            next_act = f"{proxy_proto_hint} {next_act}"
        return _make(
            "CORP_CA_UNTRUSTED",
            int(ExitCode.PRECONDITION_DENIED if is_invalid_explicit else ExitCode.RUNTIME_ERROR),
            msg,
            "profile-a-proxy-mitm-ca",
            next_act,
            "Verify TLS chain with `curl --cacert ~/.mindie/corp-ca.pem -I <url>`.",
        )

    # 6. UV_DOWNLOAD_BLOCKED
    if stage_low == "uv" or "python-build-standalone" in low or ("uv" in low and ("blocked" in low or "applocker" in low)):
        return _make(
            "UV_DOWNLOAD_BLOCKED",
            int(ExitCode.RUNTIME_ERROR),
            "uv runtime/package fetch was blocked by network or endpoint policy.",
            "uv-blocked",
            "Re-run explicitly with `--no-uv` to use the local signed Python venv + pip without silent fallback.",
            "Pass `--no-uv` together with `--wheelhouse` or `--index-url`.",
        )

    is_html = detect_html_interstitial(body_prefix, content_type=content_type)

    # 7. GITCODE_RELEASE_BLOCKED
    if (
        ("gitcode" in url_low or stage_low == "release")
        and (is_html or status in (401, 403, 451) or "sso" in low or "captive" in low)
    ):
        return _make(
            "GITCODE_RELEASE_BLOCKED",
            int(ExitCode.RUNTIME_ERROR),
            "GitCode release fetch was intercepted by SSO/captive portal or HTTP access control.",
            "profile-d-airgap",
            "Download the 5 release files via an authenticated browser session and install via Profile D (`--airgap --bundle-dir`).",
            "Download release assets in browser and run `install.py --airgap --bundle-dir <dir>`.",
        )

    # 8. PYPI_INDEX_BLOCKED
    if (
        stage_low in ("pypi", "pip", "index")
        or "pypi" in url_low
        or "pypi" in low
        or "no matching distribution" in low
        or "could not find a version" in low
    ):
        return _make(
            "PYPI_INDEX_BLOCKED",
            int(ExitCode.RUNTIME_ERROR),
            "Python package index is unreachable, returned HTML, or lacks required binary wheels.",
            "profile-c-internal-mirror",
            "Pass your organization's internal PyPI mirror via `--index-url` or install from the offline wheelhouse (`--airgap --bundle-dir`).",
            "Verify wheel availability on your internal mirror or use `--wheelhouse <wheelhouse.tar.gz>`.",
        )

    # 9. DNS_OR_FIREWALL_BLOCKED (catch-all transport/DNS/timeout/reset/socks)
    msg_default = f"Network transport failed ({type(exc).__name__ if isinstance(exc, BaseException) else 'network_error'})."
    next_default = "Run read-only `mindie-agent doctor --network --json` to classify DNS/proxy/TLS topology, or switch to Profile D offline install."
    escape_default = "Test connectivity directly in the same shell with `curl -vI <url>` or use `--airgap --bundle-dir`."
    if proxy_proto_hint:
        msg_default = f"{msg_default} {proxy_proto_hint}"
        next_default = f"{proxy_proto_hint} {next_default}"
        escape_default = proxy_proto_hint
    return _make(
        "DNS_OR_FIREWALL_BLOCKED",
        int(ExitCode.RUNTIME_ERROR),
        msg_default,
        "topology-decision-tree",
        next_default,
        escape_default,
    )


def probe_enterprise_network(
    *,
    urls: Sequence[str] = (),
    ca_bundle: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 10.0,
) -> EnterpriseNetworkProbeReport:
    """Zero-write <=10s Turn-1 enterprise network environment probe."""
    import urllib.request

    active = _env_map(env)
    budget_s = max(0.5, min(float(timeout_s), 10.0))
    deadline_mono = time.monotonic() + budget_s
    detected = collect_redacted_net_env(env=active)
    offline = is_offline_mode(env=active)
    checks: list[NetworkProbeCheck] = []
    first_error: EnterpriseNetError | None = None

    ca_source = "system"
    ca_path: str | None = None
    t0 = time.monotonic()
    try:
        resolved_ca = resolve_ca_bundle(ca_bundle=ca_bundle, env=active)
        ca_source = resolved_ca.source
        ca_path = resolved_ca.path
        checks.append(
            NetworkProbeCheck(
                name="ca_bundle",
                status="ok",
                detail=f"source={ca_source}",
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        )
    except EnterpriseNetworkError as exc:
        first_error = exc.structured
        checks.append(
            NetworkProbeCheck(
                name="ca_bundle",
                status="fail",
                detail=exc.structured.message,
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                error_code=exc.structured.error_code,
            )
        )

    if offline:
        checks.append(NetworkProbeCheck(name="offline_mode", status="ok", detail="MINDIE_OFFLINE enabled (0 network probes)"))
        return EnterpriseNetworkProbeReport(
            offline=True,
            ca_source=ca_source,
            ca_path=ca_path,
            detected_env=detected,
            checks=tuple(checks),
            error=first_error,
        )

    if first_error is None:
        for target_url in urls:
            rem = deadline_mono - time.monotonic()
            if rem <= 0.1:
                checks.append(
                    NetworkProbeCheck(
                        name=f"probe:{sanitize_url(target_url)}",
                        status="skipped",
                        detail="probe time budget exhausted",
                    )
                )
                continue
            t_req = time.monotonic()
            try:
                from urllib.parse import urlsplit

                is_loop = is_loopback_host(urlsplit(target_url).hostname)
                opener = (
                    build_loopback_opener(ca_bundle=ca_bundle, env=active)
                    if is_loop
                    else build_outbound_opener(ca_bundle=ca_bundle, env=active, https_only=True)
                )
                req = urllib.request.Request(target_url, method="GET")
                with opener.open(req, timeout=min(rem, 4.0)) as resp:
                    status_code = getattr(resp, "status", 200)
                    ct = resp.headers.get("Content-Type", "")
                    prefix = resp.read(256)
                    if detect_html_interstitial(prefix, content_type=ct):
                        classified = classify_network_failure(
                            RuntimeError("HTML interstitial detected"),
                            stage="release",
                            url=target_url,
                            http_status=status_code,
                            content_type=ct,
                            body_prefix=prefix,
                            env=active,
                        )
                        if first_error is None:
                            first_error = classified
                        checks.append(
                            NetworkProbeCheck(
                                name=f"probe:{sanitize_url(target_url)}",
                                status="fail",
                                detail=classified.message,
                                elapsed_ms=round((time.monotonic() - t_req) * 1000.0, 2),
                                error_code=classified.error_code,
                            )
                        )
                    else:
                        checks.append(
                            NetworkProbeCheck(
                                name=f"probe:{sanitize_url(target_url)}",
                                status="ok",
                                detail=f"http_{status_code}",
                                elapsed_ms=round((time.monotonic() - t_req) * 1000.0, 2),
                            )
                        )
            except TimeoutError as exc:
                classified = classify_network_failure(exc, stage="probe", url=target_url, env=active)
                if first_error is None:
                    first_error = classified
                checks.append(
                    NetworkProbeCheck(
                        name=f"probe:{sanitize_url(target_url)}",
                        status="fail",
                        detail=classified.message,
                        elapsed_ms=round((time.monotonic() - t_req) * 1000.0, 2),
                        error_code=classified.error_code,
                    )
                )
            except Exception as exc:
                classified = classify_network_failure(exc, stage="probe", url=target_url, env=active)
                if first_error is None:
                    first_error = classified
                checks.append(
                    NetworkProbeCheck(
                        name=f"probe:{sanitize_url(target_url)}",
                        status="fail",
                        detail=classified.message,
                        elapsed_ms=round((time.monotonic() - t_req) * 1000.0, 2),
                        error_code=classified.error_code,
                    )
                )

    return EnterpriseNetworkProbeReport(
        offline=False,
        ca_source=ca_source,
        ca_path=ca_path,
        detected_env=detected,
        checks=tuple(checks),
        error=first_error,
    )
