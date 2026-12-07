# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Release channel manifest consumer, HTTPS-only streaming downloader, and SHA256SUMS verifier.

[Role] Parses and validates `release-channel.json` (`mindie-release-channel/1`), enforces
HTTPS-only downloads (with local `file://` opt-in for offline tests/mirrors), verifies
streaming SHA-256 digests against `SHA256SUMS`, and enforces the 128 MiB download ceiling.
[Invariants]
- Core consumer `parse_release_channel()` is <30 lines and enforces exact 8-host forward SemVer.
- Online fetches allow `https://` only and forbid HTTP/file redirects (`_HttpsOnlyRedirectHandler`).
- Streaming downloads cap memory at O(chunk_size) and hard-abort above 128 MiB (`134_217_728` B).
- Always handles `except TimeoutError: raise` before `except OSError:`.
- All network/proxy/TLS/validation failures set `reportable=False` (P1.8).
[Timeouts & Locks] All network/stream reads honor `Deadline`; temp files cleaned in `finally`.
[Side-Effect Policy] Zero side effects on import; only download/cache writers touch disk.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent import __version__ as _PKG_VERSION
from mindie_agent.contracts.digest import lookup_sha256sum
from mindie_agent.contracts.digest import parse_sha256sums as parse_checksum_manifest
from mindie_agent.core.io import atomic_write_text, copy_and_hash_stream, sha256_file
from mindie_agent.core.net import _is_sensitive_query_key, sanitize_url
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError, PreconditionError
from mindie_agent.core.platform import resolve_cache_home, resolve_config_home
from mindie_agent.core.runtime import check_version_specifier
from mindie_agent.install import DEFAULT_CHANNEL_URL
from mindie_agent.install.api import ALL_HOST_IDS, HostId

__all__ = (
    "CHANNEL_CACHE_ENTRY_SCHEMA",
    "CHANNEL_SCHEMA",
    "DEFAULT_CHANNEL_FETCH_TIMEOUT_S",
    "DEFAULT_CHANNEL_URL",
    "MAX_CHANNEL_MANIFEST_BYTES",
    "MAX_DOWNLOAD_BYTES",
    "CachedChannelEntry",
    "ChannelCorpora",
    "ChannelDownloadError",
    "ChannelError",
    "ChannelPackage",
    "ChannelValidationError",
    "ReleaseChannel",
    "VerifiedDownload",
    "channel_url_cache_key",
    "discover_offline_bundle",
    "discover_sibling_corpora",
    "download_channel_corpora",
    "download_channel_wheelhouse",
    "download_verified_artifact",
    "fetch_release_channel",
    "fetch_sha256sums",
    "lookup_sha256sum",
    "normalize_channel_url",
    "parse_release_channel",
    "parse_sha256sums",
    "read_cached_channel",
    "read_configured_channel_url",
    "read_cached_channel_entry",
    "resolve_channel_url",
    "validate_channel_url",
    "write_cached_channel",
)

CHANNEL_SCHEMA: Literal["mindie-release-channel/1"] = "mindie-release-channel/1"
CHANNEL_CACHE_ENTRY_SCHEMA: Literal["mindie-channel-cache-entry/1"] = "mindie-channel-cache-entry/1"
MAX_DOWNLOAD_BYTES: int = 128 * 1024 * 1024  # 134_217_728 bytes (128 MiB hard cap)
MAX_CHANNEL_MANIFEST_BYTES: int = 256 * 1024
DEFAULT_CHANNEL_FETCH_TIMEOUT_S: float = 10.0
_ZERO_SHA256: str = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EXPECTED_HOSTS = frozenset(ALL_HOST_IDS)


class ChannelError(MindieCoreError):
    """Expected release-channel fetch or validation error (always reportable=False per P1.8)."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "CHANNEL_ERROR",
        remediation: str = "Verify channel URL, network/proxy settings, or use --wheelhouse-dir.",
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )


class ChannelValidationError(ChannelError):
    """Raised when `release-channel.json`, URL policy, or `SHA256SUMS` fails contract validation."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            error_code="CHANNEL_INVALID",
            remediation="Ensure release-channel.json matches mindie-release-channel/1 and HTTPS-only policy.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )


class ChannelDownloadError(ChannelError):
    """Raised on download transport, size cap, or SHA-256 mismatch failures."""

    def __init__(self, message: str, *, error_code: str = "DOWNLOAD_FAILED") -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation="Retry the download or install offline via --wheelhouse-dir.",
            exit_code=ExitCode.RUNTIME_ERROR,
        )


@dataclass(frozen=True, slots=True)
class ChannelPackage:
    """Release package descriptor from `release-channel.json`."""

    wheelhouse_url: str
    wheelhouse_sha256: str
    wheelhouse_bytes: int
    sha256sums_url: str


@dataclass(frozen=True, slots=True)
class ChannelCorpora:
    """Single-corpora bundle descriptor from `release-channel.json`."""

    repo: str
    snapshot_tag: str
    bundle_url: str
    bundle_sha256: str
    bundle_bytes: int


@dataclass(frozen=True, slots=True)
class ReleaseChannel:
    """Validated `mindie-release-channel/1` manifest."""

    version: str
    revision: int
    published_at: str
    package: ChannelPackage
    corpora: ChannelCorpora
    host_compat: tuple[tuple[HostId, str], ...]
    schema: Literal["mindie-release-channel/1"] = CHANNEL_SCHEMA

    def host_compat_map(self) -> dict[HostId, str]:
        return dict(self.host_compat)


@dataclass(frozen=True, slots=True)
class VerifiedDownload:
    """Receipt of a streaming-verified artifact download."""

    url: str
    path: Path
    sha256: str
    size_bytes: int
    verified_against_sums: bool


@dataclass(frozen=True, slots=True)
class CachedChannelEntry:
    """Atomically stored release-channel payload paired with URL-bound freshness metadata."""

    channel_url: str
    url_key: str
    cached_at_epoch: float
    channel: ReleaseChannel
    raw_json: str


def _safe_err(raw: object) -> str:
    from mindie_agent.core.redact import redact_local

    text = str(raw)
    if "://" in text:
        text = re.sub(
            r"(?:https?|file)://[^\s'\"<>]+",
            lambda match: sanitize_url(match.group(0)),
            text,
            flags=re.IGNORECASE,
        )
    return redact_local(text)[0].redacted_text


def validate_channel_url(
    raw: object,
    *,
    allow_file_url: bool = False,
    allow_loopback_http: bool = False,
) -> str:
    """Enforce HTTPS-only URL policy (with optional `file://` or loopback `http://` opt-in)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ChannelValidationError("Channel URL must be a non-empty string")
    url = raw.strip()
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as exc:
        raise ChannelValidationError("Malformed channel URL") from exc
    scheme = parsed.scheme.lower()
    if scheme == "https":
        try:
            port = parsed.port
        except ValueError as exc:
            raise ChannelValidationError("Invalid HTTPS port") from exc
        if not parsed.hostname or any(char.isspace() for char in parsed.hostname):
            raise ChannelValidationError("Invalid HTTPS host")
        if port == 0:
            raise ChannelValidationError("Invalid HTTPS port")
        return url
    if allow_loopback_http and scheme == "http":
        host = (parsed.hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return url
    if allow_file_url and scheme == "file":
        if not parsed.path:
            raise ChannelValidationError(f"file:// URL missing path: {sanitize_url(url)!r}")
        return url
    raise ChannelValidationError(
        f"Forbidden URL scheme {scheme!r} in {sanitize_url(url)!r}; only https:// is allowed"
        + (" (or file:// in offline mode)" if allow_file_url else "")
    )


def _require_dict(raw: object, field: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ChannelValidationError(f"Field {field!r} must be a JSON object")
    return raw


def _validate_nonempty_str(raw: object, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ChannelValidationError(f"Field {field!r} must be a non-empty string")
    return raw.strip()


def _validate_positive_int(raw: object, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ChannelValidationError(f"Field {field!r} must be an integer >= 1, got {raw!r}")
    return raw


def _validate_download_bytes(raw: object, field: str) -> int:
    size = _validate_positive_int(raw, field)
    if size <= 1:
        raise ChannelValidationError(
            f"Field {field!r}={size} must be > 1 byte (placeholder size rejected)"
        )
    if size > MAX_DOWNLOAD_BYTES:
        raise ChannelValidationError(
            f"Field {field!r}={size} exceeds 128 MiB hard cap ({MAX_DOWNLOAD_BYTES})"
        )
    return size


def _validate_sha256(raw: object, field: str) -> str:
    text = _validate_nonempty_str(raw, field)
    if not _SHA256_RE.match(text):
        raise ChannelValidationError(f"Field {field!r} must be 64 lowercase hex chars")
    if text == _ZERO_SHA256:
        raise ChannelValidationError(
            f"Field {field!r} must not be an all-zero SHA-256 placeholder"
        )
    return text


def _validate_version(raw: object) -> str:
    from packaging.version import InvalidVersion, Version

    text = _validate_nonempty_str(raw, "version")
    try:
        Version(text)
    except InvalidVersion as exc:
        raise ChannelValidationError(f"Invalid PEP 440 version {text!r}: {exc}") from exc
    return text


def _validate_host_compat(raw: object) -> tuple[tuple[HostId, str], ...]:
    from packaging.specifiers import InvalidSpecifier

    mapping = _require_dict(raw, "host_compat")
    keys = set(mapping.keys())
    if keys != _EXPECTED_HOSTS:
        missing = sorted(_EXPECTED_HOSTS - keys)
        extra = sorted(keys - _EXPECTED_HOSTS)
        raise ChannelValidationError(
            f"host_compat must match all 8 hosts exactly (missing={missing}, extra={extra})"
        )
    items: list[tuple[HostId, str]] = []
    for host_id in ALL_HOST_IDS:
        spec = _validate_nonempty_str(mapping[host_id], f"host_compat.{host_id}")
        try:
            check_version_specifier("0.0.0", spec, forbid_exact_pin=True)
        except (ValueError, InvalidSpecifier) as exc:
            raise ChannelValidationError(f"Invalid host_compat.{host_id}={spec!r}: {exc}") from exc
        items.append((host_id, spec))
    return tuple(items)


def parse_release_channel(raw: str | bytes, *, allow_file_url: bool = False) -> ReleaseChannel:
    """Core <30L consumer validating `mindie-release-channel/1` manifest contracts."""
    try:
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw.lstrip("\ufeff")
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ChannelValidationError(f"Invalid release-channel JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != CHANNEL_SCHEMA:
        raise ChannelValidationError(f"Expected schema={CHANNEL_SCHEMA!r}")
    version = _validate_version(data.get("version"))
    revision = _validate_positive_int(data.get("revision"), "revision")
    published_at = _validate_nonempty_str(data.get("published_at"), "published_at")
    pkg_raw = _require_dict(data.get("package"), "package")
    pkg = ChannelPackage(
        wheelhouse_url=validate_channel_url(pkg_raw.get("wheelhouse_url"), allow_file_url=allow_file_url),
        wheelhouse_sha256=_validate_sha256(pkg_raw.get("wheelhouse_sha256"), "package.wheelhouse_sha256"),
        wheelhouse_bytes=_validate_download_bytes(pkg_raw.get("wheelhouse_bytes"), "package.wheelhouse_bytes"),
        sha256sums_url=validate_channel_url(pkg_raw.get("sha256sums_url"), allow_file_url=allow_file_url),
    )
    corp_raw = _require_dict(data.get("corpora"), "corpora")
    corpora = ChannelCorpora(
        repo=_validate_nonempty_str(corp_raw.get("repo"), "corpora.repo"),
        snapshot_tag=_validate_nonempty_str(corp_raw.get("snapshot_tag"), "corpora.snapshot_tag"),
        bundle_url=validate_channel_url(corp_raw.get("bundle_url"), allow_file_url=allow_file_url),
        bundle_sha256=_validate_sha256(corp_raw.get("bundle_sha256"), "corpora.bundle_sha256"),
        bundle_bytes=_validate_download_bytes(corp_raw.get("bundle_bytes"), "corpora.bundle_bytes"),
    )
    return ReleaseChannel(version, revision, published_at, pkg, corpora, _validate_host_compat(data.get("host_compat")))


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard GNU `SHA256SUMS` lines strictly (rejecting HTML interstitials & duplicates)."""
    from mindie_agent.core.net import (
        EnterpriseNetError,
        EnterpriseNetworkError,
        detect_html_interstitial,
    )

    raw_prefix = text.lstrip("\ufeff").encode("utf-8", errors="ignore")[:512]
    if detect_html_interstitial(raw_prefix):
        raise EnterpriseNetworkError(
            EnterpriseNetError(
                error_code="GITCODE_RELEASE_BLOCKED",
                exit_code=10,
                message="Received HTML interstitial instead of SHA256SUMS manifest.",
                doc_ref="docs/install/enterprise-network.md#profile-c-internal-mirror",
                next_action_for_agent="Verify proxy/SSO access or switch to an internal mirror / --airgap bundle.",
                native_escape_hint="Use --bundle-dir / --wheelhouse offline install.",
            )
        )

    try:
        return parse_checksum_manifest(text)
    except ValueError as exc:
        raise ChannelValidationError(_safe_err(exc)) from exc


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any redirect downgrading from `https://` to `http://` or `file://`."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_channel_url(newurl, allow_file_url=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _file_url_to_path(url: str) -> Path:
    parsed = urllib.parse.urlsplit(url)
    path_str = urllib.request.url2pathname(urllib.parse.unquote(parsed.path))
    if parsed.netloc and parsed.netloc not in ("localhost", ""):
        path_str = f"//{parsed.netloc}{path_str}"
    return Path(path_str)


def _open_url_stream(
    url: str,
    *,
    allow_file_url: bool,
    deadline: Deadline | None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> tuple[BinaryIO, int | None, str | None]:
    validated = validate_channel_url(
        url, allow_file_url=allow_file_url, allow_loopback_http=allow_loopback_http
    )
    safe_url = sanitize_url(validated)
    if deadline is not None and deadline.is_expired():
        raise TimeoutError(f"Download deadline expired before opening {safe_url}")

    parsed = urllib.parse.urlsplit(validated)
    if parsed.scheme.lower() == "file":
        local_path = _file_url_to_path(validated)
        try:
            st = local_path.stat()
            fh = local_path.open("rb")
            return fh, int(st.st_size), None
        except TimeoutError:
            raise
        except OSError as exc:
            raise ChannelDownloadError(f"Cannot read local file URL {safe_url}: {_safe_err(exc)}") from exc

    from mindie_agent.core.net import (
        EnterpriseNetworkError,
        assert_network_allowed,
        build_outbound_opener,
        classify_network_failure,
    )

    assert_network_allowed("channel_fetch", airgap=airgap, url=validated)
    timeout_s = 30.0 if deadline is None else max(0.1, deadline.remaining_s())
    req = urllib.request.Request(
        validated,
        headers={"User-Agent": f"mindie-agent/{_PKG_VERSION}", "Accept": "*/*"},
    )
    opener = build_outbound_opener(
        url=validated,
        ca_bundle=ca_bundle,
        https_only=not allow_loopback_http,
        allow_loopback_http=allow_loopback_http,
    )
    try:
        resp = opener.open(req, timeout=timeout_s)
    except TimeoutError:
        raise
    except EnterpriseNetworkError:
        raise
    except urllib.error.HTTPError as exc:
        body_prefix = b""
        try:
            body_prefix = exc.read(512)
        except TimeoutError:
            raise
        except OSError:
            body_prefix = b""
        ct = exc.headers.get("Content-Type") if getattr(exc, "headers", None) else None
        net_err = classify_network_failure(
            exc, stage="channel_fetch", url=validated, http_status=exc.code, content_type=ct, body_prefix=body_prefix
        )
        if net_err.error_code in ("PROXY_AUTH_REQUIRED", "GITCODE_RELEASE_BLOCKED", "CORP_CA_UNTRUSTED"):
            raise EnterpriseNetworkError(net_err) from exc
        raise ChannelDownloadError(f"HTTP {exc.code} fetching {safe_url}: {_safe_err(exc.reason)}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"Timed out opening {safe_url}") from exc
        net_err = classify_network_failure(exc, stage="channel_fetch", url=validated)
        if net_err.error_code in ("CORP_CA_UNTRUSTED", "PROXY_AUTH_REQUIRED", "CA_BUNDLE_INVALID", "INCOMPLETE_AIRGAP_BUNDLE"):
            raise EnterpriseNetworkError(net_err) from exc
        raise ChannelDownloadError(f"Network error fetching {safe_url}: {_safe_err(exc.reason)}") from exc
    except OSError as exc:
        raise ChannelDownloadError(f"Transport error fetching {safe_url}: {_safe_err(exc)}") from exc

    content_length: int | None = None
    content_type: str | None = None
    if getattr(resp, "headers", None):
        raw_len = resp.headers.get("Content-Length")
        if raw_len is not None:
            try:
                content_length = int(raw_len.strip())
            except ValueError:
                content_length = None
        content_type = resp.headers.get("Content-Type")
    return resp, content_length, content_type


def _read_stream_bounded(
    url: str,
    *,
    max_bytes: int,
    allow_file_url: bool,
    deadline: Deadline | None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> bytes:
    safe_url = sanitize_url(url)
    stream, declared_len, content_type = _open_url_stream(
        url,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    buf = io.BytesIO()
    try:
        if declared_len is not None and declared_len > max_bytes:
            raise ChannelDownloadError(
                f"Content-Length {declared_len} exceeds limit {max_bytes} for {safe_url}",
                error_code="DOWNLOAD_SIZE_LIMIT",
            )
        try:
            copy_and_hash_stream(stream, buf, max_bytes=max_bytes, deadline=deadline)
        except TimeoutError:
            raise
        except OSError as exc:
            raise ChannelDownloadError(f"Stream read failed for {safe_url}: {_safe_err(exc)}") from exc
        except ValueError as exc:
            raise ChannelDownloadError(
                f"Download exceeded {max_bytes} byte cap for {safe_url}",
                error_code="DOWNLOAD_SIZE_LIMIT",
            ) from exc
    finally:
        stream.close()
    raw = buf.getvalue()
    if urllib.parse.urlsplit(url).scheme.lower() in ("http", "https"):
        from mindie_agent.core.net import (
            EnterpriseNetError,
            EnterpriseNetworkError,
            detect_html_interstitial,
        )

        if detect_html_interstitial(raw[:512], content_type=content_type):
            raise EnterpriseNetworkError(
                EnterpriseNetError(
                    error_code="GITCODE_RELEASE_BLOCKED",
                    exit_code=10,
                    message=f"Received HTML interstitial instead of release artifact from {safe_url}",
                    doc_ref="docs/install/enterprise-network.md#profile-c-internal-mirror",
                    next_action_for_agent="Verify proxy/SSO access or switch to an internal mirror / --airgap bundle.",
                    native_escape_hint="Use --bundle-dir / --wheelhouse offline install.",
                )
            )
    return raw


def fetch_release_channel(
    channel_url: str = DEFAULT_CHANNEL_URL,
    *,
    allow_file_url: bool = False,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> tuple[ReleaseChannel, str]:
    """Fetch and validate `release-channel.json`, returning `(ReleaseChannel, raw_json_text)`."""
    eff_deadline = (
        deadline
        if deadline is not None
        else Deadline.from_timeout(DEFAULT_CHANNEL_FETCH_TIMEOUT_S, cleanup_grace_s=0.5)
    )
    raw_bytes = _read_stream_bounded(
        channel_url,
        max_bytes=MAX_CHANNEL_MANIFEST_BYTES,
        allow_file_url=allow_file_url,
        deadline=eff_deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    channel = parse_release_channel(raw_bytes, allow_file_url=allow_file_url)
    return channel, raw_bytes.decode("utf-8-sig")


def fetch_sha256sums(
    sha256sums_url: str,
    *,
    allow_file_url: bool = False,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> dict[str, str]:
    """Fetch and parse a `SHA256SUMS` manifest under HTTPS-only & size bounds."""
    raw_bytes = _read_stream_bounded(
        sha256sums_url,
        max_bytes=MAX_CHANNEL_MANIFEST_BYTES,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ChannelValidationError(f"Invalid UTF-8 in SHA256SUMS: {exc}") from exc
    return parse_sha256sums(text)


def download_verified_artifact(
    url: str,
    dest_path: Path | str,
    *,
    expected_sha256: str,
    expected_bytes: int | None = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    sha256sums: Mapping[str, str] | None = None,
    artifact_name: str | None = None,
    allow_file_url: bool = False,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> VerifiedDownload:
    """Stream-download an artifact with hard 128 MiB cap, SHA-256 verification, and atomic commit."""
    if max_bytes <= 0 or max_bytes > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"max_bytes must be within 1..{MAX_DOWNLOAD_BYTES}, got {max_bytes}")
    digest_expected = _validate_sha256(expected_sha256, "expected_sha256")
    if expected_bytes is not None and (expected_bytes <= 0 or expected_bytes > max_bytes):
        raise ChannelValidationError(
            f"Declared artifact size {expected_bytes} outside 1..{max_bytes}"
        )

    validated_url = validate_channel_url(
        url, allow_file_url=allow_file_url, allow_loopback_http=allow_loopback_http
    )
    safe_url = sanitize_url(validated_url)
    url_basename = Path(urllib.parse.unquote(urllib.parse.urlsplit(validated_url).path)).name
    lookup_name = artifact_name or url_basename

    verified_against_sums = False
    if sha256sums is not None:
        sums_digest = lookup_sha256sum(sha256sums, lookup_name)
        if sums_digest is None:
            raise ChannelValidationError(
                f"Artifact {lookup_name!r} missing from SHA256SUMS manifest"
            )
        if sums_digest != digest_expected:
            raise ChannelDownloadError(
                f"SHA256SUMS digest mismatch for {lookup_name!r}: "
                f"manifest={digest_expected} vs SHA256SUMS={sums_digest}",
                error_code="CHECKSUM_MISMATCH",
            )
        verified_against_sums = True

    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream, declared_len, content_type = _open_url_stream(
        validated_url,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    tmp_path: Path | None = None
    is_http = urllib.parse.urlsplit(validated_url).scheme.lower() in ("http", "https")

    class ArtifactStream:
        sniffed = False

        def read(self, size: int) -> bytes:
            try:
                chunk = stream.read(size)
            except TimeoutError:
                raise
            except OSError as exc:
                raise ChannelDownloadError(
                    f"Stream interrupted for {safe_url}: {_safe_err(exc)}"
                ) from exc
            if is_http and chunk and not self.sniffed:
                self.sniffed = True
                from mindie_agent.core.net import (
                    EnterpriseNetError,
                    EnterpriseNetworkError,
                    detect_html_interstitial,
                )

                if detect_html_interstitial(chunk[:512], content_type=content_type):
                    raise EnterpriseNetworkError(
                        EnterpriseNetError(
                            error_code="GITCODE_RELEASE_BLOCKED",
                            exit_code=10,
                            message=f"Received HTML interstitial downloading {lookup_name} from {safe_url}",
                            doc_ref="docs/install/enterprise-network.md#profile-c-internal-mirror",
                            next_action_for_agent="Check proxy/SSO or switch to an internal mirror / --airgap bundle.",
                            native_escape_hint="Use --bundle-dir / --wheelhouse offline install.",
                        )
                    )
            return chunk

    try:
        if declared_len is not None and declared_len > max_bytes:
            raise ChannelDownloadError(
                f"Content-Length {declared_len} exceeds 128 MiB cap ({max_bytes})",
                error_code="DOWNLOAD_SIZE_LIMIT",
            )
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".part",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            try:
                actual_sha256, total_bytes = copy_and_hash_stream(
                    ArtifactStream(), fh, max_bytes=max_bytes, deadline=deadline,
                )
            except ValueError as exc:
                raise ChannelDownloadError(
                    f"Download exceeded hard cap of {max_bytes} bytes for {safe_url}",
                    error_code="DOWNLOAD_SIZE_LIMIT",
                ) from exc
            fh.flush()

        if expected_bytes is not None and total_bytes != expected_bytes:
            raise ChannelDownloadError(
                f"Byte length mismatch for {lookup_name!r}: expected {expected_bytes}, got {total_bytes}",
                error_code="SIZE_MISMATCH",
            )
        if actual_sha256 != digest_expected:
            raise ChannelDownloadError(
                f"SHA-256 mismatch for {lookup_name!r}: expected {digest_expected}, got {actual_sha256}",
                error_code="CHECKSUM_MISMATCH",
            )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        stream.close()
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except TimeoutError:
                raise
            except OSError:
                tmp_path = None

    return VerifiedDownload(
        url=safe_url,
        path=target,
        sha256=actual_sha256,
        size_bytes=total_bytes,
        verified_against_sums=verified_against_sums,
    )


def download_channel_wheelhouse(
    channel: ReleaseChannel,
    dest_dir: Path | str,
    *,
    allow_file_url: bool = False,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> VerifiedDownload:
    """Verify `SHA256SUMS` and stream-download the channel's wheelhouse archive."""
    sums = fetch_sha256sums(
        channel.package.sha256sums_url,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    url_path = urllib.parse.unquote(urllib.parse.urlsplit(channel.package.wheelhouse_url).path)
    filename = Path(url_path).name or f"mindie-agent-{channel.version}-wheelhouse.tar.gz"
    dest_path = Path(dest_dir) / filename
    return download_verified_artifact(
        channel.package.wheelhouse_url,
        dest_path,
        expected_sha256=channel.package.wheelhouse_sha256,
        expected_bytes=channel.package.wheelhouse_bytes,
        max_bytes=MAX_DOWNLOAD_BYTES,
        sha256sums=sums,
        artifact_name=filename,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )


def download_channel_corpora(
    channel: ReleaseChannel,
    dest_dir: Path | str,
    *,
    allow_file_url: bool = False,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
    allow_loopback_http: bool = False,
) -> VerifiedDownload:
    """Verify `SHA256SUMS` and stream-download the channel's corpora archive (REQ-021)."""
    sums = fetch_sha256sums(
        channel.package.sha256sums_url,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )
    url_path = urllib.parse.unquote(urllib.parse.urlsplit(channel.corpora.bundle_url).path)
    filename = Path(url_path).name or f"mindie-corpora-{channel.version}.tar.gz"
    dest_path = Path(dest_dir) / filename
    return download_verified_artifact(
        channel.corpora.bundle_url,
        dest_path,
        expected_sha256=channel.corpora.bundle_sha256,
        expected_bytes=channel.corpora.bundle_bytes,
        max_bytes=MAX_DOWNLOAD_BYTES,
        sha256sums=sums,
        artifact_name=filename,
        allow_file_url=allow_file_url,
        deadline=deadline,
        ca_bundle=ca_bundle,
        airgap=airgap,
        allow_loopback_http=allow_loopback_http,
    )


def discover_offline_bundle(
    bundle_dir: Path | str,
    *,
    require_corpora: bool = True,
) -> dict[str, Any]:
    """Discover and SHA256SUMS-verify co-located air-gap bundle artifacts."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise PreconditionError(
            "INCOMPLETE_AIRGAP_BUNDLE",
            f"Bundle directory does not exist: {root}",
            "Pass --bundle-dir pointing to an offline MindIE-Agent release bundle directory.",
        )
    sums_path = root / "SHA256SUMS"
    sums: dict[str, str] | None = None
    if sums_path.is_file():
        sums = parse_sha256sums(sums_path.read_text(encoding="utf-8-sig"))
    elif require_corpora:
        raise PreconditionError(
            "INCOMPLETE_AIRGAP_BUNDLE",
            f"Missing SHA256SUMS in air-gap bundle directory: {root}",
            "Include SHA256SUMS alongside wheelhouse and corpora archives.",
        )

    wh_cands = sorted(root.glob("mindie-agent-*-wheelhouse*.tar.gz")) + sorted(root.glob("*wheelhouse*.zip"))
    wh_path: Path | None = wh_cands[-1] if wh_cands else (root / "wheelhouse" if (root / "wheelhouse").is_dir() else None)
    if wh_path is None and list(root.glob("mindie_agent-*.whl")):
        wh_path = root
    if wh_path is None:
        raise PreconditionError(
            "INCOMPLETE_AIRGAP_BUNDLE",
            f"No wheelhouse archive or wheels found in {root}",
            "Include mindie-agent-<ver>-wheelhouse.tar.gz in --bundle-dir.",
        )

    corp_cands = sorted(root.glob("mindie-corpora-*.tar.gz"))
    corpora_path: Path | None = corp_cands[-1] if corp_cands else None
    if require_corpora and corpora_path is None:
        raise PreconditionError(
            "INCOMPLETE_AIRGAP_BUNDLE",
            f"Missing mindie-corpora-*.tar.gz in air-gap bundle {root}",
            "Include mindie-corpora-<ver>.tar.gz or pass --skip-corpora.",
        )

    def _verify_file(p: Path) -> str:
        actual = sha256_file(p)
        if sums is not None:
            exp = lookup_sha256sum(sums, p.name)
            if exp is None:
                raise ChannelValidationError(f"Bundle artifact {p.name!r} missing from SHA256SUMS")
            if exp != actual:
                raise ChannelDownloadError(
                    f"SHA-256 mismatch for {p.name!r}: expected {exp}, got {actual}",
                    error_code="CHECKSUM_MISMATCH",
                )
        return actual

    wh_sha = _verify_file(wh_path) if wh_path.is_file() else None
    corp_sha = _verify_file(corpora_path) if (corpora_path is not None and corpora_path.is_file()) else None
    return {
        "wheelhouse": wh_path,
        "wheelhouse_sha256": wh_sha,
        "corpora": corpora_path,
        "corpora_sha256": corp_sha,
        "sha256sums": sums,
    }


def _scrub_channel_query(query: str) -> str:
    """Scrub sensitive query parameter values while keeping URL valid and benign params intact."""
    if not query:
        return ""
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
    if not any(_is_sensitive_query_key(k) for k, _ in pairs):
        return query
    scrubbed = [
        (k, "REDACTED" if _is_sensitive_query_key(k) else v)
        for k, v in pairs
    ]
    return urllib.parse.urlencode(scrubbed)


def normalize_channel_url(url: str) -> str:
    """Canonicalize a release channel URL for deterministic cache keying and secret-free persistence."""
    raw = url.strip()
    if not raw:
        return ""
    parts = urllib.parse.urlsplit(raw)
    scheme = parts.scheme.lower()
    if not scheme:
        return raw
    query = _scrub_channel_query(parts.query)
    if scheme == "file":
        return urllib.parse.urlunsplit(("file", parts.netloc.lower(), parts.path, query, ""))
    hostname = (parts.hostname or "").lower()
    safe_netloc = parts.netloc.rsplit("@", 1)[-1] if "@" in parts.netloc else parts.netloc
    try:
        port = parts.port
    except ValueError:
        return urllib.parse.urlunsplit((scheme, safe_netloc, parts.path, query, ""))
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and port != default_port:
        host_part = f"{host_part}:{port}"
    netloc = host_part if hostname else safe_netloc
    return urllib.parse.urlunsplit((scheme, netloc, parts.path, query, ""))


def channel_url_cache_key(url: str) -> str:
    """Return a deterministic 32-hex-char SHA-256 cache key for a normalized channel URL."""
    return hashlib.sha256(normalize_channel_url(url).encode("utf-8")).hexdigest()[:32]


def _channel_cache_path(cache_home: Path, channel_url: str) -> Path:
    return cache_home / "channels" / f"{channel_url_cache_key(channel_url)}.json"


def read_cached_channel_entry(
    *,
    channel_url: str | None = None,
    cache_home: Path | None = None,
    allow_file_url: bool = False,
    max_age_s: float | None = None,
    now_epoch: float | None = None,
) -> CachedChannelEntry | None:
    """Strictly read-only load a URL-keyed cached channel payload and freshness metadata."""
    eff_url = normalize_channel_url(DEFAULT_CHANNEL_URL if channel_url is None else channel_url)
    if not eff_url:
        return None
    expected_key = channel_url_cache_key(eff_url)
    base = resolve_cache_home() if cache_home is None else Path(cache_home)
    cache_path = _channel_cache_path(base, eff_url)
    try:
        if not cache_path.is_file():
            return None
        loaded = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        record_degraded("CHANNEL_CACHE_READ_FAILED", f"{cache_path}: {exc}")
        return None
    if not isinstance(loaded, dict) or loaded.get("schema") != CHANNEL_CACHE_ENTRY_SCHEMA:
        return None
    if loaded.get("url_key") != expected_key:
        return None
    stored_url = loaded.get("channel_url")
    if not isinstance(stored_url, str) or normalize_channel_url(stored_url) != eff_url:
        return None
    cached_at_raw = loaded.get("cached_at_epoch")
    if isinstance(cached_at_raw, bool) or not isinstance(cached_at_raw, (int, float)):
        return None
    cached_at = float(cached_at_raw)
    if not math.isfinite(cached_at) or cached_at < 0.0:
        return None
    if max_age_s is not None:
        now = time.time() if now_epoch is None else float(now_epoch)
        age_s = now - cached_at
        if not math.isfinite(age_s) or age_s < 0.0 or age_s >= max_age_s:
            return None
    raw_json = loaded.get("raw_json")
    if not isinstance(raw_json, str):
        return None
    try:
        channel = parse_release_channel(raw_json, allow_file_url=allow_file_url)
    except ChannelValidationError as exc:
        record_degraded("cached_channel_invalid", type(exc).__name__)
        return None
    return CachedChannelEntry(
        channel_url=eff_url,
        url_key=expected_key,
        cached_at_epoch=cached_at,
        channel=channel,
        raw_json=raw_json,
    )


def read_cached_channel(
    *,
    channel_url: str | None = None,
    cache_home: Path | None = None,
    allow_file_url: bool = False,
    max_age_s: float | None = None,
    now_epoch: float | None = None,
) -> ReleaseChannel | None:
    """Strictly read-only load a URL-keyed cached release channel if present, fresh, and valid."""
    entry = read_cached_channel_entry(
        channel_url=channel_url,
        cache_home=cache_home,
        allow_file_url=allow_file_url,
        max_age_s=max_age_s,
        now_epoch=now_epoch,
    )
    return entry.channel if entry is not None else None


def write_cached_channel(
    raw_json: str,
    *,
    channel_url: str | None = None,
    cached_at_epoch: float | None = None,
    cache_home: Path | None = None,
    allow_file_url: bool = False,
) -> Path:
    """Validate and atomically publish a URL-keyed channel payload + freshness envelope."""
    parse_release_channel(raw_json, allow_file_url=allow_file_url)
    eff_url = normalize_channel_url(DEFAULT_CHANNEL_URL if channel_url is None else channel_url)
    if not eff_url:
        raise ChannelValidationError("Cannot cache release channel for an empty channel_url")
    cached_at = time.time() if cached_at_epoch is None else float(cached_at_epoch)
    if not math.isfinite(cached_at) or cached_at < 0.0:
        raise ChannelValidationError(f"Invalid cached_at_epoch: {cached_at_epoch!r}")
    url_key = channel_url_cache_key(eff_url)
    base = resolve_cache_home() if cache_home is None else Path(cache_home)
    target = _channel_cache_path(base, eff_url)
    normalized_raw = raw_json if raw_json.endswith("\n") else raw_json + "\n"
    envelope = {
        "schema": CHANNEL_CACHE_ENTRY_SCHEMA,
        "channel_url": eff_url,
        "url_key": url_key,
        "cached_at_epoch": cached_at,
        "raw_json": normalized_raw,
    }
    atomic_write_text(target, json.dumps(envelope, indent=2) + "\n")
    return target


def resolve_channel_url(
    cli_channel_url: str | None = None,
    *,
    config_home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve effective release channel URL (`--channel-url` > `MINDIE_CHANNEL_URL` > saved config > default)."""
    if cli_channel_url is not None and cli_channel_url.strip():
        return cli_channel_url.strip()
    env_map = os.environ if env is None else env
    env_url = env_map.get("MINDIE_CHANNEL_URL", "").strip()
    if env_url:
        return env_url
    saved = read_configured_channel_url(config_home=config_home)
    return DEFAULT_CHANNEL_URL if saved is None else saved


def read_configured_channel_url(*, config_home: Path | None = None) -> str | None:
    """Read the optional saved release source, preserving damaged configuration as an error."""
    cfg_dir = resolve_config_home() if config_home is None else Path(config_home)
    cfg_path = cfg_dir / "config.json"
    try:
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            if cfg_path.is_symlink():
                raise
            return None
        if not isinstance(loaded, dict):
            raise ValueError("expected a JSON object")
        if "channel_url" not in loaded:
            return None
        # Fetch applies the caller's file-URL policy independently.
        return validate_channel_url(loaded["channel_url"], allow_file_url=True)
    except TimeoutError:
        raise
    except (OSError, ValueError, ChannelValidationError) as exc:
        raise ChannelError(
            f"Invalid saved channel configuration at {cfg_path}: {exc}",
            error_code="CHANNEL_CONFIG_INVALID",
            remediation="Correct or remove channel_url in config.json.",
            exit_code=ExitCode.PRECONDITION_DENIED,
        ) from exc



def discover_sibling_corpora(wheelhouse_dir: Path | str) -> tuple[Path | None, str | None]:
    """Auto-discover sibling `mindie-corpora-*.tar.gz` next to a wheelhouse dir/archive & check SHA256SUMS."""
    src_abs = Path(wheelhouse_dir).expanduser().resolve()
    search_dirs: list[Path] = [src_abs, src_abs.parent] if src_abs.is_dir() else [src_abs.parent]
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        cands = sorted(sdir.glob("mindie-corpora-*.tar.gz"))
        if not cands:
            continue
        chosen = cands[-1]
        sums_path = sdir / "SHA256SUMS"
        expected_sha: str | None = None
        if sums_path.is_file():
            sums = parse_sha256sums(sums_path.read_text(encoding="utf-8-sig"))
            expected_sha = lookup_sha256sum(sums, chosen.name)
            if expected_sha is None:
                raise ChannelDownloadError(
                    f"Sibling corpora {chosen.name!r} is missing from {sums_path}",
                    error_code="CHECKSUM_MISMATCH",
                )
        return chosen, expected_sha
    return None, None
