# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local secret redaction and fail-closed outbound scanning."""

# The local scanner combines cross-chunk PEM handling, PII, cloud secrets, and
# CJK password rules. It runs in memory using the stdlib and targets <5 ms on
# 16 KiB of text. RFC 5737 documentation ranges and loopback are exempt from
# private-IP rules.
#
# Outbound redaction also requires Gitleaks >= 8.30.1. A missing scanner,
# timeout, error, or finding blocks publication with an explicit reason.
# Version and detection calls use the shared process deadline, and temporary
# staging directories are cleaned up on exit.

from __future__ import annotations

import json
import os
import re
import sys
import time
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError

__all__ = [
    "RedactionFinding",
    "RedactionResult",
    "PemStreamState",
    "redact_local",
    "redact_text_local",
    "redact_optional_text",
    "redact_json_value",
    "has_redaction_findings",
    "redact_env_assignment",
    "is_ip_literal",
    "is_home_prefix_path",
    "redact_absolute_paths",
    "redact_outbound",
    "resolve_gitleaks",
    "scan_source_files",
]

_MIN_GITLEAKS_VERSION = (8, 30, 1)
_PEM_TAIL_MAX = 128
_STREAM_CARRY_MAX = 4096
_STREAM_CHUNK_CHARS = 65536
_PYTHON_SOURCE_MAX_BYTES = 8 * 1024 * 1024
_REDACT_MARKER = "[REDACTED:"
_PASSWORD_MASK_RE = re.compile(r"\[REDACTED:[A-Z0-9_]+\]")
_GITLEAKS_ALLOW = "gitleaks:allow"
_PASSWORD_ASCII_KEYWORDS: tuple[str, ...] = (
    "passphrase",
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
)
_PASSWORD_CJK_KEYWORDS: tuple[str, ...] = (
    "密码",
    "口令",
    "密钥",
    "秘钥",
)
_PASSWORD_NEEDLES: tuple[str, ...] = _PASSWORD_ASCII_KEYWORDS + _PASSWORD_CJK_KEYWORDS


@dataclass(frozen=True, slots=True)
class RedactionFinding:
    """Single structured redaction match location and rule attribution."""

    rule_id: str
    source: Literal["r2", "r4", "password", "cloud", "pem", "gitleaks"]
    category: str
    line: int
    col: int
    length: int
    replacement: str
    path: str | None = None


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Immutable redaction output with Fail-Closed blocking metadata."""

    redacted_text: str
    findings: tuple[RedactionFinding, ...]
    blocked: bool
    block_reason: str | None
    scanner_layer: Literal["local", "outbound_dual"]
    elapsed_ms: float
    gitleaks_version: str | None = None


@dataclass(frozen=True, slots=True)
class PemStreamState:
    """Immutable cross-chunk multi-line PEM & secret boundary stream state machine."""

    in_pem_block: bool = False
    pem_label: str | None = None
    carry_tail: str = ""
    at_line_start: bool = True
    stream_buffering: bool = True


class _LazyPattern:
    """Compile a regex pattern on first use so cold CLI error paths avoid upfront re.compile."""

    __slots__ = ("_pattern", "_flags", "_compiled")

    def __init__(self, pattern: str, flags: int = 0) -> None:
        self._pattern = pattern
        self._flags = flags
        self._compiled: re.Pattern[str] | None = None

    def _get(self) -> re.Pattern[str]:
        compiled = self._compiled
        if compiled is None:
            compiled = re.compile(self._pattern, self._flags)
            self._compiled = compiled
        return compiled

    def sub(self, repl: str | Callable[[re.Match[str]], str], string: str, count: int = 0) -> str:
        return self._get().sub(repl, string, count=count)

    def search(self, string: str, pos: int = 0, endpos: int = sys.maxsize) -> re.Match[str] | None:
        return self._get().search(string, pos, endpos)

    def match(self, string: str, pos: int = 0, endpos: int = sys.maxsize) -> re.Match[str] | None:
        return self._get().match(string, pos, endpos)

    def fullmatch(self, string: str, pos: int = 0, endpos: int = sys.maxsize) -> re.Match[str] | None:
        return self._get().fullmatch(string, pos, endpos)

    def finditer(self, string: str, pos: int = 0, endpos: int = sys.maxsize) -> Iterable[re.Match[str]]:
        return self._get().finditer(string, pos, endpos)


def _notify_degraded(code: str, detail: str) -> None:
    from mindie_agent.core.platform import _notify_degraded as _platform_notify_degraded

    _platform_notify_degraded(code, detail)


@dataclass(frozen=True, slots=True)
class _RegexRule:
    rule_id: str
    source: Literal["r2", "r4", "password", "cloud"]
    category: str
    pattern: _LazyPattern
    replacement: str
    needles: tuple[str, ...]
    prefix_group: int | None = None
    suffix_group: int | None = None
    value_group: int = 0
    validator: Callable[[str, re.Match[str]], bool] | None = None
    extra_needles: tuple[str, ...] = ()
    line_anchored: bool = False


_PEM_BEGIN_RE = re.compile(
    r"-----BEGIN ([A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*)-----"
)
_PEM_END_RE = re.compile(
    r"-----END ([A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*)-----"
)
_PEM_BEGIN_PARTIAL_RE = re.compile(
    r"(?:"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*-{1,4}"
    r"|-----BEGIN [A-Z0-9 ]*"
    r"|-----B(?:E(?:G(?:I(?:N)?)?)?)?"
    r"|-{1,5}"
    r")$"
)
_PEM_END_PARTIAL_RE = re.compile(
    r"(?:"
    r"-----END [A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*-{1,4}"
    r"|-----END [A-Z0-9 ]*"
    r"|-----E(?:N(?:D)?)?"
    r"|-{1,5}"
    r")$"
)
_LINE_ANCHORED_FULL_RE = re.compile(
    r"^[ \t]*(?:(?:set-)?cookie\b|proxy(?:jump|command)\b|machine\b)",
    re.IGNORECASE | re.ASCII,
)
_LINE_ANCHORED_KV_PENDING_RE = re.compile(
    r"^[ \t]*(?:hostname|identityfile)(?:[ \t]+\S*)?$",
    re.IGNORECASE | re.ASCII,
)
_CURL_START_RE = re.compile(r"\bcurl\b", re.IGNORECASE | re.ASCII)
_DQ = r'(?:\\[^\r\n]|[^"\\\r\n])'
_DQ_RUN = r'[^"\\\r\n]+(?:\\[^\r\n][^"\\\r\n]*)*'
_SQ_RUN = r"[^'\\\r\n]+(?:(?:''|\\[^\r\n])[^'\\\r\n]*)*"
_PDQ = rf'"{_DQ}*(?:\\|"[^\s"]*)?'
_STREAM_PENDING_KV_KEY = (
    r"(?:"
    r"x-(?:api|auth|access|session)-?(?:key|token)"
    r"|(?:github|gitlab|gitcode|hf|hugging_face(?:_hub)?|openai|anthropic|vllm|"
    r"mindie|ascend|api|auth|access|refresh|session|client|private|signing|webhook|"
    r"npm|pypi|docker|registry|database|db|redis|smtp)_"
    r"(?:token|secret|key|api_key|password|passwd|credential)"
    r"|aws_secret_access_key|aws_secret_key|aws_session_token"
    r"|(?:hw(?:cloud)?|huaweicloud|obs|iam)[_-]?(?:ak|sk|access[_-]?key(?:[_-]?id)?|secret[_-]?(?:access[_-]?)?key)"
    r"|(?:aliyun|alibaba|oss|ram)[_-]?(?:access[_-]?key[_-]?)?secret"
    r"|author|owner|assignee|creator|reviewer|user|uid|employee|emp_?id|staff|工号|员工号|员工"
    r"|pod_ip|server_id|host_ip|master_addr|hccl_if_ip|rank_ip"
    r"|device_?sn|board_?sn|chip_?sn|serial_?number"
    r"|phone|tel|mobile|手机|电话|联系方式"
    r"|password|passwd|pwd|passphrase|secret|token|密码|口令|密钥|秘钥"
    r")"
)
_STREAM_PENDING_TAIL_RE = _LazyPattern(
    r"(?:"
    r"""\bauthorization["']?[ \t]*(?::[ \t]*(?:["']?[ \t]*(?:(?:bearer|basic)[ \t]+\S*|\S*))?)?"""
    r"""|\b(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-nistp(?:256|384|521))[ \t]+(?:\S+(?:[ \t]+\S*)?)?"""
    r"""|\bsshpass[ \t]+(?:-p[ \t]+["']?\S*|\S*)"""
    rf"""|"(?:(?:set-)?cookie|private_key_id|private_key|client_secret)"[ \t]*(?::[ \t]*(?:{_PDQ})?)?"""
    rf"""|{_STREAM_PENDING_KV_KEY}["']?[ \t]*(?:(?:[:=：]|是|为)[ \t]*"""
    rf"""(?:[fbr]{{0,2}}{_PDQ}|[fbr]{{0,2}}'(?:''|\\[^\r\n]|[^'\\\r\n])*(?:\\|'[^\s']*)?|\+?86[- ]\S*|\S*))?"""
    r"""|passphrase["']?[ \t]*[:=：][ \t]*[^,;，；\r\n]*"""
    r"""|(?:password|passwd|pwd|secret|token|密码|口令|密钥|秘钥)[ \t]*:[ \t]*\S+[ \t]+\S*"""
    r"""|(?:^|[ \t(\[=:,])(?:v|ver|version|release|cann|torch|python|gcc|cuda|driver)[ \t]*[-:=]?[ \t]*\S*"""
    r")$",
    re.IGNORECASE,
)
_VERSION_PREFIX_RE = re.compile(
    r"""(?:^|[\s({\[=:,])["']?(?:v|ver|version|release|cann|torch|python|gcc|cuda|driver)["']?\s*[-:=]?\s*["']?$""",
    re.IGNORECASE | re.ASCII,
)
_VERSION_SUFFIX_RE = re.compile(r"^(?:[-.](?:alpha|beta|rc|dev|post|a|b)\d*|\+)", re.IGNORECASE | re.ASCII)
_VERSION_WORD_TAILS = frozenset("vrnehcaVRNEHCA")
_NON_LF_LINEBREAKS = ("\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_EMP_CTX_PREFIX_RE = re.compile(
    r"(?i)(?:\b(?:author|owner|assignee|creator|reviewer|user|uid|employee|emp_?id|staff)\s*[:=]\s*"
    r"|(?:工号|员工号|员工)\s*[:=：]\s*)$"
)
_MAC_BOUNDARY_CHARS = frozenset("0123456789abcdefABCDEF:-")
_UNICODE_WORD_CHAR_RE = re.compile(r"\w")


def _validate_word_start(text: str, match: re.Match[str]) -> bool:
    start = match.start()
    if start == 0:
        return True
    prev = text[start - 1]
    if prev.isascii():
        return prev != "_" and not prev.isalnum()
    return _UNICODE_WORD_CHAR_RE.match(prev) is None


def _is_whitelisted_ip(ip_str: str) -> bool:
    cleaned = ip_str.strip().strip("[]")
    if cleaned in ("::1", "localhost", "0.0.0.0"):
        return True
    if cleaned.startswith(("127.", "0.", "192.0.2.", "198.51.100.", "203.0.113.")):
        return True
    if "." in cleaned:
        return False
    import ipaddress

    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_unspecified


# A final period or ellipsis is punctuation. A dotted word or digit continues the token.
IPV4_TOKEN_END = r"(?!\w|\.+\w)"
_IPV4_TOKEN_END_RE = re.compile(IPV4_TOKEN_END)


def _has_any_needle(text_lower: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text_lower for needle in needles)


def _validate_private_ip(text: str, match: re.Match[str]) -> bool:
    start = match.start()
    if start > 0:
        prev = text[start - 1]
        if prev == "." or prev == "_" or prev.isalnum():
            return False
    end = match.end()
    text_len = len(text)
    if end < text_len:
        nxt = text[end]
        if nxt.isalnum() or nxt == "_":
            return False
        if nxt == "." and _IPV4_TOKEN_END_RE.match(text, end) is None:
            return False
    if start > 0:
        scan = start - 1
        while scan >= 0 and text[scan] in " \t\r\n-:= '\"":
            scan -= 1
        if scan >= 0 and text[scan] in _VERSION_WORD_TAILS:
            ctx_before = text[max(0, start - 20) : start]
            if _VERSION_PREFIX_RE.search(ctx_before):
                return False
    if end < text_len and text[end] in "-.+":
        return not _VERSION_SUFFIX_RE.match(text[end : end + 16])
    return True


def _validate_mac_address(text: str, match: re.Match[str]) -> bool:
    start = match.start()
    if start > 0 and text[start - 1] in _MAC_BOUNDARY_CHARS:
        return False
    end = match.end()
    return not (end < len(text) and text[end] in _MAC_BOUNDARY_CHARS)


def _validate_employee_id_ctx(text: str, match: re.Match[str]) -> bool:
    start = match.start()
    ctx_before = text[max(0, start - 32) : start]
    return _EMP_CTX_PREFIX_RE.search(ctx_before) is not None


def _validate_host_or_ip_group2(text: str, match: re.Match[str]) -> bool:
    _ = text
    candidate = cast(str, match.group(2)).strip().strip("\"'")
    if not candidate or _REDACT_MARKER in candidate:
        return False
    return not _is_whitelisted_ip(candidate)


def _validate_ssh_hostname_g2(text: str, match: re.Match[str]) -> bool:
    _ = text
    candidate = cast(str, match.group(2)).strip().strip("\"'")
    if not candidate or _REDACT_MARKER in candidate:
        return False
    if candidate in ("=", "==", ":=", "!=") or not any(ch.isalnum() for ch in candidate):
        return False
    return not _is_whitelisted_ip(candidate)


def _validate_ipv6_ula(text: str, match: re.Match[str]) -> bool:
    _ = text
    candidate = match.group(0)
    if "::" not in candidate and candidate.count(":") < 2:
        return False
    import ipaddress

    try:
        addr = ipaddress.IPv6Address(candidate)
    except ValueError as exc:
        _notify_degraded("ipv6_candidate_invalid", type(exc).__name__)
        return False
    return addr.is_private or addr.is_link_local


def _validate_not_redacted_g2(text: str, match: re.Match[str]) -> bool:
    _ = text
    return _REDACT_MARKER not in cast(str, match.group(2))


def _validate_user_path_g2(text: str, match: re.Match[str]) -> bool:
    user = cast(str, match.group(2))
    if _REDACT_MARKER in user:
        return False
    first = user[0]
    # A negated regex character class matching a path component is syntax.
    if first == "[" and user == "[^" and text[match.end(2):].startswith(r"/\s"):
        return False
    if first not in "<{%$":
        return True
    return not (
        (first == "<" and user.endswith(">"))
        or (first == "{" and user.endswith("}"))
        or (user.startswith("${") and user.endswith("}"))
        or (first == "%" and user.endswith("%"))
        or first == "$"
    )


_SECRET_FILEPATH_VALUE_RE = re.compile(
    r"^(?!/(?:Users|home)/)[A-Za-z0-9_./-]+/[A-Za-z0-9_.-]+\.(?:txt|pem|key|crt|cer|cfg|conf|json|ya?ml|ks|p12|jks|pwd|sec)$",
    re.IGNORECASE | re.ASCII,
)


def _validate_not_redacted_g3(text: str, match: re.Match[str]) -> bool:
    _ = text
    return _REDACT_MARKER not in match.group(3)


def _validate_env_secret_g3(text: str, match: re.Match[str]) -> bool:
    _ = text
    quote = cast(str, match.group(2))
    val = match.group(3)
    if _REDACT_MARKER in val:
        return False
    return bool(quote or ("(" not in val and ")" not in val and "[" not in val))


_DOC_CONTAINER_SUFFIXES: tuple[str, ...] = ("-wiki", "_wiki", "-docs", "_docs")
_BENIGN_TOKEN_PREFIXES: tuple[str, ...] = (
    "pad_",
    "eos_",
    "bos_",
    "unk_",
    "cls_",
    "sep_",
    "mask_",
    "special_",
    "stop_",
    "max_",
    "num_",
    "input_",
    "output_",
    "next_",
    "prompt_",
    "decode_",
    "prefill_",
    "cancel_",
    "fence_",
    "lease_",
    "job_",
    "reset_",
    "start_",
    "pid_",
)
_BENIGN_UNQUOTED_VALUES: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "true",
        "false",
        "?",
        "0",
        "1",
        "int",
        "str",
        "bool",
        "float",
        "bytes",
        "object",
        "any",
        "cancellationtoken",
        "optional",
        "literal",
        "dict",
        "list",
        "tuple",
        "set",
    }
)
_PY_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PY_ATTR_EXPR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_PY_TOKEN_SENTINEL_RE = re.compile(r"__(?:[A-Z]+(?:_[A-Z]+)*|[a-z]+(?:_[a-z]+)*)__")
_PY_TOKEN_TAG_RE = re.compile(r"[a-z]{1,12}(?:_[a-z]{1,12})*[0-9]{0,3}")
_PY_TOKEN_CREDENTIAL_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(?:api|auth(?:entication|orization)?|access|bearer|credential[s]?|"
    r"key|jwt|oauth|pass(?:word|wd|phrase)?|pwd|private|refresh|secret|session|client|signing|webhook)(?![a-z0-9])"
)
_PY_TOKEN_PROVIDER_RE = re.compile(r"(?i)^(?:sk-|gh[pousr]_|github_pat_|hf_|akia|npm_)")
_PY_TOKEN_BUILDER_RE = re.compile(
    r"""\+[ \t]*(?:[A-Za-z_]\w*|(["'])[a-z]{1,12}\1|(["'])[-_./: ]{1,3}\2\.join\(.*\))"""
    r"[ \t]*(?:#[^\r\n]*)?\s*"
)
_PY_TITLE_RE = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)*")
_EMBEDDED_TOKEN_SENTINEL_RE = re.compile(
    r"""\s*const[ \t]+([A-Za-z_]\w*_(?i:token))[ \t]*=[ \t]*(["'])[A-Za-z_]+\2;\s*"""
)


def _validate_internal_container(text: str, match: re.Match[str]) -> bool:
    matched = match.group(0).lower()
    if matched.endswith(_DOC_CONTAINER_SUFFIXES):
        return False
    start = match.start()
    ctx_before = text[max(0, start - 64) : start].lower()
    # Ignore scratch paths under /tmp/ (e.g. /tmp/mindie-npu-test-stage1-.../op.py)
    tmp_idx = ctx_before.rfind("/tmp/")
    if tmp_idx != -1:
        between = ctx_before[tmp_idx + 5 :]
        if not any(ch in between for ch in (" ", "\t", "\n", "\r", '"', "'")):
            return False
    return True


# --- R2 (21 rules) ---
_R2_RULES: tuple[_RegexRule, ...] = (
    _RegexRule(
        "r2_auth_bearer",
        "r2",
        "auth_header",
        _LazyPattern(r"""(?i)(Authorization["']?\s*:\s*["']?Bearer\s+)([A-Za-z0-9._~+/=-]{8,})"""),
        "[REDACTED:BEARER_TOKEN]",
        ("bearer",),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_auth_basic",
        "r2",
        "auth_header",
        _LazyPattern(r"""(?i)(Authorization["']?\s*:\s*["']?Basic\s+)([A-Za-z0-9+/=]{8,})"""),
        "[REDACTED:BASIC_AUTH]",
        ("basic",),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_github_pat",
        "r2",
        "vcs_token",
        _LazyPattern(r"gh[pousr]_[A-Za-z0-9]{20,}\b"),
        "[REDACTED:GITHUB_TOKEN]",
        ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_github_fine_pat",
        "r2",
        "vcs_token",
        _LazyPattern(r"github_pat_[A-Za-z0-9_]{22,}\b"),
        "[REDACTED:GITHUB_PAT]",
        ("github_pat_",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_gitlab_pat",
        "r2",
        "vcs_token",
        _LazyPattern(r"glpat-[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED:GITLAB_PAT]",
        ("glpat-",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_gitcode_token",
        "r2",
        "vcs_token",
        _LazyPattern(r"\b(?:gitcode_pat_|gcpat_)[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED:GITCODE_TOKEN]",
        ("gitcode_pat_", "gcpat_"),
    ),
    _RegexRule(
        "r2_jwt_token",
        "r2",
        "jwt",
        _LazyPattern(
            r"(?:(?<![A-Za-z0-9_-])|(?<=\\[nrt]))"
            r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        ),
        "[REDACTED:JWT]",
        ("eyj",),
    ),
    _RegexRule(
        "r2_basic_auth_url",
        "r2",
        "url_credential",
        _LazyPattern(r"\b((?:https?|ftp|ssh|socks5h?)://)([^\s:@/]{1,64}:[^\s@/]{1,128})(@)"),
        "[REDACTED:URL_CREDS]",
        ("://",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_cookie_header",
        "r2",
        "cookie",
        _LazyPattern(r"(?im)^((?:Set-)?Cookie\s*:\s*)([^\r\n]+)$"),
        "[REDACTED:COOKIE]",
        ("cookie",),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
        line_anchored=True,
    ),
    _RegexRule(
        "r2_cookie_json",
        "r2",
        "cookie",
        _LazyPattern(rf'(?i)("(?:Set-)?Cookie"\s*:\s*")({_DQ_RUN})(")'),
        "[REDACTED:COOKIE]",
        ("cookie",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_x_api_key_header",
        "r2",
        "api_key",
        _LazyPattern(
            r"""(?i)\b(X-(?:API|Auth|Access|Session)-?(?:Key|Token)["']?\s*[:=]\s*["']?)([A-Za-z0-9._~+/=-]{8,})(["']?)"""
        ),
        "[REDACTED:API_KEY]",
        ("x-api", "x-auth", "x-access", "x-session"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_ssh_public_key",
        "r2",
        "ssh_key",
        _LazyPattern(r"\b(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-nistp(?:256|384|521))\s+[A-Za-z0-9+/=]{24,}(?:\s+\S+)?"),
        "[REDACTED:SSH_KEY]",
        ("ssh-rsa", "ssh-ed25519", "ssh-dss", "ecdsa-sha2-"),
    ),
    _RegexRule(
        "r2_env_secret_assign",
        "r2",
        "env_credential",
        _LazyPattern(
            r"""(?i)\b((?:GITHUB|GITLAB|GITCODE|HF|HUGGING_FACE(?:_HUB)?|OPENAI|ANTHROPIC|VLLM|"""
            r"""MINDIE|ASCEND|API|AUTH|ACCESS|REFRESH|SESSION|CLIENT|PRIVATE|SIGNING|WEBHOOK|"""
            r"""NPM|PYPI|DOCKER|REGISTRY|DATABASE|DB|REDIS|SMTP)_"""
            r"""(?:TOKEN|SECRET|KEY|API_KEY|PASSWORD|PASSWD|CREDENTIAL)["']?\s*[:=]\s*(["'])?)"""
            r"""((?(2)(?:\\[^\r\n]|(?!\2)[^\\\r\n]){6,}|[^\s"'`,;]{6,}))((?(2)\2))"""
        ),
        "[REDACTED:ENV_SECRET]",
        ("_token", "_secret", "_key", "_password", "_passwd", "_credential"),
        prefix_group=1,
        suffix_group=4,
        value_group=3,
        validator=_validate_env_secret_g3,
    ),
    _RegexRule(
        "r2_hf_token",
        "r2",
        "api_token",
        _LazyPattern(r"hf_[A-Za-z0-9]{20,}\b"),
        "[REDACTED:HF_TOKEN]",
        ("hf_",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_pypi_token",
        "r2",
        "api_token",
        _LazyPattern(r"pypi-[A-Za-z0-9_-]{32,}\b"),
        "[REDACTED:PYPI_TOKEN]",
        ("pypi-",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_npm_token",
        "r2",
        "api_token",
        _LazyPattern(r"npm_[A-Za-z0-9]{20,}\b"),
        "[REDACTED:NPM_TOKEN]",
        ("npm_",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_slack_token",
        "r2",
        "api_token",
        _LazyPattern(r"xox[baprs]-[0-9A-Za-z-]{16,}\b"),
        "[REDACTED:SLACK_TOKEN]",
        ("xox",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_openai_key",
        "r2",
        "api_key",
        _LazyPattern(r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
        "[REDACTED:API_KEY]",
        ("sk-",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r2_db_conn_uri",
        "r2",
        "db_credential",
        _LazyPattern(
            r"\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)://)"
            r"([^\s:@/]+:[^\s@/]+)(@)"
        ),
        "[REDACTED:DB_CREDS]",
        ("://",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_sshpass_flag",
        "r2",
        "ssh_credential",
        _LazyPattern(r"(?i)(sshpass\s+-p\s+[\"']?)([^\s\"']+)([\"']?)"),
        "[REDACTED:SSH_PASSWORD]",
        ("sshpass",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_curl_user_flag",
        "r2",
        "cli_credential",
        _LazyPattern(r"(?i)(curl\b[^\r\n]*?(?:-u|--user)\s+[\"']?)([^\s:\"'`]+:[^\s\"'`]+)([\"']?)"),
        "[REDACTED:CURL_CREDS]",
        ("curl",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r2_netrc_entry",
        "r2",
        "netrc_credential",
        _LazyPattern(r"(?im)^(\s*machine\s+\S+\s+login\s+\S+\s+password\s+)(\S+)"),
        "[REDACTED:NETRC_PASSWORD]",
        ("machine",),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
        line_anchored=True,
    ),
)

# --- Cloud Secrets (9 rules) ---
_CLOUD_RULES: tuple[_RegexRule, ...] = (
    _RegexRule(
        "cloud_aws_access_key",
        "cloud",
        "aws_key",
        _LazyPattern(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
        "[REDACTED:AWS_ACCESS_KEY]",
        ("akia", "asia", "abia", "acca"),
    ),
    _RegexRule(
        "cloud_aws_secret_key",
        "cloud",
        "aws_secret",
        _LazyPattern(
            r"""(?i)\b((?:aws_secret_access_key|aws_secret_key|aws_session_token)["']?\s*[:=]\s*["']?)"""
            r"""([A-Za-z0-9/+=]{32,})(["']?)"""
        ),
        "[REDACTED:AWS_SECRET]",
        ("aws_secret", "aws_session_token"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "cloud_huawei_ak_prefix",
        "cloud",
        "huawei_ak",
        _LazyPattern(r"HPUA[A-Z0-9]{16}\b"),
        "[REDACTED:HUAWEI_AK]",
        ("hpua",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "cloud_huawei_ak",
        "cloud",
        "huawei_ak",
        _LazyPattern(
            r"""(?ia)\b((?:hw(?:cloud)?|huaweicloud|obs|iam)[_-]?(?:ak|access[_-]?key(?:[_-]?id)?)["']?\s*[:=]\s*["']?)"""
            r"""([A-Z0-9]{16,32})(["']?)"""
        ),
        "[REDACTED:HUAWEI_AK]",
        ("hw", "huawei", "obs", "iam"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
        extra_needles=("ak", "access"),
    ),
    _RegexRule(
        "cloud_huawei_sk",
        "cloud",
        "huawei_sk",
        _LazyPattern(
            r"""(?ia)\b((?:hw(?:cloud)?|huaweicloud|obs|iam)[_-]?(?:sk|secret[_-]?(?:access[_-]?)?key)["']?\s*[:=]\s*["']?)"""
            r"""([A-Za-z0-9+/=_-]{32,64})(["']?)"""
        ),
        "[REDACTED:HUAWEI_SK]",
        ("hw", "huawei", "obs", "iam"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
        extra_needles=("sk", "secret"),
    ),
    _RegexRule(
        "cloud_aliyun_ak",
        "cloud",
        "aliyun_ak",
        _LazyPattern(r"\bLTAI[A-Za-z0-9]{12,26}\b", re.ASCII),
        "[REDACTED:ALIYUN_AK]",
        ("ltai",),
    ),
    _RegexRule(
        "cloud_aliyun_sk",
        "cloud",
        "aliyun_sk",
        _LazyPattern(
            r"""(?ia)\b((?:aliyun|alibaba|oss|ram)[_-]?(?:access[_-]?key[_-]?)?secret["']?\s*[:=]\s*["']?)"""
            r"""([A-Za-z0-9]{24,48})(["']?)"""
        ),
        "[REDACTED:ALIYUN_SK]",
        ("secret",),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
        extra_needles=("aliyun", "alibaba", "oss", "ram"),
    ),
    _RegexRule(
        "cloud_gcp_sa_field",
        "cloud",
        "gcp_secret",
        _LazyPattern(rf'(?i)("(?:private_key_id|private_key|client_secret)"\s*:\s*")({_DQ}{{16,}})(")'),
        "[REDACTED:GCP_SECRET]",
        ("private_key_id", "private_key", "client_secret"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "cloud_gcp_api_key",
        "cloud",
        "gcp_api_key",
        _LazyPattern(r"AIza[0-9A-Za-z_-]{35}\b"),
        "[REDACTED:GCP_API_KEY]",
        ("aiza",),
        validator=_validate_word_start,
    ),
)

# --- r4 (27 Ascend & enterprise PII / intranet rules) ---
_CONTAINER_ROLES = ("dev", "prod", "test", "ci", "train", "infer", "node", "pod")
_R4_RULES: tuple[_RegexRule, ...] = (
    _RegexRule(
        "r4_corp_email",
        "r4",
        "corp_email",
        _LazyPattern(
            r"\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)*"
            r"(?:huawei\.com|hisilicon\.com|hicloud\.com|corp\.internal|intra\.net)\b",
            re.IGNORECASE | re.ASCII,
        ),
        "[REDACTED:CORP_EMAIL]",
        ("@",),
        extra_needles=("huawei.com", "hisilicon.com", "hicloud.com", "corp." "internal", "intra.net"),
    ),
    _RegexRule(
        "r4_ssh_user_host",
        "r4",
        "ssh_target",
        _LazyPattern(
            r"(\\[nrt]|\b)([a-z][a-z0-9._-]{1,31}@(?:(?:10(?:\.\d{1,3}){3}|(?:172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3})|remote_\d+))(?!\w|\.\w)",
            re.IGNORECASE | re.ASCII,
        ),
        "[REDACTED:SSH_TARGET]",
        ("@",),
        prefix_group=1,
        value_group=2,
        extra_needles=("@10.", "@172.", "@192.168.", "@remote_"),
    ),
    _RegexRule(
        "r4_remote_alias",
        "r4",
        "host_alias",
        _LazyPattern(r"\bremote_\d+\b", re.ASCII),
        "[REDACTED:HOST_ALIAS]",
        ("remote_",),
    ),
    _RegexRule(
        "r4_dts_ticket",
        "r4",
        "dts_ticket",
        _LazyPattern(r"\bDTS\d{12,}\b", re.ASCII),
        "[REDACTED:DTS_ID]",
        ("dts",),
    ),
    _RegexRule(
        "r4_employee_id_ctx",
        "r4",
        "employee_id",
        _LazyPattern(r"\b([a-zA-Z]\d{8})\b", re.ASCII),
        "[REDACTED:EMPLOYEE_ID]",
        ("author", "owner", "assignee", "creator", "reviewer", "user", "uid", "emp", "staff", "工号", "员工"),
        value_group=1,
        validator=_validate_employee_id_ctx,
    ),
    _RegexRule(
        "r4_macos_user_path",
        "r4",
        "user_path",
        # Keep the literal prefix searchable and exclude the same Windows drive paths.
        _LazyPattern(r"""(/Users/)(?<![A-Za-z]:/Users/)(?!\[REDACTED:)([^/\\\s"'`:;,)\]}]+)(?=/|$|[\s"'`:;,)\]}])"""),
        "[REDACTED:USER]",
        ("/users/",),
        prefix_group=1,
        value_group=2,
        validator=_validate_user_path_g2,
    ),
    _RegexRule(
        "r4_linux_home_path",
        "r4",
        "user_path",
        _LazyPattern(r"""(/home/)(?!\[REDACTED:)([^/\\\s"'`:;,)\]}]+)(?=/|$|[\s"'`:;,)\]}])"""),
        "[REDACTED:USER]",
        ("/home/",),
        prefix_group=1,
        value_group=2,
        validator=_validate_user_path_g2,
    ),
    _RegexRule(
        "r4_win_user_path",
        "r4",
        "user_path",
        _LazyPattern(
            r"""(?ia)([A-Z]:\\{1,2}Users\\{1,2})(?!\[REDACTED:)([^\\\s"'`:;,)\]}]+)(?=\\|$|[\s"'`:;,)\]}])"""
        ),
        "[REDACTED:USER]",
        ("\\users\\",),
        prefix_group=1,
        value_group=2,
        validator=_validate_user_path_g2,
    ),
    _RegexRule(
        "r4_win_user_path_fwd",
        "r4",
        "user_path",
        _LazyPattern(r"""(?ia)([A-Z]:/Users/)(?!\[REDACTED:)([^/\s"'`:;,)\]}]+)(?=/|$|[\s"'`:;,)\]}])"""),
        "[REDACTED:USER]",
        (":/users/",),
        prefix_group=1,
        value_group=2,
        validator=_validate_user_path_g2,
    ),
    _RegexRule(
        "r4_hccl_rank_ip",
        "r4",
        "cluster_ip",
        _LazyPattern(
            r'(?ia)((?:pod_ip|server_id|host_ip|master_addr|hccl_if_ip|rank_ip)"?\s*[:=]\s*"?)'
            r'((?:\d{1,3}\.){3}\d{1,3})("?)'
        ),
        "[REDACTED:CLUSTER_IP]",
        ("pod_ip", "server_id", "host_ip", "master_addr", "hccl_if_ip", "rank_ip"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_host_or_ip_group2,
    ),
    _RegexRule(
        "r4_rfc1918_10",
        "r4",
        "private_ip",
        _LazyPattern(
            r"10\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)",
            re.ASCII,
        ),
        "[REDACTED:PRIVATE_IP]",
        ("10.",),
        validator=_validate_private_ip,
    ),
    _RegexRule(
        "r4_rfc1918_172",
        "r4",
        "private_ip",
        _LazyPattern(
            r"172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)",
            re.ASCII,
        ),
        "[REDACTED:PRIVATE_IP]",
        ("172.",),
        validator=_validate_private_ip,
    ),
    _RegexRule(
        "r4_rfc1918_192",
        "r4",
        "private_ip",
        _LazyPattern(
            r"192\.168\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)",
            re.ASCII,
        ),
        "[REDACTED:PRIVATE_IP]",
        ("192.168.",),
        validator=_validate_private_ip,
    ),
    _RegexRule(
        "r4_cgnat_100",
        "r4",
        "private_ip",
        _LazyPattern(
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)",
            re.ASCII,
        ),
        "[REDACTED:PRIVATE_IP]",
        ("100.",),
        validator=_validate_private_ip,
    ),
    _RegexRule(
        "r4_ssh_hostname_cfg",
        "r4",
        "ssh_config",
        _LazyPattern(r"(?ima)^(\s*HostName\s+)(\S+)"),
        "[REDACTED:SSH_HOST]",
        ("hostname",),
        prefix_group=1,
        value_group=2,
        validator=_validate_ssh_hostname_g2,
        line_anchored=True,
    ),
    _RegexRule(
        "r4_ssh_identity_file",
        "r4",
        "ssh_config",
        _LazyPattern(r"(?ima)^(\s*IdentityFile\s+)(\S+)"),
        "[REDACTED:SSH_KEY_PATH]",
        ("identityfile",),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
        line_anchored=True,
    ),
    _RegexRule(
        "r4_ssh_proxyjump",
        "r4",
        "ssh_config",
        _LazyPattern(r"(?ima)^(\s*Proxy(?:Jump|Command)\s+)([^\r\n]+)$"),
        "[REDACTED:SSH_PROXY]",
        ("proxyjump", "proxycommand"),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
        line_anchored=True,
    ),
    _RegexRule(
        "r4_docker_registry_internal",
        "r4",
        "internal_registry",
        _LazyPattern(
            r"(?i)\b(?:swr|harbor|registry)\.[a-z0-9.-]+\.(?:huawei\.com|myhuaweicloud\.com|internal|local)(?::\d+)?/[a-z0-9._/-]+"
        ),
        "[REDACTED:INTERNAL_REGISTRY]",
        ("swr.", "harbor.", "registry."),
    ),
    _RegexRule(
        "r4_internal_domain",
        "r4",
        "internal_host",
        _LazyPattern(
            r"(?ia)\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{1,63})*"
            r"\.(?:huawei\.com|hisilicon\.com|intra\.net|internal|local|corp|lan)"
            r"(?![\w-]|\.[a-z0-9-])"
        ),
        "[REDACTED:INTERNAL_HOST]",
        (".huawei.com", ".hisilicon.com", ".intra.net", ".internal", ".local", ".corp", ".lan"),
    ),
    _RegexRule(
        "r4_internal_container",
        "r4",
        "container_name",
        _LazyPattern(
            rf"(?ia)\b(?:ascend|mindie|vllm|cann|npu)[_-](?:{'|'.join(_CONTAINER_ROLES)})"
            r"[_-][a-z0-9][a-z0-9._-]{2,}\b"
        ),
        "[REDACTED:CONTAINER_NAME]",
        ("ascend_", "ascend-", "mindie_", "mindie-", "vllm_", "vllm-", "cann_", "cann-", "npu_", "npu-"),
        validator=_validate_internal_container,
        extra_needles=tuple(role + sep for role in _CONTAINER_ROLES for sep in "_-"),
    ),
    _RegexRule(
        "r4_k8s_pod_name",
        "r4",
        "pod_name",
        _LazyPattern(r"(?ia)\b(?:mindie|ascend|vllm|npu)-(?:worker|master|server|router|deploy)-[a-z0-9]{5,10}-[a-z0-9]{5}\b"),
        "[REDACTED:POD_NAME]",
        ("-worker-", "-master-", "-server-", "-router-", "-deploy-"),
        extra_needles=("mindie-", "ascend-", "vllm-", "npu-"),
    ),
    _RegexRule(
        "r4_ascend_cluster_host",
        "r4",
        "internal_host",
        _LazyPattern(r"(?ia)\b(?:a(?:tlas|scend|[235])|npu)[-_]?(?:node|host|srv|rack|blade|cluster)[-_]?\d{1,4}\b"),
        "[REDACTED:INTERNAL_HOST]",
        ("node", "host", "srv", "rack", "blade", "cluster"),
        extra_needles=("npu", "atlas", "ascend", *(f"a{generation}" for generation in (2, 3, 5))),
    ),
    _RegexRule(
        "r4_internal_rack_id",
        "r4",
        "internal_host",
        _LazyPattern(r"(?ia)(?<![a-z0-9])rack[-_]?\d{1,4}(?![a-z0-9])"),
        "[REDACTED:INTERNAL_HOST]",
        ("rack",),
    ),
    _RegexRule(
        "r4_mac_address",
        "r4",
        "mac_address",
        _LazyPattern(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", re.ASCII),
        "[REDACTED:MAC_ADDR]",
        (":",),
        validator=_validate_mac_address,
    ),
    _RegexRule(
        "r4_ipv6_ula",
        "r4",
        "private_ipv6",
        _LazyPattern(r"(?i)\b(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):(?:[0-9a-f]{0,4}:){1,6}[0-9a-f]{0,4}\b"),
        "[REDACTED:PRIVATE_IPV6]",
        ("fc", "fd", "fe8", "fe9", "fea", "feb"),
        extra_needles=(":",),
        validator=_validate_ipv6_ula,
    ),
    _RegexRule(
        "r4_ascend_device_sn",
        "r4",
        "device_sn",
        _LazyPattern(
            r"""(?i)\b((?:device_?sn|board_?sn|chip_?sn|serial_?number)["']?\s*[:=]\s*["']?)([A-Z0-9]{12,32})(["']?)\b"""
        ),
        "[REDACTED:DEVICE_SN]",
        ("device_sn", "devicesn", "board_sn", "boardsn", "chip_sn", "chipsn", "serial_number", "serialnumber"),
        prefix_group=1,
        suffix_group=3,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
    _RegexRule(
        "r4_internal_git_ssh",
        "r4",
        "internal_git",
        _LazyPattern(r"git@(?!(?:github\.com|gitlab\.com|gitcode\.com|gitee\.com)\b)[a-zA-Z0-9._-]+:[a-zA-Z0-9._/-]+"),
        "[REDACTED:INTERNAL_GIT]",
        ("git@",),
        validator=_validate_word_start,
    ),
    _RegexRule(
        "r4_cn_phone_ctx",
        "r4",
        "phone",
        _LazyPattern(r"(?i)((?:phone|tel|mobile|手机|电话|联系方式)\s*[:=：]\s*)((?:\+?86[- ]?)?1[3-9]\d{9})\b"),
        "[REDACTED:PHONE]",
        ("phone", "tel", "mobile", "手机", "电话", "联系方式"),
        prefix_group=1,
        value_group=2,
        validator=_validate_not_redacted_g2,
    ),
)

_ALL_REGEX_RULES: tuple[_RegexRule, ...] = _R2_RULES + _CLOUD_RULES + _R4_RULES
_LINE_LOCAL_NEEDLES = all(
    "\n" not in needle
    for rule in _ALL_REGEX_RULES
    for needle in (*rule.needles, *rule.extra_needles)
) and all("\n" not in needle for needle in _PASSWORD_NEEDLES)

_PASSWORD_RE_CACHE: dict[
    tuple[tuple[str, ...], tuple[str, ...]],
    tuple[re.Pattern[str], bool],
] = {}


def _compile_password_re(
    active_ascii: tuple[str, ...],
    active_cjk: tuple[str, ...],
) -> tuple[re.Pattern[str], bool]:
    cache_key = (active_ascii, active_cjk)
    cached = _PASSWORD_RE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    has_phrase = "passphrase" in active_ascii
    parts: list[str] = []
    if active_ascii:
        ascii_terms = [
            "(?P<phrase>passphrase)" if kw == "passphrase" else kw
            for kw in active_ascii
        ]
        ascii_pat = ascii_terms[0] if len(ascii_terms) == 1 else f"(?:{'|'.join(ascii_terms)})"
        parts.append(f"(?i:{ascii_pat})")
    if active_cjk:
        parts.extend(active_cjk)
    kw_pat = parts[0] if len(parts) == 1 else f"(?:{'|'.join(parts)})"
    bare_pat = (
        r"""(?P<bare>(?(phrase)(?!["'])(?:\[REDACTED:[A-Z0-9_]+\]|[^,;，；。)\]}\r\n])+|[^\s"'`,;，；。)\]}]+))"""
        if has_phrase
        else r"""(?P<bare>[^\s"'`,;，；。)\]}]+)"""
    )
    pattern = (
        f"""({kw_pat}["']?[ \\t]*(?:[:=：](?!=)|是|为)[ \\t]*)"""
        r"(?:"
        rf'"(?P<double>{_DQ_RUN})"'
        rf"|'(?P<single>{_SQ_RUN})'"
        f"|{bare_pat}"
        r")"
    )
    compiled = (re.compile(pattern), has_phrase)
    _PASSWORD_RE_CACHE[cache_key] = compiled
    return compiled


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    pos = text.find("\n")
    while pos != -1:
        offsets.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return offsets


def _pos_to_line_col(offsets: list[int], pos: int) -> tuple[int, int]:
    idx = bisect_right(offsets, pos) - 1
    if idx < 0:
        idx = 0
    return idx + 1, (pos - offsets[idx]) + 1


def _next_line_start(prev: bool, emitted: str) -> bool:
    if not emitted:
        return prev
    return emitted.endswith("\n")


def _compute_pem_end_carry(tail: str) -> str:
    if not tail:
        return ""
    window = tail[-_PEM_TAIL_MAX:]
    partial_m = _PEM_END_PARTIAL_RE.search(window)
    if partial_m is None:
        return ""
    return window[partial_m.start() :]


def _split_stream_safe_tail(tail_slice: str, *, at_line_start: bool) -> tuple[str, str]:
    """Split a streaming slice into a boundary-safe prefix and minimal carry tail."""
    if not tail_slice:
        return "", ""
    last_nl = tail_slice.rfind("\n")
    if last_nl == len(tail_slice) - 1:
        return tail_slice, ""

    if last_nl != -1:
        complete_prefix = tail_slice[: last_nl + 1]
        line = tail_slice[last_nl + 1 :]
        line_start = True
    else:
        complete_prefix = ""
        line = tail_slice
        line_start = at_line_start

    line_len = len(line)
    min_hold_start = max(0, line_len - _STREAM_CARRY_MAX)

    if not line.strip(" \t"):
        if line_start:
            return complete_prefix + line[:min_hold_start], line[min_hold_start:]
        return tail_slice, ""

    hold_start = line_len

    if line[-1] not in (" ", "\t"):
        tok_start = max(line.rfind(" "), line.rfind("\t")) + 1
        hold_start = min(hold_start, tok_start)
        if line_start and not line[:tok_start].strip(" \t"):
            hold_start = 0

    pem_offset = max(0, line_len - _PEM_TAIL_MAX)
    pem_m = _PEM_BEGIN_PARTIAL_RE.search(line[pem_offset:])
    if pem_m is not None:
        hold_start = min(hold_start, pem_offset + pem_m.start())

    if line_start and hold_start > 0 and (
        _LINE_ANCHORED_FULL_RE.match(line) is not None
        or _LINE_ANCHORED_KV_PENDING_RE.match(line) is not None
    ):
        hold_start = 0

    if hold_start > 0 and "curl" in line.lower():
        curl_m = _CURL_START_RE.search(line)
        if curl_m is not None:
            hold_start = min(hold_start, curl_m.start())

    if hold_start > 0:
        pend_m = _STREAM_PENDING_TAIL_RE.search(line[min_hold_start:])
        if pend_m is not None:
            pos = min_hold_start + pend_m.start()
            if line[pos] in (" ", "\t"):
                while pos < line_len and line[pos] in (" ", "\t"):
                    pos += 1
            else:
                while pos > 0 and line[pos - 1] not in (" ", "\t"):
                    pos -= 1
            hold_start = min(hold_start, pos)

    if hold_start < min_hold_start:
        hold_start = min_hold_start

    return complete_prefix + line[:hold_start], line[hold_start:]


def _redact_pem_stream(
    text: str,
    *,
    path: str | None,
    pem_state: PemStreamState | None,
) -> tuple[str, list[RedactionFinding], PemStreamState]:
    streaming = pem_state is not None and pem_state.stream_buffering
    in_block = pem_state.in_pem_block if pem_state is not None else False
    label = pem_state.pem_label if pem_state is not None else None
    at_line_start = pem_state.at_line_start if (pem_state is not None and streaming) else True
    work = (pem_state.carry_tail + text) if pem_state is not None else text

    if not in_block and "-----" not in work:
        if not streaming:
            return (
                work,
                [],
                PemStreamState(
                    in_pem_block=False,
                    pem_label=None,
                    carry_tail="",
                    at_line_start=True,
                    stream_buffering=False,
                ),
            )
        safe_prefix, carry = _split_stream_safe_tail(work, at_line_start=at_line_start)
        return (
            safe_prefix,
            [],
            PemStreamState(
                in_pem_block=False,
                pem_label=None,
                carry_tail=carry,
                at_line_start=_next_line_start(at_line_start, safe_prefix),
                stream_buffering=True,
            ),
        )

    findings: list[RedactionFinding] = []
    out_parts: list[str] = []
    offsets = _line_offsets(work)
    cursor = 0
    total_len = len(work)

    while cursor < total_len:
        if in_block:
            end_m = _PEM_END_RE.search(work, cursor)
            if end_m is None:
                carry = _compute_pem_end_carry(work[cursor:]) if streaming else ""
                emitted = "".join(out_parts)
                return (
                    emitted,
                    findings,
                    PemStreamState(
                        in_pem_block=True,
                        pem_label=label,
                        carry_tail=carry,
                        at_line_start=_next_line_start(at_line_start, emitted),
                        stream_buffering=streaming,
                    ),
                )
            cursor = end_m.end()
            in_block = False
            label = None
        else:
            begin_m = _PEM_BEGIN_RE.search(work, cursor)
            if begin_m is None:
                tail_slice = work[cursor:]
                pre_emitted = "".join(out_parts)
                tail_line_start = _next_line_start(at_line_start, pre_emitted)
                if streaming and tail_slice:
                    safe_prefix, carry = _split_stream_safe_tail(tail_slice, at_line_start=tail_line_start)
                else:
                    safe_prefix, carry = tail_slice, ""
                out_parts.append(safe_prefix)
                emitted = "".join(out_parts)
                return (
                    emitted,
                    findings,
                    PemStreamState(
                        in_pem_block=False,
                        pem_label=None,
                        carry_tail=carry,
                        at_line_start=_next_line_start(at_line_start, emitted),
                        stream_buffering=streaming,
                    ),
                )

            out_parts.append(work[cursor : begin_m.start()])
            line, col = _pos_to_line_col(offsets, begin_m.start())
            label = cast(str, begin_m.group(1)).strip()
            end_m = _PEM_END_RE.search(work, begin_m.end())
            span_len = (end_m.end() if end_m is not None else total_len) - begin_m.start()
            out_parts.append("[REDACTED:PEM_KEY]")
            findings.append(
                RedactionFinding("pem_private_key", "pem", "private_key", line, col, span_len, "[REDACTED:PEM_KEY]", path)
            )
            if end_m is not None:
                cursor = end_m.end()
                in_block = False
                label = None
            else:
                carry = _compute_pem_end_carry(work[begin_m.end() :]) if streaming else ""
                emitted = "".join(out_parts)
                return (
                    emitted,
                    findings,
                    PemStreamState(True, label, carry, _next_line_start(at_line_start, emitted), streaming),
                )

    emitted = "".join(out_parts)
    return (
        emitted,
        findings,
        PemStreamState(
            in_pem_block=in_block,
            pem_label=label,
            carry_tail="",
            at_line_start=_next_line_start(at_line_start, emitted),
            stream_buffering=streaming,
        ),
    )


def _python_name_positions(text: str) -> set[tuple[int, int]]:
    from io import StringIO
    from tokenize import NAME, TokenError, generate_tokens

    positions: set[tuple[int, int]] = set()
    try:
        for token in generate_tokens(StringIO(text).readline):
            if token.type == NAME:
                positions.add((token.start[0], token.start[1] + 1))
    except (TokenError, SyntaxError) as exc:
        _notify_degraded("source_token_context_unavailable", type(exc).__name__)
    return positions


def _apply_rule(
    text: str,
    rule: _RegexRule,
    path: str | None,
    findings: list[RedactionFinding],
    *,
    at_line_start: bool = True,
    skip_python_names: bool = False,
) -> tuple[str, bool]:
    changed = False
    line_no = 1
    line_start = 0
    last_pos = 0
    python_names: set[tuple[int, int]] | None = None
    line_anchored = rule.line_anchored
    validator = rule.validator
    value_group = rule.value_group
    prefix_group = rule.prefix_group
    suffix_group = rule.suffix_group
    replacement = rule.replacement
    rule_id = rule.rule_id
    source = rule.source
    category = rule.category
    append_finding = findings.append
    marker = _REDACT_MARKER
    count_nl = text.count
    rfind_nl = text.rfind
    no_affix = prefix_group is None and suffix_group is None

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed, line_no, line_start, last_pos, python_names
        if line_anchored and not at_line_start and match.start() == 0:
            return match.group(0)
        if validator is not None and not validator(text, match):
            return match.group(0)
        val = match.group(value_group)
        if marker in val:
            return match.group(0)
        val_start = match.start(value_group)
        nl = count_nl("\n", last_pos, val_start)
        if nl:
            line_no += nl
            line_start = rfind_nl("\n", last_pos, val_start) + 1
        last_pos = val_start
        col = (val_start - line_start) + 1
        if skip_python_names:
            if python_names is None:
                python_names = _python_name_positions(text)
            if (line_no, col) in python_names:
                return match.group(0)
        append_finding(RedactionFinding(rule_id, source, category, line_no, col, len(val), replacement, path))
        changed = True
        if no_affix:
            return replacement
        prefix = match.group(prefix_group) if prefix_group is not None else ""
        suffix = match.group(suffix_group) if suffix_group is not None else ""
        return f"{prefix}{replacement}{suffix}"

    new_text = rule.pattern.sub(_replace, text)
    return new_text, changed


def _is_benign_code_rhs(
    raw_line: str,
    match: re.Match[str],
    val: str,
    *,
    line_start: int = 0,
    line_end: int | None = None,
) -> bool:
    """Distinguish Python type annotations & identifier-copy expressions from unquoted secrets (REQ-011)."""
    if "(" in val or ")" in val or "[" in val or "]" in val:
        return True
    if not val or not val[0].isascii():
        return False
    val_low = val.lower()
    if val_low in _BENIGN_UNQUOTED_VALUES:
        return True
    if val_low in ("f", "b", "r", "rf", "fr"):
        # f-string / raw-string prefix matched as unquoted before quote; allow only if interpolated `{`
        end_pos = match.end("bare")
        if line_end is None:
            nl = raw_line.find("\n", end_pos)
            eff_end = len(raw_line) if nl == -1 else nl + 1
        else:
            eff_end = line_end
        rest_line = raw_line[end_pos:eff_end]
        if rest_line[:1] in ("'", '"') and "{" in rest_line:
            return True
    if _PY_ATTR_EXPR_RE.match(val):
        return True
    if not _PY_IDENT_RE.match(val):
        return False
    # Identical identifier copy e.g. `cancel_token=cancel_token` or `password=password`
    key_start = match.start(1)
    lhs_scan = key_start
    while lhs_scan > line_start and (raw_line[lhs_scan - 1].isalnum() or raw_line[lhs_scan - 1] == "_"):
        lhs_scan -= 1
    prefix_text = cast(str, match.group(1))
    lhs_ident = raw_line[lhs_scan:key_start] + prefix_text.split(":")[0].split("=")[0].strip().strip("\"'")
    if (
        val == lhs_ident
        or val_low == lhs_ident.lower()
        or val_low
        in (
            "pw",
            "pwd",
            "password",
            "supplied_password",
            "passwd",
            "passphrase",
            "secret",
            "token",
            "auth_val",
            "secret_val",
            "token_val",
            "ft",
            "fence",
            "tok",
            "val",
            "raw",
        )
    ):
        return True
    # Quoted dict key with unquoted snake_case variable value e.g. {"PRIVATE-TOKEN": auth_val}
    sep_part = prefix_text.strip()
    if sep_part.endswith(":") and '"' in prefix_text and "_" in val and val.islower():
        return True
    # Type annotation style `name: TypeName | None = ...` (only when colon-separated with no quotes)
    if sep_part.endswith(":") and not sep_part.startswith(('"', "'")):
        end_pos = match.end("bare")
        if line_end is None:
            nl = raw_line.find("\n", end_pos)
            eff_end = len(raw_line) if nl == -1 else nl + 1
        else:
            eff_end = line_end
        trailing = raw_line[end_pos:eff_end].lstrip()
        if (
            (trailing.startswith(("|", "=", ",", ")", "\n", "\r")) or trailing == "")
            and (val[0].isupper() or val_low in _BENIGN_UNQUOTED_VALUES)
        ):
            return True
    return False


def _python_multiline_string_lines(text: str) -> set[int] | None:
    from ast import Constant, JoinedStr, parse, walk

    try:
        tree = parse(text)
    except (SyntaxError, ValueError) as exc:
        _notify_degraded("source_ast_context_unavailable", type(exc).__name__)
        return None
    return {
        line
        for node in walk(tree)
        if isinstance(node, (Constant, JoinedStr)) and node.end_lineno and node.end_lineno > node.lineno
        for line in range(node.lineno + 1, node.end_lineno + 1)
    }


def _is_benign_python_token(
    line: str, match: re.Match[str], value_group: str, *, in_multiline_string: bool,
) -> bool:
    """Recognize non-credential token values in source expressions."""
    from io import StringIO
    from tokenize import NAME, NUMBER, STRING, TokenError, generate_tokens

    key_start = match.start(1)
    before = line[:key_start]
    key_prefix = re.search(r"[\w-]+$", before)
    qualifier = key_prefix.group(0).lower() if key_prefix else ""
    value = cast(str, match[value_group])
    quoted = value_group != "bare"
    if quoted and (_PY_TOKEN_CREDENTIAL_RE.search(value) or _PY_TOKEN_PROVIDER_RE.match(value.lstrip("_"))):
        return False
    sentinel = quoted and len(value) <= 32 and _PY_TOKEN_SENTINEL_RE.fullmatch(value) is not None
    if in_multiline_string:
        # Embedded script constants use a declaration and a statement terminator.
        declaration = _EMBEDDED_TOKEN_SENTINEL_RE.fullmatch(line) if sentinel else None
        return declaration is not None and not _PY_TOKEN_CREDENTIAL_RE.search(cast(str, declaration[1]))
    if value_group == "bare" and re.fullmatch(r"\{[A-Za-z_]\w*", value):
        return re.search(r"""\bf["']""", before, re.IGNORECASE) is not None
    if value_group == "bare" and (
        qualifier in {"per_", "per_head_", "_pre"} or qualifier.endswith(("_per_", "_per_vstep_"))
    ) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        return True

    rhs = match.start(value_group)
    key = ""
    dict_key = False
    try:
        for token in generate_tokens(StringIO(line).readline):
            if token.end[1] <= rhs:
                if token.start[1] <= key_start < token.end[1] and token.type in (NAME, STRING):
                    key = token.string.strip("\"'")
                    dict_key = token.type == STRING and cast(str, match[1]).rstrip().endswith(":")
                continue
            if value_group == "bare":
                if token.type == NUMBER and token.start[1] == rhs and key == "QUANT_MODE_HIF8_PERTOKEN":
                    return value.isdecimal() and len(value) <= 2
                return token.type == NAME and token.start[1] == rhs
            if not key or _PY_TOKEN_CREDENTIAL_RE.search(key):
                return False
            if token.type != STRING or token.start[1] != rhs - 1 or token.end[1] != match.end(value_group) + 1:
                return False
            # Only literal quantization aliases in Python mappings, never free-form token values.
            if dict_key and line[token.end[1]:].lstrip().startswith((",", "}")):
                if key == value == "per_token":
                    return True
                if re.fullmatch(r"w[48]a8_pertoken", key):
                    return value == key.removesuffix("pertoken") + "dynamic"
            if dict_key and key.endswith(" Token") and _PY_TITLE_RE.fullmatch(key):
                return len(value) <= 24 and (
                    re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff]+", value) is not None
                    or _PY_TITLE_RE.fullmatch(value) is not None
                )
            if key.lower() != "token" and not key.lower().endswith("_token"):
                return False
            if sentinel:
                return True
            if len(value) > 24:
                return False
            suffix = line[token.end[1]:].lstrip()
            if suffix.startswith("+"):
                return _PY_TOKEN_BUILDER_RE.fullmatch(suffix) is not None and (
                    _PY_TOKEN_TAG_RE.fullmatch(value) is not None or re.fullmatch(r"[0-9]{1,4}_", value) is not None
                )
            if key != "token":
                return False
            if dict_key:
                return _PY_TOKEN_TAG_RE.fullmatch(value) is not None
            return re.fullmatch(r"[a-z][0-9]", value) is not None
    except (IndentationError, TokenError) as exc:
        _notify_degraded("source_token_context_unavailable", type(exc).__name__)
        return False
    return False


def _redact_passwords(
    text: str,
    lower_text: str,
    path: str | None,
    findings: list[RedactionFinding],
    *,
    python_source: bool,
) -> str:
    active_ascii = tuple(kw for kw in _PASSWORD_ASCII_KEYWORDS if kw in lower_text)
    active_cjk = tuple(kw for kw in _PASSWORD_CJK_KEYWORDS if kw in lower_text)
    if not active_ascii and not active_cjk:
        return text
    password_re, has_phrase = _compile_password_re(active_ascii, active_cjk)

    if not python_source and not _has_any_needle(text, _NON_LF_LINEBREAKS):
        line_no = 1
        line_start = 0
        last_pos = 0
        append_finding = findings.append
        marker = _REDACT_MARKER
        count_nl = text.count
        rfind_nl = text.rfind
        pw_mask_fullmatch = _PASSWORD_MASK_RE.fullmatch
        secret_fp_match = _SECRET_FILEPATH_VALUE_RE.match
        check_tok_prefix = "token" in active_ascii

        def _replace_pw_fast(match: re.Match[str]) -> str:
            nonlocal line_no, line_start, last_pos
            prefix = cast(str, match.group(1))
            value_group = match.lastgroup
            assert value_group is not None
            raw_val = cast(str, match[value_group])
            is_phrase = has_phrase and (cast(str | None, match["phrase"]) is not None)
            val = raw_val.rstrip() if (is_phrase and value_group == "bare") else raw_val
            if pw_mask_fullmatch(val) if is_phrase else marker in val:
                return match.group(0)
            val_start = match.start(value_group)
            nl = count_nl("\n", last_pos, val_start)
            if nl:
                line_no += nl
                line_start = rfind_nl("\n", last_pos, val_start) + 1
            last_pos = val_start
            col_1 = (val_start - line_start) + 1
            if check_tok_prefix:
                key_start = match.start(1)
                if key_start > line_start and text[key_start - 1] == "_":
                    lhs_ctx = text[max(line_start, key_start - 20) : key_start].lower()
                    if prefix.lower().startswith("token") and lhs_ctx.endswith(_BENIGN_TOKEN_PREFIXES):
                        return match.group(0)
            quoted = value_group != "bare"
            if not quoted and not is_phrase and _is_benign_code_rhs(text, match, val, line_start=line_start):
                return match.group(0)
            if quoted and not is_phrase and secret_fp_match(val):
                return match.group(0)
            append_finding(
                RedactionFinding(
                    "password_assignment", "password", "password", line_no, col_1, len(val), "[REDACTED:PASSWORD]", path
                )
            )
            if quoted:
                quote = text[val_start - 1]
                return f"{prefix}{quote}[REDACTED:PASSWORD]{quote}"
            return f"{prefix}[REDACTED:PASSWORD]{raw_val[len(val):]}"

        return password_re.sub(_replace_pw_fast, text)

    multiline_strings = None
    multiline_scanned = False
    out_lines: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(keepends=True), start=1):
        low_line = raw_line.lower()
        if not _has_any_needle(low_line, _PASSWORD_NEEDLES):
            out_lines.append(raw_line)
            continue

        def _replace_pw(match: re.Match[str], _line_no: int = line_no, _raw_line: str = raw_line) -> str:
            nonlocal multiline_strings, multiline_scanned
            prefix = cast(str, match.group(1))
            value_group = match.lastgroup
            assert value_group is not None
            raw_val = cast(str, match[value_group])
            is_phrase = has_phrase and (cast(str | None, match["phrase"]) is not None)
            val = raw_val.rstrip() if (is_phrase and value_group == "bare") else raw_val
            if (_PASSWORD_MASK_RE.fullmatch(val) if is_phrase else _REDACT_MARKER in val):
                return match.group(0)
            if python_source and prefix.lower().startswith("token"):
                if not multiline_scanned:
                    multiline_strings = _python_multiline_string_lines(text)
                    multiline_scanned = True
                if multiline_strings is not None and _is_benign_python_token(
                    _raw_line, match, value_group,
                    in_multiline_string=_line_no in multiline_strings,
                ):
                    return match.group(0)
            key_start = match.start(1)
            if key_start > 0 and _raw_line[key_start - 1] == "_":
                lhs_ctx = _raw_line[max(0, key_start - 20) : key_start].lower()
                if prefix.lower().startswith("token") and lhs_ctx.endswith(_BENIGN_TOKEN_PREFIXES):
                    return match.group(0)
            quoted = value_group != "bare"
            if not quoted and (not is_phrase or python_source) and _is_benign_code_rhs(_raw_line, match, val):
                return match.group(0)
            if quoted and not is_phrase and _SECRET_FILEPATH_VALUE_RE.match(val):
                return match.group(0)
            val_start = match.start(value_group)
            findings.append(
                RedactionFinding("password_assignment", "password", "password", _line_no, val_start + 1, len(val), "[REDACTED:PASSWORD]", path)
            )
            if quoted:
                quote = _raw_line[val_start - 1]
                return f"{prefix}{quote}[REDACTED:PASSWORD]{quote}"
            return f"{prefix}[REDACTED:PASSWORD]{raw_val[len(val):]}"

        out_lines.append(password_re.sub(_replace_pw, raw_line))
    return "".join(out_lines)


def _redact_body_rules(
    current: str,
    *,
    path: str | None,
    findings: list[RedactionFinding],
    at_line_start: bool,
    python_source: bool = False,
) -> str:
    if not current:
        return current
    # Redaction is monotonic (replacements never introduce new secrets), so
    # pre-gating on a single pre-redaction lowercased copy avoids repeated
    # full-text lowercasing and prevents [REDACTED:*] from triggering rules.
    # Needle checks ask only whether a substring appears. On repetitive
    # logs use each distinct line once for these checks. All substitutions,
    # context checks and finding offsets still use the complete text.
    orig_lower = current.lower()
    if _LINE_LOCAL_NEEDLES and len(orig_lower) >= 4096 and "\n" in orig_lower:
        orig_lower = "\n".join({line: None for line in orig_lower.split("\n")})
    for rule in _ALL_REGEX_RULES:
        if not _has_any_needle(orig_lower, rule.needles):
            continue
        if rule.extra_needles and not _has_any_needle(orig_lower, rule.extra_needles):
            continue
        updated, changed = _apply_rule(
            current, rule, path, findings, at_line_start=at_line_start,
            skip_python_names=python_source and rule.category == "internal_host",
        )
        if changed:
            current = updated
    return _redact_passwords(current, orig_lower, path, findings, python_source=python_source)


def redact_local(
    text: str,
    *,
    path: str | None = None,
    pem_state: PemStreamState | None = None,
    _python_source: bool = False,
) -> tuple[RedactionResult, PemStreamState]:
    """Run pure-stdlib local redaction (<5ms on 16 KiB) with cross-chunk PEM state."""
    started = time.perf_counter()
    start_at_line_start = (
        pem_state.at_line_start
        if (pem_state is not None and pem_state.stream_buffering)
        else True
    )
    current, findings, next_state = _redact_pem_stream(text, path=path, pem_state=pem_state)
    current = _redact_body_rules(
        current,
        path=path,
        findings=findings,
        at_line_start=start_at_line_start,
        python_source=_python_source,
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    result = RedactionResult(current, tuple(findings), False, None, "local", elapsed_ms, None)
    return result, next_state


def resolve_gitleaks(explicit_bin: Path | str | None = None) -> Path | None:
    """Resolve gitleaks via explicit path, environment, data-home bin, or PATH."""
    return _resolve_gitleaks_binary(explicit_bin)


def _resolve_gitleaks_binary(explicit_bin: Path | str | None) -> Path | None:
    if explicit_bin is not None:
        candidate = Path(explicit_bin)
        return candidate if candidate.is_file() else None
    env_bin = os.environ.get("MINDIE_GITLEAKS_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin)
        return candidate if candidate.is_file() else None
    from mindie_agent.core.platform import resolve_data_home, which_native

    name = "gitleaks.exe" if os.name == "nt" else "gitleaks"
    cached = resolve_data_home() / "bin" / name
    return cached if cached.is_file() else which_native("gitleaks")


def _parse_semver(raw: str) -> tuple[str, tuple[int, int, int]] | None:
    match = _SEMVER_RE.search(raw)
    if match is None:
        return None
    ver = (int(cast(str, match.group(1))), int(cast(str, match.group(2))), int(match.group(3)))
    return f"{ver[0]}.{ver[1]}.{ver[2]}", ver


def _redact_python_source(text: str, path: str) -> tuple[tuple[RedactionFinding, ...], str | None]:
    result, state = redact_local(text, path=path, _python_source=True)
    if state.in_pem_block:
        return result.findings, "layer1_unclosed_pem_block"
    if result.redacted_text == text:
        return result.findings, None
    residual, _ = redact_local(result.redacted_text, path=path, _python_source=True)
    return result.findings + residual.findings, None


def _stream_redact_file(
    file_path: Path, rel_label: str, *, outbound: bool = False,
) -> tuple[str, list[RedactionFinding], str | None]:
    state = PemStreamState()
    redacted_parts: list[str] = []
    all_findings: list[RedactionFinding] = []
    line_offset = 0
    pragma_tail = ""

    try:
        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            while True:
                chunk = handle.read(_STREAM_CHUNK_CHARS)
                if not chunk:
                    break
                if outbound:
                    raw_text = pragma_tail + chunk
                    pragma = raw_text.lower().find(_GITLEAKS_ALLOW)
                    if pragma >= 0:
                        finding = RedactionFinding(
                            "gitleaks_allow_pragma", "gitleaks", "bypass_pragma",
                            line_offset - pragma_tail.count("\n") + raw_text.count("\n", 0, pragma) + 1,
                            1, len(_GITLEAKS_ALLOW), "[BLOCKED:GITLEAKS]", rel_label,
                        )
                        return "", [finding], "gitleaks_allow_pragma"
                    pragma_tail = raw_text[-(len(_GITLEAKS_ALLOW) - 1):]
                res, state = redact_local(chunk, path=rel_label, pem_state=state)
                redacted_parts.append(res.redacted_text)
                for f in res.findings:
                    all_findings.append(replace(f, line=f.line + line_offset, path=rel_label))
                line_offset += chunk.count("\n")
    except TimeoutError:
        raise
    except OSError as exc:
        return "", [], f"file_read_error:{type(exc).__name__}"

    if state.carry_tail and not state.in_pem_block:
        tail_findings: list[RedactionFinding] = []
        tail_text = _redact_body_rules(
            state.carry_tail,
            path=rel_label,
            findings=tail_findings,
            at_line_start=state.at_line_start,
        )
        redacted_parts.append(tail_text)
        for f in tail_findings:
            all_findings.append(replace(f, line=f.line + line_offset, path=rel_label))

    redacted_full = "".join(redacted_parts)
    if state.in_pem_block:
        return redacted_full, all_findings, "layer1_unclosed_pem_block"

    residual, _ = redact_local(redacted_full, path=rel_label)
    if residual.findings:
        all_findings.extend(residual.findings)
        return redacted_full, all_findings, f"layer1_residual_secrets:{len(residual.findings)}"
    return redacted_full, all_findings, None


def redact_outbound(
    files: Sequence[Path | str],
    *,
    gitleaks_bin: Path | str | None = None,
    deadline: Deadline | None = None,
) -> tuple[RedactionResult, ...]:
    """Run Fail-Closed dual-layer outbound redaction (local engine + Gitleaks >= 8.30.1)."""
    if not files:
        return ()

    started = time.perf_counter()
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    layer1_entries: list[tuple[Path, str, list[RedactionFinding], str | None]] = []

    for raw_path in files:
        p = Path(raw_path)
        redacted_text, findings, l1_block = _stream_redact_file(p, str(p), outbound=True)
        layer1_entries.append((p, redacted_text, findings, l1_block))

    def _fail_all(reason: str, gl_ver: str | None = None) -> tuple[RedactionResult, ...]:
        elapsed = (time.perf_counter() - started) * 1000.0
        return tuple(
            RedactionResult(text, tuple(findings), True, l1_block or reason, "outbound_dual", elapsed, gl_ver)
            for _, text, findings, l1_block in layer1_entries
        )

    gl_path = _resolve_gitleaks_binary(gitleaks_bin)
    if gl_path is None:
        return _fail_all("gitleaks_missing: gitleaks >= 8.30.1 required for outbound publishing")
    gl_path = gl_path.resolve()

    if budget.is_expired():
        return _fail_all("gitleaks_deadline_expired")

    import tempfile

    from mindie_agent.core.process import ProcessSpec, run_owned

    scanner_env_unset = tuple(key for key in os.environ if key.upper().startswith("GITLEAKS_"))
    ver_out = run_owned(
        ProcessSpec(
            argv=(str(gl_path), "version"),
            env_unset=scanner_env_unset,
            deadline=budget,
            max_capture_bytes=64 * 1024,
        )
    )
    if ver_out.timed_out:
        return _fail_all("gitleaks_version_timeout")
    if ver_out.outcome is not OutcomeState.SUCCEEDED:
        return _fail_all(f"gitleaks_version_failed:exit_{ver_out.exit_code}")

    ver_text = (ver_out.stdout + b"\n" + ver_out.stderr).decode("utf-8", errors="replace")
    parsed_ver = _parse_semver(ver_text)
    if parsed_ver is None:
        return _fail_all("gitleaks_version_unparseable")
    ver_str, ver_tuple = parsed_ver
    if ver_tuple < _MIN_GITLEAKS_VERSION:
        return _fail_all(
            f"gitleaks_version_too_old:{ver_str}<8.30.1",
            gl_ver=ver_str,
        )

    if budget.is_expired():
        return _fail_all("gitleaks_deadline_expired", gl_ver=ver_str)

    per_file_gl_findings: list[list[RedactionFinding]] = [[] for _ in layer1_entries]
    global_block: str | None = None

    with tempfile.TemporaryDirectory(prefix="mindie-gitleaks-") as tmp_dir:
        staging_root = Path(tmp_dir)
        inputs = staging_root / "inputs"
        inputs.mkdir()
        config = staging_root / "gitleaks.toml"
        config.write_text("[extend]\nuseDefault = true\n", encoding="utf-8")
        ignore = staging_root / ".gitleaksignore"
        ignore.touch()
        staged_name_to_idx: dict[str, int] = {}
        for idx, (orig_path, redacted_text, _, _) in enumerate(layer1_entries):
            safe_name = f"item_{idx:04d}_{orig_path.name}"
            staged_file = inputs / safe_name
            staged_file.write_text(redacted_text, encoding="utf-8")
            staged_name_to_idx[safe_name] = idx

        scan_out = run_owned(
            ProcessSpec(
                argv=(
                    str(gl_path),
                    "detect",
                    "--no-git",
                    "--source",
                    str(inputs),
                    "--config",
                    str(config),
                    "--gitleaks-ignore-path",
                    str(ignore),
                    "--ignore-gitleaks-allow",
                    "--report-format",
                    "json",
                    "--report-path",
                    "-",
                ),
                cwd=staging_root,
                env_unset=scanner_env_unset,
                deadline=budget,
                max_capture_bytes=16 * 1024 * 1024,
            )
        )

    if scan_out.timed_out:
        return _fail_all("gitleaks_scan_timeout", gl_ver=ver_str)
    if scan_out.cancelled:
        return _fail_all("gitleaks_scan_cancelled", gl_ver=ver_str)

    if scan_out.exit_code == 0:
        global_block = None
    elif scan_out.exit_code == 1:
        raw_report = scan_out.stdout.decode("utf-8", errors="replace").strip()
        try:
            report_items = cast(object, json.loads(raw_report)) if raw_report else []
        except json.JSONDecodeError as exc:
            return _fail_all(f"gitleaks_leaks_detected_invalid_json:{exc.msg}", gl_ver=ver_str)

        if not isinstance(report_items, list) or not report_items:
            return _fail_all("gitleaks_leaks_detected", gl_ver=ver_str)

        unattributed = False
        for item in cast(list[object], report_items):
            if not isinstance(item, dict):
                unattributed = True
                continue
            finding = cast(dict[str, object], item)
            fname = Path(str(finding.get("File", ""))).name
            file_index = staged_name_to_idx.get(fname)
            if file_index is None:
                unattributed = True
                continue
            original_filename = str(layer1_entries[file_index][0])
            rule_id = str(finding.get("RuleID") or "gitleaks_rule")
            start_line = int(cast(str | int | float, finding.get("StartLine") or 1))
            start_col = int(cast(str | int | float, finding.get("StartColumn") or 1))
            secret_val = str(finding.get("Secret") or finding.get("Match") or "")
            per_file_gl_findings[file_index].append(
                RedactionFinding(rule_id, "gitleaks", "secret", max(1, start_line), max(1, start_col), max(1, len(secret_val)), "[BLOCKED:GITLEAKS]", original_filename)
            )
        if unattributed:
            global_block = "gitleaks_leaks_detected"
    else:
        return _fail_all(f"gitleaks_scan_failed:exit_{scan_out.exit_code}", gl_ver=ver_str)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    results: list[RedactionResult] = []
    for idx, (_, redacted_text, l1_findings, l1_block) in enumerate(layer1_entries):
        gl_hits = per_file_gl_findings[idx]
        combined = tuple(l1_findings + gl_hits)
        reason = l1_block
        if gl_hits and reason is None:
            reason = f"gitleaks_detected:{len(gl_hits)}"
        if reason is None and global_block is not None:
            reason = global_block
        results.append(
            RedactionResult(redacted_text, combined, reason is not None, reason, "outbound_dual", elapsed_ms, ver_str)
        )
    return tuple(results)


def scan_source_files(
    paths: Iterable[Path | str],
    *,
    repo_root: Path | str,
    max_python_source_bytes: int = _PYTHON_SOURCE_MAX_BYTES,
) -> tuple[RedactionFinding, ...]:
    """Scan repository source files within repo_root using the built-in local redaction engine."""
    from mindie_agent.core.platform import is_subpath

    root = Path(repo_root).resolve()
    all_findings: list[RedactionFinding] = []

    for raw in paths:
        candidate = Path(raw)
        resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not is_subpath(resolved, root):
            raise PreconditionError(
                "PATH_OUTSIDE_ROOT",
                f"Source scan path escapes repo_root {root}: {raw}",
                "Pass source paths confined strictly inside repo_root.",
            )
        if not resolved.is_file():
            continue
        rel_label = str(resolved.relative_to(root))
        source = None
        try:
            with resolved.open("rb") as probe:
                head = probe.read(8192)
                if b"\x00" in head:
                    continue
                if resolved.suffix == ".py" and resolved.stat().st_size <= max_python_source_bytes:
                    # Bound the read even if the file grows after stat().
                    data = head + probe.read(max_python_source_bytes + 1 - len(head))
                    if len(data) <= max_python_source_bytes:
                        source = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        except TimeoutError:
            raise
        except OSError as exc:
            all_findings.append(
                RedactionFinding("file_read_error", "r2", "scan_error", 1, 1, 1, f"[BLOCKED:READ_ERROR:{type(exc).__name__}]", rel_label)
            )
            continue

        file_findings: Sequence[RedactionFinding]
        if source is not None:
            file_findings, err_reason = _redact_python_source(source, rel_label)
        else:
            _, file_findings, err_reason = _stream_redact_file(resolved, rel_label)
        all_findings.extend(file_findings)
        if err_reason and err_reason.startswith("file_read_error"):
            all_findings.append(
                RedactionFinding("file_read_error", "r2", "scan_error", 1, 1, 1, f"[BLOCKED:{err_reason}]", rel_label)
            )

    return tuple(all_findings)


def redact_text_local(text: str, *, path: str | None = None) -> str:
    return redact_local(text, path=path)[0].redacted_text


def redact_optional_text(text: str | None, *, limit: int | None = None) -> str | None:
    if text is None:
        return None
    redacted = redact_text_local(text)
    return redacted if limit is None else redacted[:limit]


def redact_json_value(value: object, *, on_finding: Callable[[RedactionFinding], None] | None = None) -> object:
    """Redact every key and string leaf using iterative traversal."""
    def clean(text: str) -> str:
        result, _ = redact_local(text)
        if on_finding is not None:
            for finding in result.findings:
                on_finding(finding)
        return result.redacted_text

    def visit(item: object) -> tuple[object, Iterable[tuple[str | int, object]] | None]:
        if isinstance(item, Mapping):
            return {}, ((clean(str(key)), child) for key, child in item.items())
        if isinstance(item, (list, tuple)):
            return [None] * len(item), enumerate(item)
        if isinstance(item, str):
            return clean(item), None
        if item is None or isinstance(item, (bool, int, float)):
            return item, None
        raise TypeError(f"Unsupported JSON value: {type(item).__name__}")

    root, children = visit(value)
    if children is None:
        return root
    active = {id(value)}
    stack = [(id(value), root, iter(children))]
    while stack:
        identity, target, pending = stack[-1]
        entry = next(pending, None)
        if entry is None:
            stack.pop()
            active.remove(identity)
            continue
        key, child = entry
        if id(child) in active:
            raise ValueError("Cyclic JSON value")
        result, descendants = visit(child)
        if isinstance(target, list) and isinstance(key, int):
            cast(list[object], target)[key] = result
        elif isinstance(target, dict):
            cast(dict[str | int, object], target)[key] = result
        if descendants is not None:
            active.add(id(child))
            stack.append((id(child), result, iter(descendants)))
    return root


def has_redaction_findings(value: object) -> bool:
    """Check text or a JSON tree for local scanner findings."""
    pending = [value]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            if redact_local(node)[0].findings:
                return True
        elif id(node) not in seen and isinstance(node, (Mapping, list, tuple)):
            seen.add(id(node))
            if isinstance(node, Mapping):
                pending.extend(str(key) for key in node)
                pending.extend(node.values())
            else:
                pending.extend(node)
    return False


def redact_env_assignment(key: str, value: str) -> str:
    """Redact a value in assignment context."""
    prefix = f"{key}="
    redacted = redact_text_local(prefix + value)
    return redacted[len(prefix) :] if redacted.startswith(prefix) else redacted


def is_ip_literal(value: str) -> bool:
    token = value.strip()
    if token.startswith("[") and token.endswith("]"):
        token = token[1:-1]
    import ipaddress

    try:
        ipaddress.ip_address(token)
    except ValueError:
        return False
    return True


_HOME_PREFIX = re.compile(r"^(?:/(?:Users|home|root)(?:/|$)|[a-z]:[\\/]Users(?:[\\/]|$))", re.I)


def is_home_prefix_path(value: str) -> bool:
    return bool(_HOME_PREFIX.match(value))


_PATH_ROOT = r"(?:[a-z]:[\\/]++|\\{2,}|/{1,2}|~[\w.-]*/)"
_PATH_CHAR = r"""[^\s/\\"'\x00\x60,;|<>\[\]{}()]"""
_PATH_ATOM = (
    r"""(?:\\[ \t]|\[[^\s/\\"'\x00\]]++\]|\([^\s/\\"'\x00)]++\)"""
    rf"|(?<!^),(?=\S)|{_PATH_CHAR})"
)
_PATH_WORD = rf"{_PATH_ATOM}++"
_PATH_EXTENSION_WORD = rf"{_PATH_ATOM}*\.\w[\w-]*+\.*+(?!(?!:){_PATH_ATOM})"
_PATH_TAIL_WORD = rf"(?:(?!:(?:\s|\d++(?=$|[\s)\]]|,(?!\S)))){_PATH_ATOM})++"
_PATH_SPACE = rf"[ \t]++(?!(?:{_PATH_ROOT}|file://)|[\w.-]+[ \t]*=)"
_PATH_TAIL_SPACE = rf"{_PATH_SPACE}(?!while[ \t]+\w+ing\b)"
# Separators delimit directory names. An extension delimits an unquoted spaced
# basename in prose. An extensionless basename can continue up to a log field or clause.
_PATH_BODY = (
    rf"(?:{_PATH_WORD}(?:{_PATH_SPACE}{_PATH_WORD})*[/\\]++)*"
    rf"(?:{_PATH_EXTENSION_WORD}|{_PATH_WORD}(?:{_PATH_SPACE}{_PATH_WORD})*?"
    rf"{_PATH_SPACE}{_PATH_EXTENSION_WORD}|{_PATH_TAIL_WORD}(?:{_PATH_TAIL_SPACE}{_PATH_TAIL_WORD})*)"
)
FILE_URL_PATH_PATTERN = rf"\bfile://{_PATH_ROOT}?{_PATH_BODY}"
_ABSOLUTE_PATH = _LazyPattern(
    rf"""(?i)(?P<quote>["'\x60])(?:{_PATH_ROOT}|file://)(?:(?!(?P=quote))[^\x00\r\n])+(?P=quote)"""
    rf"|{FILE_URL_PATH_PATTERN}|(?<![\w./\\-])(?!(?<=[a-z0-9+.-]:)//){_PATH_ROOT}{_PATH_BODY}"
)
_ABSOLUTE_PATH_VALUE = _LazyPattern(
    rf"(?i)(?:{_PATH_ROOT}|file://)[^\s\x00]++(?:{_PATH_SPACE}[^\s\x00]++)*"
)


def redact_absolute_paths(text: str, replacement: str, *, whole_value: bool = False) -> str:
    """Mask absolute paths."""
    if whole_value and _ABSOLUTE_PATH_VALUE.fullmatch(text):
        return replacement
    def replace_path(match: re.Match[str]) -> str:
        quote = cast(str | None, match["quote"]) or ""
        return f"{quote}{replacement}{quote}"

    return _ABSOLUTE_PATH.sub(replace_path, text)
