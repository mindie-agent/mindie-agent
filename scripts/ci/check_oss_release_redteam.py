#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Audit tracked source, reachable Git history, and built MindIE release artifacts."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import ipaddress
import json
import os
import re
import stat
import string
import sys
import tarfile
import tomllib
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from email import policy
from email.parser import BytesHeaderParser
from functools import cache
from pathlib import Path, PurePosixPath
from threading import Thread

from check_cann_firewall import NATIVE_SIGNATURES, Budget, Firewall
from check_data_sha256 import normalized
from check_license_headers import ALL_EXTS, validate_source

ROOT = Path(__file__).resolve().parents[2]
ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
LICENSE = "MulanPSL-2.0"
PROJECT = "pyproject.toml"
NOTICES = "THIRD_PARTY_NOTICES.md"
HOST_PACKAGE = "packages/mindie-host-js/package.json"
FIREWALL = "scripts/ci/cann_license_firewall.json"
PRIMITIVES = "mindie_agent/sim/_data/primitives/"
BUNDLE = "mindie_agent/install/_bundled/"
INSTALL_ASSETS = {
    "plugins/ssot.yaml": BUNDLE + "plugins/ssot.yaml",
    "plugins/templates/SKILL.md.tmpl": BUNDLE + "plugins/templates/SKILL.md.tmpl",
    "skills/mindie-optimize/SKILL.md": BUNDLE + "skills/mindie-optimize/SKILL.md",
    "skills/mindie-workflows/SKILL.md": BUNDLE + "skills/mindie-workflows/SKILL.md",
    **{
        f"packages/mindie-host-js/{name}": BUNDLE + "mindie-host-js/" + name
        for name in ("package.json", "index.mjs", "win_process.mjs", "paths.mjs", "index.d.ts")
    },
}
PERMISSIVE = r"(?:0BSD|BSD-[23]-Clause|Apache-2\.0|MIT|ISC|PSF-2\.0|MulanPSL-2\.0|Unlicense)"
VENDOR_DIRS = {"vendor", "vendors", "vendored", "_vendor", "third_party", "third-party"}

# Match only the explicitly listed non-public address ranges. In particular, ipaddress's
# broader is_private classification would also include the documentation networks.
PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(value)
    for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")
)
IPV4 = re.compile(r"(?<![\w.])(?:10|172|192|100)\.(?:[0-9]{1,3}\.){2}[0-9]{1,3}(?!\w|\.\d)")
IPV6 = re.compile(
    r"(?i)(?<![\w:])f[cd][0-9a-f]{2}:(?:[a-f\d]{0,4}:){1,6}(?:[a-f\d]{1,4}|:)?(?![\w:])"
)
HOME_PATH = re.compile(
    r"(?i)(?<![\w./\\])(?:/(?:Users|home)/|[a-z]:(?:/+|\\+)Users(?:/+|\\+))([\w.-]+)"
)
GENERIC_USERS = {
    "alice",
    "bob",
    "carol",
    "dev",
    "example",
    "guest",
    "nobody",
    "root",
    "runner",
    "test",
    "tester",
    "testuser",
    "ubuntu",
    "user",
    "username",
    "yourname",
    "public",
    "default",
    "demo",
}
EMPLOYEE = re.compile(r"(?<![\w-])[a-zA-Z][0-9]{8}(?![\w-])", re.ASCII)
HASH_FIELD = re.compile(
    r"(?i)(?:commit|\bsha(?:1|256)?|\bhash|\boid|\brevision)[\w -]*[=:][\s`'\"]*$"
)
EMAIL = re.compile(r"(?i)(?<![\w@])[\w.+-]+@((?:[a-z\d-]+\.)+[a-z]{2,})(?![\w-])")
CORPORATE_DOMAINS = ("huawei.com", "hisilicon.com")
INTERNAL_SUFFIXES = ("internal", "corp", "intranet", "local", "lan", "localdomain")
INTERNAL_HINTS = tuple("." + suffix for suffix in INTERNAL_SUFFIXES)
EXAMPLE_HOSTS = {"example", "corp", "internal", "company", "localhost", "dummy", "test", "fake"}
FQDN = re.compile(
    r"(?i)(?<![\w@./-])(?:[a-z\d](?:[a-z\d-]*[a-z\d])?\.)+"
    rf"(?:{'|'.join(INTERNAL_SUFFIXES)})(?![\w.-])"
)
HOST_PREFIX = re.compile(
    r"(?:https?|ssh|sftp|rsync|git)://|"
    r"\b(?:ssh(?:[ \t]+-[AJp][ \t]+[^ \t]+)*|proxyjump|hostname)[ \t]+|"
    r"\b(?:host(?:name)?|ssh_host|jump_host|bastion|endpoint)[\"']?[ \t]*[=:][ \t]*[\"']?",
    re.I,
)
NETWORK_HOST = re.compile(r"(?:[\w.-]+@)?([a-z][a-z\d_-]*(?:\.[a-z\d_-]+)*)(?![\w.-])", re.I)
FLEET_ALIAS = re.compile(
    r"(?i)\b(?:a[235]|ascend|atlas|npu)-[0-9]{1,3}(?:-[0-9]{1,3}){2}-(?:host|node|ctr|lab|rack)\b"
)
INFRA_LABEL = re.compile(
    r"(?i)(?:^|[-_.])(?:bastion|jump(?:box|host)?|intranet|rack|cluster|lab|rdm|vpn)"
    r"(?:\d+|[-_.]|$)"
)
SECRET = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z\d]{30,}|github_pat_[A-Za-z\d_]{30,}|"
    r"glpat-[A-Za-z\d_-]{20,}|AKIA[A-Z\d]{16}|sk-[A-Za-z\d_-]{20,}|hf_[A-Za-z\d]{30,}|"
    r"xox[baprs]-[A-Za-z\d-]{16,}|eyJ[A-Za-z\d_-]+\.eyJ[A-Za-z\d_-]+\.[A-Za-z\d_-]{12,})\b"
)
PEM = re.compile(
    r"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY)-----[ \t]*\r?\n"
    r"([A-Za-z0-9+/=\r\n]+)-----END \1-----"
)
SECRET_HINT = (
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "AKIA",
    "sk-",
    "xox",
    "hf_",
    "eyJ",
)
ASSIGNMENT = re.compile(
    r"(?i)(?<![a-z\d])(?:pass(?:word|wd)|token|secret|api[_-]?key|"
    r"authorization)[\"']?[ \t]*[:=][ \t]*(?:"
    r"(?P<quote>['\"])(?P<quoted>[^\r\n]+?)(?P=quote)|(?P<bare>[^\s'\";,}\])]+))"
)
BEARER = re.compile(r"(?i)\bbearer[ \t]+([a-z\d][a-z\d._~+/=-]{7,})(?![\w-])")
URL_CREDENTIAL = re.compile(r"://[^\s:@/]+:([^\s@/]+)@")
ASSIGNMENT_HINTS = (
    "password",
    "passwd",
    "token",
    "secret",
    "api_key",
    "api-key",
    "apikey",
    "authorization",
)
PLACEHOLDER = re.compile(
    r"(?i)(?:^|[-_./])(?:fake|dummy|example|placeholder|redacted|masked|sample|test|mock|"
    r"changeme|hunter2|s3cr3t|sekret|password|your|xxxxx+)(?:[-_./\d]|$)"
)
SAMPLE_HOST = re.compile(
    r"(?i)^(?:node|host|worker|cluster|rack|lab|jump|bastion)[-_]?(?:\d{1,2}|[a-d])?$"
)
SOURCE_CANN = {".c", ".h", ".cc", ".cpp", ".hpp", ".inc"}
CANN_LICENSE = re.compile(r"(?i)CANN\s+(?:Open\s+Software\s+Licen[cs]e|OSL)\s*(?:Version\s*)?2\.0")
INCLUDE = re.compile(r"(?m)^[ \t]*#[ \t]*include[ \t]*[<\"]([^>\"\n]+)[>\"]")
PACKAGE_NAME = re.compile(r"(?i)^\s*([a-z\d][a-z\d._-]*)")


@dataclass(frozen=True, slots=True, order=True)
class Hit:
    line: int
    rule: str
    severity: str
    evidence: str


@dataclass(frozen=True, slots=True, order=True)
class Finding:
    scope: str
    file: str
    hit: Hit
    commits: tuple[str, ...] = ()
    artifact: str = ""


@dataclass(slots=True)
class Audit:
    head: str = ""
    findings: list[Finding] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)

    def record(self, scope: str, file: str, hits: Iterable[Hit], *, artifact: str = "") -> None:
        commits = (self.head,) if scope != "artifact" else ()
        self.findings.extend(Finding(scope, file, hit, commits, artifact) for hit in hits)


def git(repo: Path, *args: str, input_data: bytes | None = None) -> bytes:
    # The checkout's process runner has no third-party imports.
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

    result = run_owned(
        ProcessSpec(
            ("git", "--no-replace-objects", *args),
            Deadline.from_timeout(45),
            cwd=repo,
            stdin_bytes=input_data,
            max_capture_bytes=24 << 20,
        )
    )
    if result.exit_code != 0 or result.stdout_truncated:
        raise ValueError(f"Git {args[0]} failed or exceeded its output limit")
    return result.stdout


def decode(data: bytes) -> str | None:
    if data.startswith((b"\xff\xfe\0\0", b"\0\0\xfe\xff")):
        return data.decode("utf-32", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\0" not in data:
        return data.decode("utf-8-sig", errors="replace")
    if data.startswith(b"SQLite format 3\0"):
        # Preserve newline offsets and examine embedded fixture strings without opening the DB.
        return data.decode("utf-8", errors="replace").replace("\0", " ")
    return None


def example_domain(host: str) -> bool:
    labels = host.lower().split(".")
    return labels[-1] in {"example", "invalid", "test", "localhost"} or (
        labels[-2:] in (["example", "com"], ["example", "net"], ["example", "org"])
    )


def corporate_domain(host: str) -> bool:
    host = host.lower()
    return any(host == base or host.endswith("." + base) for base in CORPORATE_DOMAINS)


def literal_secret(value: str) -> bool:
    if (
        len(value) < 8
        or value.startswith(("$", "<", "{", "%", "[", "*", "\\"))
        or PLACEHOLDER.search(value)
        or value.lower() in {"undefined", "required", "provided"}
        or any(char.isspace() for char in value)
    ):
        return False
    return bool(re.search(r"[a-zA-Z]", value) and re.search(r"[\d!@#%+/=]", value))


def private_address(value: str) -> bool:
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return any(addr in net for net in PRIVATE_NETWORKS)


def marked_lines(text: str, markers: tuple[str, ...]) -> set[tuple[int, int]]:
    """Find candidate lines using literal substrings before running the context regexes."""
    lines = set()
    for marker in markers:
        start = text.find(marker)
        while start >= 0:
            begin = text.rfind("\n", 0, start) + 1
            end = text.find("\n", start)
            if end == -1:
                end = len(text)
            lines.add((begin, end))
            start = text.find(marker, end + 1)
    return lines


def line_matches(
    pattern: re.Pattern[str], text: str, lines: Iterable[tuple[int, int]]
) -> Iterator[re.Match[str]]:
    for start, end in lines:
        yield from pattern.finditer(text, start, end)


def leak_hits(text: str) -> tuple[Hit, ...]:
    if not text:
        return ()
    hits: set[Hit] = set()
    newlines: list[int] | None = None

    def add(match: re.Match, rule: str, severity: str, evidence: str) -> None:
        nonlocal newlines
        if newlines is None:
            newlines = [m.start() for m in re.finditer("\n", text)]
        hits.add(Hit(bisect_left(newlines, match.start()) + 1, rule, severity, evidence))

    if any(prefix in text for prefix in ("10.", "172.", "192.", "100.")):
        for match in IPV4.finditer(text):
            end = match.end()
            # A zero-host-bit CIDR literal is a range declaration, unless it is a site subnet.
            value = match[0]
            if private_address(value) and not (text[end : end + 1] == "/" and value in RANGE_BASES):
                add(match, "private-ip", "P1", "[private IPv4 redacted]")
    lower = text.lower()
    if len(lower) != len(text):
        lower = text.translate(ASCII_LOWER)
    if "fc" in lower or "fd" in lower:
        for match in IPV6.finditer(text):
            value = match[0].lower()
            if private_address(value) and not (
                value in RANGE_BASES and text[match.end() : match.end() + 1] == "/"
            ):
                add(match, "private-ip", "P1", "[ULA IPv6 redacted]")
    if "/home/" in lower or "users" in lower:
        for match in HOME_PATH.finditer(text):
            if match[1].lower() not in GENERIC_USERS and not example_domain(match[1]):
                add(match, "personal-path", "P1", "[workstation home path redacted]")
    if "@" in text:
        for match in line_matches(EMAIL, text, marked_lines(lower, ("@",))):
            host = match[1]
            if not example_domain(host) and (
                corporate_domain(host)
                or ("." in host and host.rsplit(".", 1)[-1] in INTERNAL_SUFFIXES)
                or EMPLOYEE.fullmatch(match[0].split("@", 1)[0])
            ):
                add(match, "corporate-email", "P1", "[corporate email redacted]")
    for match in EMPLOYEE.finditer(text):
        following = text[match.end() : match.end() + 10]
        if re.match(r"[ \t]+\d{2}:\d{2}:\d{2}", following):
            continue
        leading = text[max(0, match.start() - 45) : match.start()]
        if not HASH_FIELD.search(leading) and text[match.end() : match.end() + 1] != "@":
            add(match, "employee-id", "P1", "[employee ID redacted]")
    internal_lines = marked_lines(lower, INTERNAL_HINTS)
    if internal_lines:
        for match in line_matches(FQDN, text, internal_lines):
            labels = match[0].lower().split(".")
            # A resolver suffix or an attribute such as threading.local is not a host.
            if (
                labels[0] not in EXAMPLE_HOSTS
                and not example_domain(match[0])
                and (labels[-1] != "local" or len(labels) > 2 or INFRA_LABEL.search(match[0]))
                and text[match.end() : match.end() + 1] != "("
            ):
                add(match, "internal-host", "P1", "[internal hostname redacted]")
    host_lines = marked_lines(
        lower,
        (
            "://",
            "ssh ",
            "proxyjump",
            "hostname",
            "ssh_host",
            "jump_host",
            "bastion",
            "endpoint",
            "host=",
            '"host"',
        ),
    )
    for prefix in line_matches(HOST_PREFIX, text, host_lines):
        match = NETWORK_HOST.match(text, prefix.end())
        if not match:
            continue
        host = match[1].lower()
        if (
            (
                INFRA_LABEL.search(host)
                or ("." in host and host.rsplit(".", 1)[-1] in INTERNAL_SUFFIXES)
            )
            and not (example_domain(host) or SAMPLE_HOST.fullmatch(host))
            and host.split(".")[0] not in EXAMPLE_HOSTS
        ):
            add(match, "internal-host", "P1", "[internal hostname redacted]")
    if any(prefix in lower for prefix in ("a2-", "a3-", "a5-", "atlas-", "ascend-", "npu-")):
        for match in FLEET_ALIAS.finditer(text):
            _, first, second, third, _ = match[0].lower().split("-")
            if not example_domain(match[0]) and (first, second, third) not in {
                ("192", "0", "2"),
                ("198", "51", "100"),
                ("203", "0", "113"),
            }:
                add(match, "internal-host", "P1", "[fleet address alias redacted]")
    if "PRIVATE KEY" in text:
        for match in PEM.finditer(text):
            try:
                key = base64.b64decode("".join(match[2].splitlines()), validate=True)
            except binascii.Error:
                continue
            if key.startswith((b"openssh-key-v1\x00", b"\x30")) and len(key) > 40:
                add(match, "secret", "P0", "[PEM private key redacted]")
    if any(marker in text for marker in SECRET_HINT):
        for match in SECRET.finditer(text):
            if not PLACEHOLDER.search(match[0]):
                add(match, "secret", "P0", "[provider token redacted]")
    assignment_lines = marked_lines(lower, ASSIGNMENT_HINTS)
    if assignment_lines:
        for match in line_matches(ASSIGNMENT, text, assignment_lines):
            value = match["quoted"] or match["bare"]
            if literal_secret(value) and (
                match["quoted"]
                or (
                    not value.isidentifier()
                    and not re.match(r"[A-Za-z_]\w*(?:[.(\[]|\\[nrt])", value)
                )
            ):
                add(match, "secret", "P0", "[credential assignment redacted]")
    for hint, pattern in (("bearer ", BEARER), ("://", URL_CREDENTIAL)):
        if hint in lower:
            for match in pattern.finditer(text):
                if literal_secret(match[1]):
                    add(match, "secret", "P0", "[authentication credential redacted]")
    return tuple(sorted(hits))


RANGE_BASES = {str(net.network_address) for net in PRIVATE_NETWORKS}


@cache
def path_hits(path: str) -> tuple[Hit, ...]:
    return leak_hits(path)


@dataclass(frozen=True, slots=True)
class Content:
    digest: str
    head: bytes
    text_hits: tuple[Hit, ...]
    includes: tuple[tuple[int, str], ...]
    cann_line: int | None
    cann_symbols: tuple[int, ...]


def inspect(data: bytes, denied_symbols: re.Pattern[str] | None = None) -> Content:
    text = decode(data) or ""
    includes = (
        tuple(
            (text.count("\n", 0, match.start(1)) + 1, PurePosixPath(match[1]).name.casefold())
            for match in INCLUDE.finditer(text)
        )
        if "#" in text and "include" in text
        else ()
    )
    license_match = (
        CANN_LICENSE.search(text[:4096]) if text.lstrip().startswith(("/*", "//")) else None
    )
    return Content(
        hashlib.sha256(data).hexdigest(),
        data[:8],
        leak_hits(text),
        includes,
        text.count("\n", 0, license_match.start()) + 1 if license_match else None,
        tuple(text.count("\n", 0, match.start()) + 1 for match in denied_symbols.finditer(text))
        if denied_symbols
        else (),
    )


def firewall_hits(name: str, content: Content, gate: Firewall, scope: str) -> Iterator[Hit]:
    path = PurePosixPath(name.casefold())
    if (
        path.name in gate.denied_basename
        or content.digest in gate.denied_hashes
        or any(path.is_relative_to(root) for root in gate.relative_roots)
    ):
        yield Hit(1, "cann-content", "P0", "Restricted SDK filename, path or digest")
    if path.suffix in SOURCE_CANN:
        if content.cann_line:
            yield Hit(content.cann_line, "cann-content", "P0", "CANN OSL 2.0 source notice")
        for lineno in content.cann_symbols:
            yield Hit(lineno, "cann-content", "P0", "CANN firewall manifest denied symbol")
    allowed = gate.production if scope == "artifact" else gate.authored
    if allowed.get(name) == content.digest:
        return
    if content.head.startswith(NATIVE_SIGNATURES) or (
        scope != "history"
        and (path.name.endswith(gate.denied_suffix) or re.search(r"\.so(?:\.\d+)+$", path.name))
    ):
        yield Hit(1, "cann-unapproved", "P1", "Native content outside the clearance manifest")
    if path.suffix in SOURCE_CANN and scope != "history":
        for lineno, header in content.includes:
            if header in gate.denied_basename:
                yield Hit(lineno, "cann-unapproved", "P1", f"Unapproved SDK include <{header}>")


def git_entries(data: bytes) -> Iterator[tuple[str, str, str]]:
    for entry in data.split(b"\0"):
        if entry:
            fields, path = entry.split(b"\t", 1)
            mode, _, oid = fields.decode("ascii").split()
            yield mode, oid, os.fsdecode(path)


def tracked(
    repo: Path,
    audit: Audit,
    gate: Firewall,
    denied_symbols: re.Pattern[str] | None,
) -> dict[str, str]:
    head = {name: oid for _, oid, name in git_entries(git(repo, "ls-tree", "-rz", audit.head))}
    hash_name = "sha1" if len(audit.head) == 40 else "sha256"
    documents: dict[str, str] = {}
    for mode, _, name in git_entries(git(repo, "ls-files", "--stage", "-z")):
        audit.counts["tracked_paths"] += 1
        path = repo / name
        if mode == "160000":
            audit.record(
                "tracked", name, [Hit(1, "submodule", "P1", "Gitlink requires a separate audit")]
            )
            continue
        if path.is_symlink():
            data = os.fsencode(os.readlink(path))
            if path.resolve().is_file() and any(
                path.resolve().is_relative_to(root) for root in gate.roots
            ):
                audit.record(
                    "tracked", name, [Hit(1, "cann-content", "P0", "Link into restricted SDK root")]
                )
        elif path.is_file():
            data = path.read_bytes()
        else:
            audit.record(
                "tracked", name, [Hit(1, "scan-input", "P1", "Tracked path absent from checkout")]
            )
            continue
        digest = hashlib.new(hash_name, f"blob {len(data)}\0".encode())
        digest.update(data)
        location = (audit.head,) if head.get(name) == digest.hexdigest() else ("WORKTREE",)
        content = inspect(data, denied_symbols)
        audit.findings.extend(
            Finding("tracked", name, hit, location)
            for hit in (
                *content.text_hits,
                *path_hits(name),
                *firewall_hits(name, content, gate, "tracked"),
            )
        )
        text = decode(data)
        if text is not None:
            documents[name] = text
    audit.counts["tracked_text_files"] = len(documents)
    return documents


def git_objects(repo: Path) -> Iterator[tuple[str, str, bytes]]:
    oids = git(repo, "rev-list", "--objects", "--all", "--no-object-names")
    from mindie_agent.core.process import SpawnSpec, spawn_owned

    with spawn_owned(
        SpawnSpec(("git", "--no-replace-objects", "cat-file", "--batch"), cwd=repo)
    ) as process:

        def send_objects() -> None:
            with process.stdin as stream:
                stream.write(oids)

        writer = Thread(target=send_objects)
        writer.start()
        try:
            stream = process.stdout
            for expected in oids.splitlines():
                actual, object_type, count = stream.readline().split()
                data = stream.read(int(count))
                if actual != expected or len(data) != int(count) or stream.read(1) != b"\n":
                    raise ValueError("Truncated or mismatched Git object")
                yield actual.decode("ascii"), object_type.decode("ascii"), data
            if process.wait(timeout=5) != 0:
                raise ValueError("Git object scan did not complete")
        finally:
            process.close()
            writer.join()


def tree_entries(data: bytes, oid_bytes: int) -> Iterator[tuple[bool, str, str]]:
    start = 0
    while start < len(data):
        end = data.index(b"\0", start)
        mode, name = data[start:end].split(b" ", 1)
        start = end + 1 + oid_bytes
        yield mode == b"40000", os.fsdecode(name), data[end + 1 : start].hex()


def history(
    repo: Path,
    audit: Audit,
    gate: Firewall,
    denied_symbols: re.Pattern[str] | None,
) -> None:
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        raise ValueError("Full history audit needs a non-shallow clone")
    trees: dict[str, tuple[tuple[bool, str, str], ...]] = {}
    content: dict[str, Content] = {}
    commits: dict[str, str] = {}
    oid_bytes = len(audit.head) // 2
    for oid, kind, data in git_objects(repo):
        audit.counts[f"history_{kind}_objects"] += 1
        if kind == "blob":
            content[oid] = inspect(data, denied_symbols)
        elif kind == "tree":
            trees[oid] = tuple(tree_entries(data, oid_bytes))
        elif kind in {"commit", "tag"}:
            headers, _, body = data.partition(b"\n\n")
            if kind == "commit":
                commits[oid] = headers.splitlines()[0].removeprefix(b"tree ").decode("ascii")
            for lineno, header in enumerate(headers.splitlines(), 1):
                role = header.split(b" ", 1)[0].decode("ascii", errors="replace")
                if role in {"author", "committer", "tagger"}:
                    audit.findings.extend(
                        Finding(
                            "history-metadata",
                            f"<{role}>",
                            Hit(lineno, hit.rule, hit.severity, hit.evidence),
                            (oid,),
                        )
                        for hit in leak_hits(header.decode("utf-8", errors="replace"))
                    )
            audit.findings.extend(
                Finding("history-message", f"<{kind}-message>", hit, (oid,))
                for hit in leak_hits(body.decode("utf-8", errors="replace"))
            )

    tree_cache: dict[tuple[str, str], tuple[tuple[str, Hit], ...]] = {}

    def matching_paths(tree: str, prefix: str) -> tuple[tuple[str, Hit], ...]:
        key = tree, prefix
        if key not in tree_cache:
            found: list[tuple[str, Hit]] = []
            for directory, name, oid in trees[tree]:
                path = prefix + name
                if directory:
                    found.extend(matching_paths(oid, path + "/"))
                elif oid in content:
                    blob = content[oid]
                    hits = (
                        *blob.text_hits,
                        *path_hits(path),
                        *firewall_hits(path, blob, gate, "history"),
                    )
                    found.extend((path, hit) for hit in hits)
            tree_cache[key] = tuple(found)
        return tree_cache[key]

    locations: dict[tuple[str, Hit], list[str]] = defaultdict(list)
    for commit, tree in commits.items():
        for location in set(matching_paths(tree, "")):
            locations[location].append(commit)
    audit.findings.extend(
        Finding("history-file", path, hit, tuple(sorted(revisions)))
        for (path, hit), revisions in locations.items()
    )


def valid_license(text: str) -> bool:
    headings = (
        "木兰宽松许可证",
        "第2版",
        "授予版权许可",
        "授予专利许可",
        "分发限制",
        "条款结束",
        "Mulan PSL v2",
        "Grant of Copyright License",
        "Grant of Patent License",
        "Distribution Restriction",
        "Disclaimer of Warranty and Limitation of Liability",
        "END OF THE TERMS AND CONDITIONS",
    )
    return all(heading in text for heading in headings)


def line_of(text: str, pattern: str) -> int:
    match = re.search(pattern, text, re.M)
    return text.count("\n", 0, match.start()) + 1 if match else 1


def python_dependencies(config: dict) -> Iterator[tuple[str, str]]:
    project = config["project"]
    for section, entries in (
        ("runtime", project.get("dependencies", ())),
        *(
            (f"extra {name}", group)
            for name, group in project.get("optional-dependencies", {}).items()
        ),
        ("build", config.get("build-system", {}).get("requires", ())),
    ):
        for requirement in entries:
            match = PACKAGE_NAME.match(requirement)
            if match:
                yield match[1], section


def declared_dependencies(
    documents: dict[str, str], config: dict
) -> Iterator[tuple[str, str, str]]:
    for name, section in python_dependencies(config):
        yield PROJECT, name, section
    for path, text in documents.items():
        basename = PurePosixPath(path).name
        if basename in {"package.json", "package-lock.json", "npm-shrinkwrap.json"}:
            data = json.loads(text)
            if basename == "package.json":
                for section in (
                    "dependencies",
                    "optionalDependencies",
                    "peerDependencies",
                    "devDependencies",
                ):
                    for name in data.get(section, {}):
                        yield path, name, section
            else:
                for key, package in data.get("packages", {}).items():
                    if "node_modules/" in key and not package.get("link"):
                        yield (
                            path,
                            package.get("name", key.rsplit("node_modules/", 1)[-1]),
                            "locked JS dependency",
                        )
                if "packages" not in data:

                    def locked(entries: dict) -> Iterator[str]:
                        for name, entry in entries.items():
                            yield name
                            yield from locked(entry.get("dependencies", {}))

                    for name in locked(data.get("dependencies", {})):
                        yield path, name, "locked JS dependency"
        elif basename in {"uv.lock", "poetry.lock", "pdm.lock"}:
            for package in tomllib.loads(text).get("package", ()):
                if package["name"] != config["project"]["name"]:
                    yield path, package["name"], "locked Python dependency"
        elif basename == "Pipfile.lock":
            for section, entries in json.loads(text).items():
                if section != "_meta":
                    for name in entries:
                        yield path, name, "locked Python dependency"
        elif basename in {"yarn.lock", "pnpm-lock.yaml"}:
            # Package keys are top-level descriptors in Yarn and two-space keys under
            # packages: in pnpm. Support both scoped names and versioned descriptors.
            if basename == "pnpm-lock.yaml":
                text = re.split(r"^packages:\s*$", text, maxsplit=1, flags=re.M)[-1]
                text = re.split(r"^\S", text, maxsplit=1, flags=re.M)[0]
                prefix = "  "
            else:
                prefix = ""
            for match in re.finditer(rf"(?m)^{prefix}['\"]?/?(@?[\w./-]+)@[^\s]+", text):
                yield path, match[1], "locked JS dependency"


def compatible_notice(notices: str, name: str) -> bool:
    dependency = re.escape(name).replace(r"\-", "[-_.]")
    name_pattern = rf"(?<![\w@/.-]){dependency}(?![\w/.-])"
    # Require an identifiable notice entry and its license in the same entry.
    for entry in re.split(r"(?m)\n\s*\n|\n(?=(?:\||[-*] )\S)", notices):
        if not re.search(name_pattern, entry, re.I):
            continue
        expression = re.search(
            r"(?i)(?:license(?: expression)?|spdx-license-identifier)[*`\s]*:[*`\s]*([^\n|]+)",
            entry,
        )
        if expression:
            value = expression[1].strip("`*. ")
            if re.fullmatch(rf"{PERMISSIVE}(?:\s+(?:AND|OR)\s+{PERMISSIVE})*", value, re.I):
                return True
        elif re.search(rf"(?:\||`)\s*{PERMISSIVE}\s*(?:\||`)", entry, re.I):
            return True
    return False


def license_audit(documents: dict[str, str], config: dict, audit: Audit) -> None:
    def report(path: str, line: int, rule: str, reason: str) -> None:
        severity = "P2" if rule == "notice-path" else "P1"
        audit.record("license", path, [Hit(line, rule, severity, reason)])

    if not valid_license(documents.get("LICENSE", "")):
        report("LICENSE", 1, "license-text", "Mulan PSL v2 bilingual terms missing or incomplete")
    if config["project"].get("license") != LICENSE:
        report(
            PROJECT,
            line_of(documents[PROJECT], r"^license\s*="),
            "license-text",
            "Project license must declare MulanPSL-2.0",
        )
    host = json.loads(documents.get(HOST_PACKAGE, "{}"))
    if host.get("license") != LICENSE:
        report(
            HOST_PACKAGE,
            line_of(documents.get(HOST_PACKAGE, ""), r'^\s*"license"'),
            "license-text",
            "Bundled JS package must declare MulanPSL-2.0",
        )
    notices = documents.get(NOTICES, "")
    if not notices.strip():
        report(NOTICES, 1, "third-party-notice", "Third-party notices missing")
    for match in re.finditer(r"`(src/[\w/.-]+/?)", notices):
        prefix = match[1].rstrip("/")
        if not any(path == prefix or path.startswith(prefix + "/") for path in documents):
            report(
                NOTICES,
                notices.count("\n", 0, match.start()) + 1,
                "notice-path",
                "Converged-package notice references an absent src/ path",
            )
    dependencies = sorted(set(declared_dependencies(documents, config)))
    audit.counts["dependency_declarations"] = len(dependencies)
    for path, name, section in dependencies:
        if not compatible_notice(notices, name):
            line = line_of(documents[path], rf"^[^\n]*?['\"]{re.escape(name)}(?=[\s'\"<>=!~;@\[])")
            report(
                path,
                line,
                "third-party-notice",
                f"{name} ({section}) lacks a compatible license entry in {NOTICES}",
            )

    checked_vendor: set[str] = set()
    for path, text in documents.items():
        parts = PurePosixPath(path).parts
        vendor = next((i for i, part in enumerate(parts[:-1]) if part in VENDOR_DIRS), None)
        suffix = PurePosixPath(path).suffix.lower()
        if vendor is not None:
            project = parts[vendor + 1]
            if project == "mindie-host-js" and text == documents.get(
                f"packages/{project}/{'/'.join(parts[vendor + 2 :])}"
            ):
                pass  # Generated copy of the first-party host package.
            else:
                directory = "/".join(parts[: vendor + 2])
                if directory not in checked_vendor and not compatible_notice(notices, project):
                    report(
                        path,
                        1,
                        "third-party-notice",
                        "Vendored component lacks a compatible notice entry",
                    )
                checked_vendor.add(directory)
                continue
        if suffix in ALL_EXTS:
            audit.counts["source_headers"] += 1
            if reason := validate_source(text, suffix):
                lineno = 2 if text.startswith("#!") else 1
                report(path, lineno, "source-header", reason)
        # A separate copyright or attribution can survive an otherwise valid first-party header.
        for match in re.finditer(
            r"(?im)^\s*(?:[#*/]+\s*)?(?:portions\s+)?"
            r"(?:copied|adapted|derived|vendored) from \b(https?://[^\s)>]+)",
            text[:4096],
        ):
            origin = match[1]
            if origin not in notices:
                report(
                    path,
                    text.count("\n", 0, match.start(1)) + 1,
                    "third-party-notice",
                    "Copied-source attribution missing from the notices",
                )


def static_packaging(documents: dict[str, str], config: dict, audit: Audit) -> None:
    targets = config.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {})
    wheel = targets.get("wheel", {})
    wheel_line = line_of(documents[PROJECT], r"^\[tool\.hatch\.build\.targets\.wheel\]")
    force = wheel.get("force-include", {})
    patterns = config["project"].get(
        "license-files", ("LICEN[CS]E*", "COPYING*", "NOTICE*", "AUTHORS*")
    )
    for filename in ("LICENSE", NOTICES):
        if filename not in force and not any(
            PurePosixPath(filename).match(glob) for glob in patterns
        ):
            audit.record(
                "packaging-static",
                PROJECT,
                [
                    Hit(
                        wheel_line,
                        "wheel-license-file",
                        "P1",
                        f"Wheel selection does not include {filename}",
                    )
                ],
            )
    for source, expected in INSTALL_ASSETS.items():
        if force.get(source) != expected or source not in documents:
            audit.record(
                "packaging-static",
                PROJECT,
                [
                    Hit(
                        wheel_line,
                        "wheel-runtime-asset",
                        "P1",
                        f"Missing wheel force-include for {source}",
                    )
                ],
            )
    sdist = targets.get("sdist", {})
    included = sdist.get("only-include")
    if included is not None:
        required = {
            PROJECT,
            "README.md",
            "LICENSE",
            NOTICES,
            PRIMITIVES + "manifest.json",
            *INSTALL_ASSETS,
        }
        missing = sorted(
            path
            for path in required
            if not any(PurePosixPath(path).is_relative_to(root) for root in included)
        )
        for path in missing:
            line = line_of(documents[PROJECT], r"^only-include\s*=")
            audit.record(
                "packaging-static",
                PROJECT,
                [Hit(line, "sdist-runtime-asset", "P1", f"sdist only-include omits {path}")],
            )


def forbidden(name: str, kind: str, *, is_file: bool) -> bool:
    path = PurePosixPath(name.lower())
    if set(path.parts) & {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "scratch",
        "tmp",
        ".tmp",
    }:
        return True
    bundled_node = (
        is_file
        and name.startswith("mindie_agent/knowledge/_bundled/corpora/nodes/")
        and name.endswith(".md")
    )
    return (
        (kind == "wheel" and (("tests" in path.parts and not bundled_node) or path.name == "test.mjs"))
        or path.name
        in {".ds_store", "agents.md", ".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"}
        or (path.name.startswith(".env.") and path.name != ".env.example")
        or path.name.endswith((".pyc", ".pyo", ".env", ".key", ".p12", ".pfx", ".tmp", ".swp", "~"))
    )


def zip_members(path: Path) -> Iterator[tuple[str, bytes | None]]:
    with zipfile.ZipFile(path) as archive:
        budget = Budget()
        for member in archive.infolist():
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or member.flag_bits & 1:
                raise ValueError("Wheel contains an encrypted or linked member")
            budget.consume(member.file_size)
            yield member.filename.rstrip("/"), None if member.is_dir() else archive.read(member)


def tar_members(path: Path, kind: str) -> Iterator[tuple[str, bytes | None]]:
    with tarfile.open(path, mode="r:gz") as archive:
        budget = Budget()
        root = None
        for member in archive:
            name = member.name.removeprefix("./")
            if name == "." and member.isdir():
                continue
            normalized(name)
            if kind == "sdist":
                parent, separator, relative = name.partition("/")
                if root is None:
                    root = parent
                if parent != root or (not separator and not member.isdir()):
                    raise ValueError("sdist must have one top-level directory")
                if not separator:
                    continue
                name = relative
            budget.consume(member.size)
            if member.isdir():
                yield name, None
            elif member.isfile() and not member.sparse:
                with archive.extractfile(member) as stream:
                    yield name, stream.read()
            else:
                raise ValueError(f"{kind} contains a link, sparse file or special member")


def artifact(
    path: Path,
    kind: str,
    audit: Audit,
    gate: Firewall,
    denied_symbols: re.Pattern[str] | None,
) -> None:
    def report(name: str, rule: str, evidence: str, severity: str = "P1") -> None:
        audit.record("artifact", name, [Hit(1, rule, severity, evidence)], artifact=path.name)

    names: set[str] = set()
    files: set[str] = set()
    metadata: dict[str, bytes] = {}
    for name, data in zip_members(path) if kind == "wheel" else tar_members(path, kind):
        normalized(name)
        if name.casefold() in names:
            report(name, "archive-path", "Duplicate or case-colliding member")
        names.add(name.casefold())
        audit.counts[f"{kind}_members"] += 1
        if forbidden(name, kind, is_file=data is not None):
            report(name, "archive-path", "Forbidden release member")
        audit.record("artifact", name, path_hits(name), artifact=path.name)
        if data is None:
            continue
        files.add(name)
        content = inspect(data, denied_symbols)
        audit.record(
            "artifact",
            name,
            (*content.text_hits, *firewall_hits(name, content, gate, "artifact")),
            artifact=path.name,
        )
        if (
            PurePosixPath(name).name in {"LICENSE", NOTICES, "METADATA", "PKG-INFO"}
            or name == PRIMITIVES + "manifest.json"
        ):
            metadata[name] = data
    required = {"corpus-manifest.json", "LICENSE"}
    if kind != "corpus":
        required = set(gate.production) | {PRIMITIVES + "manifest.json"}
        required.update(INSTALL_ASSETS.values() if kind == "wheel" else INSTALL_ASSETS)
    if kind == "sdist":
        required.update({PROJECT, "README.md", "LICENSE", NOTICES, "PKG-INFO"})
        if pkg_info := metadata.get("PKG-INFO"):
            message = BytesHeaderParser(policy=policy.default).parsebytes(pkg_info)
            if message.get("License-Expression", message.get("License")) != LICENSE:
                report("PKG-INFO", "archive-metadata", "sdist does not declare MulanPSL-2.0")
    elif kind == "wheel":
        candidates = [name for name in metadata if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)]
        if len(candidates) != 1:
            report("*.dist-info/METADATA", "archive-metadata", "Expected one wheel METADATA file")
        else:
            name = candidates[0]
            root = name.rsplit("/", 1)[0]
            required.update({f"{root}/WHEEL", f"{root}/RECORD"})
            message = BytesHeaderParser(policy=policy.default).parsebytes(metadata[name])
            if message.get("License-Expression", message.get("License")) != LICENSE:
                report(name, "archive-metadata", "Wheel does not declare MulanPSL-2.0")
            for filename in ("LICENSE", NOTICES):
                choices = {f"{root}/licenses/{filename}", f"{root}/{filename}", filename}
                if not files & choices:
                    report(name, "archive-license", f"Wheel is missing {filename}")
    if manifest := metadata.get(PRIMITIVES + "manifest.json"):
        tables = json.loads(manifest)["tables"]
        if not tables:
            report(
                PRIMITIVES + "manifest.json", "archive-assets", "Primitives manifest has no tables"
            )
        for row in tables.values():
            required.add(PRIMITIVES + normalized(row["file"]))
    for name in sorted(required - files):
        report(name, "archive-assets", "Required runtime or release asset missing")
    for name, data in metadata.items():
        if PurePosixPath(name).name == "LICENSE" and not valid_license(decode(data) or ""):
            report(name, "archive-license", "Incomplete Mulan PSL v2 terms")
        elif PurePosixPath(name).name == NOTICES and not data.strip():
            report(name, "archive-license", "Third-party notices file is empty")


FIXES = {
    "private-ip": "Replace site addresses with documentation addresses or inject them at runtime.",
    "personal-path": "Use a relative path, a home variable, or a synthetic account.",
    "internal-host": "Use a reserved example hostname or runtime configuration.",
    "corporate-email": "Obtain clearance or use an approved public identity.",
    "employee-id": "Use a public or explicitly invented identifier.",
    "secret": "Rotate active credentials and remove the value from release refs.",
    "cann-content": "Remove restricted SDK content and verify the native allowlist.",
    "cann-unapproved": "Verify provenance and obtain CANN clearance or remove the member.",
    "source-header": "Add the approved header at the canonical source or generator.",
    "third-party-notice": "Record provenance and license terms in the release notices.",
    "wheel-license-file": "Include the notice as a license file and verify the wheel.",
    "notice-path": "Point the notice to the current source and bundled data paths.",
}


def public_finding(item: Finding) -> Finding:
    name = item.file
    label = item.artifact
    if path_hits(name):
        fingerprint = hashlib.sha256(os.fsencode(name)).hexdigest()[:12]
        name = f"<sensitive filename redacted {fingerprint}>"
    if path_hits(label):
        label = "<sensitive artifact filename redacted>"
    return Finding(item.scope, name, item.hit, item.commits, label)


def markdown(
    audit: Audit,
    findings: list[Finding],
    history_enabled: bool,
    artifacts: list,
    *,
    preview: bool = False,
) -> str:
    lines = [
        "# Track 4 OSS release audit",
        "",
        f"Revision `{audit.head}`",
        "",
        f"Scanner verdict **{'FAIL' if findings else 'PASS'}**",
        "",
        "Pattern matches for private data require provenance review, especially in fixtures.",
        "",
        "| Check | Scope | Findings |",
        "| --- | --- | ---: |",
    ]
    scopes = (
        ("Tracked files", f"{audit.counts['tracked_paths']} paths", {"tracked"}),
        (
            "Reachable history",
            (
                f"{audit.counts['history_commit_objects']} commits and "
                f"{audit.counts['history_blob_objects']} distinct blobs"
            )
            if history_enabled
            else "Skipped",
            {"history-file", "history-metadata", "history-message"},
        ),
        (
            "Distribution archives",
            f"{len(artifacts)} supplied" if artifacts else "Skipped",
            {"artifact"},
        ),
        (
            "Licenses and build rules",
            f"{audit.counts['source_headers']} source headers and "
            f"{audit.counts['dependency_declarations']} dependency declarations",
            {"license", "packaging-static"},
        ),
    )
    for title, count, group in scopes:
        lines.append(f"| {title} | {count} | {sum(row.scope in group for row in findings)} |")
    shown = sorted(findings, key=lambda row: row.hit.severity)[:10] if preview else findings
    for scope in sorted({row.scope for row in shown}):
        lines.extend(("", f"## {scope}", ""))
        for row in (item for item in shown if item.scope == scope):
            location = f"{row.file}:{row.hit.line}"
            first = row.commits[0] if row.commits else row.artifact
            where = f"{first}:{location}" if first else location
            fix = FIXES.get(row.hit.rule, "Correct the release input and rerun the audit.")
            line = f"- **{row.hit.severity} {row.hit.rule}** `{where}`. {row.hit.evidence}. {fix}"
            lines.append(line[:317] + "..." if preview and len(line) > 320 else line)
            if not preview and len(row.commits) > 1:
                lines.append(
                    f"  Also present at `{location}` in "
                    + ", ".join(f"`{commit}`" for commit in row.commits[1:])
                    + "."
                )
    if preview and findings:
        lines.extend(("", f"Showing {len(shown)} of {len(findings)} findings. Use --full, -o, or --json-out for the full report."))
    return "\n".join(lines) + "\n"


def _tar_artifact_kind(path: Path) -> str:
    return "corpus" if path.name.startswith("mindie-corpora-") and path.name.endswith(".tar.gz") else "sdist"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--scan-history", action="store_true")
    parser.add_argument("--wheel", type=Path, action="append", default=[])
    parser.add_argument("--sdist", type=Path, action="append", default=[])
    parser.add_argument("--dist-dir", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("-o", type=Path, metavar="REPORT", help="Write a Markdown audit report")
    parser.add_argument("--full", action="store_true", help="Print the full Markdown audit report")
    args = parser.parse_args()
    audit = Audit()
    artifacts = [(path, "wheel") for path in args.wheel]
    artifacts.extend((path, _tar_artifact_kind(path)) for path in args.sdist)
    try:
        manifest = json.loads((args.repo / FIREWALL).read_bytes())
        gate = Firewall(manifest)
        symbols = manifest.get("denied_symbols", ())
        denied_symbols = (
            re.compile(r"\b(?:" + "|".join(map(re.escape, symbols)) + r")\b") if symbols else None
        )
        audit.head = git(args.repo, "rev-parse", "HEAD").decode("ascii").strip()
        documents = tracked(args.repo, audit, gate, denied_symbols)
        if args.scan_history:
            history(args.repo, audit, gate, denied_symbols)
        config = tomllib.loads(documents[PROJECT])
        license_audit(documents, config, audit)
        static_packaging(documents, config, audit)
        if args.dist_dir:
            if not args.dist_dir.is_dir():
                raise ValueError("Distribution directory is missing")
            discovered = [(p, "wheel") for p in args.dist_dir.glob("*.whl")]
            discovered += [
                (p, _tar_artifact_kind(p))
                for p in args.dist_dir.glob("*.tar.gz")
                if not p.name.endswith("-wheelhouse.tar.gz")
            ]
            project = config["project"]["name"].replace("-", "_")
            discovered += [(p, "wheel") for p in args.dist_dir.glob(f"wheelhouse/{project}-*.whl")]
            if not discovered:
                raise ValueError("Distribution directory contains no release archives")
            artifacts.extend(discovered)
        artifacts = sorted({(path.resolve(), kind) for path, kind in artifacts})
        for path, kind in artifacts:
            try:
                artifact(path, kind, audit, gate, denied_symbols)
            except (OSError, KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
                audit.record(
                    "artifact",
                    "<archive>",
                    [
                        Hit(
                            1,
                            "scan-input",
                            "P1",
                            f"Archive audit incomplete ({type(exc).__name__})",
                        )
                    ],
                    artifact=path.name,
                )
    except (OSError, KeyError, ValueError) as exc:
        audit.record(
            "scan",
            "<input>",
            [Hit(1, "scan-input", "P1", f"Repository audit incomplete ({type(exc).__name__})")],
        )
    findings = sorted({public_finding(item) for item in audit.findings})
    if args.o:
        report = markdown(audit, findings, args.scan_history, artifacts)
        args.o.write_text(report, encoding="utf-8", newline="\n")
    if args.json_out:
        payload = {
            "head": audit.head,
            "counts": audit.counts,
            "passed": not findings,
            "findings": [asdict(finding) for finding in findings],
        }
        args.json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n"
        )
    print(markdown(audit, findings, args.scan_history, artifacts, preview=not args.full), end="")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
