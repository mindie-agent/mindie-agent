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

"""[Role] 8th CI gate: enforce enterprise network, TLS, CA/proxy, P2.8 SKILL.md, and doc_ref anchor invariants.

[Invariants]
- ENT001: Zero silent/unconditional TLS verification bypasses (`verify=False`, `_create_unverified_context`,
  `ServerCertificateValidationCallback`) and zero forced `http.sslBackend=schannel` EVERYWHERE;
  zero `CERT_NONE`, `--insecure`, `curl -k`, `SkipCertificateCheck`, or `http.sslVerify=false` outside
  explicit user opt-in net gatekeepers (`core/net.py`, `scripts/install.py`, `install.sh`, `install.ps1`,
  `install/cli.py`, `knowledge/git_host.py`), where opt-in MUST be gated by `MINDIE_INSECURE_TLS`/`insecure_tls`.
- ENT002: Zero raw `urllib.request.urlopen()` or unguarded `ssl.create_default_context()` outside
  sole L1 gatekeeper `mindie_agent/core/net.py` (and standalone `scripts/install.py`).
- ENT003: Zero hardcoded GitHub default org URLs (`github.com/Ascend/`, `github.com/mindie-agent/`)
  or `default="github"` CLI defaults contradicting single-repo GitCode authority.
- ENT004: Strict `P2.8` runtime `SKILL.md` / `SKILL.md.tmpl` budget (`<= 20` lines, `<= 600` tokens,
  0 enterprise/install prose) and 0 enterprise/install prose in `skills/**/SKILL.md`.
- ENT005: 100% of `doc_ref` `#anchors` referenced in `core/net.py` & `scripts/install.py` exist
  verbatim in `docs/install/enterprise-network.md`.
- ENT006: `scripts/release/build_release.py` locks core wheelhouse deps (`pyyaml`, `packaging`).
[Timeouts & Locks] Pure read-only static scan (<0.3s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

MAX_RUNTIME_SKILL_LINES: int = 20
MAX_RUNTIME_SKILL_TOKENS: int = 600

_NET_GATEKEEPER_PATHS: frozenset[str] = frozenset(
    {
        'mindie_agent/core/net.py',
        "scripts/install.py",
    }
)

_INSECURE_TLS_OPT_IN_GATEKEEPERS: frozenset[str] = frozenset(
    {
        'mindie_agent/core/net.py',
        "scripts/install.py",
        "install.sh",
        "install.ps1",
        'mindie_agent/install/cli.py',
        'mindie_agent/knowledge/git_host.py',
    }
)

_ALWAYS_FORBIDDEN_TLS_STR_RE = re.compile(
    r"(?:http\.sslbackend\s*=\s*schannel|sslbackend\s*=\s*schannel)",
    re.IGNORECASE,
)
_GATED_OPT_IN_TLS_STR_RE = re.compile(
    r"(?:--insecure\b|http\.sslverify\s*=\s*false|sslverify\s*=\s*false)",
    re.IGNORECASE,
)
_ALWAYS_FORBIDDEN_SHELL_RE = re.compile(
    r"(?:ServerCertificateValidationCallback|http\.sslBackend\s*=\s*schannel|sslBackend\s*=\s*schannel)",
    re.IGNORECASE,
)
_GATED_OPT_IN_SHELL_RE = re.compile(
    r"(?:--insecure\b|\bcurl\b[^\n#]*\s-[A-Za-z]*k\b|SkipCertificateCheck|http\.sslVerify\s*=\s*false)",
    re.IGNORECASE,
)
_SHELL_COND_START_RE = re.compile(r"^(?:if\b|elif\b|case\b|switch\b)", re.IGNORECASE)
_SHELL_COND_END_RE = re.compile(r"^(?:fi\b|esac\b|\})", re.IGNORECASE)
_SHELL_OPT_IN_REF_RE = re.compile(r"(?:MINDIE_INSECURE_TLS|INSECURE_TLS|\$Insecure|--insecure\))", re.IGNORECASE)
_SHELL_CAT_HEREDOC_RE = re.compile(r"\bcat\s+<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")
_FORBIDDEN_GITHUB_URL_RE = re.compile(
    r"https?://(?:www\.)?github\.com/(?:Ascend|mindie-agent)/",
    re.IGNORECASE,
)
_SKILL_ENTERPRISE_PROSE_RE = re.compile(
    r"(?:--ca-bundle|--airgap|--bundle-dir|\bHTTPS_PROXY\b|\bHTTP_PROXY\b|\bSSL_CERT_FILE\b|"
    r"\bSHA256SUMS\b|enterprise-network\.md|\binstall\.sh\b|\binstall\.ps1\b)",
)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[^\s\u4e00-\u9fff]+")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_EXPLICIT_ANCHOR_RE = re.compile(r"\{#([a-z0-9_-]+)\}|<a\s+[^>]*id=[\"']([a-z0-9_-]+)[\"']", re.IGNORECASE)
_ANCHOR_REF_RE = re.compile(r"(?:enterprise-network\.md|_DOC_BASE\}?)#([a-z0-9][a-z0-9_-]*)")


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def scan_python_source(source: str, rel: str) -> list[str]:
    """AST-scan a Python production module for ENT001, ENT002, and ENT003 violations."""
    norm_rel = rel.replace("\\", "/")
    tree = ast.parse(source, filename=norm_rel)
    doc_ids = _docstring_node_ids(tree)
    hits: list[tuple[int, str]] = []

    # Track aliases for urllib.request.urlopen and ssl.create_default_context
    urlopen_names: set[str] = set()
    ssl_ctx_names: set[str] = set()
    ssl_mods: set[str] = {"ssl"}
    urllib_req_mods: set[str] = {"urllib.request"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                as_name = alias.asname or alias.name
                if alias.name == "ssl":
                    ssl_mods.add(as_name)
                elif alias.name == "urllib.request":
                    urllib_req_mods.add(as_name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                as_name = alias.asname or alias.name
                if node.module == "urllib.request" and alias.name == "urlopen":
                    urlopen_names.add(as_name)
                elif node.module == "urllib" and alias.name == "request":
                    urllib_req_mods.add(as_name)
                elif node.module == "ssl" and alias.name in ("create_default_context", "_create_default_https_context"):
                    ssl_ctx_names.add(as_name)

    is_gatekeeper = norm_rel in _NET_GATEKEEPER_PATHS
    is_opt_in_gatekeeper = norm_rel in _INSECURE_TLS_OPT_IN_GATEKEEPERS

    parent_map: dict[int, ast.AST] = {}
    has_opt_in_gate = False
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent
        if isinstance(parent, ast.Constant) and isinstance(parent.value, str) and id(parent) not in doc_ids:
            if "MINDIE_INSECURE_TLS" in parent.value or "insecure_tls" in parent.value:
                has_opt_in_gate = True
        elif (
            isinstance(parent, ast.Name) and parent.id in ("MINDIE_INSECURE_TLS", "insecure_tls")
        ) or (isinstance(parent, ast.arg) and parent.arg == "insecure_tls"):
            has_opt_in_gate = True

    def _inside_if(target: ast.AST) -> bool:
        cur: ast.AST | None = parent_map.get(id(target))
        while cur is not None:
            if isinstance(cur, ast.If):
                return True
            cur = parent_map.get(id(cur))
        return False

    for node in ast.walk(tree):
        # ENT001: Always ban _create_unverified_context / verify=False / schannel everywhere;
        # ban CERT_NONE / --insecure / sslVerify=false outside explicit opt-in gatekeepers or when unguarded.
        if isinstance(node, ast.Attribute) and node.attr == "_create_unverified_context":
            hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden TLS bypass symbol `{node.attr}`"))
        elif isinstance(node, ast.Name) and node.id == "_create_unverified_context":
            hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden TLS bypass symbol `{node.id}`"))
        elif (isinstance(node, ast.Attribute) and node.attr == "CERT_NONE") or (
            isinstance(node, ast.Name) and node.id == "CERT_NONE"
        ):
            if not (is_opt_in_gatekeeper and has_opt_in_gate and _inside_if(node)):
                hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden TLS bypass symbol `CERT_NONE`"))
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden `verify=False` TLS bypass"))
                # ENT003: CLI default="github"
                if (
                    kw.arg == "default"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and kw.value.value.lower() == "github"
                    and _dotted(node.func).endswith("add_argument")
                ):
                    hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT003: CLI option defaults to `github` instead of `gitcode`"))

            # ENT002: raw urllib.request.urlopen / ssl.create_default_context outside core/net.py
            if not is_gatekeeper:
                func_dotted = _dotted(node.func)
                if (
                    (isinstance(node.func, ast.Name) and node.func.id in urlopen_names)
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "urlopen" and _dotted(node.func.value) in urllib_req_mods)
                ):
                    hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT002: raw `{func_dotted}()` bypasses `core.net` CA/proxy/airgap policy"))
                if (
                    (isinstance(node.func, ast.Name) and node.func.id in ssl_ctx_names)
                    or (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr in ("create_default_context", "_create_default_https_context")
                        and _dotted(node.func.value) in ssl_mods
                    )
                ):
                    hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT002: raw `{func_dotted}()` bypasses `core.net.build_ssl_context()`"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if _ALWAYS_FORBIDDEN_TLS_STR_RE.search(node.value):
                hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden schannel flag in string literal"))
            elif _GATED_OPT_IN_TLS_STR_RE.search(node.value) and not (is_opt_in_gatekeeper and has_opt_in_gate):
                hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT001: forbidden TLS/schannel flag in string literal"))
            if _FORBIDDEN_GITHUB_URL_RE.search(node.value):
                hits.append((node.lineno, f"{norm_rel}:{node.lineno}: ENT003: hardcoded GitHub org default URL `{node.value[:80]}`"))

    hits.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in hits]


def scan_script_text(text: str, rel: str) -> list[str]:
    """Scan shell/PowerShell wrapper scripts for ENT001 TLS bypasses (skipping comments & cat help heredocs)."""
    norm_rel = rel.replace("\\", "/")
    is_opt_in_gatekeeper = norm_rel in _INSECURE_TLS_OPT_IN_GATEKEEPERS
    code_lines: list[tuple[int, str, str]] = []
    heredoc_end: str | None = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if heredoc_end is not None:
            if line.strip() == heredoc_end:
                heredoc_end = None
            continue
        if not stripped or stripped.startswith("#"):
            continue
        hd_match = _SHELL_CAT_HEREDOC_RE.search(line)
        if hd_match is not None:
            heredoc_end = hd_match.group(1)
            continue
        code_lines.append((lineno, line, stripped))
    has_opt_in_gate = any("MINDIE_INSECURE_TLS" in line for _, line, _ in code_lines)

    hits: list[str] = []
    cond_depth = 0
    for lineno, line, stripped in code_lines:
        if _SHELL_COND_END_RE.match(stripped):
            cond_depth = max(0, cond_depth - 1)
        is_cond_start = bool(_SHELL_COND_START_RE.match(stripped))
        if _ALWAYS_FORBIDDEN_SHELL_RE.search(line):
            hits.append(f"{rel}:{lineno}: ENT001: forbidden TLS bypass or schannel flag in script")
        elif _GATED_OPT_IN_SHELL_RE.search(line):
            gated = (
                is_opt_in_gatekeeper
                and has_opt_in_gate
                and (cond_depth > 0 or is_cond_start or bool(_SHELL_OPT_IN_REF_RE.search(line)))
            )
            if not gated:
                hits.append(f"{rel}:{lineno}: ENT001: forbidden TLS bypass or schannel flag in script")
        if is_cond_start and not re.search(r"\b(?:fi|esac)\b", stripped):
            cond_depth += 1
    return hits


def check_skill_p28(root: Path) -> list[str]:
    """ENT004: Enforce P2.8 SKILL.md <=20L/<=600tok & zero enterprise/install prose."""
    violations: list[str] = []
    runtime_skills: list[Path] = []
    gen_dir = root / "plugins" / "generated"
    if gen_dir.is_dir():
        runtime_skills.extend(sorted(gen_dir.rglob("SKILL.md")))
    tmpl = root / "plugins" / "templates" / "SKILL.md.tmpl"
    if tmpl.is_file():
        runtime_skills.append(tmpl)

    for skill in runtime_skills:
        rel = skill.relative_to(root).as_posix()
        text = skill.read_text(encoding="utf-8")
        is_resident_skill = (
            skill == tmpl
            or rel.endswith("/skills/mindie-agent/SKILL.md")
        )
        if is_resident_skill:
            lines = text.splitlines()
            tokens = len(_TOKEN_RE.findall(text))
            if len(lines) > MAX_RUNTIME_SKILL_LINES:
                violations.append(
                    f"{rel}: ENT004: {len(lines)} lines exceeds P2.8 budget <= {MAX_RUNTIME_SKILL_LINES}"
                )
            if tokens > MAX_RUNTIME_SKILL_TOKENS:
                violations.append(
                    f"{rel}: ENT004: ~{tokens} tokens exceeds P2.8 budget <= {MAX_RUNTIME_SKILL_TOKENS}"
                )
        m = _SKILL_ENTERPRISE_PROSE_RE.search(text)
        if m is not None:
            violations.append(f"{rel}: ENT004: P2.8 violation — enterprise/install token `{m.group(0)}` in runtime SKILL.md")

    skills_dir = root / "skills"
    if skills_dir.is_dir():
        for skill in sorted(skills_dir.rglob("SKILL.md")):
            rel = skill.relative_to(root).as_posix()
            text = skill.read_text(encoding="utf-8")
            m = _SKILL_ENTERPRISE_PROSE_RE.search(text)
            if m is not None:
                violations.append(f"{rel}: ENT004: P2.8 violation — enterprise/install token `{m.group(0)}` in skill")
    return violations


def _slugify_heading(raw_heading: str) -> str:
    cleaned = re.sub(r"\{#[^}]+\}", "", raw_heading).strip().lower()
    cleaned = re.sub(r"[`*_~]", "", cleaned)
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned).strip("-")
    return cleaned


def _extract_markdown_anchors(doc_text: str) -> set[str]:
    anchors: set[str] = set()
    for line in doc_text.splitlines():
        for m in _EXPLICIT_ANCHOR_RE.finditer(line):
            aid = (m.group(1) or m.group(2) or "").strip().lower()
            if aid:
                anchors.add(aid)
        hm = _HEADING_RE.match(line)
        if hm:
            slug = _slugify_heading(hm.group(1))
            if slug:
                anchors.add(slug)
    return anchors


def _extract_referenced_anchors(py_path: Path) -> set[str]:
    if not py_path.is_file():
        return set()
    source = py_path.read_text(encoding="utf-8")
    anchors = set(_ANCHOR_REF_RE.findall(source))

    # Also capture anchors passed to `_make(..., "<anchor>", ...)` in classify_network_failure
    tree = ast.parse(source, filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func) == "_make" and len(node.args) >= 4:
            arg3 = node.args[3]
            if isinstance(arg3, ast.Constant) and isinstance(arg3.value, str) and arg3.value:
                anchors.add(arg3.value.strip().lower())
    return anchors


def check_doc_ref_anchors(root: Path) -> list[str]:
    """ENT005: Verify 100% of `doc_ref` #anchors in core/net.py & scripts/install.py exist in enterprise-network.md."""
    referenced: set[str] = set()
    for rel in ('mindie_agent/core/net.py', "scripts/install.py"):
        referenced.update(_extract_referenced_anchors(root / rel))
    if not referenced:
        return []

    doc_path = root / "docs" / "install" / "enterprise-network.md"
    if not doc_path.is_file():
        return [
            f"docs/install/enterprise-network.md: ENT005: missing enterprise-network doc required by {len(referenced)} doc_ref anchor(s): {sorted(referenced)}"
        ]

    available = _extract_markdown_anchors(doc_path.read_text(encoding="utf-8"))
    missing = sorted(a for a in referenced if a.lower() not in available)
    return [
        f"docs/install/enterprise-network.md: ENT005: missing doc_ref anchor `#{anchor}`"
        for anchor in missing
    ]


def check_build_release_wheelhouse(root: Path) -> list[str]:
    """ENT006: Verify build_release.py declares pyyaml & packaging in REQUIRED_CORE_DEPS."""
    br = root / "scripts" / "release" / "build_release.py"
    if not br.is_file():
        return []
    text = br.read_text(encoding="utf-8")
    violations: list[str] = []
    if '"pyyaml"' not in text.lower() or '"packaging"' not in text.lower():
        violations.append("scripts/release/build_release.py: ENT006: REQUIRED_CORE_DEPS must lock both `pyyaml` and `packaging`")
    return violations


def check_repo(root: Path) -> list[str]:
    """Run all 6 enterprise network invariant checks (ENT001-006) across the repository."""
    violations: list[str] = []
    src_dir = root / "mindie_agent"
    if src_dir.is_dir():
        for py in sorted(src_dir.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            violations.extend(scan_python_source(py.read_text(encoding="utf-8"), py.relative_to(root).as_posix()))

    install_py = root / "scripts" / "install.py"
    if install_py.is_file():
        violations.extend(scan_python_source(install_py.read_text(encoding="utf-8"), "scripts/install.py"))

    for script_name in ("install.sh", "install.ps1"):
        sp = root / script_name
        if sp.is_file():
            violations.extend(scan_script_text(sp.read_text(encoding="utf-8"), script_name))

    violations.extend(check_skill_p28(root))
    violations.extend(check_doc_ref_anchors(root))
    violations.extend(check_build_release_wheelhouse(root))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="8th CI gate: enforce enterprise TLS, CA/proxy, P2.8 SKILL.md, and doc_ref anchor invariants."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    violations = check_repo(root)
    if violations:
        sys.stderr.write(f"check_enterprise_net_invariants violations ({len(violations)}):\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_enterprise_net_invariants: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
