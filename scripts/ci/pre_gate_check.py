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

"""[Role] Fast one-shot pre-Red-Team mechanical CI gate runner (<= 5s).

[Invariants]
- Runs syntax compile, LF EOL, license headers (--fix-headers optional), SFG diff-delta,
  DFX/safety AST checks, monorepo isolation, ruff lint (when available), docs/AGENTS &
  bilingual H2 parity, L4 asset SHA-256, HostQueue size (+ <1 KiB margin warning),
  sim_hub_dag (when sim/ touched), and git merge-tree in one pass.
- Materializes --target <ref> into an isolated temporary tree via git archive so every
  gate evaluates the exact target snapshot (including pyproject.toml).
- Fails closed (non-zero exit) on any violation; read-only unless --fix-headers is passed.
[Timeouts & Locks] Pure static & git check (<= 5s typical on changed files).
[Side-Effect Policy] Read-only except when --fix-headers explicitly stamps changed files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI_DIR = Path(__file__).resolve().parent
HOST_QUEUE_MAX_BYTES = 98_304
HOST_QUEUE_MARGIN_WARN_BYTES = 1_024
_MAX_AUTO_JOBS = 12
_FENCE_RE = re.compile(r"(^|\n)```[^\n]*\n.*?(\n```(?=\n|$)|$)", re.DOTALL)
_H2_RE = re.compile(r"^##\s+", re.MULTILINE)


def _raise_linux_stack_limit() -> None:
    if not sys.platform.startswith("linux"):
        return
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    target = 64 * 1024 * 1024
    if hard == resource.RLIM_INFINITY:
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_STACK, (target, hard))
    elif hard > 0 and soft < hard:
        clamped = min(target, hard)
        if soft < clamped:
            resource.setrlimit(resource.RLIMIT_STACK, (clamped, hard))


def _ensure_ci_import_path() -> None:
    ci_str = str(CI_DIR)
    if ci_str not in sys.path:
        sys.path.insert(0, ci_str)


@dataclass(frozen=True, slots=True)
class GateResult:
    name: str
    status: str  # "PASS", "FAIL", "SKIP"
    elapsed_s: float
    summary: str
    details: tuple[str, ...] = ()


def _git_run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _git_ref_exists(root: Path, ref: str) -> bool:
    return _git_run(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def _resolve_base_ref(root: Path, requested: str | None) -> str | None:
    if requested:
        if not _git_ref_exists(root, requested):
            raise ValueError(f"Base ref does not resolve to a commit: {requested!r}")
        return requested
    for candidate in ("feat/v0.2.0-dev", "origin/feat/v0.2.0-dev", "HEAD~1", "HEAD"):
        if _git_ref_exists(root, candidate):
            return candidate
    return None


def _collect_changed_paths(
    root: Path,
    base_ref: str | None,
    target_ref: str | None,
    *,
    diff_filter: str = "ACMR",
) -> list[str]:
    if base_ref is None:
        proc = _git_run(root, "ls-files", "--cached", "--others", "--exclude-standard")
        return sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
    if target_ref and target_ref.upper() != "WORKTREE":
        proc = _git_run(
            root, "diff", "--no-renames", "--name-only", f"--diff-filter={diff_filter}", base_ref, target_ref
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or f"git diff failed for {base_ref}..{target_ref}")
        return sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
    tracked = _git_run(root, "diff", "--no-renames", "--name-only", f"--diff-filter={diff_filter}", base_ref)
    if tracked.returncode != 0:
        raise ValueError(tracked.stderr.strip() or f"git diff failed against {base_ref}")
    untracked = _git_run(root, "ls-files", "--others", "--exclude-standard")
    paths = {line.strip() for line in tracked.stdout.splitlines() if line.strip()}
    paths.update(line.strip() for line in untracked.stdout.splitlines() if line.strip())
    return sorted(paths)


@contextlib.contextmanager
def _materialize_target_root(git_root: Path, target_ref: str | None):
    if not target_ref or target_ref.upper() == "WORKTREE":
        yield git_root
        return
    if not _git_ref_exists(git_root, target_ref):
        raise ValueError(f"Target ref does not resolve to a commit: {target_ref!r}")
    with tempfile.TemporaryDirectory(prefix="pre-gate-target-") as tmp:
        tmp_path = Path(tmp)
        tar_path = tmp_path / "target.tar"
        out_dir = tmp_path / "tree"
        out_dir.mkdir(parents=True, exist_ok=True)
        arch = _git_run(git_root, "archive", "--format=tar", f"--output={tar_path}", target_ref)
        if arch.returncode != 0:
            raise ValueError(arch.stderr.strip() or f"git archive failed for {target_ref}")
        kwargs = {"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}
        with tarfile.open(tar_path, "r:") as tf:
            tf.extractall(out_dir, **kwargs)
        yield out_dir


def _read_git_blob(root: Path, ref: str | None, rel: str) -> bytes | None:
    if not ref:
        return None
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{rel}"],
        capture_output=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def _is_license_target(rel: str, check_license_headers: object) -> bool:
    suffix = Path(rel).suffix.lower()
    if suffix not in check_license_headers.ALL_EXTS:  # type: ignore[attr-defined]
        return False
    if "/" in rel:
        top = rel.split("/", 1)[0]
        return top in check_license_headers.TARGET_DIRS  # type: ignore[attr-defined]
    return rel in check_license_headers.ROOT_FILES  # type: ignore[attr-defined]


def _maybe_fix_headers(root: Path, changed: list[str], target_ref: str | None) -> int:
    if target_ref and target_ref.upper() != "WORKTREE":
        return 0
    _ensure_ci_import_path()
    import check_license_headers

    stamped = 0
    for rel in changed:
        if not _is_license_target(rel, check_license_headers):
            continue
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        updated = check_license_headers.apply_license_header(text, path.suffix)
        if updated != text:
            path.write_bytes(updated.encode("utf-8"))
            stamped += 1
    return stamped


def _check_syntax_compile(root: Path, changed: list[str]) -> GateResult:
    t0 = time.monotonic()
    py_changed = [rel for rel in changed if rel.endswith(".py")]
    if not py_changed:
        return GateResult("syntax_compile", "PASS", round(time.monotonic() - t0, 3), "0 changed .py files")
    errors: list[str] = []
    checked = 0
    for rel in py_changed:
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        try:
            compile(path.read_bytes().decode("utf-8"), rel, "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: {exc}")
    elapsed = round(time.monotonic() - t0, 3)
    if errors:
        return GateResult("syntax_compile", "FAIL", elapsed, f"{len(errors)} syntax error(s)", tuple(errors))
    return GateResult("syntax_compile", "PASS", elapsed, f"{checked} changed .py file(s) compile")


def _check_license_on_changed(root: Path, changed: list[str], *, fixed_count: int = 0) -> GateResult:
    t0 = time.monotonic()
    _ensure_ci_import_path()
    import check_license_headers

    violations: list[str] = []
    checked = 0
    for rel in changed:
        if not _is_license_target(rel, check_license_headers):
            continue
        path = root / rel
        if not path.is_file():
            continue
        checked += 1
        suffix = Path(rel).suffix.lower()
        err = check_license_headers.validate_source(path.read_text(encoding="utf-8", errors="replace"), suffix)
        if err is not None:
            violations.append(f"{rel}: {err}")
    elapsed = round(time.monotonic() - t0, 3)
    if violations:
        return GateResult("license_headers", "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations))
    suffix_note = f" ({fixed_count} stamped)" if fixed_count else ""
    return GateResult("license_headers", "PASS", elapsed, f"{checked} changed file(s) clean{suffix_note}")


def _check_sfg_delta(
    git_root: Path,
    effective_root: Path,
    changed: list[str],
    base_ref: str | None,
) -> GateResult:
    t0 = time.monotonic()
    _ensure_ci_import_path()
    import check_no_silent_fallback

    py_changed = [rel for rel in changed if rel.startswith("mindie_agent/") and rel.endswith(".py")]
    if not py_changed:
        return GateResult("no_silent_fallback_delta", "PASS", round(time.monotonic() - t0, 3), "0 changed mindie_agent .py files")

    def _scan_blob(rel: str, blob: bytes) -> list[tuple[str, str, str, str, int, str]]:
        with tempfile.TemporaryDirectory(prefix="pre-gate-sfg-") as tmp:
            tmp_root = Path(tmp)
            dest = tmp_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            findings, _ = check_no_silent_fallback.check_paths(tmp_root, [dest])
            return [
                (item.rule, item.severity, item.symbol, item.snippet, item.line, item.message)
                for item in findings
            ]

    added_hits: list[str] = []
    for rel in py_changed:
        cur_path = effective_root / rel
        if not cur_path.is_file():
            continue
        cur_items = _scan_blob(rel, cur_path.read_bytes())
        base_blob = _read_git_blob(git_root, base_ref, rel)
        base_items = _scan_blob(rel, base_blob) if base_blob is not None else []
        base_counter = Counter((r, sym, snip) for r, _sev, sym, snip, _ln, _msg in base_items)
        for rule, sev, sym, snip, ln, msg in cur_items:
            key = (rule, sym, snip)
            if base_counter[key] > 0:
                base_counter[key] -= 1
            else:
                added_hits.append(f"[{rule}/{sev}] {rel}:{ln} ({sym}): {msg}")

    elapsed = round(time.monotonic() - t0, 3)
    if added_hits:
        return GateResult("no_silent_fallback_delta", "FAIL", elapsed, f"{len(added_hits)} new SFG hit(s)", tuple(added_hits))
    return GateResult("no_silent_fallback_delta", "PASS", elapsed, f"{len(py_changed)} changed file(s), 0 new SFG hits")


def _check_zero_fallback_hard_gates(
    git_root: Path,
    effective_root: Path,
    changed: list[str],
    base_ref: str | None,
) -> GateResult:
    t0 = time.monotonic()
    _ensure_ci_import_path()
    import check_zero_fallback_hard_gates

    targets = [rel for rel in changed if rel.endswith((".py", ".json", ".md"))]
    added = check_zero_fallback_hard_gates.scan_diff_ratchet(git_root, effective_root, targets, base_ref)
    elapsed = round(time.monotonic() - t0, 3)
    if added:
        details = tuple(
            f"[{f.rule}:{f.severity}] {f.path}:{f.line} ({f.symbol}) -> {f.message}" for f in added[:50]
        )
        return GateResult(
            "zero_fallback_hard_gates",
            "FAIL",
            elapsed,
            f"{len(added)} hard-gate violation(s) in changed files",
            details,
        )
    return GateResult(
        "zero_fallback_hard_gates",
        "PASS",
        elapsed,
        f"{len(targets)} changed file(s), 0 new ZH001..ZH010 hits",
    )


def _check_lf(root: Path, changed: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    _ensure_ci_import_path()
    import check_lf_eol

    if full_scan or not changed:
        violations = check_lf_eol.check_repo(root)
    else:
        violations = []
        for rel in changed:
            path = root / rel
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix.lower() in check_lf_eol.EXEMPT_SUFFIXES:
                continue
            data = path.read_bytes()
            if check_lf_eol._is_binary(path, data[:8192]):
                continue
            if b"\r\n" in data:
                violations.append(rel)
    elapsed = round(time.monotonic() - t0, 3)
    if violations:
        return GateResult("lf_eol", "FAIL", elapsed, f"{len(violations)} CRLF file(s)", tuple(violations))
    return GateResult("lf_eol", "PASS", elapsed, "all checked files LF")


def _count_h2(text: str) -> int:
    stripped = _FENCE_RE.sub("\n", text)
    return len(_H2_RE.findall(stripped))


def _check_bilingual_h2_parity(root: Path, changed: list[str]) -> GateResult:
    t0 = time.monotonic()
    checked_pairs: set[tuple[str, str]] = set()
    violations: list[str] = []
    for rel in changed:
        if not rel.endswith(".md"):
            continue
        if rel.startswith(("docs/archive/", "docs/releases/")):
            continue
        pair = (rel[:-6] + ".md", rel) if rel.endswith(".en.md") else (rel, rel[:-3] + ".en.md")
        if pair in checked_pairs:
            continue
        zh_path, en_path = root / pair[0], root / pair[1]
        if not zh_path.is_file() or not en_path.is_file():
            continue
        checked_pairs.add(pair)
        zh_h2 = _count_h2(zh_path.read_text(encoding="utf-8", errors="replace"))
        en_h2 = _count_h2(en_path.read_text(encoding="utf-8", errors="replace"))
        if zh_h2 != en_h2:
            violations.append(f"{pair[0]} ({zh_h2} H2) != {pair[1]} ({en_h2} H2)")
    elapsed = round(time.monotonic() - t0, 3)
    if violations:
        return GateResult("bilingual_h2_parity", "FAIL", elapsed, f"{len(violations)} mismatch(es)", tuple(violations))
    return GateResult("bilingual_h2_parity", "PASS", elapsed, f"{len(checked_pairs)} pair(s) matched")


def _check_docs_and_agents(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    md_changed = [
        rel
        for rel in changed_all
        if rel == "AGENTS.md"
        or rel.endswith("/AGENTS.md")
        or rel.startswith("README")
        or (rel.startswith("docs/") and rel.endswith(".md"))
    ]
    if not full_scan and not md_changed:
        return GateResult("docs_and_agents", "SKIP", round(time.monotonic() - t0, 3), "docs/AGENTS unchanged")
    _ensure_ci_import_path()
    import check_docs_and_agents

    if full_scan:
        violations = check_docs_and_agents.check_repo(root)
    else:
        violations = []
        if any(rel == "AGENTS.md" or rel.endswith("/AGENTS.md") for rel in md_changed):
            violations.extend(check_docs_and_agents._check_agents_budget(root))
        for rel in md_changed:
            md_path = root / rel
            if md_path.is_file() and not rel.startswith("docs/archive/"):
                violations.extend(check_docs_and_agents._check_markdown_file(md_path, root))
        if any(rel.startswith("docs/archive/") for rel in md_changed):
            violations.extend(check_docs_and_agents._check_archive_dir(root))
    elapsed = round(time.monotonic() - t0, 3)
    if violations:
        return GateResult("docs_and_agents", "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations[:20]))
    return GateResult("docs_and_agents", "PASS", elapsed, f"{len(md_changed)} doc/AGENTS file(s) clean")


def _check_assets_sha256(root: Path) -> GateResult:
    t0 = time.monotonic()
    _ensure_ci_import_path()
    import check_data_sha256

    baseline = root / "scripts/ci/l4_asset_baseline.json"
    deltas_path = root / "scripts/ci/l4_asset_deltas.json"
    has_asset_dir = any((root / r).is_dir() for r in check_data_sha256.ASSET_ROOTS)
    if not baseline.is_file() and not has_asset_dir:
        return GateResult("data_sha256", "SKIP", round(time.monotonic() - t0, 3), "no asset inventory in root")
    try:
        expected, deltas = check_data_sha256.load_lock(baseline, deltas_path)
        names = (
            p.relative_to(root).as_posix()
            for r in check_data_sha256.ASSET_ROOTS
            if (root / r).is_dir()
            for p in (root / r).rglob("*.json")
        )
        check_data_sha256.verify(expected, names, lambda name: (root / name).read_bytes(), "checkout")
    except TimeoutError:
        raise
    except (OSError, KeyError, ValueError) as exc:
        hint = check_data_sha256._format_fail_hint(exc).strip()
        details = (str(exc), *([hint] if hint else []))
        return GateResult("data_sha256", "FAIL", round(time.monotonic() - t0, 3), str(exc), details)
    return GateResult("data_sha256", "PASS", round(time.monotonic() - t0, 3), f"{len(expected)} paths, {deltas} deltas")


def _check_monorepo(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    if not (root / "mindie_agent").is_dir():
        return GateResult("monorepo_isolation", "SKIP", round(time.monotonic() - t0, 3), "no mindie_agent/ in root")
    relevant = full_scan or any(
        (rel.startswith("mindie_agent/") and rel.endswith(".py")) or rel == "pyproject.toml"
        for rel in changed_all
    )
    if not relevant:
        return GateResult("monorepo_isolation", "SKIP", round(time.monotonic() - t0, 3), "mindie_agent .py unchanged (pass --full to force)")
    _ensure_ci_import_path()
    _raise_linux_stack_limit()
    import check_monorepo_isolation

    try:
        index, findings = check_monorepo_isolation.inspect(root)
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, SyntaxError) as exc:
        return GateResult("monorepo_isolation", "FAIL", round(time.monotonic() - t0, 3), str(exc), (str(exc),))
    elapsed = round(time.monotonic() - t0, 3)
    if findings:
        return GateResult("monorepo_isolation", "FAIL", elapsed, f"{len(findings)} finding(s)", tuple(findings[:20]))
    scanned = len(index["modules"])
    return GateResult("monorepo_isolation", "PASS", elapsed, f"{scanned} module(s) clean")


def _check_win_no_window_scoped(
    root: Path, changed_acmr: list[str], check_win_no_window: object
) -> GateResult:
    t0 = time.monotonic()
    py_changed = [
        rel
        for rel in changed_acmr
        if rel.startswith("mindie_agent/")
        and rel.endswith(".py")
        and rel not in check_win_no_window.ALLOWED_PROCESS_MODULES  # type: ignore[attr-defined]
        and (root / rel).is_file()
    ]
    plugins_changed = any(rel.startswith("plugins/") for rel in changed_acmr)
    if not py_changed and not plugins_changed:
        return GateResult("win_no_window", "PASS", round(time.monotonic() - t0, 3), "0 changed target files")
    violations: list[str] = []
    for rel in py_changed:
        p = root / rel
        try:
            if rel in check_win_no_window.REMOTE_LINUX_STANDALONE_PAYLOADS:  # type: ignore[attr-defined]
                violations.extend(check_win_no_window._scan_standalone_remote_payload(p, rel))  # type: ignore[attr-defined]
            else:
                violations.extend(check_win_no_window._scan_python_file(p, rel))  # type: ignore[attr-defined]
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
    if plugins_changed and (root / "plugins").is_dir():
        violations.extend(check_win_no_window._scan_plugins(root / "plugins", root))  # type: ignore[attr-defined]
    elapsed = round(time.monotonic() - t0, 3)
    count_label = len(py_changed) + (1 if plugins_changed else 0)
    if violations:
        return GateResult("win_no_window", "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations[:20]))
    return GateResult("win_no_window", "PASS", elapsed, f"{count_label} changed target(s) clean")


def _check_enterprise_net_scoped(
    root: Path,
    changed_acmr: list[str],
    changed_all: list[str],
    ent: object,
) -> GateResult:
    t0 = time.monotonic()
    py_files = [
        rel
        for rel in changed_acmr
        if (rel.startswith("mindie_agent/") and rel.endswith(".py")) or rel == "scripts/install.py"
    ]
    shell_files = [rel for rel in changed_acmr if rel in {"install.sh", "install.ps1"}]
    skill_touched = any(rel.startswith("skills/") for rel in changed_all)
    doc_ref_touched = any(rel.startswith(("mindie_agent/", "docs/")) for rel in changed_all)
    wheelhouse_touched = "scripts/release/build_release.py" in changed_all
    if not any([py_files, shell_files, skill_touched, doc_ref_touched, wheelhouse_touched]):
        return GateResult("enterprise_net_invariants", "PASS", round(time.monotonic() - t0, 3), "0 changed target files")

    violations: list[str] = []
    for rel in py_files:
        p = root / rel
        if not p.is_file():
            continue
        try:
            violations.extend(ent.scan_python_source(p.read_text(encoding="utf-8", errors="replace"), rel))  # type: ignore[attr-defined]
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
    for rel in shell_files:
        p = root / rel
        if p.is_file():
            violations.extend(ent.scan_script_text(p.read_text(encoding="utf-8", errors="replace"), rel))  # type: ignore[attr-defined]
    if skill_touched:
        violations.extend(ent.check_skill_p28(root))  # type: ignore[attr-defined]
    if doc_ref_touched:
        violations.extend(ent.check_doc_ref_anchors(root))  # type: ignore[attr-defined]
    if wheelhouse_touched:
        violations.extend(ent.check_build_release_wheelhouse(root))  # type: ignore[attr-defined]

    elapsed = round(time.monotonic() - t0, 3)
    if violations:
        return GateResult("enterprise_net_invariants", "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations[:20]))
    return GateResult("enterprise_net_invariants", "PASS", elapsed, "changed enterprise net targets clean")


def _scan_changed_or_full_python(
    root: Path,
    changed_acmr: list[str],
    changed_all: list[str],
    *,
    full_scan: bool,
) -> list[GateResult]:
    _ensure_ci_import_path()
    import check_cross_platform_safety
    import check_dfx_no_silent_suppression
    import check_enterprise_net_invariants
    import check_no_raw_kill0
    import check_timeout_before_oserror
    import check_win_no_window

    if full_scan:
        repo_checkers = [
            ("dfx_no_silent_suppression", check_dfx_no_silent_suppression.check_repo),
            ("timeout_before_oserror", check_timeout_before_oserror.check_repo),
            ("no_raw_kill0", check_no_raw_kill0.check_repo),
            ("win_no_window", check_win_no_window.check_repo),
            ("cross_platform_safety", check_cross_platform_safety.check_repo),
            ("enterprise_net_invariants", check_enterprise_net_invariants.check_repo),
        ]
        out: list[GateResult] = []
        for name, repo_fn in repo_checkers:
            t0 = time.monotonic()
            violations = list(repo_fn(root))
            elapsed = round(time.monotonic() - t0, 3)
            if violations:
                out.append(GateResult(name, "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations[:20])))
            else:
                out.append(GateResult(name, "PASS", elapsed, "full-repo clean"))
        return out

    py_changed = [
        rel
        for rel in changed_acmr
        if rel.startswith("mindie_agent/") and rel.endswith(".py") and (root / rel).is_file()
    ]
    test_py_changed = [
        rel
        for rel in changed_acmr
        if rel.startswith("tests/") and rel.endswith(".py") and (root / rel).is_file()
    ]
    simple_specs = [
        ("dfx_no_silent_suppression", check_dfx_no_silent_suppression.scan_file, py_changed),
        ("timeout_before_oserror", check_timeout_before_oserror.scan_file, py_changed),
        ("no_raw_kill0", check_no_raw_kill0._scan_file, py_changed + test_py_changed),
        ("cross_platform_safety", check_cross_platform_safety.scan_file, py_changed),
    ]
    out = []
    for name, file_fn, scope in simple_specs:
        t0 = time.monotonic()
        if not scope:
            out.append(GateResult(name, "PASS", round(time.monotonic() - t0, 3), "0 changed target .py files"))
            continue
        violations = []
        for rel in scope:
            try:
                violations.extend(file_fn(root / rel, rel))
            except SyntaxError as exc:
                violations.append(f"{rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
        elapsed = round(time.monotonic() - t0, 3)
        if violations:
            out.append(GateResult(name, "FAIL", elapsed, f"{len(violations)} violation(s)", tuple(violations[:20])))
        else:
            out.append(GateResult(name, "PASS", elapsed, f"{len(scope)} changed file(s) clean"))

    out.append(_check_win_no_window_scoped(root, changed_acmr, check_win_no_window))
    out.append(_check_enterprise_net_scoped(root, changed_acmr, changed_all, check_enterprise_net_invariants))
    return out


def _check_ruff(root: Path, changed: list[str], *, require_ruff: bool) -> GateResult:
    t0 = time.monotonic()
    py_changed = [rel for rel in changed if rel.endswith(".py") and (root / rel).is_file()]
    if not py_changed:
        return GateResult("ruff_lint", "PASS", round(time.monotonic() - t0, 3), "0 changed .py files")
    ruff_bin = shutil.which("ruff")
    if not ruff_bin:
        elapsed = round(time.monotonic() - t0, 3)
        if require_ruff:
            return GateResult("ruff_lint", "FAIL", elapsed, "ruff not found on PATH (--require-ruff)")
        return GateResult("ruff_lint", "SKIP", elapsed, "ruff not on PATH")

    cmd = [ruff_bin, "check", "--no-fix"]
    cfg = root / "pyproject.toml"
    if cfg.is_file():
        cmd.extend(["--config", str(cfg)])
    cmd.extend(py_changed)
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, check=False)
    elapsed = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        lines = tuple(line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip())[:20]
        return GateResult("ruff_lint", "FAIL", elapsed, f"ruff exited {proc.returncode}", lines)
    return GateResult("ruff_lint", "PASS", elapsed, f"{len(py_changed)} changed file(s) clean")


def _check_host_queue_size(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    touched = full_scan or any(
        rel.startswith("mindie_agent/coord/host_queue") or rel == "mindie_agent/core/sqlite.py"
        for rel in changed_all
    )
    if not touched:
        return GateResult("host_queue_size", "SKIP", round(time.monotonic() - t0, 3), "host_queue/sqlite unchanged")
    if not (root / "mindie_agent/coord/host_queue_client.py").is_file():
        return GateResult("host_queue_size", "SKIP", round(time.monotonic() - t0, 3), "no host_queue_client.py in root")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, '.'); "
            "from mindie_agent.coord.host_queue_client import load_host_queue_payload; "
            "print(load_host_queue_payload().size_bytes)",
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        return GateResult("host_queue_size", "FAIL", elapsed, "probe failed", (msg,))
    size_bytes = int(proc.stdout.strip().splitlines()[-1])
    if size_bytes > HOST_QUEUE_MAX_BYTES:
        return GateResult(
            "host_queue_size",
            "FAIL",
            elapsed,
            f"{size_bytes} > {HOST_QUEUE_MAX_BYTES} bytes",
            (f"HostQueue zipapp payload {size_bytes} bytes exceeds {HOST_QUEUE_MAX_BYTES} byte limit",),
        )
    margin = HOST_QUEUE_MAX_BYTES - size_bytes
    if margin < HOST_QUEUE_MARGIN_WARN_BYTES:
        warn = (
            f"WARNING: HostQueue headroom is only {margin} B (< {HOST_QUEUE_MARGIN_WARN_BYTES} B warning threshold)"
        )
        return GateResult(
            "host_queue_size",
            "PASS",
            elapsed,
            f"{size_bytes}/{HOST_QUEUE_MAX_BYTES} bytes (LOW HEADROOM: {margin} B left)",
            (warn,),
        )
    return GateResult("host_queue_size", "PASS", elapsed, f"{size_bytes}/{HOST_QUEUE_MAX_BYTES} bytes")


def _check_sim_hub_dag(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    sim_touched = full_scan or any(rel.startswith("mindie_agent/sim/") for rel in changed_all)
    if not sim_touched:
        return GateResult("sim_hub_dag", "SKIP", round(time.monotonic() - t0, 3), "mindie_agent/sim/ unchanged")
    if not (root / "mindie_agent/sim").is_dir():
        return GateResult("sim_hub_dag", "SKIP", round(time.monotonic() - t0, 3), "no mindie_agent/sim/ in root")
    _ensure_ci_import_path()
    import check_sim_hub_dag

    report = check_sim_hub_dag.audit(root, "all", strict_leaf_purity=True)
    elapsed = round(time.monotonic() - t0, 3)
    if report.get("status") != "PASS":
        fail_keys = (
            "unclassified_files",
            "scan_errors",
            "hub_sccs",
            "leaf_sccs",
            "forbidden_edges",
            "singleton_violations",
            "d7_violations",
        )
        bad_counts = ", ".join(f"{k}={len(report.get(k, ()))}" for k in fail_keys if report.get(k))
        details: list[str] = []
        for k in fail_keys:
            for item in report.get(k, ()):
                details.append(f"{k}: {item}")
                if len(details) >= 20:
                    break
            if len(details) >= 20:
                break
        return GateResult("sim_hub_dag", "FAIL", elapsed, bad_counts or "sim_hub_dag FAIL", tuple(details))
    return GateResult(
        "sim_hub_dag", "PASS", elapsed, f"phase=all strict_leaf_purity=True scanned={report.get('scanned', 0)} clean",
    )


def _check_sim_typecheck(
    git_root: Path,
    effective_root: Path,
    changed: list[str],
    base_ref: str | None,
    *,
    require_mypy: bool,
) -> GateResult:
    t0 = time.monotonic()
    pkg_targets = [
        rel for rel in changed
        if rel.startswith("mindie_agent/") and rel.endswith(".py") and (effective_root / rel).is_file()
    ]
    if not pkg_targets:
        return GateResult("sim_typecheck", "SKIP", round(time.monotonic() - t0, 3), "mindie_agent/ unchanged")
    _ensure_ci_import_path()
    import check_sim_typecheck

    mypy_cmd = check_sim_typecheck.find_mypy_command()
    if mypy_cmd is None:
        elapsed = round(time.monotonic() - t0, 3)
        if require_mypy:
            return GateResult("sim_typecheck", "FAIL", elapsed, "mypy not found (--require-mypy)")
        return GateResult("sim_typecheck", "SKIP", elapsed, "mypy not installed")

    added, err = check_sim_typecheck.scan_diff_ratchet(
        git_root,
        effective_root,
        pkg_targets,
        base_ref,
        mypy_cmd=mypy_cmd,
    )
    elapsed = round(time.monotonic() - t0, 3)
    if err is not None:
        return GateResult("sim_typecheck", "FAIL", elapsed, f"mypy execution error: {err}")
    if added:
        details = tuple(
            f"[{f.rule}:{f.code}] {f.path}:{f.line} -> {f.message}" for f in added[:40]
        )
        return GateResult(
            "sim_typecheck",
            "FAIL",
            elapsed,
            f"{len(added)} new mypy/suppression violation(s) across {len(pkg_targets)} mindie_agent file(s)",
            details,
        )
    return GateResult("sim_typecheck", "PASS", elapsed, f"{len(pkg_targets)} changed mindie_agent file(s) type-clean")


def _check_sim_total_typing(
    git_root: Path,
    root: Path,
    changed: list[str],
    base_ref: str | None,
    target_ref: str | None,
    *,
    full_scan: bool,
) -> GateResult:
    gate = "sim_total_typing"
    script = "scripts/ci/check_sim_total_typing.py"
    baseline = "scripts/ci/sim_total_typing_baseline.json"
    config = "scripts/ci/sim-total-mypy.ini"
    protected_paths = {script, baseline, config}
    if not full_scan and not any(p.startswith("mindie_agent/sim/") or p in protected_paths for p in changed):
        return GateResult(gate, "SKIP", 0, "Sim sources and total-typing gate unchanged")
    protected = _read_git_blob(git_root, base_ref, script)
    if not (root / script).is_file():
        if protected is not None or protected_paths.intersection(changed):
            return GateResult(gate, "FAIL", 0, f"missing {script}")
        return GateResult(gate, "SKIP", 0, "total-typing gate absent from this snapshot")
    args = ["--repo", str(root), "--git-repo", str(git_root), "--verify"]
    if base_ref:
        args.extend(["--base", base_ref])
    if target_ref and target_ref.upper() != "WORKTREE":
        args.extend(["--target", target_ref])
    result = _run_subprocess_gate(gate, script, args, root=root)
    if result.status != "PASS" or protected is None or not protected_paths.intersection(changed):
        return result
    # Check changes to the gate itself with the checker from the protected ref.
    with tempfile.TemporaryDirectory(prefix="pre-gate-sim-total-") as tmp:
        reference = Path(tmp) / "check_sim_total_typing.py"
        reference.write_bytes(protected)
        control = _run_subprocess_gate(gate, str(reference), args, root=root)
    return GateResult(
        gate, control.status, round(result.elapsed_s + control.elapsed_s, 3),
        control.summary, control.details,
    )


def _check_external_typing(
    git_root: Path,
    root: Path,
    changed: list[str],
    base_ref: str | None,
    target_ref: str | None,
    *,
    full_scan: bool,
) -> GateResult:
    script = "scripts/ci/check_sim_total_typing.py"
    prefixes = ("mindie_agent/contracts/", "mindie_agent/profiler/sim_export/", "mindie_agent/integrations/", "scripts/dev/")
    touched = full_scan or any(path == script or path.startswith(prefixes) for path in changed)
    args = ["--check-external-typing", "--repo", str(root), "--git-repo", str(git_root)]
    if base_ref:
        args.extend(["--base", base_ref])
    if target_ref and target_ref.upper() != "WORKTREE":
        args.extend(["--target", target_ref])
    return _run_subprocess_gate(
        "external_typing", script, args, root=root,
        skip_reason=None if touched else "External typing sources and gate unchanged",
    )


# Gates intentionally executed outside per-PR pre_gate_check / ci.yml (offline external repo, NPU hardware, or wave orchestration).
_EXPLICIT_NON_PR_GATES: dict[str, str] = {
    "scripts/ci/check_l4_accuracy.py": "requires live Ascend NPU benchmark runs",
    "scripts/ci/check_l4_ownership.py": "L4 release ownership audit run during release sign-off",
    "scripts/ci/check_perf_regression.py": "benchmark perf regression suite run on dedicated runner",
    "scripts/ci/check_shard_disjointness.py": "multi-shard wave preflight orchestrator tool",
    "scripts/ci/sim/check_operator_provenance.py": "requires local ops-transformer and vllm-ascend Git objects",
}


def _run_subprocess_gate(
    name: str,
    script_rel: str,
    args: list[str],
    *,
    root: Path,
    skip_reason: str | None = None,
) -> GateResult:
    t0 = time.monotonic()
    if skip_reason is not None:
        return GateResult(name, "SKIP", round(time.monotonic() - t0, 3), skip_reason)
    script_path = root / script_rel
    if not script_path.is_file():
        return GateResult(name, "SKIP", round(time.monotonic() - t0, 3), f"{script_rel} not in root")
    proc = subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    if proc.returncode != 0:
        summary = lines[-1][:100] if lines else f"exited {proc.returncode}"
        return GateResult(name, "FAIL", elapsed, summary, tuple(lines[:30]))
    summary = lines[-1][:100] if lines else "clean"
    return GateResult(name, "PASS", elapsed, summary)


def _check_ci_gate_wiring(root: Path) -> GateResult:
    """Verify every scripts/ci/**/check_*.py is wired into pre_gate_check or GitHub workflows (no orphan gates)."""
    t0 = time.monotonic()
    ci_dir = root / "scripts" / "ci"
    if not ci_dir.is_dir():
        return GateResult("ci_gate_wiring", "SKIP", round(time.monotonic() - t0, 3), "scripts/ci missing")
    wiring_texts: list[str] = []
    for wf in (
        root / "scripts" / "ci" / "pre_gate_check.py",
        root / ".github" / "workflows" / "ci.yml",
        root / ".github" / "workflows" / "release.yml",
    ):
        if wf.is_file():
            wiring_texts.append(wf.read_text(encoding="utf-8", errors="replace"))
    combined = "\n".join(wiring_texts)
    orphans: list[str] = []
    checked = 0
    for pattern in ("check_*.py", "sim/check_*.py"):
        for fp in sorted(ci_dir.glob(pattern)):
            rel = fp.relative_to(root).as_posix()
            checked += 1
            if rel in _EXPLICIT_NON_PR_GATES:
                continue
            if fp.stem not in combined:
                orphans.append(rel)
    elapsed = round(time.monotonic() - t0, 3)
    if orphans:
        return GateResult(
            "ci_gate_wiring",
            "FAIL",
            elapsed,
            f"{len(orphans)} orphaned CI gate script(s) not wired into pre_gate_check/ci.yml",
            tuple(orphans),
        )
    return GateResult("ci_gate_wiring", "PASS", elapsed, f"{checked} CI gate script(s) wired or registered")


def _reconnected_legacy_gate_callables(
    git_root: Path,
    effective_root: Path,
    changed_acmr: list[str],
    changed_all: list[str],
    base_ref: str | None,
    target_ref: str | None,
    *,
    full_scan: bool,
) -> tuple[list[tuple[str, Callable[[], GateResult]]], Callable[[], GateResult]]:
    py_changed = [r for r in changed_acmr if r.endswith(".py") and (effective_root / r).is_file()]
    sim_touched = full_scan or any(r.startswith("mindie_agent/sim/") for r in changed_all)
    prims_touched = full_scan or any(r.startswith("mindie_agent/sim/_data/primitives/") for r in changed_all)
    docs_or_sim_touched = sim_touched or any(r.startswith("docs/") for r in changed_all)
    surface_touched = full_scan or any(
        r.startswith(
            (
                "mindie_agent/cli/",
                "mindie_agent/core/cli_",
                "mindie_agent/profiler/",
                "mindie_agent/kernel/",
                "mindie_agent/debugger/",
                "mindie_agent/exp/",
                "mindie_agent/check/",
                "mindie_agent/coord/",
                "mindie_agent/diagnostics/",
                "mindie_agent/knowledge/",
                "mindie_agent/workflows/",
                "mindie_agent/remote/",
                "mindie_agent/mcp/",
                "mindie_agent/sim/cli",
                "mindie_agent/install/",
                "mindie_agent/integrations/",
                "mindie_agent/_guides/",
                "skills/",
                "plugins/",
                "docs/cli-and-mcp",
            )
        )
        or r.endswith((".hpp", ".cpp"))
        or r in {"scripts/ci/check_surface_alignment.py", "tests/live_npu_surface_matrix.json"}
        for r in changed_all
    )
    live_npu_matrix_touched = full_scan or any(
        r.startswith(("mindie_agent/", "tests/"))
        or r in {"scripts/ci/check_live_npu_matrix.py", "scripts/ci/run_live_npu_pytest.py"}
        for r in changed_all
    )
    sku_constants_touched = full_scan or any(
        r in {
            "mindie_agent/contracts/kernel.py",
            "mindie_agent/kernel/motif_generator.py",
            "mindie_agent/kernel/target_kit/direct_elf_harness.py",
            "mindie_agent/kernel/native/sku_constants.hpp",
            "mindie_agent/kernel/native/a5_tile_primitives.hpp",
            "scripts/ci/check_native_sku_constants.py",
        }
        or r.startswith("mindie_agent/kernel/native/")
        for r in changed_all
    )

    ad_args = ["--root", str(git_root), "--base", base_ref or "HEAD~1"]
    ref_args = ["--root", str(git_root), "--base", base_ref or "HEAD~1"]
    if target_ref and target_ref.upper() != "WORKTREE":
        ad_args.extend(["--head", target_ref])
        ref_args.extend(["--target", target_ref])
    else:
        ad_args.append("--include-worktree")

    subprocess_specs: list[tuple[str, Callable[[], GateResult]]] = [
        (
            "anti_defensive_diff",
            lambda: _run_subprocess_gate(
                "anti_defensive_diff",
                "scripts/ci/check_anti_defensive_diff.py",
                ad_args,
                root=effective_root,
                skip_reason=None if py_changed else "0 changed .py files",
            ),
        ),
        (
            "cann_firewall",
            lambda: _run_subprocess_gate(
                "cann_firewall",
                "scripts/ci/check_cann_firewall.py",
                [],
                root=effective_root,
            ),
        ),
        (
            "oss_release_redteam",
            lambda: _run_subprocess_gate(
                "oss_release_redteam",
                "scripts/ci/check_oss_release_redteam.py",
                ["--repo", str(git_root)],
                root=effective_root,
                skip_reason=None if effective_root == git_root else "skipped on materialized temp ref",
            ),
        ),
        (
            "primitives_purity",
            lambda: _run_subprocess_gate(
                "primitives_purity",
                "scripts/ci/check_primitives_purity.py",
                [],
                root=effective_root,
                skip_reason=None if prims_touched else "primitives unchanged",
            ),
        ),
        (
            "sim_cli_abi_docs_parity",
            lambda: _run_subprocess_gate(
                "sim_cli_abi_docs_parity",
                "scripts/ci/check_sim_cli_abi_docs_parity.py",
                [],
                root=effective_root,
                skip_reason=None if docs_or_sim_touched else "sim/docs unchanged",
            ),
        ),
        (
            "surface_alignment",
            lambda: _run_subprocess_gate(
                "surface_alignment",
                "scripts/ci/check_surface_alignment.py",
                ["--root", str(effective_root)],
                root=effective_root,
                skip_reason=None if surface_touched else "CLI/docs/guides/skills/plugins unchanged",
            ),
        ),
        (
            "live_npu_matrix",
            lambda: _run_subprocess_gate(
                "live_npu_matrix",
                "scripts/ci/check_live_npu_matrix.py",
                ["--root", str(effective_root)],
                root=effective_root,
                skip_reason=None if live_npu_matrix_touched else "mindie_agent/ and tests/ unchanged",
            ),
        ),
        (
            "native_sku_constants",
            lambda: _run_subprocess_gate(
                "native_sku_constants",
                "scripts/ci/check_native_sku_constants.py",
                ["--root", str(effective_root), "--check"],
                root=effective_root,
                skip_reason=None if sku_constants_touched else "SKU SSOT and native headers unchanged",
            ),
        ),
        (
            "sim_feature_truth",
            lambda: _run_subprocess_gate(
                "sim_feature_truth",
                "scripts/ci/check_sim_feature_truth.py",
                ["--self-test"],
                root=effective_root,
                skip_reason=None if sim_touched else "mindie_agent/sim/ unchanged",
            ),
        ),
        (
            "sim_abi_leaf_closure",
            lambda: _run_subprocess_gate(
                "sim_abi_leaf_closure",
                "scripts/ci/check_sim_abi_leaf_closure.py",
                [],
                root=effective_root,
                skip_reason=None if sim_touched else "mindie_agent/sim/ unchanged",
            ),
        ),
        (
            "sim_no_magic_numbers",
            lambda: _run_subprocess_gate(
                "sim_no_magic_numbers",
                "scripts/ci/sim/check_no_magic_numbers.py",
                ref_args,
                root=effective_root,
                skip_reason=None if sim_touched or "scripts/ci/sim/check_no_magic_numbers.py" in changed_all
                else "mindie_agent/sim/ and magic-number gate unchanged",
            ),
        ),
        (
            "no_two_skin",
            lambda: _run_subprocess_gate(
                "no_two_skin",
                "scripts/ci/check_no_two_skin.py",
                ref_args,
                root=effective_root,
            ),
        ),
        (
            "sim_decouple",
            lambda: _run_subprocess_gate(
                "sim_decouple",
                "scripts/ci/check_sim_decouple.py",
                ["--phase", "b4_strict"],
                root=effective_root,
                skip_reason=None if sim_touched else "mindie_agent/sim/ unchanged",
            ),
        ),
        (
            "sim_arch_governance",
            lambda: _run_subprocess_gate(
                "sim_arch_governance",
                "scripts/ci/sim/check_arch_governance.py",
                ["--strict"],
                root=effective_root,
                skip_reason=None if sim_touched else "mindie_agent/sim/ unchanged",
            ),
        ),
    ]
    return subprocess_specs, lambda: _check_ci_gate_wiring(effective_root)


def _check_reconnected_legacy_gates(
    git_root: Path,
    effective_root: Path,
    changed_acmr: list[str],
    changed_all: list[str],
    base_ref: str | None,
    target_ref: str | None,
    *,
    full_scan: bool,
) -> list[GateResult]:
    subprocess_specs, wiring_fn = _reconnected_legacy_gate_callables(
        git_root, effective_root, changed_acmr, changed_all, base_ref, target_ref, full_scan=full_scan,
    )
    return [fn() for _, fn in subprocess_specs] + [wiring_fn()]


def _merge_via_temp_clone(root: Path, branch_a: str, branch_b: str) -> tuple[bool, str, tuple[str, ...]]:
    rev_a = _git_run(root, "rev-parse", "--verify", f"{branch_a}^{{commit}}")
    rev_b = _git_run(root, "rev-parse", "--verify", f"{branch_b}^{{commit}}")
    if rev_a.returncode != 0 or rev_b.returncode != 0:
        msg = (rev_a.stderr or rev_b.stderr).strip() or "invalid branch ref"
        return False, f"invalid ref vs {branch_a}", (msg,)
    oid_a = rev_a.stdout.strip().splitlines()[0]
    oid_b = rev_b.stdout.strip().splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="pre-gate-merge-") as tmp:
        clone = subprocess.run(
            ["git", "clone", "--local", "--shared", "--no-checkout", str(root), tmp],
            capture_output=True,
            text=True,
            check=False,
        )
        if clone.returncode != 0:
            msg = (clone.stderr or clone.stdout).strip() or "git clone --shared failed"
            return False, f"merge setup failed vs {branch_a}", (msg,)
        tmp_path = Path(tmp)
        co = _git_run(tmp_path, "checkout", "--detach", "--force", oid_a)
        if co.returncode != 0:
            msg = (co.stderr or co.stdout).strip() or f"checkout {branch_a} failed"
            return False, f"merge setup failed vs {branch_a}", (msg,)
        mg = _git_run(
            tmp_path,
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "merge",
            "--no-commit",
            "--no-ff",
            oid_b,
        )
        if mg.returncode == 0:
            return True, f"clean vs {branch_a} (clone merge)", ()
        msg = (mg.stdout + "\n" + mg.stderr).strip()
        lines = tuple(line for line in msg.splitlines() if line.strip())[:20]
        return False, f"merge conflict vs {branch_a}", lines


def check_git_merge_clean(
    root: Path,
    branch_a: str,
    branch_b: str,
    *,
    force_clone_fallback: bool = False,
) -> tuple[bool, str, tuple[str, ...]]:
    if not force_clone_fallback:
        proc = _git_run(root, "merge-tree", "--write-tree", branch_a, branch_b)
        if proc.returncode == 0:
            tree_oid = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else "ok"
            return True, f"clean vs {branch_a} ({tree_oid[:12]})", ()
        err_lower = proc.stderr.lower()
        unsupported = (
            "unknown rev --write-tree" in err_lower
            or "unrecognized option" in err_lower
            or "usage:" in err_lower
        )
        if not unsupported:
            msg = (proc.stdout + "\n" + proc.stderr).strip()
            lines = tuple(line for line in msg.splitlines() if line.strip())[:20]
            return False, f"merge conflict vs {branch_a}", lines
    return _merge_via_temp_clone(root, branch_a, branch_b)


def _check_merge_tree(root: Path, merge_target: str | None, target_ref: str | None) -> GateResult:
    t0 = time.monotonic()
    if not merge_target:
        return GateResult("merge_tree", "SKIP", round(time.monotonic() - t0, 3), "--merge-target not set")
    head_ref = target_ref if (target_ref and target_ref.upper() != "WORKTREE") else "HEAD"
    clean, summary, details = check_git_merge_clean(root, merge_target, head_ref)
    elapsed = round(time.monotonic() - t0, 3)
    return GateResult("merge_tree", "PASS" if clean else "FAIL", elapsed, summary, details)


def _check_green_receipt(root: Path, commit: str) -> GateResult:
    """Exercise the archived commit with the same interpreter for import and collection."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mindie_agent.core.process import Deadline, ProcessSpec, run_owned

    t0 = time.monotonic()
    import_probe = (
        "from pathlib import Path\n"
        "import mindie_agent.sim\n"
        "if not Path(mindie_agent.sim.__file__).resolve().is_relative_to(Path.cwd()):\n"
        "    raise SystemExit('Sim was imported from outside the target commit')\n"
    )
    commands = (
        ("import mindie_agent.sim", ("-c", import_probe)),
        (
            "pytest --collect-only -q tests/sim",
            ("-m", "pytest", "--collect-only", "-q", "tests/sim"),
        ),
    )
    details = []
    for label, args in commands:
        result = run_owned(
            ProcessSpec(
                (sys.executable, *args),
                Deadline.from_timeout(180),
                cwd=root,
                env_overrides=(("PYTHONPATH", str(root)), ("PYTHONDONTWRITEBYTECODE", "1")),
            )
        )
        elapsed = round(time.monotonic() - t0, 3)
        if (
            result.exit_code != 0
            or result.timed_out
            or result.stdout_truncated
            or result.stderr_truncated
        ):
            tail = (result.stdout + result.stderr).decode(errors="replace").splitlines()[-20:]
            return GateResult(
                "green_receipt", "FAIL", elapsed, f"{commit}: {label} failed", (*details, *tail)
            )
        details.append(f"{label} passed")
    return GateResult("green_receipt", "PASS", elapsed, commit, tuple(details))


def _check_monorepo_subproc(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    if not (root / "mindie_agent").is_dir():
        return GateResult("monorepo_isolation", "SKIP", round(time.monotonic() - t0, 3), "no mindie_agent/ in root")
    relevant = full_scan or any(
        (rel.startswith("mindie_agent/") and rel.endswith(".py")) or rel == "pyproject.toml"
        for rel in changed_all
    )
    if not relevant:
        return GateResult(
            "monorepo_isolation", "SKIP", round(time.monotonic() - t0, 3),
            "mindie_agent .py unchanged (pass --full to force)",
        )
    script = ROOT / "scripts/ci/check_monorepo_isolation.py"
    if not script.is_file():
        return _check_monorepo(root, changed_all, full_scan=full_scan)
    proc = subprocess.run(
        [sys.executable, str(script), "--root", str(root)],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    if proc.returncode != 0:
        summary = lines[-1][:100] if lines else f"exited {proc.returncode}"
        return GateResult("monorepo_isolation", "FAIL", elapsed, summary, tuple(lines[:20]))
    summary = lines[-1][:100] if lines else "clean"
    return GateResult("monorepo_isolation", "PASS", elapsed, summary)


def _check_sim_hub_dag_subproc(root: Path, changed_all: list[str], *, full_scan: bool) -> GateResult:
    t0 = time.monotonic()
    sim_touched = full_scan or any(rel.startswith("mindie_agent/sim/") for rel in changed_all)
    if not sim_touched:
        return GateResult("sim_hub_dag", "SKIP", round(time.monotonic() - t0, 3), "mindie_agent/sim/ unchanged")
    if not (root / "mindie_agent/sim").is_dir():
        return GateResult("sim_hub_dag", "SKIP", round(time.monotonic() - t0, 3), "no mindie_agent/sim/ in root")
    script = ROOT / "scripts/ci/check_sim_hub_dag.py"
    if not script.is_file():
        return _check_sim_hub_dag(root, changed_all, full_scan=full_scan)
    proc = subprocess.run(
        [sys.executable, str(script), "--root", str(root), "--phase", "all", "--strict-leaf-purity"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    if proc.returncode != 0:
        summary = lines[-1][:100] if lines else f"exited {proc.returncode}"
        return GateResult("sim_hub_dag", "FAIL", elapsed, summary, tuple(lines[:20]))
    summary = lines[-1][:100] if lines else "clean"
    return GateResult("sim_hub_dag", "PASS", elapsed, summary)


def run_pre_gate(
    root: Path,
    *,
    base_ref: str | None = None,
    target_ref: str | None = None,
    merge_target: str | None = None,
    fix_headers: bool = False,
    require_ruff: bool = False,
    require_mypy: bool = False,
    full_scan: bool = False,
    only: str | None = None,
    green_receipt: bool = False,
    jobs: int | None = None,
) -> tuple[bool, list[GateResult], list[str]]:
    resolved_root = root.resolve()
    resolved_base = _resolve_base_ref(resolved_root, base_ref)
    if only not in (None, "sfg"):
        raise ValueError(f"Unknown --only check: {only}")
    if jobs is not None and jobs < 1:
        raise ValueError("--jobs must be >= 1")
    worker_count = jobs if jobs is not None else min(_MAX_AUTO_JOBS, max(1, os.cpu_count() or 1))
    if green_receipt:
        if target_ref and target_ref.upper() == "WORKTREE":
            raise ValueError("--green-receipt needs a committed --target")
        pinned = _git_run(resolved_root, "rev-parse", "--verify", "--end-of-options", f"{target_ref or 'HEAD'}^{{commit}}")
        if pinned.returncode:
            raise ValueError(pinned.stderr.strip())
        target_ref = pinned.stdout.strip()
    changed_acmr = _collect_changed_paths(resolved_root, resolved_base, target_ref, diff_filter="ACMR")
    changed_all = _collect_changed_paths(resolved_root, resolved_base, target_ref, diff_filter="ACMRD")
    _ensure_ci_import_path()
    with _materialize_target_root(resolved_root, target_ref) as effective_root:
        fixed_count = _maybe_fix_headers(resolved_root, changed_acmr, target_ref) if fix_headers and only is None else 0
        if only == "sfg":
            sfg = _check_sfg_delta(resolved_root, effective_root, changed_acmr, resolved_base)
            zh = _check_zero_fallback_hard_gates(resolved_root, effective_root, changed_all, resolved_base)
            results = [sfg, zh]
            if green_receipt:
                assert target_ref is not None
                results.append(_check_green_receipt(effective_root, target_ref))
        else:
            legacy_subproc_specs, wiring_fn = _reconnected_legacy_gate_callables(
                resolved_root,
                effective_root,
                changed_acmr,
                changed_all,
                resolved_base,
                target_ref,
                full_scan=full_scan,
            )
            subproc_tasks: dict[str, Callable[[], GateResult]] = {
                # Schedule heaviest subprocess gates first so they start immediately at T=0.
                "sim_total_typing": lambda: _check_sim_total_typing(
                    resolved_root, effective_root, changed_all, resolved_base, target_ref, full_scan=full_scan,
                ),
                "monorepo_isolation": lambda: _check_monorepo_subproc(
                    effective_root, changed_all, full_scan=full_scan,
                ),
                "sim_hub_dag": lambda: _check_sim_hub_dag_subproc(
                    effective_root, changed_all, full_scan=full_scan,
                ),
                "external_typing": lambda: _check_external_typing(
                    resolved_root, effective_root, changed_all, resolved_base, target_ref, full_scan=full_scan,
                ),
                "sim_typecheck": lambda: _check_sim_typecheck(
                    resolved_root, effective_root, changed_acmr, resolved_base, require_mypy=require_mypy,
                ),
                "sim_wave5r1_gates": lambda: _run_subprocess_gate(
                    "sim_wave5r1_gates", "scripts/ci/check_sim_wave5r1_gates.py", [], root=effective_root,
                ),
                "ruff_lint": lambda: _check_ruff(effective_root, changed_acmr, require_ruff=require_ruff),
                "host_queue_size": lambda: _check_host_queue_size(effective_root, changed_all, full_scan=full_scan),
                "merge_tree": lambda: _check_merge_tree(resolved_root, merge_target, target_ref),
            }
            for legacy_name, legacy_fn in legacy_subproc_specs:
                subproc_tasks[legacy_name] = legacy_fn
            if green_receipt:
                assert target_ref is not None
                green_commit = target_ref
                subproc_tasks["green_receipt"] = lambda: _check_green_receipt(effective_root, green_commit)

            # Submit heaviest legacy gates right after typing so all long subprocesses overlap.
            priority_order = (
                "sim_total_typing",
                "sim_decouple",
                "sim_arch_governance",
                "monorepo_isolation",
                "sim_typecheck",
                "sim_wave5r1_gates",
                "no_two_skin",
                "sim_hub_dag",
                "external_typing",
                "oss_release_redteam",
                "sim_abi_leaf_closure",
                "cann_firewall",
            )
            submit_keys = [
                *[k for k in priority_order if k in subproc_tasks],
                *[k for k in subproc_tasks if k not in priority_order],
            ]

            subproc_results: dict[str, GateResult] = {}
            if worker_count > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(worker_count, len(submit_keys))) as pool:
                    futures = {key: pool.submit(subproc_tasks[key]) for key in submit_keys}
                    # Run GIL-bound in-process Python gates on the main thread while OS subprocesses run in parallel.
                    syntax_res = _check_syntax_compile(effective_root, changed_acmr)
                    license_res = _check_license_on_changed(effective_root, changed_acmr, fixed_count=fixed_count)
                    sfg = _check_sfg_delta(resolved_root, effective_root, changed_acmr, resolved_base)
                    zh = _check_zero_fallback_hard_gates(resolved_root, effective_root, changed_all, resolved_base)
                    lf_res = _check_lf(effective_root, changed_acmr, full_scan=full_scan)
                    bilingual_res = _check_bilingual_h2_parity(effective_root, changed_acmr)
                    docs_res = _check_docs_and_agents(effective_root, changed_all, full_scan=full_scan)
                    assets_res = _check_assets_sha256(effective_root)
                    py_scan_res = _scan_changed_or_full_python(
                        effective_root, changed_acmr, changed_all, full_scan=full_scan,
                    )
                    wiring_res = wiring_fn()
                    for key, fut in futures.items():
                        subproc_results[key] = fut.result()
                monorepo_res = subproc_results["monorepo_isolation"]
                sim_hub_dag_res = subproc_results["sim_hub_dag"]
            else:
                syntax_res = _check_syntax_compile(effective_root, changed_acmr)
                license_res = _check_license_on_changed(effective_root, changed_acmr, fixed_count=fixed_count)
                sfg = _check_sfg_delta(resolved_root, effective_root, changed_acmr, resolved_base)
                zh = _check_zero_fallback_hard_gates(resolved_root, effective_root, changed_all, resolved_base)
                lf_res = _check_lf(effective_root, changed_acmr, full_scan=full_scan)
                bilingual_res = _check_bilingual_h2_parity(effective_root, changed_acmr)
                docs_res = _check_docs_and_agents(effective_root, changed_all, full_scan=full_scan)
                assets_res = _check_assets_sha256(effective_root)
                monorepo_res = _check_monorepo(effective_root, changed_all, full_scan=full_scan)
                py_scan_res = _scan_changed_or_full_python(
                    effective_root, changed_acmr, changed_all, full_scan=full_scan,
                )
                sim_hub_dag_res = _check_sim_hub_dag(effective_root, changed_all, full_scan=full_scan)
                wiring_res = wiring_fn()
                for key in submit_keys:
                    if key in ("monorepo_isolation", "sim_hub_dag"):
                        continue
                    subproc_results[key] = subproc_tasks[key]()

            results = [
                syntax_res,
                license_res,
                sfg,
                zh,
                lf_res,
                bilingual_res,
                docs_res,
                assets_res,
                monorepo_res,
                *py_scan_res,
                subproc_results["ruff_lint"],
                subproc_results["host_queue_size"],
                sim_hub_dag_res,
                subproc_results["sim_wave5r1_gates"],
                subproc_results["sim_typecheck"],
                subproc_results["sim_total_typing"],
                subproc_results["external_typing"],
                *[subproc_results[legacy_name] for legacy_name, _ in legacy_subproc_specs],
                wiring_res,
                subproc_results["merge_tree"],
            ]
            if green_receipt:
                results.append(subproc_results["green_receipt"])
    ok = all(item.status != "FAIL" for item in results)
    return ok, results, changed_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot pre-Red-Team mechanical CI check.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--base", type=str, default=None, help="Base git ref (default feat/v0.2.0-dev or HEAD~1).")
    parser.add_argument("--target", type=str, default=None, help="Target git ref or WORKTREE (default working tree).")
    parser.add_argument("--merge-target", type=str, default=None, help="Optional ref to test merge cleanliness.")
    parser.add_argument("--fix-headers", action="store_true", help="Stamp missing Mulan PSL v2 headers on changed files.")
    parser.add_argument("--require-ruff", action="store_true", help="Fail if ruff binary is missing from PATH.")
    parser.add_argument("--require-mypy", action="store_true", help="Fail if mypy is missing when mindie_agent/sim/ changes.")
    parser.add_argument("--full", action="store_true", help="Force full-repo scans even on small diffs.")
    parser.add_argument("--only", choices=("sfg",), help="Run only the baseline-delta silent-fallback check.")
    parser.add_argument("--green-receipt", action="store_true",
                        help="Import Sim and collect tests/sim at --target (defaults to HEAD).")
    parser.add_argument("-j", "--jobs", type=int, default=None,
                        help="Parallel worker count for subprocess gates (default: auto up to 12; 1 for serial).")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    try:
        ok, results, changed = run_pre_gate(
            args.root,
            base_ref=args.base,
            target_ref=args.target,
            merge_target=args.merge_target,
            fix_headers=args.fix_headers,
            require_ruff=args.require_ruff,
            require_mypy=args.require_mypy,
            full_scan=args.full,
            only=args.only,
            green_receipt=args.green_receipt,
            jobs=args.jobs,
        )
    except ValueError as exc:
        if args.json:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        else:
            sys.stderr.write(f"PRE_GATE_VERDICT=FAIL {exc}\n")
        return 2

    total_s = round(time.monotonic() - t0, 3)
    if args.json:
        payload = {
            "ok": ok,
            "elapsed_s": total_s,
            "changed_files": changed,
            "checks": [asdict(item) for item in results],
        }
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return 0 if ok else 1

    print(f"{'CHECK':<28} {'STATUS':<6} {'TIME':>6}  SUMMARY")
    print("-" * 76)
    for item in results:
        print(f"{item.name:<28} {item.status:<6} {item.elapsed_s:>5.2f}s  {item.summary}")
        for detail in item.details:
            print(f"    -> {detail}")
    verdict = "PASS" if ok else "FAIL"
    print(f"PRE_GATE_VERDICT={verdict} ({len(changed)} changed files, {total_s:.2f}s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
