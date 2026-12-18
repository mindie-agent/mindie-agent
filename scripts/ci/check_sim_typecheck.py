# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static type-checking hard CI gate (`mypy`) for `mindie_agent/sim/`.

[Role]
  Enforce real static type safety across `mindie_agent/sim/` so contract drift
  (`attr-defined`, `arg-type`, `union-attr`, `return-value`, etc.) is caught at
  edit time rather than hidden behind `getattr(...)` / `Any` fallbacks.

[Invariants]
  * Diff-ratchet mode (`--base <ref>`, wired into `pre_gate_check.py`):
    - Any NEW `mindie_agent/sim/**/*.py` file must have ZERO mypy errors.
    - Any MODIFIED `mindie_agent/sim/**/*.py` file must introduce ZERO new mypy
      errors compared to `--base` (verified via `mypy --shadow-file`).
    - Anti-cheat suppression ratchet: ZERO new `# type: ignore` comments and
      ZERO new `cast(Any, ...)` calls in any touched `mindie_agent/sim/` file.
  * Strict full-package mode (`--strict`):
    - Runs mypy across all target `mindie_agent/sim/` paths and emits per-subdir
      and per-error-code debt metrics; fails closed on any error.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
PKG_PREFIX: Final[str] = "mindie_agent/"
SIM_PREFIX: Final[str] = PKG_PREFIX  # backwards-compatible alias

_MYPY_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+)(?::\d+)?: error: (?P<msg>.+?)(?:\s+\[(?P<code>[a-zA-Z0-9_-]+)\])?$"
)
_TYPE_IGNORE_RE: Final[re.Pattern[str]] = re.compile(r"#\s*type:\s*ignore\b")


@dataclass(frozen=True, slots=True)
class TypecheckFinding:
    rule: str
    path: str
    line: int
    code: str
    message: str


def find_mypy_command() -> list[str] | None:
    """Discover a runnable `mypy` command (PATH, ~/.local/bin/mypy, or python -m mypy)."""
    direct = shutil.which("mypy")
    if direct:
        return [direct]
    local_bin = Path.home() / ".local" / "bin" / ("mypy.exe" if os.name == "nt" else "mypy")
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return [str(local_bin)]
    if importlib.util.find_spec("mypy") is not None:
        return [sys.executable, "-m", "mypy"]
    return None


def _read_git_blob(git_root: Path, ref: str, rel: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(git_root), "show", f"{ref}:{rel}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def _changed_sim_files(root: Path, base_ref: str) -> list[str]:
    tracked = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "--diff-filter=ACMR", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    rels = {ln.strip() for ln in tracked.stdout.splitlines() if ln.strip()}
    rels.update(ln.strip() for ln in untracked.stdout.splitlines() if ln.strip())
    return sorted(r for r in rels if r.startswith(SIM_PREFIX) and r.endswith(".py"))


def scan_suppressions(rel: str, text: str) -> list[TypecheckFinding]:
    """Detect `# type: ignore` comments and `cast(Any, ...)` escape hatches."""
    findings: list[TypecheckFinding] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError):
        tokens = []
    for tok in tokens:
        if tok.type == tokenize.COMMENT and _TYPE_IGNORE_RE.search(tok.string):
            findings.append(
                TypecheckFinding(
                    rule="TC_IGNORE",
                    path=rel,
                    line=tok.start[0],
                    code="type-ignore",
                    message=f"Banned `# type: ignore` escape hatch ({tok.string.strip()[:80]}); fix the type contract instead.",
                )
            )
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError:
        return findings
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) < 2:
            continue
        is_cast = (isinstance(node.func, ast.Name) and node.func.id == "cast") or (
            isinstance(node.func, ast.Attribute) and node.func.attr == "cast"
        )
        if not is_cast:
            continue
        target = node.args[0]
        is_any = (
            (isinstance(target, ast.Name) and target.id == "Any")
            or (isinstance(target, ast.Attribute) and target.attr == "Any")
            or (isinstance(target, ast.Constant) and target.value == "Any")
        )
        if is_any:
            findings.append(
                TypecheckFinding(
                    rule="TC_CAST_ANY",
                    path=rel,
                    line=node.lineno,
                    code="cast-any",
                    message="Banned `cast(Any, ...)` escape hatch; use a concrete domain type.",
                )
            )
    return findings


def _normalize_path(raw: str, root: Path) -> str:
    norm = raw.replace("\\", "/")
    root_posix = root.resolve().as_posix().rstrip("/") + "/"
    if norm.startswith(root_posix):
        return norm[len(root_posix):]
    if norm.startswith("./"):
        return norm[2:]
    return norm


def run_mypy_on_paths(
    root: Path,
    rel_paths: list[str],
    *,
    mypy_cmd: list[str],
    shadow_files: list[tuple[str, Path]] | None = None,
    cache_dir: Path | None = None,
    filter_to_paths: set[str] | None = None,
) -> tuple[list[TypecheckFinding], str | None]:
    """Run `mypy` on `rel_paths` under `root` and return parsed `TypecheckFinding` list."""
    if not rel_paths:
        return [], None
    cmd = list(mypy_cmd)
    cfg = root / "pyproject.toml"
    cfg_bytes = b""
    if cfg.is_file():
        cfg_text = cfg.read_text(encoding="utf-8", errors="replace")
        if "[tool.mypy]" in cfg_text:
            cmd.extend(["--config-file", str(cfg)])
            cfg_bytes = cfg_text.encode()
        else:
            cmd.extend([
                "--python-version", "3.11",
                "--ignore-missing-imports",
                "--no-implicit-optional",
                "--check-untyped-defs",
                "--warn-unused-ignores",
                "--warn-redundant-casts",
            ])
    else:
        cmd.extend([
            "--python-version", "3.11",
            "--ignore-missing-imports",
            "--no-implicit-optional",
            "--check-untyped-defs",
            "--warn-unused-ignores",
            "--warn-redundant-casts",
        ])
    cmd.extend([
        "--show-error-codes",
        "--no-error-summary",
        "--hide-error-context",
        "--no-color-output",
    ])
    lock_fp: io.TextIOWrapper | None = None
    env_cache = os.environ.get("MINDIE_TYPECHECK_MYPY_CACHE_DIR")
    if cache_dir is not None:
        cmd.extend(["--cache-dir", str(cache_dir)])
    elif env_cache and not shadow_files:
        key_src = f"{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}|".encode() + cfg_bytes
        bucket = Path(env_cache) / hashlib.sha256(key_src).hexdigest()[:16]
        bucket.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--cache-dir", str(bucket)])
        if _fcntl is not None:
            lock_fp = bucket.with_suffix(".lock").open("a+", encoding="utf-8")
            _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_EX)
    for src_rel, shadow_path in shadow_files or ():
        cmd.extend(["--shadow-file", src_rel, str(shadow_path)])
    cmd.extend(rel_paths)

    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, check=False)
    finally:
        if lock_fp is not None:
            if _fcntl is not None:
                _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_UN)
            lock_fp.close()
    findings: list[TypecheckFinding] = []
    unparsed_err: list[str] = []
    for raw_line in (proc.stdout + "\n" + proc.stderr).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _MYPY_LINE_RE.match(line)
        if not m:
            if ": note:" not in line and not line.startswith("Success:"):
                unparsed_err.append(line)
            continue
        rel = _normalize_path(m.group("path"), root)
        if filter_to_paths is not None and rel not in filter_to_paths:
            continue
        findings.append(
            TypecheckFinding(
                rule="TC_MYPY",
                path=rel,
                line=int(m.group("line")),
                code=m.group("code") or "misc",
                message=m.group("msg").strip(),
            )
        )
    if proc.returncode not in (0, 1) and not findings:
        return [], "; ".join(unparsed_err[:5]) or f"mypy exited {proc.returncode}"
    return findings, None


def scan_diff_ratchet(
    git_root: Path,
    effective_root: Path,
    changed: list[str],
    base_ref: str | None,
    *,
    mypy_cmd: list[str],
) -> tuple[list[TypecheckFinding], str | None]:
    """Return newly added mypy errors or suppression escape hatches in `changed` sim files."""
    sim_targets = sorted(
        rel for rel in changed
        if rel.startswith(SIM_PREFIX) and rel.endswith(".py") and (effective_root / rel).is_file()
    )
    if not sim_targets:
        return [], None

    added: list[TypecheckFinding] = []
    base_texts: dict[str, str | None] = {}
    for rel in sim_targets:
        cur_text = (effective_root / rel).read_text(encoding="utf-8", errors="replace")
        base_text = _read_git_blob(git_root, base_ref, rel) if base_ref else None
        base_texts[rel] = base_text

        # Anti-cheat suppression ratchet: zero new `# type: ignore` or `cast(Any, ...)`.
        cur_sup = scan_suppressions(rel, cur_text)
        base_sup = scan_suppressions(rel, base_text) if base_text is not None else []
        base_sup_counts = Counter((x.rule, x.code) for x in base_sup)
        for item in cur_sup:
            key = (item.rule, item.code)
            if base_sup_counts[key] > 0:
                base_sup_counts[key] -= 1
            else:
                added.append(item)

    target_set = set(sim_targets)
    cur_errors, err = run_mypy_on_paths(
        effective_root,
        sim_targets,
        mypy_cmd=mypy_cmd,
        filter_to_paths=target_set,
    )
    if err is not None:
        return added, err
    if not cur_errors:
        return added, None

    # Partition files with current errors into newly added (strict 0 errors) vs modified (shadow-file ratchet).
    cur_by_file: dict[str, list[TypecheckFinding]] = {}
    for item in cur_errors:
        cur_by_file.setdefault(item.path, []).append(item)

    modified_with_errors: list[str] = []
    for rel, items in sorted(cur_by_file.items()):
        if base_texts.get(rel) is None:
            added.extend(items)
        else:
            modified_with_errors.append(rel)

    if modified_with_errors:
        with tempfile.TemporaryDirectory(prefix="sim-mypy-base-") as tmp:
            tmp_dir = Path(tmp)
            shadow_pairs: list[tuple[str, Path]] = []
            for idx, rel in enumerate(modified_with_errors):
                shadow_fp = tmp_dir / f"shadow_{idx}.py"
                shadow_fp.write_text(base_texts[rel] or "", encoding="utf-8")
                shadow_pairs.append((rel, shadow_fp))
            base_errors, base_err = run_mypy_on_paths(
                effective_root,
                modified_with_errors,
                mypy_cmd=mypy_cmd,
                shadow_files=shadow_pairs,
                cache_dir=tmp_dir / "cache",
                filter_to_paths=set(modified_with_errors),
            )
            if base_err is not None:
                return added, base_err
            base_by_file: dict[str, Counter[tuple[str, str]]] = {}
            for item in base_errors:
                base_by_file.setdefault(item.path, Counter())[(item.code, item.message)] += 1
            for rel in modified_with_errors:
                base_counter = base_by_file.get(rel, Counter())
                for item in cur_by_file[rel]:
                    key = (item.code, item.message)
                    if base_counter[key] > 0:
                        base_counter[key] -= 1
                    else:
                        added.append(item)

    return added, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static type-checking gate (mypy + anti-type-ignore ratchet) for mindie_agent/sim/."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--path", action="append", default=[], help="Explicit sim file/dir relative to --root (repeatable).")
    parser.add_argument("--base", default=None, help="Git ref for monotonic diff-ratchet mode.")
    parser.add_argument("--strict", action="store_true", help="Full target scan mode (no baseline diff).")
    parser.add_argument("--require-mypy", action="store_true", help="Fail closed if mypy is not installed.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    mypy_cmd = find_mypy_command()
    if mypy_cmd is None:
        msg = "mypy not found on PATH, ~/.local/bin/mypy, or current Python environment"
        if args.as_json:
            print(json.dumps({"status": "FAIL" if args.require_mypy else "SKIP", "error": msg}))
        else:
            print(f"check_sim_typecheck: {'FAIL' if args.require_mypy else 'SKIP'} ({msg})")
        return 1 if args.require_mypy else 0

    if args.base and not args.strict:
        targets = args.path if args.path else _changed_sim_files(root, args.base)
        findings, err = scan_diff_ratchet(root, root, targets, args.base, mypy_cmd=mypy_cmd)
        mode = f"diff-ratchet({args.base})"
    else:
        targets = args.path if args.path else ["mindie_agent"]
        findings, err = run_mypy_on_paths(root, targets, mypy_cmd=mypy_cmd)
        mode = "strict-full"

    if err is not None:
        if args.as_json:
            print(json.dumps({"mode": mode, "status": "FAIL", "error": err}))
        else:
            print(f"check_sim_typecheck [{mode}]: ERROR ({err})")
        return 2

    by_code = Counter(f.code for f in findings)
    by_subdir = Counter(
        f.path[len(SIM_PREFIX):].split("/")[0] if f.path.startswith(SIM_PREFIX) else f.path
        for f in findings
    )
    if args.as_json:
        print(
            json.dumps(
                {
                    "mode": mode,
                    "total_findings": len(findings),
                    "by_code": dict(sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0]))),
                    "by_subdir": dict(sorted(by_subdir.items(), key=lambda kv: (-kv[1], kv[0]))),
                    "findings": [asdict(f) for f in findings],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for f in findings[:120]:
            print(f"[{f.rule}:{f.code}] {f.path}:{f.line} -> {f.message}")
        if len(findings) > 120:
            print(f"... ({len(findings) - 120} more findings omitted; pass --json for full list)")
        top_codes = ", ".join(f"{k}={v}" for k, v in by_code.most_common(8)) or "0"
        status = "FAIL" if findings else "OK"
        print(f"check_sim_typecheck [{mode}]: {status} ({len(findings)} finding(s); {top_codes})")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
