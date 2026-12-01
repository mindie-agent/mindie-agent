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

"""[Role] Multi-shard ownership disjointness & conflict-free merge validator (< 0.1s).

[Invariants]
- Validates shard-plan JSON files across all repo schemas (id|shard_id, files|owned_paths,
  new_files, git_rm_files, forbidden_prefixes).
- Fails closed on overlaps (> 0), forbidden_prefixes hits (> 0), missing baseline/disk
  targets (> 0), and optional git merge-tree conflicts across branches.
[Timeouts & Locks] Pure stdlib JSON + git tree inspection (read-only).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
_GLOB_CHARS = frozenset("*?[")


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
    for candidate in ("feat/v0.2.0-dev", "origin/feat/v0.2.0-dev", "HEAD"):
        if _git_ref_exists(root, candidate):
            return candidate
    return None


def normalize_posix_spec(raw: str) -> tuple[str, bool]:
    had_trailing_slash = raw.endswith("/")
    cleaned = raw.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")
    if not cleaned:
        raise ValueError(f"Empty shard path spec: {raw!r}")
    logical = PurePosixPath(cleaned)
    if logical.is_absolute() or ".." in logical.parts:
        raise ValueError(f"Unsafe shard path spec {raw!r}")
    norm = logical.as_posix()
    return norm, had_trailing_slash


def _compile_posix_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                    continue
                parts.append(".*")
                i += 2
                continue
            parts.append("[^/]*")
        elif ch == "?":
            parts.append("[^/]")
        elif ch == "[":
            end = pattern.find("]", i + 1)
            if end == -1:
                parts.append(re.escape(ch))
            else:
                inner = pattern[i + 1 : end]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                parts.append(f"[{inner}]")
                i = end
        else:
            parts.append(re.escape(ch))
        i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _has_glob(spec: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in spec)


def _matches_prefix(path: str, prefix: str) -> bool:
    norm_prefix = prefix.rstrip("/")
    return path == norm_prefix or path.startswith(norm_prefix + "/")


def _collect_repo_files(root: Path, base_ref: str | None) -> tuple[set[str], set[str]]:
    base_files: set[str] = set()
    if base_ref:
        proc = _git_run(root, "ls-tree", "-r", "--name-only", base_ref)
        if proc.returncode == 0:
            base_files = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    disk_files: set[str] = set()
    for p in root.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_file():
            disk_files.add(p.relative_to(root).as_posix())
    return base_files, disk_files


def _merge_via_temp_clone(root: Path, branch_a: str, branch_b: str) -> tuple[bool, str]:
    rev_a = _git_run(root, "rev-parse", "--verify", f"{branch_a}^{{commit}}")
    rev_b = _git_run(root, "rev-parse", "--verify", f"{branch_b}^{{commit}}")
    if rev_a.returncode != 0 or rev_b.returncode != 0:
        msg = (rev_a.stderr or rev_b.stderr).strip() or "invalid branch ref"
        return False, msg
    oid_a = rev_a.stdout.strip().splitlines()[0]
    oid_b = rev_b.stdout.strip().splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="shard-merge-") as tmp:
        clone = subprocess.run(
            ["git", "clone", "--local", "--shared", "--no-checkout", str(root), tmp],
            capture_output=True,
            text=True,
            check=False,
        )
        if clone.returncode != 0:
            return False, (clone.stderr or clone.stdout).strip() or "git clone --shared failed"
        tmp_path = Path(tmp)
        co = _git_run(tmp_path, "checkout", "--detach", "--force", oid_a)
        if co.returncode != 0:
            return False, (co.stderr or co.stdout).strip() or f"checkout {branch_a} failed"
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
            return True, "clean (clone merge)"
        return False, (mg.stdout or mg.stderr).strip() or "conflict"


def check_git_merge_clean(
    root: Path,
    branch_a: str,
    branch_b: str,
    *,
    force_clone_fallback: bool = False,
) -> tuple[bool, str]:
    if not force_clone_fallback:
        proc = _git_run(root, "merge-tree", "--write-tree", branch_a, branch_b)
        if proc.returncode == 0:
            return True, "clean"
        err_lower = proc.stderr.lower()
        unsupported = (
            "unknown rev --write-tree" in err_lower
            or "unrecognized option" in err_lower
            or "usage:" in err_lower
        )
        if not unsupported:
            return False, (proc.stdout or proc.stderr).strip() or "conflict"
    return _merge_via_temp_clone(root, branch_a, branch_b)


def validate_shard_plan(
    root: Path,
    plan_data: object,
    *,
    base_ref: str | None = None,
) -> dict[str, object]:
    resolved_root = root.resolve()
    resolved_base = _resolve_base_ref(resolved_root, base_ref) if (resolved_root / ".git").exists() else None
    base_files, disk_files = _collect_repo_files(resolved_root, resolved_base)
    universe_files = sorted(base_files | disk_files)
    existing_ref_files = base_files if resolved_base else disk_files

    if isinstance(plan_data, dict):
        raw_shards = plan_data.get("shards")
        global_forbidden = list(plan_data.get("forbidden_prefixes") or ())
    elif isinstance(plan_data, list):
        raw_shards = plan_data
        global_forbidden = []
    else:
        raise ValueError("Shard plan JSON must be an object with 'shards' or a list of shard specs")

    if not isinstance(raw_shards, list) or not raw_shards:
        raise ValueError("Shard plan must contain a non-empty 'shards' list")

    normalized_global_forbidden = [normalize_posix_spec(str(p))[0] for p in global_forbidden]
    file_owners: dict[str, set[str]] = defaultdict(set)
    spec_owners: list[tuple[str, str, bool]] = []
    forbidden_hits: list[str] = []
    missing_existing: list[str] = []
    seen_shard_ids: set[str] = set()
    overlaps: list[str] = []

    for idx, shard in enumerate(raw_shards):
        if not isinstance(shard, dict):
            raise ValueError(f"Shard entry at index {idx} must be a JSON object")
        shard_id = str(shard.get("id") or shard.get("shard_id") or shard.get("name") or "").strip()
        if not shard_id:
            raise ValueError(f"Shard entry at index {idx} is missing 'id' / 'shard_id'")
        if shard_id in seen_shard_ids:
            overlaps.append(f"DUPLICATE_SHARD_ID: {shard_id}")
        seen_shard_ids.add(shard_id)

        shard_forbidden = normalized_global_forbidden + [
            normalize_posix_spec(str(p))[0] for p in (shard.get("forbidden_prefixes") or ())
        ]
        owned_specs = list(shard.get("files") or ()) + list(shard.get("owned_paths") or ())
        new_specs = list(shard.get("new_files") or ())
        rm_specs = list(shard.get("git_rm_files") or ())
        new_set = {normalize_posix_spec(str(s))[0] for s in new_specs}

        all_shard_items: list[tuple[str, str]] = [
            *[(str(s), "owned") for s in owned_specs],
            *[(str(s), "new") for s in new_specs],
            *[(str(s), "rm") for s in rm_specs],
        ]
        for raw_spec, kind in all_shard_items:
            norm, had_slash = normalize_posix_spec(raw_spec)
            for forb in shard_forbidden:
                if _matches_prefix(norm, forb) or _matches_prefix(forb, norm.rstrip("/*")):
                    forbidden_hits.append(f"FORBIDDEN_SCOPE [{shard_id}] {raw_spec} hits forbidden prefix {forb}")

            if _has_glob(norm):
                rx = _compile_posix_glob(norm)
                matched = [f for f in universe_files if rx.match(f)]
                if not matched and kind != "new":
                    missing_existing.append(f"MISSING_FILE [{shard_id}] glob matched 0 files: {raw_spec}")
                for f in matched:
                    file_owners[f].add(shard_id)
                    for forb in shard_forbidden:
                        if _matches_prefix(f, forb):
                            forbidden_hits.append(f"FORBIDDEN_SCOPE [{shard_id}] {f} (via {raw_spec}) hits {forb}")
                spec_owners.append((shard_id, norm, True))
                continue

            dir_children = [f for f in universe_files if f.startswith(norm + "/")]
            if had_slash or ((resolved_root / norm).is_dir() and norm not in existing_ref_files):
                if not dir_children and kind != "new":
                    missing_existing.append(f"MISSING_FILE [{shard_id}] directory has no files: {raw_spec}")
                for f in dir_children:
                    file_owners[f].add(shard_id)
                spec_owners.append((shard_id, norm, True))
                continue

            file_owners[norm].add(shard_id)
            spec_owners.append((shard_id, norm, False))
            if kind == "rm":
                if norm not in existing_ref_files:
                    missing_existing.append(f"MISSING_FILE [{shard_id}] git_rm_files missing: {norm}")
            elif kind == "owned" and norm not in new_set and norm not in existing_ref_files:
                missing_existing.append(f"MISSING_FILE [{shard_id}] missing at base/disk: {norm}")

    for path, owners in sorted(file_owners.items()):
        if len(owners) > 1:
            overlaps.append(f"OVERLAP {path} claimed by {', '.join(sorted(owners))}")

    for i, (sid_a, spec_a, is_pat_a) in enumerate(spec_owners):
        for sid_b, spec_b, is_pat_b in spec_owners[i + 1 :]:
            if sid_a == sid_b:
                continue
            if not is_pat_a and not is_pat_b:
                continue
            if _has_glob(spec_a):
                if not _has_glob(spec_b) and _compile_posix_glob(spec_a).match(spec_b):
                    overlaps.append(f"OVERLAP pattern {spec_a} ({sid_a}) covers {spec_b} ({sid_b})")
            elif _has_glob(spec_b):
                if _compile_posix_glob(spec_b).match(spec_a):
                    overlaps.append(f"OVERLAP pattern {spec_b} ({sid_b}) covers {spec_a} ({sid_a})")
            else:
                if _matches_prefix(spec_b, spec_a) or _matches_prefix(spec_a, spec_b):
                    overlaps.append(f"OVERLAP prefix {spec_a} ({sid_a}) overlaps {spec_b} ({sid_b})")

    overlaps = sorted(set(overlaps))
    forbidden_hits = sorted(set(forbidden_hits))
    missing_existing = sorted(set(missing_existing))
    ok = not overlaps and not forbidden_hits and not missing_existing
    return {
        "ok": ok,
        "shard_count": len(seen_shard_ids),
        "overlaps": overlaps,
        "forbidden_hits": forbidden_hits,
        "missing_existing": missing_existing,
        "branch_conflicts": [],
    }


def verify_branches(
    root: Path,
    branches: list[str],
    *,
    base_ref: str | None = None,
    force_clone_fallback: bool = False,
) -> list[str]:
    resolved_root = root.resolve()
    resolved_base = _resolve_base_ref(resolved_root, base_ref)
    if not resolved_base:
        raise ValueError("Cannot resolve --base ref for --verify-branches")
    conflicts: list[str] = []
    for br in branches:
        clean, detail = check_git_merge_clean(
            resolved_root, resolved_base, br, force_clone_fallback=force_clone_fallback
        )
        if not clean:
            conflicts.append(f"BRANCH_CONFLICT {br} vs {resolved_base}: {detail}")
    for i, br_a in enumerate(branches):
        for br_b in branches[i + 1 :]:
            clean, detail = check_git_merge_clean(
                resolved_root, br_a, br_b, force_clone_fallback=force_clone_fallback
            )
            if not clean:
                conflicts.append(f"PAIRWISE_CONFLICT {br_a} vs {br_b}: {detail}")
    return conflicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate multi-shard file disjointness and merge cleanliness.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--plan", type=Path, default=None, help="Path to shard-plan JSON.")
    parser.add_argument("--base", type=str, default=None, help="Base git ref (default feat/v0.2.0-dev or HEAD).")
    parser.add_argument(
        "--verify-branches",
        nargs="*",
        default=[],
        help="Optional branch/commit refs to check conflict-free merge against --base and pairwise.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    if args.plan is None and not args.verify_branches:
        parser.exit(2, "SHARD_DISJOINTNESS_ERROR: provide --plan <path> and/or --verify-branches ...\n")

    try:
        if args.plan is not None:
            plan_data = json.loads(args.plan.read_bytes())
            report = validate_shard_plan(args.root, plan_data, base_ref=args.base)
        else:
            report = {
                "ok": True,
                "shard_count": 0,
                "overlaps": [],
                "forbidden_hits": [],
                "missing_existing": [],
                "branch_conflicts": [],
            }
        if args.verify_branches:
            conflicts = verify_branches(args.root, args.verify_branches, base_ref=args.base)
            report["branch_conflicts"] = conflicts
            if conflicts:
                report["ok"] = False
    except TimeoutError:
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        if args.json:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        else:
            sys.stderr.write(f"SHARD_DISJOINTNESS_VERDICT=FAIL {exc}\n")
        return 2

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return 0 if report["ok"] else 1

    issues = [
        *report["overlaps"],  # type: ignore[misc]
        *report["forbidden_hits"],  # type: ignore[misc]
        *report["missing_existing"],  # type: ignore[misc]
        *report["branch_conflicts"],  # type: ignore[misc]
    ]
    for item in issues:
        print(f"  - {item}")
    verdict = "PASS" if report["ok"] else "FAIL"
    print(
        f"SHARD_DISJOINTNESS_VERDICT={verdict} "
        f"shards={report['shard_count']} "
        f"overlaps={len(report['overlaps'])} "  # type: ignore[arg-type]
        f"forbidden_hits={len(report['forbidden_hits'])} "  # type: ignore[arg-type]
        f"missing_existing={len(report['missing_existing'])} "  # type: ignore[arg-type]
        f"branch_conflicts={len(report['branch_conflicts'])}"  # type: ignore[arg-type]
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
