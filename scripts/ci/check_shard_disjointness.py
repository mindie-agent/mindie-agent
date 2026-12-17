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

"""Validate shard ownership at the sealed plan commit and worker changes at the wave start."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindie_agent.core.process import (  # noqa: E402
    Deadline,
    ProcessSpec,
    SpawnSpec,
    run_owned,
    spawn_owned,
)
from scripts.ci import check_sim_hub_dag, pre_gate_check  # noqa: E402

_SCHEMA = "mindie-sim.wave-b-master-shard-plan/3.3"
_GLOB_CHARS = frozenset("*?[")
_ISSUES = (
    "overlaps",
    "forbidden_hits",
    "missing_existing",
    "existing_in_new_files",
    "dep_issues",
    "ordered_cutover_errors",
    "deletion_consumer_issues",
    "same_wave_api_races",
    "worker_diff_issues",
    "branch_conflicts",
)


def _git(root: Path, *args: str) -> bytes:
    result = run_owned(ProcessSpec(("git", *args), Deadline.from_timeout(60), cwd=root))
    if result.timed_out:
        raise TimeoutError(f"git {args[0]} timed out")
    if result.exit_code != 0 or result.stdout_truncated:
        detail = result.stderr.decode(errors="replace").strip() or f"exit {result.exit_code}"
        if result.stdout_truncated:
            detail = "truncated output"
        raise ValueError(f"git {' '.join(args)}: {detail}")
    return result.stdout


def _commit(root: Path, ref: str) -> str:
    return (
        _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        .decode()
        .strip()
    )


def _require_ancestor(root: Path, ancestor: str, descendant: str) -> None:
    if _git(root, "merge-base", ancestor, descendant).decode().strip() != ancestor:
        raise ValueError(f"{descendant} must descend from {ancestor}")


def _wave_start(root: Path, plan_oid: str | None, wave_base: str | None) -> str | None:
    if wave_base is None:
        return plan_oid
    wave_oid = _commit(root, wave_base)
    if plan_oid is not None:
        _require_ancestor(root, plan_oid, wave_oid)
    return wave_oid


def _legacy_base(root: Path) -> str | None:
    for ref in ("feat/v0.2.0-dev", "origin/feat/v0.2.0-dev", "HEAD"):
        if pre_gate_check._git_ref_exists(root, ref):
            return _commit(root, ref)
    return None


def _plan_base(root: Path, manifest: dict, requested: str | None) -> str | None:
    preflight = manifest.get("preflight", {})
    if not isinstance(preflight, dict):
        raise ValueError("preflight must be an object")
    sealed = manifest.get("base_commit")
    if manifest.get("schema") == _SCHEMA or "base_commit" in manifest or "base_commit" in preflight:
        for label, value in (
            ("base_commit", sealed),
            ("preflight.base_commit", preflight.get("base_commit", sealed)),
        ):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
                raise ValueError(f"{label} must be a sealed 40-hex commit, got {value!r}")
            if value != sealed:
                raise ValueError("preflight.base_commit differs from base_commit")
    if requested is not None or (sealed is not None and (root / ".git").exists()):
        oid = _commit(root, requested if requested is not None else sealed)
        if sealed is not None and oid != sealed:
            raise ValueError(f"--plan-base resolves to {oid}, manifest base_commit is {sealed}")
        return oid
    if (root / ".git").exists():
        return _legacy_base(root)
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


@cache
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


def _tree(root: Path, ref: str | None) -> dict[str, str]:
    """Map paths to Git blob IDs, or to the empty string for a filesystem snapshot."""
    if ref is not None:
        entries = {}
        for record in _git(root, "ls-tree", "-rz", ref).split(b"\0")[:-1]:
            meta, path = record.split(b"\t", 1)
            entries[os.fsdecode(path)] = meta.split()[2].decode("ascii")
        return entries
    if (root / ".git").exists():
        paths = map(
            os.fsdecode,
            _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0")[
                :-1
            ],
        )
    else:
        paths = (p.relative_to(root).as_posix() for p in root.rglob("*") if ".git" not in p.parts)
    return {path: "" for path in paths if (root / path).is_file() or (root / path).is_symlink()}


def _strings(data: dict, key: str) -> list[str]:
    items = data.get(key, [])
    if not isinstance(items, list) or any(
        not isinstance(item, str) or not item.strip() for item in items
    ):
        raise ValueError(f"{key} must be a list of nonempty strings")
    return items


@dataclass(frozen=True, slots=True)
class Claim:
    shard: str
    field: str
    path: str
    directory: bool

    def matches(self, path: str) -> bool:
        if _has_glob(self.path):
            return bool(_compile_posix_glob(self.path).fullmatch(path))
        return _matches_prefix(path, self.path) if self.directory else path == self.path

    @property
    def pattern(self) -> bool:
        return self.directory or _has_glob(self.path)


def _shards(manifest: dict, issues: dict[str, list[str]]) -> tuple[dict[str, dict], str | None]:
    rows = manifest.get("shards")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Shard plan must contain a non-empty 'shards' list")
    preflight_id = None
    if "preflight" in manifest:
        preflight = manifest["preflight"]
        preflight_id = preflight.get("id", "preflight")
        rows = [dict(preflight, id=preflight_id), *rows]
    shards = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Shard entry at index {index} must be an object")
        shard = row.get("id") or row.get("shard_id") or row.get("name")
        if not isinstance(shard, str) or not shard.strip():
            raise ValueError(f"Shard entry at index {index} is missing 'id' / 'shard_id'")
        if shard in shards:
            issues["overlaps"].append(f"DUPLICATE_SHARD_ID: {shard}")
        shards[shard] = row
    return shards, preflight_id


def _wave_ranks(
    manifest: dict, shards: dict[str, dict], preflight: str | None, errors: list[str]
) -> dict[str, int]:
    if manifest.get("schema") != _SCHEMA and "waves" not in manifest:
        return {}
    waves = _strings(manifest, "waves")
    if not waves or len(waves) != len(set(waves)):
        errors.append("waves must be a nonempty ordered list of distinct waves")
    wave_numbers = [re.fullmatch(r"B(\d+)([a-z]+)", name) for name in waves]
    if wave_numbers and all(wave_numbers):
        schedule = [(int(w[1]), w[2]) for w in wave_numbers if w is not None]
        if schedule != sorted(schedule):
            errors.append("Execution phases must be in ascending order")
    order = {name: position for position, name in enumerate(waves)}
    ranks = {}
    deps = {}
    for shard, row in shards.items():
        if shard == preflight:
            ranks[shard] = -1
            continue
        wave = row.get("wave")
        if not isinstance(wave, str) or wave not in order:
            errors.append(f"{shard}: unknown wave {wave!r}")
        else:
            ranks[shard] = order[wave]
        if "depends_on" not in row and manifest.get("schema") == _SCHEMA:
            errors.append(f"{shard}: missing depends_on")
        deps[shard] = _strings(row, "depends_on")
    for shard, predecessors in deps.items():
        for dep in predecessors:
            if dep not in shards:
                errors.append(f"{shard}: unknown dependency {dep}")
            elif dep in ranks and shard in ranks and ranks[dep] >= ranks[shard]:
                errors.append(f"{shard}: dependency {dep} must be in a strictly earlier wave")
    try:
        TopologicalSorter(deps).prepare()
    except CycleError as exc:
        errors.append("dependency cycle: " + " -> ".join(exc.args[1]))
    return ranks


def _claims(shards: dict[str, dict], base_files: set[str]) -> list[Claim]:
    directories = {str(parent) for path in base_files for parent in PurePosixPath(path).parents}
    claims = []
    for shard, row in shards.items():
        for field in ("files", "owned_paths", "new_files", "git_rm_files", "ordered_cutover_files"):
            for raw in _strings(row, field):
                path, directory = normalize_posix_spec(raw)
                claims.append(
                    Claim(
                        shard,
                        "files" if field == "owned_paths" else field,
                        path,
                        directory or path in directories,
                    )
                )
    return claims


def _index_claims(claims: list[Claim], paths: Iterable[str]) -> dict[str, list[Claim]]:
    # Include planned additions even before any branch has created the files.
    universe = set(paths) | {claim.path for claim in claims if not claim.pattern}
    by_path = defaultdict(list)
    for claim in claims:
        matches = (p for p in universe if claim.matches(p)) if claim.pattern else (claim.path,)
        for path in matches:
            by_path[path].append(claim)
    return by_path


def _forbidden(manifest: dict, row: dict) -> list[str]:
    return [
        normalize_posix_spec(p)[0]
        for p in _strings(manifest, "forbidden_prefixes") + _strings(row, "forbidden_prefixes")
    ]


def _check_ownership(
    manifest: dict,
    forbidden: dict[str, list[str]],
    claims: list[Claim],
    by_path: dict[str, list[Claim]],
    base_files: set[str],
    issues: dict[str, list[str]],
) -> None:
    existing: set[Claim] = set()
    for path, owners in by_path.items():
        regular = {claim.shard for claim in owners if claim.field != "ordered_cutover_files"}
        if len(regular) > 1:
            issues["overlaps"].append(f"OVERLAP {path} claimed by {', '.join(sorted(regular))}")
        for claim in owners:
            if path in base_files:
                existing.add(claim)
                if claim.field == "new_files":
                    issues["existing_in_new_files"].append(
                        f"EXISTING_NEW_FILE [{claim.shard}] {path}"
                    )
            for prefix in forbidden[claim.shard]:
                if _matches_prefix(path, prefix):
                    issues["forbidden_hits"].append(
                        f"FORBIDDEN_SCOPE [{claim.shard}] {path} hits {prefix}"
                    )

    legacy_new = {
        (c.shard, c.path)
        for c in claims
        if c.field == "new_files" and manifest.get("schema") != _SCHEMA
    }
    for claim in claims:
        needs_file = claim.field == "git_rm_files" or (
            claim.field == "files" and (claim.shard, claim.path) not in legacy_new
        )
        if needs_file and claim not in existing:
            issues["missing_existing"].append(
                f"MISSING_FILE [{claim.shard}] {claim.field}: {claim.path}"
            )
        for prefix in forbidden[claim.shard]:
            if _matches_prefix(claim.path, prefix) or _matches_prefix(
                prefix, claim.path.rstrip("/*")
            ):
                issues["forbidden_hits"].append(
                    f"FORBIDDEN_SCOPE [{claim.shard}] {claim.path} hits {prefix}"
                )

    patterns = [c for c in claims if c.pattern and c.field != "ordered_cutover_files"]
    for a, b in combinations(patterns, 2):
        if a.shard != b.shard and (a.matches(b.path) or b.matches(a.path)):
            issues["overlaps"].append(
                f"OVERLAP pattern {a.path} ({a.shard}) and {b.path} ({b.shard})"
            )


def _cutovers(
    manifest: dict,
    claims: list[Claim],
    by_path: dict[str, list[Claim]],
    ranks: dict[str, int],
    errors: list[str],
) -> set[tuple[str, str]]:
    declared = {(c.shard, c.path) for c in claims if c.field == "ordered_cutover_files"}
    approved = set()
    handoffs = manifest.get("ordered_cutover_handoffs", [])
    if not isinstance(handoffs, list):
        raise ValueError("ordered_cutover_handoffs must be a list")
    for entry in handoffs:
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            raise ValueError("ordered_cutover_handoffs entry must declare a file")
        path = normalize_posix_spec(entry["file"])[0]
        freeze, amputate = entry.get("freeze_shard"), entry.get("amputate_shard")
        if "consumer_shards" not in entry:
            errors.append(f"{path}: missing consumer_shards")
            continue
        consumers = _strings(entry, "consumer_shards")
        if any(not isinstance(s, str) or s not in ranks for s in (freeze, *consumers, amputate)):
            errors.append(
                f"{path}: handoff references unknown shard or wave: {freeze}, {consumers}, {amputate}"
            )
        elif (amputate, path) not in declared:
            errors.append(f"{path}: missing from {amputate}.ordered_cutover_files")
        elif not any(
            c.shard == freeze and c.field in ("files", "new_files") for c in by_path.get(path, ())
        ):
            errors.append(f"{path}: freeze_shard {freeze} does not own the file")
        elif any(ranks[s] >= ranks[amputate] for s in (freeze, *consumers)):
            errors.append(
                f"{path}: freeze_shard and consumer_shards must strictly precede {amputate}"
            )
        else:
            approved.add((amputate, path))
    for shard, path in sorted(declared - approved):
        errors.append(f"{path}: no valid handoff for {shard}.ordered_cutover_files")
    for path in {path for _, path in declared}:
        owners_by_rank = defaultdict(set)
        for c in by_path.get(path, ()):
            if c.shard in ranks:
                owners_by_rank[ranks[c.shard]].add(c.shard)
        for owners in owners_by_rank.values():
            if len(owners) > 1:
                errors.append(
                    f"{path}: same-wave cutover overlap between {', '.join(sorted(owners))}"
                )
    return approved if not errors else set()


def _sources(
    root: Path, tree: dict[str, str], paths: list[str], ref: str | None
) -> Iterator[tuple[str, bytes]]:
    if ref is None:
        for path in paths:
            yield path, (root / path).read_bytes()
        return
    # Request one blob at a time. No per-file subprocess, checkout, or dependency on .gitattributes.
    with spawn_owned(SpawnSpec(("git", "cat-file", "--batch"), cwd=root)) as process:
        stdin, stdout = process.stdin, process.stdout
        assert stdin is not None and stdout is not None
        for path in paths:
            oid = tree[path].encode("ascii")
            stdin.write(oid + b"\n")
            stdin.flush()
            header = stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise ValueError(f"Cannot read {ref}:{path} as a Git blob")
            size = int(header[2])
            data = stdout.read(size)
            if len(data) != size or stdout.read(1) != b"\n":
                raise ValueError(f"Truncated Git blob at {ref}:{path}")
            yield path, data
        stdin.close()
        if process.wait(timeout=10) != 0:
            raise ValueError(f"git cat-file failed while reading {ref}")


def _module(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def _direct_imports(path: str, source: bytes, modules: set[str]) -> Iterator[tuple[int, str]]:
    package = path.rpartition("/")[0].replace("/", ".")
    try:
        for node in ast.walk(ast.parse(source, filename=path)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for module, _ in check_sim_hub_dag.import_targets(node, package, modules):
                    yield node.lineno, module
    except (ImportError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Cannot audit imports in {path}: {exc}") from exc


def _check_imports(
    root: Path,
    ref: str | None,
    tree: dict[str, str],
    by_path: dict[str, list[Claim]],
    ranks: dict[str, int],
    same_wave: bool,
    issues: dict[str, list[str]],
    *,
    frozen_shards: set[str],
    changed: set[str] | None = None,
) -> None:
    if not ranks:
        return
    deletions = {
        p: c.shard
        for p, owners in by_path.items()
        for c in owners
        if c.field == "git_rm_files" and p.endswith(".py")
    }
    if not same_wave and not deletions:
        return
    owners = {p: {c.shard for c in group if c.shard in ranks} for p, group in by_path.items()}
    python_paths = {p for p in tree if p.endswith(".py")}
    modules = {_module(p): p for p in (python_paths | by_path.keys()) if p.endswith(".py")}
    module_names = set(modules)
    scan = python_paths if changed is None else python_paths & changed
    paths = sorted(p for p in scan if deletions or p in owners)
    for path, source in _sources(root, tree, paths, ref):
        source_shards = owners.get(path, set())
        for line, module in _direct_imports(path, source, module_names):
            target = modules.get(module)
            if target is None or target == path:
                continue
            edge = f"{path}:{line} -> {target}"
            deleting = deletions.get(target)
            if deleting in ranks and not any(ranks[s] <= ranks[deleting] for s in source_shards):
                owner = ", ".join(sorted(source_shards)) or "unowned"
                issues["deletion_consumer_issues"].append(
                    f"{edge}: importer ({owner}) needs an owner by {deleting}"
                )
            if same_wave:
                for src in source_shards:
                    for dst in owners.get(target, ()):
                        if (
                            src != dst
                            and ranks[src] == ranks[dst]
                            and (src not in frozen_shards or dst not in frozen_shards)
                        ):
                            issues["same_wave_api_races"].append(f"{edge} ({src} -> {dst})")


def _diff(root: Path, base: str, target: str | None) -> set[tuple[str, str]]:
    revisions = (base,) if target is None else (f"{base}..{target}",)
    fields = _git(root, "diff", "--no-renames", "--name-status", "-z", *revisions, "--").split(
        b"\0"
    )[:-1]
    changes = {
        (status.decode("ascii"), os.fsdecode(path))
        for status, path in zip(fields[::2], fields[1::2], strict=True)
    }
    if target is None:
        untracked = _git(root, "ls-files", "-z", "--others", "--exclude-standard").split(b"\0")[:-1]
        changes.update(("A", os.fsdecode(path)) for path in untracked)
    return changes


def _check_worker(
    changes: set[tuple[str, str]],
    shard: str,
    claims: list[Claim],
    cutovers: set[tuple[str, str]],
    forbidden: list[str],
    errors: list[str],
) -> None:
    verbs = {"files": "M", "new_files": "A", "git_rm_files": "D"}
    for status, path in sorted(changes):
        if any(_matches_prefix(path, prefix) for prefix in forbidden):
            errors.append(f"WORKER_DIFF [{shard}] {status} {path} hits a forbidden prefix")
            continue
        if status == "M" and (shard, path) in cutovers:
            continue
        if not any(
            c.shard == shard and verbs.get(c.field) == status and c.matches(path) for c in claims
        ):
            errors.append(
                f"WORKER_DIFF [{shard}] {status} {path} outside allowed paths or operations"
            )


def check_git_merge_clean(
    root: Path, branch_a: str, branch_b: str, *, force_clone_fallback: bool = False
) -> tuple[bool, str]:
    clean, summary, details = pre_gate_check.check_git_merge_clean(
        root, branch_a, branch_b, force_clone_fallback=force_clone_fallback
    )
    return clean, "\n".join(details) if details else summary


def verify_branches(
    root: Path,
    branches: Sequence[str],
    *,
    base_ref: str | None = None,
    force_clone_fallback: bool = False,
    require_wave_base: bool = False,
    audit_changes: Callable[[str, set[str]], None] | None = None,
) -> list[str]:
    base = _commit(root, base_ref) if base_ref is not None else _legacy_base(root)
    if base is None:
        raise ValueError("Cannot resolve base ref for --verify-branches")
    conflicts = []
    paths = {}
    tips = {}
    for branch in branches:
        try:
            oid = _commit(root, branch)
        except ValueError as exc:
            conflicts.append(f"BRANCH_CONFLICT {branch}: {exc}")
            continue
        tips[branch] = oid
        if require_wave_base:
            _require_ancestor(root, base, oid)
        paths[branch] = {p for _, p in _diff(root, base, oid)}
        if audit_changes is not None:
            audit_changes(oid, paths[branch])
        clean, detail = check_git_merge_clean(
            root, base, oid, force_clone_fallback=force_clone_fallback
        )
        if not clean:
            conflicts.append(f"BRANCH_CONFLICT {branch} vs {base}: {detail}")
    for a, b in combinations(tips, 2):
        for path in sorted(paths[a] & paths[b]):
            conflicts.append(f"BRANCH_OVERLAP {a} and {b}: {path}")
        clean, detail = check_git_merge_clean(
            root, tips[a], tips[b], force_clone_fallback=force_clone_fallback
        )
        if not clean:
            conflicts.append(f"PAIRWISE_CONFLICT {a} vs {b}: {detail}")
    return conflicts


def _report(shard_count: int, issues: dict[str, list[str]]) -> dict[str, object]:
    return {
        "ok": not any(issues.values()),
        "shard_count": shard_count,
        **{key: sorted(set(items)) for key, items in issues.items()},
    }


def validate_shard_plan(
    root: Path,
    plan_data: object,
    *,
    base_ref: str | None = None,
    wave_base: str | None = None,
    shard: str | None = None,
    verify_worker_diff: str | None = None,
    include_worktree: bool = False,
    check_same_wave_imports: bool = False,
    branches: Sequence[str] = (),
) -> dict[str, object]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Repository root does not exist: {root}")
    manifest = {"shards": plan_data} if isinstance(plan_data, list) else plan_data
    if not isinstance(manifest, dict):
        raise ValueError("Shard plan JSON must be an object with 'shards' or a list of shard specs")
    plan_oid = _plan_base(root, manifest, base_ref)
    wave_oid = _wave_start(root, plan_oid, wave_base)
    issues: dict[str, list[str]] = {key: [] for key in _ISSUES}
    shards, preflight = _shards(manifest, issues)
    ranks = _wave_ranks(manifest, shards, preflight, issues["dep_issues"])
    frozen_shards = {
        shard_id
        for shard_id, row in shards.items()
        if row.get("interface_freeze_mode") == "no_public_signature_breaking_changes"
    }
    plan_tree = _tree(root, plan_oid)
    base_files = set(plan_tree)
    claims = _claims(shards, base_files)
    by_path = _index_claims(claims, base_files)
    forbidden = {shard_id: _forbidden(manifest, row) for shard_id, row in shards.items()}
    _check_ownership(manifest, forbidden, claims, by_path, base_files, issues)
    cutovers = _cutovers(manifest, claims, by_path, ranks, issues["ordered_cutover_errors"])

    def audit(ref: str | None, changed: set[str] | None = None) -> None:
        tree = plan_tree if ref == plan_oid else _tree(root, ref)
        index = by_path if tree is plan_tree else _index_claims(claims, tree)
        _check_imports(
            root,
            ref,
            tree,
            index,
            ranks,
            check_same_wave_imports or bool(branches),
            issues,
            frozen_shards=frozen_shards,
            changed=changed,
        )

    if (shard is None) != (verify_worker_diff is None):
        raise ValueError("--shard and --verify-worker-diff must be supplied together")
    if include_worktree and verify_worker_diff is None:
        raise ValueError("--include-worktree requires --verify-worker-diff")
    if check_same_wave_imports and "waves" not in manifest:
        raise ValueError("--check-same-wave-imports requires a plan with waves")
    # The standalone import gate also sees files created since sealing (B4-01).
    audit_ref = None if check_same_wave_imports and wave_base is None and not branches else wave_oid
    if verify_worker_diff is not None:
        if shard not in shards or wave_oid is None:
            raise ValueError(
                f"--verify-worker-diff needs a Git base and a declared shard, got {shard!r}"
            )
        target = verify_worker_diff or ("HEAD" if wave_base is not None else "WORKTREE")
        audit_ref = None if target == "WORKTREE" else _commit(root, target)
        if wave_base is not None:
            _require_ancestor(root, wave_oid, audit_ref or _commit(root, "HEAD"))
        changes = _diff(root, wave_oid, audit_ref)
        if include_worktree and audit_ref is not None:
            local = _diff(root, "HEAD", None)
            dirty_paths = {p for _, p in local}
            net = {(op, p) for op, p in _diff(root, wave_oid, None) if p in dirty_paths}
            changes.update(net)
            # A local reversal may have no net diff from wave start (e.g. deleting a new file).
            reversed_paths = dirty_paths - {p for _, p in net}
            changes.update((op, p) for op, p in local if p in reversed_paths)
            audit(None, changed=dirty_paths)
        _check_worker(
            changes, shard, claims, cutovers, forbidden[shard], issues["worker_diff_issues"]
        )
    audit(audit_ref)

    if branches:
        issues["branch_conflicts"].extend(
            verify_branches(
                root,
                branches,
                base_ref=wave_oid,
                require_wave_base=wave_base is not None,
                audit_changes=audit if ranks else None,
            )
        )
    return _report(len(shards) - int(preflight is not None), issues)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--plan", "--manifest", type=Path, help="Path to shard-plan JSON.")
    parser.add_argument(
        "--plan-base", "--base", help="Immutable commit for existing and planned paths."
    )
    parser.add_argument("--wave-base", help="Start commit of the wave for worker and branch diffs.")
    parser.add_argument("--shard", help="Owner of the worker diff.")
    parser.add_argument(
        "--verify-worker-diff",
        nargs="?",
        const="",
        metavar="REV",
        help="Check a commit or WORKTREE (default HEAD with --wave-base, otherwise WORKTREE).",
    )
    parser.add_argument(
        "--include-worktree", action="store_true", help="Also check uncommitted worker changes."
    )
    parser.add_argument(
        "--check-same-wave-imports",
        action="store_true",
        help="Check direct AST imports across same-wave shards.",
    )
    parser.add_argument(
        "--verify-branches",
        nargs="*",
        default=[],
        help="Check pairwise changed paths and merge cleanliness.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)
    try:
        if args.plan is not None:
            report = validate_shard_plan(
                args.root,
                json.loads(args.plan.read_bytes()),
                base_ref=args.plan_base,
                wave_base=args.wave_base,
                shard=args.shard,
                verify_worker_diff=args.verify_worker_diff,
                include_worktree=args.include_worktree,
                check_same_wave_imports=args.check_same_wave_imports,
                branches=args.verify_branches,
            )
        elif args.verify_branches and not (
            args.shard
            or args.check_same_wave_imports
            or args.include_worktree
            or args.verify_worker_diff is not None
        ):
            issues = {key: [] for key in _ISSUES}
            plan_oid = _commit(args.root, args.plan_base) if args.plan_base is not None else None
            issues["branch_conflicts"] = verify_branches(
                args.root,
                args.verify_branches,
                base_ref=_wave_start(args.root, plan_oid, args.wave_base),
                require_wave_base=args.wave_base is not None,
            )
            report = _report(0, issues)
        else:
            raise ValueError(
                "provide --plan <path> for shard checks, or --verify-branches <refs...>"
            )
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"SHARD_DISJOINTNESS_VERDICT=FAIL {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for key in _ISSUES:
            for message in report[key]:
                print(f"  - {message}")
        verdict = "PASS" if report["ok"] else "FAIL"
        counts = " ".join(f"{key}={len(report[key])}" for key in _ISSUES)
        print(f"SHARD_DISJOINTNESS_VERDICT={verdict} shards={report['shard_count']} {counts}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
