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

"""Check simulator production reachability, Stage-E sources, and dispatch receipts.

Pass --base to ratchet new public definitions, and --target (or --head) to read
a committed snapshot. Source checks use the worktree by default.

--audit-ledger reads a JSON object with an entries list (shards is an alias),
or a bare list. The object may include wave_id, plan_path (relative to the
ledger), and gemini_repo_edit_count. Each entry requires shard_id,
wave_base_sha, output_commit_sha, runner, auth_provider, model, exit_code,
and gemini_repo_edit_count.

--plan overrides plan_path. The plan is a JSON list or an object with a
shards/entries list. Each row is a shard ID string or an object with shard_id,
id, or name.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

if __package__:
    from .sim import _arch_governance_ag015 as ag015
else:
    from sim import _arch_governance_ag015 as ag015

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mindie_agent.core.process import Deadline, ProcessSpec, run_owned  # noqa: E402

ORPHAN = "TS001_ORPHAN_SIM_PUBLIC_SYMBOL"
SSOT = "TS002_SCRIPTS_DEV_SSOT_IMPORT"
ZERO_SHA = "TS003_NO_FORGED_ZERO_SHA"
LEDGER = "TS004_CODEX_DISPATCH_LEDGER_AUDIT"

_SIM = "mindie_agent/sim"
_DEV = "scripts/dev"
_WEEKLY_AUDIT = "scripts/ci/sim/weekly_track_audit.py"
_PYPROJECT = "pyproject.toml"
_SCAN_PATHS = (_SIM, _DEV, _WEEKLY_AUDIT, _PYPROJECT)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_ADMISSION = "mindie_agent.contracts.stage_e_admission"
_CANONICAL_QUANT = "STAGE_E_CANONICAL_QUANT_CLASSES"
_CATALOG_NAME = re.compile(
    r"(?:^|_)(?:MODELS|PINS|PINNED|TRACKS|MODEL_(?:CONFIGS?|CATALOG|INVENTORY|REVISIONS))(?:_|$)"
)
_CATALOG_FIELDS = frozenset({"pin_id", "commit", "commit_sha", "revision", "model_id", "model_slug"})
_OPENAI_RUNNER = re.compile(r"""(?:^|[/\\\s"'])p5_openai_fast\.py(?=$|[\s"'])""")
_MAGPIE_RUNNER = re.compile(r"""(?:^|[/\\\s"'])p5_magpie_fast\.py(?=$|[\s"'])""")
_COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")
_ZERO_SHA_VALUE = "0" * 64
_JSON_ZERO_SHA = re.compile(r'(?<!\\)"0{64}"')


@dataclass(frozen=True, slots=True, order=True)
class Finding:
    rule: str
    path: str
    line: int
    message: str


def _git(root: Path, *args: str) -> bytes:
    result = run_owned(ProcessSpec(("git", *args), Deadline.from_timeout(30), cwd=root))
    if result.timed_out:
        raise TimeoutError(f"git {args[0]} timed out")
    if result.exit_code != 0 or result.stdout_truncated or result.stderr_truncated:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"git {args[0]} failed: {detail or result.exit_code}")
    return result.stdout


def _git_paths(root: Path, *args: str) -> set[str]:
    return {os.fsdecode(path) for path in _git(root, *args).split(b"\0") if path}


def _commit(root: Path, ref: str) -> str:
    return _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


def _scan_path(path: str) -> bool:
    return path in {_WEEKLY_AUDIT, _PYPROJECT} or (
        path.startswith((_SIM + "/", _DEV + "/"))
        and PurePosixPath(path).suffix in {".py", ".json"}
        and "__pycache__" not in PurePosixPath(path).parts
    )


def _worktree_sources(root: Path) -> Iterator[tuple[str, str]]:
    for directory in (_SIM, _DEV):
        for file in sorted((root / directory).rglob("*")):
            path = file.relative_to(root).as_posix()
            if _scan_path(path) and file.is_file():
                yield path, file.read_text(encoding="utf-8")
    for path in (_WEEKLY_AUDIT, _PYPROJECT):
        if (root / path).is_file():
            yield path, (root / path).read_text(encoding="utf-8")


def _committed_sources(root: Path, ref: str) -> Iterator[tuple[str, str]]:
    paths = _git_paths(root, "ls-tree", "-z", "--name-only", ref, "--", *_SCAN_PATHS)
    if paths:
        archive = _git(root, "archive", "--format=tar.gz", ref, "--", *sorted(paths))
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tree:
            for entry in tree:
                if entry.isfile() and _scan_path(entry.name):
                    source = tree.extractfile(entry)
                    if source is not None:
                        yield entry.name, source.read().decode()


def _public_definitions(tree: ast.Module) -> dict[tuple[type, str], int]:
    definitions: dict[tuple[type, str], int] = {}
    type_checking, typing_modules = ag015._typing_check_aliases(tree)

    def collect(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, _DEFINITIONS):
                if not node.name.startswith("_"):
                    definitions.setdefault((type(node), node.name), node.lineno)
            elif isinstance(node, ast.If) and ag015._is_type_checking_if(node, type_checking, typing_modules):
                collect(node.orelse)
            else:
                ag015._walk_nested_stmt_bodies(node, collect)

    collect(tree.body)
    return definitions


def _new_definitions(
    root: Path, base: str, target: str | None, trees: dict[str, ast.Module],
) -> list[tuple[str, str, int]]:
    refs = (base, target) if target else (base,)
    changed = _git_paths(root, "diff", "--no-renames", "--diff-filter=ACM", "--name-only", "-z", *refs, "--", _SIM)
    if target is None:
        changed.update(_git_paths(root, "ls-files", "--others", "--exclude-standard", "-z", "--", _SIM))
    candidates = sorted(path for path in changed & trees.keys() if path.startswith(_SIM + "/"))
    if not candidates:
        return []
    old_paths = _git_paths(root, "ls-tree", "-rz", "--name-only", base, "--", _SIM)
    result = []
    for path in candidates:
        current = _public_definitions(trees[path])
        if path in old_paths and current:
            previous = ast.parse(_git(root, "show", f"{base}:{path}"), filename=path)
            for key in _public_definitions(previous):
                current.pop(key, None)
        result.extend((path, name, line) for (_, name), line in current.items())
    return result


def _reachable_symbols(root: Path, trees: dict[str, ast.Module]) -> set[tuple[str, str]]:
    modules = {
        ag015._module_name_for_rel(PurePosixPath(path)): PurePosixPath(path)
        for path in trees if path.startswith(_SIM + "/")
    }
    indices = {
        name: ag015._build_module_index(name, path, trees[path.as_posix()], modules)
        for name, path in modules.items()
    }
    seeds, _ = ag015._check_public_entrypoint_contract(root, indices)
    descriptor_roots, _ = ag015._leaf_descriptor_roots(indices)
    solver = ag015._ReachabilitySolver(indices, modules, ag015._parse_builtin_stack_plugins(indices))
    solver.solve((*seeds, (ag015._LEAF_REGISTRY_MODULE, "_DEFAULT_DESCRIPTORS"), *descriptor_roots))
    return solver.reached_symbols


def _canonical_module(module: str) -> bool:
    return module in {_ADMISSION, ag015.SIM_MODULE} or module.startswith(ag015.SIM_MODULE + ".")


def _scan_ssot(path: str, tree: ast.Module) -> list[Finding]:
    findings = []
    canonical_import = False
    module_refs: set[str] = set()
    attributes: list[ast.Attribute] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if _canonical_module(node.module):
                canonical_import |= any(alias.name.isupper() for alias in node.names)
            module_refs.update(
                alias.asname or alias.name for alias in node.names if _canonical_module(f"{node.module}.{alias.name}")
            )
        elif isinstance(node, ast.Import):
            module_refs.update(alias.asname or alias.name for alias in node.names if _canonical_module(alias.name))
        elif isinstance(node, ast.Attribute) and node.attr.isupper():
            attributes.append(node)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            if _CANONICAL_QUANT in names:
                findings.append(Finding(SSOT, path, node.lineno, f"Import {_CANONICAL_QUANT} from its canonical source."))
            value = node.value
            if isinstance(value, ast.Dict) and value.keys:
                row_fields = {
                    key.value for row in value.values if isinstance(row, ast.Dict)
                    for key in row.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)
                }
                named_catalog = any(_CATALOG_NAME.search(name.upper()) for name in names)
                literal_keys = all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in value.keys)
                if literal_keys and (named_catalog or row_fields & _CATALOG_FIELDS):
                    findings.append(Finding(SSOT, path, node.lineno, "Import the canonical model or pin inventory."))
    if not canonical_import and not any(ast.unparse(attr.value) in module_refs for attr in attributes):
        findings.append(Finding(SSOT, path, 1, "Import a canonical constant from Stage-E admission or mindie_agent.sim."))
    return findings


def _is_zero_sha(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value == _ZERO_SHA_VALUE
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return (
            isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)
            and (node.left.value, node.right.value) in {("0", 64), (64, "0")}
            and (type(node.left.value) is int or type(node.right.value) is int)
        )
    return False


def check_sources(root: Path, base_ref: str | None, target_ref: str | None) -> list[Finding]:
    base = _commit(root, base_ref) if base_ref else None
    target = _commit(root, target_ref) if target_ref and target_ref.upper() != "WORKTREE" else None
    sources = _committed_sources(root, target) if target else _worktree_sources(root)
    trees: dict[str, ast.Module] = {}
    findings: list[Finding] = []
    project = ""
    for path, source in sources:
        if path == _PYPROJECT:
            project = source
            continue
        if path.endswith(".json"):
            findings.extend(
                Finding(ZERO_SHA, path, source.count("\n", 0, match.start()) + 1, "Use a real evidence/source SHA-256.")
                for match in _JSON_ZERO_SHA.finditer(source)
            )
            continue
        tree = ast.parse(source, filename=path)
        if source.strip() and (path == _WEEKLY_AUDIT or path.startswith(_DEV + "/")):
            findings.extend(_scan_ssot(path, tree))
        if path.startswith((_SIM + "/", _DEV + "/")):
            findings.extend(
                Finding(ZERO_SHA, path, node.lineno, "Use a real evidence/source SHA-256.")
                for node in ast.walk(tree) if _is_zero_sha(node)
            )
        if base and path.startswith(_SIM + "/"):
            trees[path] = tree

    candidates = _new_definitions(root, base, target, trees) if base else []
    if candidates:
        if target:
            with tempfile.TemporaryDirectory(prefix="ts-entrypoints-") as tmp:
                snapshot = Path(tmp)
                if project:
                    (snapshot / _PYPROJECT).write_text(project, encoding="utf-8")
                reached = _reachable_symbols(snapshot, trees)
        else:
            reached = _reachable_symbols(root, trees)
        findings.extend(
            Finding(ORPHAN, path, line, f"Public symbol {name!r} is unreachable from the AG015-B production roots.")
            for path, name, line in candidates
            if (ag015._module_name_for_rel(PurePosixPath(path)), name) not in reached
        )
    return findings


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _zero(value: object) -> bool:
    return type(value) is int and value == 0


def _rows(payload: object, first: str, second: str) -> list[object]:
    rows = payload.get(first, payload.get(second)) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"expected a nonempty JSON list under {first!r} or {second!r}")
    return rows


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate JSON field {name!r}")
        fields[name] = value
    return fields


def _ledger_commit(value: object, repo: Path | None) -> str:
    if not isinstance(value, str) or not _COMMIT_SHA.fullmatch(value) or not value.strip("0"):
        raise ValueError("expected a nonzero lowercase hexadecimal commit SHA of 7 to 40 characters")
    if repo is None:
        return value
    resolved = _commit(repo, value)
    if not resolved.startswith(value):
        raise ValueError(f"{value!r} does not resolve to a commit by SHA")
    return resolved


def _plan_shards(path: Path, repo: Path | None) -> tuple[set[str], str | None]:
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
    rows = _rows(data, "shards", "entries")
    shards: set[str] = set()
    for row in rows:
        shard = (row.get("shard_id") or row.get("id") or row.get("name")) if isinstance(row, dict) else row
        if not isinstance(shard, str) or not shard.strip():
            raise ValueError(f"{path}: each plan shard requires a nonempty shard ID")
        shards.add(shard)
    base = None
    if isinstance(data, dict) and "base_commit" in data:
        try:
            base = _ledger_commit(data["base_commit"], repo)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid base_commit ({exc})") from exc
    return shards, base


def _invalid_dispatch(entry: dict[str, object]) -> list[str]:
    runner = entry.get("runner")
    runner = runner if isinstance(runner, str) else ""
    provider = entry.get("provider")
    invalid = []
    if runner == "codex-magpie" or _MAGPIE_RUNNER.search(runner):
        if "p5_magpie_sol" in runner.casefold() or _OPENAI_RUNNER.search(runner):
            invalid.append("runner (expected a single fast Codex dispatcher)")
        if entry.get("auth_provider") != "magpie_home" or provider not in (None, "", "magpie_home"):
            invalid.append("auth_provider/provider (expected magpie_home)")
        if entry.get("model") != "codex/gpt-6.2-sol":
            invalid.append("model (expected codex/gpt-6.2-sol)")
        if entry.get("service_tier") != "fast":
            invalid.append("service_tier (expected fast)")
    else:
        if "magpie" in runner.casefold() or not _OPENAI_RUNNER.search(runner):
            invalid.append("runner (expected p5_openai_fast.py or p5_magpie_fast.py / codex-magpie)")
        if entry.get("auth_provider") != "openai" or "magpie" in str(provider).casefold():
            invalid.append("auth_provider/provider (expected openai)")
        if entry.get("model") != "gpt-6.2-sol":
            invalid.append("model (expected gpt-6.2-sol)")
    return invalid


def audit_ledger(path: Path, plan: Path | None = None, *, repo: Path | None = None) -> list[Finding]:
    findings: list[Finding] = []

    def reject(message: str) -> None:
        findings.append(Finding(LEDGER, str(path), 1, message))

    try:
        payload = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
        entries = _rows(payload, "entries", "shards")
        if isinstance(payload, dict):
            if "gemini_repo_edit_count" in payload and not _zero(payload["gemini_repo_edit_count"]):
                reject("Top-level gemini_repo_edit_count must be the integer 0.")
            if any("magpie" in str(payload.get(key)).casefold() for key in ("runner", "provider", "auth_provider")):
                invalid = _invalid_dispatch({
                    "runner": "codex-magpie", "auth_provider": "magpie_home",
                    "model": "codex/gpt-6.2-sol", "service_tier": "fast",
                } | payload)
                if invalid:
                    reject(f"Top-level Codex dispatch has invalid fields: {', '.join(invalid)}.")
            if plan is None and "plan_path" in payload:
                value = payload["plan_path"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("plan_path must be a nonempty path")
                plan = path.parent / value
        shards, base = _plan_shards(plan, repo) if plan is not None else (set(), None)
        passing: set[str] = set()
        for index, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                reject(f"Entry {index} must be an object.")
                continue
            invalid = [] if _nonempty(entry.get("shard_id")) else ["shard_id"]
            for key in ("wave_base_sha", "output_commit_sha"):
                try:
                    commit = _ledger_commit(entry.get(key), repo)
                except ValueError as exc:
                    invalid.append(f"{key} ({exc})")
                    continue
                if repo is not None and base is not None:
                    try:
                        _git(repo, "merge-base", "--is-ancestor", base, commit)
                    except ValueError:
                        invalid.append(f"{key} ({base} is not an ancestor of {commit})")
            invalid.extend(_invalid_dispatch(entry))
            invalid.extend(key for key in ("exit_code", "gemini_repo_edit_count") if not _zero(entry.get(key)))
            if invalid:
                reject(f"Entry {index} ({entry.get('shard_id')!r}) has invalid fields: {', '.join(invalid)}.")
            else:
                passing.add(entry["shard_id"])
        for shard in sorted(shards - passing):
            reject(f"Missing passing ledger entry for plan shard {shard!r}.")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        reject(str(exc))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", "--root", type=Path, default=ROOT, help="repository checkout")
    parser.add_argument("--base", help="base commit for public-symbol reachability")
    parser.add_argument("--target", "--head", help="target commit (default: worktree)")
    parser.add_argument("--audit-ledger", type=Path, help="JSON Codex dispatch ledger")
    parser.add_argument("--plan", type=Path, help="JSON shard plan for ledger completeness")
    parser.add_argument("--json", action="store_true", help="emit JSON findings")
    args = parser.parse_args(argv)
    if args.plan and not args.audit_ledger:
        parser.error("--plan requires --audit-ledger")
    errors: list[str] = []
    findings: list[Finding] = []
    try:
        repo = args.repo.resolve()
        findings = check_sources(repo, args.base, args.target)
        if args.audit_ledger is not None:
            findings.extend(audit_ledger(args.audit_ledger, args.plan, repo=repo if (repo / ".git").exists() else None))
    except (OSError, ValueError, SyntaxError, tarfile.TarError) as exc:
        errors.append(str(exc))
    findings.sort()
    status = "FAIL" if findings or errors else "PASS"
    if args.json:
        print(json.dumps({"status": status, "findings": [asdict(item) for item in findings], "errors": errors}))
    else:
        for item in findings:
            print(f"[{item.rule}] {item.path}:{item.line}: {item.message}")
        for error in errors:
            print(error, file=sys.stderr)
        print(f"check_no_two_skin: {status} ({len(findings)} findings)")
    return int(status == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
