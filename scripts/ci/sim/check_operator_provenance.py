# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify pinned upstream sources used by simulator operator implementations.

[Role] Check literal SourceRef declarations against local Git objects without importing operators.
[Invariants] Require repository-relative paths, full commits and SHA-256 digests.
[Timeouts & Locks] Bounded local Git reads. No locks or network.
[Side-Effect Policy] Reads source and Git objects without modifying repositories.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mindie_agent.core.process import Deadline, ProcessSpec, run_owned  # noqa: E402

_SOURCE_FIELDS = ("repository", "revision", "relative_path", "source_sha256")
_CONSTRUCTORS = {"SourceRef": _SOURCE_FIELDS}
_REVISION = re.compile(r"[0-9a-fA-F]{40}\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_GIT_TIMEOUT_SECONDS = 20
_OPERATOR_DIRECTORY = Path('mindie_agent/sim/prediction/operators')
_UNAVAILABLE_MOUNT = {"source_repository_missing", "source_repository_not_mount_root"}


@dataclass(frozen=True)
class Violation:
    location: str
    reason: str


def _constant(node, names):
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise ValueError(f"nonliteral_reference_field:{node.id}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _constant(node.left, names) + _constant(node.right, names)
    return ast.literal_eval(node)


def _constants(tree):
    names = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = (statement.target,)
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id.isupper():
                try:
                    names[target.id] = _constant(statement.value, names)
                except (TypeError, ValueError):
                    names.pop(target.id, None)
    return names


def _ast_references(root):
    violations, refs = [], []
    for file in sorted((root / _OPERATOR_DIRECTORY).rglob("*.py")):
        rel = file.relative_to(root)
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(rel))
        except TimeoutError:
            raise
        except (SyntaxError, OSError, UnicodeError) as exc:
            violations.append(Violation(str(rel), f"source_scan_failed:{exc}"))
            continue
        names = _constants(tree)
        aliases = dict(_CONSTRUCTORS)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                aliases.update({name.asname or name.name: _CONSTRUCTORS[name.name]
                                for name in node.names if name.name in _CONSTRUCTORS})
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                fields = aliases.get(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                fields = _CONSTRUCTORS.get(node.func.attr)
            else:
                fields = None
            if fields is None:
                continue
            location = f"{rel.as_posix()}:{node.lineno}"
            try:
                if len(node.args) > len(fields):
                    raise ValueError("too_many_reference_fields")
                values = dict(zip(fields, (_constant(arg, names) for arg in node.args), strict=False))
                for keyword in node.keywords:
                    if keyword.arg not in fields or keyword.arg in values:
                        raise ValueError("unknown_or_duplicate_reference_field")
                    values[keyword.arg] = _constant(keyword.value, names)
                if set(values) != set(fields):
                    raise ValueError("missing_reference_fields")
            except (ValueError, TypeError) as exc:
                violations.append(Violation(location, f"invalid_static_source_ref:{exc}"))
                continue
            refs.append((location, values))
    return refs, violations


def _valid_fields(ref):
    for key in _SOURCE_FIELDS:
        if not isinstance(ref.get(key), str) or not ref[key].strip():
            return f"missing_{key}"
    if not _REVISION.fullmatch(ref["revision"]):
        return "invalid_revision"
    path = ref["relative_path"]
    if set(path.split("/")) & {".", "..", ""} or any(char in path for char in ("\\", ":", "\x00")):
        return "invalid_relative_path"
    if not _SHA256.fullmatch(ref["source_sha256"]):
        return "invalid_source_sha256"
    return None


def _load_blob(repo_dir, revision, path):
    if repo_dir is None or not repo_dir.is_dir():
        return "source_repository_missing", None

    def read(*args):
        result = run_owned(ProcessSpec(
            ("git", "--no-replace-objects", *args),
            Deadline.from_timeout(_GIT_TIMEOUT_SECONDS),
            cwd=repo_dir,
            env_overrides=(("GIT_NO_LAZY_FETCH", "1"), ("GIT_ALLOW_PROTOCOL", "")),
        ))
        if result.exit_code is None or result.stdout_truncated:
            raise OSError("local Git read failed")
        return result

    try:
        mount = repo_dir.resolve()
        bare = read("rev-parse", "--is-bare-repository")
        if bare.exit_code:
            return "source_repository_not_mount_root", None
        root = read("rev-parse", "--path-format=absolute",
                    "--git-dir" if bare.stdout.strip() == b"true" else "--show-toplevel")
        if root.exit_code or Path(os.fsdecode(root.stdout.rstrip(b"\n"))).resolve() != mount:
            return "source_repository_not_mount_root", None
        commit = read("cat-file", "-t", revision)
        if commit.exit_code or commit.stdout.strip() != b"commit":
            return "source_revision_not_commit", None
        object_name = f"{revision}:{path}"
        blob_type = read("cat-file", "-t", object_name)
        if blob_type.exit_code:
            return "source_blob_missing", None
        if blob_type.stdout.strip() != b"blob":
            return "source_path_not_blob", None
        result = read("cat-file", "blob", object_name)
    except TimeoutError:
        raise
    except OSError:
        return "source_git_read_failed", None
    if result.exit_code:
        return "source_blob_missing", None
    blob = result.stdout
    lines = blob.split(b"\n") if blob else []
    if blob.endswith(b"\n"):
        lines.pop()
    return hashlib.sha256(blob).hexdigest(), lines


def _repository_directories(repository, refs_root, repo_map):
    raw_basename = repository.rsplit("/", 1)[-1]
    # Catalog labels can describe a toolchain after the upstream slug.
    basename = re.sub(r" \([^()]+\)\Z", "", raw_basename)
    mapped = repo_map.get(repository, repo_map.get(raw_basename, repo_map.get(basename)))
    if mapped is not None:
        return (mapped,)
    if basename in {"", ".", ".."} or any(char in basename for char in "\\:\x00"):
        raise ValueError(f"invalid_repository_basename:{repository}")
    primary = refs_root / basename
    if refs_root.name == "npu_refs":
        # Source snapshots in npu_refs may have their Git checkout in the sibling root.
        checkout = refs_root.with_name("upstream-refs") / basename
        if checkout.is_dir():
            return primary, checkout
    return (primary,)


def verify(root, *, refs_root=None, repo_map=None):
    refs, violations = _ast_references(root)
    if not refs:
        violations.append(Violation(str(_OPERATOR_DIRECTORY), "no_source_refs_found"))
    verified, blobs = set(), {}
    repo_map = repo_map or {}
    refs_root = (refs_root if refs_root is not None else Path.home() / "npu_refs").absolute()
    for location, ref in refs:
        invalid = _valid_fields(ref)
        if invalid is not None:
            violations.append(Violation(location, invalid))
            continue
        identity = tuple(ref[key] for key in _SOURCE_FIELDS)
        if identity in verified:
            continue
        verified.add(identity)
        repository, revision, path, sha = (ref[key] for key in _SOURCE_FIELDS)
        try:
            directories = _repository_directories(repository, refs_root, repo_map)
        except ValueError as exc:
            violations.append(Violation(location, str(exc)))
            continue
        for directory in directories:
            key = directory, revision, path
            if key not in blobs:
                blobs[key] = _load_blob(*key)
            digest, lines = blobs[key]
            if digest not in _UNAVAILABLE_MOUNT:
                break
        if lines is None:
            violations.append(Violation(location, f"{digest}:{repository}:{path}"))
            continue
        if digest != sha.lower():
            violations.append(Violation(location, f"source_sha256_mismatch:{repository}:{path}"))
    return len(verified), violations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--refs-root", type=Path,
        help="reference root (default: ~/npu_refs, with sibling upstream-refs for missing Git mounts)",
    )
    parser.add_argument("--repo-map", metavar="NAME=PATH", action="append", default=[])
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / _OPERATOR_DIRECTORY).is_dir():
        parser.error(f"root must contain {_OPERATOR_DIRECTORY.as_posix()}")
    repo_map = {}
    for entry in args.repo_map:
        name, _, path = entry.partition("=")
        if not name.strip() or not path.strip() or name in repo_map:
            parser.error("each --repo-map must be a unique NAME=PATH")
        repo_map[name] = Path(path)
    checked, violations = verify(root, refs_root=args.refs_root, repo_map=repo_map)
    if args.format == "json":
        print(json.dumps({"checked": checked, "violations": [asdict(item) for item in violations]}, indent=2))
    else:
        for item in violations:
            print(f"{item.location}: {item.reason}")
        print(f"operator provenance violations: {len(violations)} ({checked} references checked)")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
