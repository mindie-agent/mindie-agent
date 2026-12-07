# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify source provenance for builtin K2/K3 template catalogs.

[Role] Audit Python source declarations, runtime inventory, and pinned blobs.
[Invariants] Exact SHA-256, repository-relative paths, and inclusive symbol ranges.
[Timeouts & Locks] Bounded local Git reads. No locks or network.
[Side-Effect Policy] Reads source and Git objects without modifying repositories.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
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
_TEMPLATE_FIELDS = (*_SOURCE_FIELDS, "symbol", "line_range")
_CONSTRUCTORS = {"SourceRef": _SOURCE_FIELDS, "TemplateSourceRef": _TEMPLATE_FIELDS}
_REVISION = re.compile(r"[0-9a-fA-F]{40}\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_GIT_TIMEOUT_SECONDS = 20
_TEMPLATE_DIRECTORY = Path('mindie_agent/sim/templates')
_CANN_SYMBOLS_PATH = Path("mindie_agent/contracts/abi_registry/symbols.py")
_UNAVAILABLE_MOUNT = {"source_repository_missing", "source_repository_not_mount_root"}


@dataclass(frozen=True)
class Violation:
    location: str
    reason: str


def _constant(node, names, cann_symbols=None):
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise ValueError(f"nonliteral_reference_field:{node.id}")
    if (
        isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "cann_symbols" and cann_symbols is not None
    ):
        if node.attr in cann_symbols:
            return cann_symbols[node.attr]
        raise ValueError(f"unknown_cann_symbol:{node.attr}")
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_constant(item, names, cann_symbols) for item in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _constant(node.left, names, cann_symbols) + _constant(node.right, names, cann_symbols)
    return ast.literal_eval(node)


def _constants(tree, cann_symbols=None):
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
                    names[target.id] = _constant(statement.value, names, cann_symbols)
                except (TypeError, ValueError):
                    names.pop(target.id, None)
    return names


def _read_cann_symbols(root):
    path = root / _CANN_SYMBOLS_PATH
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        and isinstance(node.annotation, ast.Name) and node.annotation.id == "Final"
        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    }


def _projection_calls(tree, relative):
    # The validated TemplateSourceRef fields are copied verbatim into SourceRef.
    # This projection has no independent provenance record.
    if relative != _TEMPLATE_DIRECTORY / "contracts.py":
        return set()
    projected = set()
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "TemplateSourceRef":
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef) or method.name != "to_source_ref":
                continue
            for statement in method.body:
                call = statement.value if isinstance(statement, ast.Return) else None
                if (
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "SourceRef" and not call.keywords
                    and len(call.args) == len(_SOURCE_FIELDS)
                    and all(isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                            and arg.value.id == "self" and arg.attr == key
                            for arg, key in zip(call.args, _SOURCE_FIELDS, strict=True))
                ):
                    projected.add(call)
    return projected


def _ast_references(root):
    violations, refs = [], []
    cann_symbols = None
    for file in sorted((root / _TEMPLATE_DIRECTORY).rglob("*.py")):
        rel = file.relative_to(root)
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(rel))
        except TimeoutError:
            raise
        except (SyntaxError, OSError, UnicodeError) as exc:
            violations.append(Violation(str(rel), f"source_scan_failed:{exc}"))
            continue
        symbols = None
        if any(
            isinstance(node, ast.ImportFrom) and node.level == 0
            and node.module == "mindie_agent.contracts.abi_registry"
            and any(alias.name == "symbols" and alias.asname == "cann_symbols" for alias in node.names)
            for node in tree.body
        ):
            if cann_symbols is None:
                try:
                    cann_symbols = _read_cann_symbols(root)
                except TimeoutError:
                    raise
                except (SyntaxError, OSError, UnicodeError) as exc:
                    violations.append(Violation(_CANN_SYMBOLS_PATH.as_posix(), f"source_scan_failed:{exc}"))
                    cann_symbols = {}
            symbols = cann_symbols
        names = _constants(tree, symbols)
        aliases = dict(_CONSTRUCTORS)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                aliases.update({name.asname or name.name: _CONSTRUCTORS[name.name]
                                for name in node.names if name.name in _CONSTRUCTORS})
        projected = _projection_calls(tree, rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node in projected:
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
                values = dict(zip(fields, (_constant(arg, names, symbols) for arg in node.args), strict=False))
                for keyword in node.keywords:
                    if keyword.arg not in fields or keyword.arg in values:
                        raise ValueError("unknown_or_duplicate_reference_field")
                    values[keyword.arg] = _constant(keyword.value, names, symbols)
                if set(values) != set(fields):
                    raise ValueError("missing_reference_fields")
            except (ValueError, TypeError) as exc:
                violations.append(Violation(location, f"invalid_static_source_ref:{exc}"))
                continue
            refs.append((location, values))
    return refs, violations


def _runtime_references(root):
    previous_bytecode_policy = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    src_root = root
    sys.path.insert(0, str(src_root))
    try:
        registry = importlib.import_module('mindie_agent.sim.templates.registry')
        if Path(registry.__file__).resolve().parent != root / _TEMPLATE_DIRECTORY:
            raise ValueError("runtime_catalog_outside_requested_root")
        return [("runtime_catalog", ref.to_dict()) for ref in registry.all_template_source_refs()]
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous_bytecode_policy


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
    if set(ref).intersection({"symbol", "line_range"}):
        if not isinstance(ref.get("symbol"), str) or not ref["symbol"].strip():
            return "invalid_symbol"
        lines = ref.get("line_range")
        if (
            not isinstance(lines, (tuple, list)) or len(lines) != 2
            or any(type(value) is not int for value in lines) or not 1 <= lines[0] <= lines[1]
        ):
            return "invalid_line_range"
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


def _identity(ref):
    return tuple((key, tuple(value) if key == "line_range" else value)
                 for key, value in sorted(ref.items()))


def verify(root, *, runtime=True, refs_root=None, repo_map=None):
    refs, violations = _ast_references(root)
    if runtime:
        try:
            dynamic = _runtime_references(root)
        except Exception as exc:
            violations.append(Violation("runtime_catalog", f"runtime_catalog_failed:{exc}"))
        else:
            expected = {_identity(ref) for _, ref in refs if _valid_fields(ref) is None and "symbol" in ref}
            observed = {_identity(ref) for _, ref in dynamic if _valid_fields(ref) is None}
            if expected != observed:
                violations.append(Violation("runtime_catalog", "source_ref_inventory_differs_from_ast"))
            refs.extend(dynamic)
    if not refs:
        violations.append(Violation(str(_TEMPLATE_DIRECTORY), "no_source_refs_found"))
    verified, blobs = set(), {}
    repo_map = repo_map or {}
    refs_root = (refs_root if refs_root is not None else Path.home() / "npu_refs").absolute()
    for location, ref in refs:
        invalid = _valid_fields(ref)
        if invalid is not None:
            violations.append(Violation(location, invalid))
            continue
        identity = _identity(ref)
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
        if "symbol" in ref:
            start, end = ref["line_range"]
            symbol = ref["symbol"]
            if end > len(lines):
                violations.append(Violation(location, f"source_line_range_exceeds_blob:{path}:{end}"))
            elif not re.search(
                rb"(?<![A-Za-z0-9_])" + re.escape(symbol.encode("utf-8")) + rb"(?![A-Za-z0-9_])",
                b"\n".join(lines[start - 1:end]),
            ):
                violations.append(Violation(location, f"symbol_missing_from_range:{path}:{symbol}"))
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
    parser.add_argument("--runtime", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not (root / _TEMPLATE_DIRECTORY).is_dir():
        parser.error(f"root must contain {_TEMPLATE_DIRECTORY.as_posix()}")
    repo_map = {}
    for entry in args.repo_map:
        name, _, path = entry.partition("=")
        if not name.strip() or not path.strip() or name in repo_map:
            parser.error("each --repo-map must be a unique NAME=PATH")
        repo_map[name] = Path(path)
    checked, violations = verify(root, runtime=args.runtime, refs_root=args.refs_root, repo_map=repo_map)
    if args.format == "json":
        print(json.dumps({"checked": checked, "violations": [asdict(item) for item in violations]}, indent=2))
    else:
        for item in violations:
            print(f"{item.location}: {item.reason}")
        print(f"template provenance violations: {len(violations)} ({checked} references checked)")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
