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

"""[Role] Diff-scoped incremental pytest target & xdist worker selector (< 0.3s).

[Invariants]
- Maps changed files (git diff against base + untracked) to minimal affected test suites
  by tier (fast | standard | full) and computes adaptive -n xdist concurrency.
- Strictly read-only, pure stdlib, deterministic output.
[Timeouts & Locks] Pure AST + path routing (no test execution).
[Side-Effect Policy] Read-only.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[2]
_NON_SIM_PKGS = frozenset(
    {
        "core",
        "remote",
        "coord",
        "knowledge",
        "diagnostics",
        "check",
        "debugger",
        "offload",
        "exp",
        "mcp",
        "cli",
        "install",
        "integrations",
        "kernel",
    }
)
_SIM_RUNTIME_HEAVY = "tests/sim/runtime/test_formal_lean_locks.py"
_SIM_HEAVY_DEFERRED = (
    "tests/sim/product/test_full_universe_invariants.py",
    "tests/sim/product/test_law5_silicon_bands.py",
    "tests/sim/product/test_dual_track_bounds_invariants.py",
    _SIM_RUNTIME_HEAVY,
)
_PROFILER_HEAVY = "tests/profiler/test_native_comparison_slice.py"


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


def collect_changed_paths(root: Path, base_ref: str | None, target_ref: str | None = None) -> list[str]:
    if base_ref is None:
        proc = _git_run(root, "ls-files", "--cached", "--others", "--exclude-standard")
        return sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
    if target_ref and target_ref.upper() != "WORKTREE":
        proc = _git_run(root, "diff", "--no-renames", "--name-only", "--diff-filter=ACMRD", base_ref, target_ref)
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or f"git diff failed for {base_ref}..{target_ref}")
        return sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
    tracked = _git_run(root, "diff", "--no-renames", "--name-only", "--diff-filter=ACMRD", base_ref)
    if tracked.returncode != 0:
        raise ValueError(tracked.stderr.strip() or f"git diff failed against {base_ref}")
    untracked = _git_run(root, "ls-files", "--others", "--exclude-standard")
    paths = {line.strip() for line in tracked.stdout.splitlines() if line.strip()}
    paths.update(line.strip() for line in untracked.stdout.splitlines() if line.strip())
    return sorted(paths)


def _mod_from_path(rel: str) -> str:
    parts = list(Path(rel).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _reverse_importer_packages(root: Path, changed_modules: list[str]) -> list[str]:
    if not changed_modules or not (root / "mindie_agent").is_dir():
        return []
    targets = set(changed_modules)
    tokens = {part for mod in targets for part in mod.split(".") if part != "mindie_agent"}
    importer_pkgs: set[str] = set()
    for py_path in sorted((root / "mindie_agent").rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(root).as_posix()
        src_mod = _mod_from_path(rel)
        pkg_parts = src_mod.split(".")
        if len(pkg_parts) < 2:
            continue
        caller_pkg = pkg_parts[1]
        text = py_path.read_text(encoding="utf-8", errors="replace")
        if not any(tok in text for tok in tokens):
            continue
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            continue
        cur_pkg = ".".join(pkg_parts[:-1]) if py_path.name != "__init__.py" else src_mod
        hits_target = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == t or alias.name.startswith(t + ".") for t in targets):
                        hits_target = True
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    up = node.level - 1
                    base_parts = cur_pkg.split(".")
                    prefix = ".".join(base_parts[: len(base_parts) - up]) if up < len(base_parts) else ""
                    base = f"{prefix}.{node.module}" if (prefix and node.module) else (node.module or prefix)
                else:
                    base = node.module or ""
                candidates = {base} | {f"{base}.{a.name}" for a in node.names if base}
                if any(c == t or c.startswith(t + ".") or t.startswith(c + ".") for c in candidates for t in targets):
                    hits_target = True
            if hits_target:
                importer_pkgs.add(caller_pkg)
                break
    return sorted(importer_pkgs)


def _add_if_exists(root: Path, bucket: list[str], seen: set[str], rel: str) -> None:
    if rel in seen:
        return
    if (root / rel).exists():
        seen.add(rel)
        bucket.append(rel)


def _add_glob(root: Path, bucket: list[str], seen: set[str], pattern: str) -> None:
    for match in sorted(root.glob(pattern)):
        if match.exists() and "__pycache__" not in match.parts:
            rel = match.relative_to(root).as_posix()
            if rel not in seen:
                seen.add(rel)
                bucket.append(rel)


def _add_dir_excluding(root: Path, bucket: list[str], seen: set[str], rel_dir: str, exclude: set[str]) -> None:
    base = root / rel_dir
    if not base.is_dir():
        return
    for match in sorted(base.rglob("test_*.py")):
        rel = match.relative_to(root).as_posix()
        if rel not in exclude and rel not in seen:
            seen.add(rel)
            bucket.append(rel)


def _count_test_files(root: Path, targets: list[str]) -> int:
    test_files: set[str] = set()
    for rel in targets:
        p = root / rel
        if p.is_file():
            test_files.add(rel)
        elif p.is_dir():
            for child in p.rglob("test_*.py"):
                test_files.add(child.relative_to(root).as_posix())
    return len(test_files)


def compute_workers(file_count: int, max_workers: int = 16) -> int:
    if file_count <= 1:
        return 1
    return min(max_workers, max(4, file_count * 2))


class Selection(TypedDict):
    tier: str
    changed_files: list[str]
    tests: list[str]
    test_file_count: int
    workers: int
    deferred: list[str]
    extra_commands: list[str]


def select_tests(
    root: Path,
    changed: list[str],
    *,
    tier: str = "standard",
    max_workers: int = 16,
) -> Selection:
    resolved = root.resolve()
    selected: list[str] = []
    seen: set[str] = set()
    deferred: list[str] = []
    deferred_seen: set[str] = set()
    extra_commands: list[str] = []
    reverse_targets: list[str] = []

    def add(rel: str) -> None:
        _add_if_exists(resolved, selected, seen, rel)

    def defer(rel: str) -> None:
        if tier == "full":
            add(rel)
        elif rel not in deferred_seen and (resolved / rel).exists():
            deferred_seen.add(rel)
            deferred.append(rel)

    for rel in changed:
        if rel in {
            "mindie_agent/contracts/kernel.py", "mindie_agent/contracts/jit.py",
            "mindie_agent/contracts/hw_probe.py", "mindie_agent/contracts/tiling_meta.py",
            "mindie_agent/contracts/comm_fusion.py",
            "mindie_agent/contracts/factor_contrast.py",
            "mindie_agent/integrations/kernel_bridge.py",
            "mindie_agent/cli/kernel.py", "mindie_agent/cli/kernel_jit.py",
            "mindie_agent/cli/kernel_comm.py", "mindie_agent/cli/kernel_requests.py",
            "mindie_agent/exp/ledger.py", "mindie_agent/exp/factor_contrast.py",
            "scripts/ci/cann_license_firewall.json",
            "scripts/ci/check_native_sku_constants.py",
        } or rel.startswith("mindie_agent/kernel/") or rel.endswith((".hpp", ".cpp")):
            add("tests/kernel/")
            add("tests/exp/test_device_elf.py")
            if rel in {
                "mindie_agent/contracts/factor_contrast.py",
                "mindie_agent/exp/factor_contrast.py",
                "mindie_agent/exp/ledger.py",
            }:
                add("tests/exp/")
            if rel.endswith("cycle_timer.hpp"):
                add("tests/profiler/test_op_pipe.py")
            sku_cmd = "python3 scripts/ci/check_native_sku_constants.py --self-test"
            if (resolved / "scripts/ci/check_native_sku_constants.py").is_file() and sku_cmd not in extra_commands:
                extra_commands.append(sku_cmd)
        if rel in {
            "scripts/ci/check_live_npu_matrix.py",
            "scripts/ci/run_live_npu_pytest.py",
            "tests/live_npu_surface_matrix.json",
            "tests/live_npu_future_surfaces.json",
            "tests/conftest.py",
        }:
            add("tests/gates/test_live_npu_surface_matrix.py")
            if rel == "scripts/ci/run_live_npu_pytest.py":
                add("tests/scripts/test_run_live_npu_pytest_unit.py")
            if rel == "tests/conftest.py":
                add("tests/core/test_pytest_case_timeout.py")
        if (
            rel.startswith(("mindie_agent/_guides/", "skills/", "plugins/", "docs/cli-and-mcp"))
            or rel in {
                "mindie_agent/install/plugins_gen.py",
                "mindie_agent/core/cli_validators.py",
                "mindie_agent/cli/kernel_requests.py",
                "mindie_agent/debugger/cli.py",
                "scripts/ci/check_surface_alignment.py",
                "tests/live_npu_surface_matrix.json",
            }
        ):
            add("tests/gates/test_surface_alignment.py")
            add("tests/install/test_plugins_gen_manifest.py")
            if tier in {"standard", "full"}:
                add("tests/cli/test_cli_tree_contract.py")
            sa_cmd = "python3 scripts/ci/check_surface_alignment.py --self-test"
            if (resolved / "scripts/ci/check_surface_alignment.py").is_file() and sa_cmd not in extra_commands:
                extra_commands.append(sa_cmd)
        if rel == "mindie_agent/integrations/profile_analysis.py":
            add("tests/integrations/test_profile_placement.py")
            add("tests/profiler/test_op_pipe.py")
        formal_change = rel.startswith(("formal/", "docs/architecture/mindie-sim-closure-spec",
                                        "tests/sim/spec_oracle/")) or rel == "scripts/check_lean_no_sorry.py"
        sim_change = rel.startswith("mindie_agent/sim/")
        if formal_change or sim_change or rel.startswith("mindie_agent/profiler/reconcile/"):
            add("tests/sim/spec_oracle/")
        if formal_change or (sim_change and tier != "fast"):
            add(_SIM_RUNTIME_HEAVY)
        if rel.startswith("tests/") and Path(rel).name.startswith("test_") and rel.endswith(".py"):
            add(rel)
            continue

        if rel.startswith("scripts/ci/") and rel.endswith(".py"):
            add("tests/scripts/")
            add("scripts/ci/tests/")
            script_path = resolved / rel
            if script_path.is_file() and rel != "scripts/ci/select_tests.py" and "--self-test" in script_path.read_text(encoding="utf-8", errors="replace"):
                cmd = f"python3 {rel} --self-test"
                if cmd not in extra_commands:
                    extra_commands.append(cmd)
            if tier in {"standard", "full"}:
                add("tests/gates/")
            continue

        if rel.startswith("scripts/"):
            add("tests/scripts/")
            if tier in {"standard", "full"}:
                add("tests/gates/")
            continue

        if rel.startswith("mindie_agent/sim/prediction/operators/"):
            parts = Path(rel).parts
            if len(parts) >= 5:
                fam = parts[4]
                add(f"tests/sim/leaves/test_leaf_{fam}.py")
            add("tests/perf/test_l0_contracts_ir.py")
            add("tests/perf/test_l1_operator_formulas.py")
            if tier in {"standard", "full"}:
                add("tests/perf/test_l2_subgraph_and_collectives.py")
                add("tests/subgraph_guards/")
            for heavy in _SIM_HEAVY_DEFERRED:
                defer(heavy)
            continue

        if rel.startswith(("mindie_agent/sim/ir/", "mindie_agent/sim/hub/", "mindie_agent/sim/schema/")):
            add("tests/perf/test_l0_contracts_ir.py")
            add("tests/sim/spine/")
            _add_glob(resolved, selected, seen, "tests/sim/test_p1_*.py")
            if tier in {"standard", "full"}:
                add("tests/perf/test_l1_operator_formulas.py")
                add("tests/perf/test_l2_subgraph_and_collectives.py")
                add("tests/subgraph_guards/")
            defer("tests/sim/product/")
            continue

        if rel.startswith("mindie_agent/sim/prediction/"):
            parts = Path(rel).parts
            sub = parts[3] if len(parts) > 3 else ""
            if sub == "runtime" or sub.startswith("engine") or sub == "scheduling":
                if tier == "fast":
                    _add_dir_excluding(resolved, selected, seen, "tests/sim/runtime", {_SIM_RUNTIME_HEAVY})
                else:
                    add("tests/sim/runtime/")
                add("tests/perf/test_l0_contracts_ir.py")
                add("tests/perf/test_l1_operator_formulas.py")
                add("tests/perf/test_l2_subgraph_and_collectives.py")
                defer("tests/sim/product/")
                continue

        if rel.startswith("mindie_agent/sim/"):
            stem = Path(rel).stem
            _add_glob(resolved, selected, seen, f"tests/sim/**/test_*{stem}*.py")
            add("tests/sim/hub/")
            add("tests/sim/spine/")
            add("tests/perf/test_l0_contracts_ir.py")
            defer("tests/sim/product/")
            continue

        if rel.startswith("mindie_agent/profiler/"):
            parts = Path(rel).parts
            subpkg = parts[2] if len(parts) > 3 else ""
            stem = Path(rel).stem
            before = len(selected)
            if stem and stem != "__init__":
                _add_glob(resolved, selected, seen, f"tests/profiler/test_*{stem}*.py")
            if subpkg:
                _add_glob(resolved, selected, seen, f"tests/profiler/test_*{subpkg}*.py")
            compare_touched = rel.startswith("mindie_agent/profiler/compare/")
            if tier in {"standard", "full"} or len(selected) == before:
                if tier == "full" or compare_touched:
                    add("tests/profiler/")
                else:
                    _add_dir_excluding(resolved, selected, seen, "tests/profiler", {_PROFILER_HEAVY})
            if not compare_touched and tier != "full":
                defer(_PROFILER_HEAVY)
            continue

        if rel.startswith("mindie_agent/workflows/"):
            stem = Path(rel).stem
            if stem and stem != "__init__":
                _add_glob(resolved, selected, seen, f"tests/workflows/test_*{stem}*.py")
            add("tests/workflows/test_workflow_cli.py")
            if tier in {"standard", "full"}:
                add("tests/workflows/")
            defer("tests/integration/")
            continue

        if rel.startswith("mindie_agent/contracts/"):
            add("tests/contracts/")
            reverse_targets.append(_mod_from_path(rel))
            if tier in {"standard", "full"}:
                add("tests/gates/")
            continue

        if rel.startswith("mindie_agent/"):
            parts = Path(rel).parts
            pkg = parts[1] if len(parts) > 2 else ""
            if pkg in _NON_SIM_PKGS:
                add(f"tests/{pkg}/")
                if pkg in {"core", "mcp"}:
                    add("tests/gates/")
                if tier in {"standard", "full"}:
                    reverse_targets.append(_mod_from_path(rel))
                defer("tests/property/")
                defer("tests/chaos/")
                defer("tests/live_patrol/")

    deferred = [item for item in deferred if item not in seen]

    if reverse_targets:
        for caller_pkg in _reverse_importer_packages(resolved, reverse_targets):
            add(f"tests/{caller_pkg}/")

    dir_prefixes = tuple(item for item in selected if item.endswith("/"))
    selected = [
        item
        for item in selected
        if item.endswith("/") or not any(item.startswith(prefix) for prefix in dir_prefixes)
    ]
    file_count = _count_test_files(resolved, selected)
    workers = compute_workers(file_count, max_workers=max_workers)
    return {
        "tier": tier,
        "changed_files": changed,
        "tests": selected,
        "test_file_count": file_count,
        "workers": workers,
        "deferred": deferred,
        "extra_commands": extra_commands,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff-scoped incremental pytest selector.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--base", type=str, default=None, help="Base git ref (default feat/v0.2.0-dev or HEAD~1).")
    parser.add_argument("--target", type=str, default=None, help="Target git ref or WORKTREE (default working tree).")
    parser.add_argument(
        "--tier",
        choices=("fast", "standard", "full"),
        default="standard",
        help="Selection breadth tier (default standard).",
    )
    parser.add_argument("--max-workers", type=int, default=16, help="Maximum xdist worker count (default 16).")
    parser.add_argument(
        "--print-cmd",
        action="store_true",
        help="Print pytest arguments (-n <workers> --dist=loadscope <paths...>).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    resolved_root = args.root.resolve()
    try:
        resolved_base = _resolve_base_ref(resolved_root, args.base)
        changed = collect_changed_paths(resolved_root, resolved_base, args.target)
    except ValueError as exc:
        sys.stderr.write(f"SELECT_TESTS_ERROR: {exc}\n")
        return 2

    report = select_tests(resolved_root, changed, tier=args.tier, max_workers=args.max_workers)
    tests = report["tests"]
    workers = report["workers"]

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return 0
    if args.print_cmd:
        if not tests:
            return 0
        if workers <= 1:
            print(" ".join(tests))
        else:
            print(f"-n {workers} --dist=loadscope " + " ".join(tests))
        return 0
    for path in tests:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
