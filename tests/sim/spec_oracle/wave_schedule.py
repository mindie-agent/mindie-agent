# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Partition tracked, surviving Sim sources and refresh measured closure baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import pytest
from scripts.ci.check_sim_total_typing import LOCKED_TOTAL_TYPED_DIRS, SIM_PATH, git, git_commit

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = Path(__file__).with_name("closure_manifest.json")
WAVES = ("5A", "5B1", "5B2", "5C1", "5R0", "5R1", "5R2a", "5R2b", "5C2", "5D1", "5D2")

# Patterns are relative to mindie_agent/sim. Unknown families require a wave owner.
OWNERSHIP = {
    "5A": ("reconciliation/", "observations/", "cohort_accuracy.py", "dfx_trace.py", "coverage/"),
    "5B1": ("frontend/", "prediction/frontend/", "structure/", "structure*.py", "subgraph_math.py",
            "onboarding/", "compose/", "workload/", "model_catalog.py", "feature_mechanisms.py",
            "prediction/values/", "prediction/structure*.py", "prediction/graph*.py"),
    "5B2": ("rewrite/", "prediction/sharding/", "prediction/program/", "prediction/execution/",
            "prediction/fusion/", "prediction/fusion*.py", "prediction/rewrite*.py",
            "prediction/lowering.py", "prediction/transforms.py", "prediction/instructions.py",
            "prediction/source_program_service.py", "prediction/physical_recipe*.py"),
    "5C1": ("export/", "export.py", "reporting.py", "cli/", "cli.py", "api.py", "public/", "public.py",
            "__init__.py", "__main__.py", "extension*.py", "custom_hardware.py", "hardware_derivation.py",
            "prediction/efficiency/", "prediction/results.py", "prediction/evaluation.py",
            "prediction/ownership.py", "prediction/spine.py", "prediction/api.py", "prediction/__init__.py"),
    "5C2": ("optimization/", "solve.py", "sweep/", "prediction/disaggregated/", "prediction/offload/",
            "prediction/cache_path/", "prediction/cache_execution/", "prediction/capacity/",
            "prediction/scheduling/", "prediction/speculative/", "prediction/pd_connector/",
            "prediction/scheduler/", "study.py", "sku_comparison.py", "runtime_advisor.py"),
    "5D1": ("prediction/engine*.py", "prediction/engine_periodic/", "prediction/network/",
            "prediction/runtime/", "prediction/body*.py", "prediction/cache_representation.py",
            "prediction/call_builders.py", "prediction/feedforward.py", "prediction/implementation_selection.py",
            "prediction/mechanism.py", "prediction/memory*.py", "prediction/native_binding.py",
            "prediction/operator_analysis.py", "prediction/prefix_reads.py", "prediction/projections.py",
            "prediction/streams.py", "prediction/tensors.py", "prediction/topology.py", "prediction/transactions.py"),
    "5D2": ("prediction/operators/", "prediction/collectives/", "prediction/communication.py"),
}


def partition(paths: list[str], locked_dirs: tuple[str, ...]) -> dict[str, list[str]]:
    from fnmatch import fnmatchcase

    groups: dict[str, list[str]] = {wave: [] for wave in (*WAVES, "locked", "unmapped")}
    for path in sorted(paths):
        relative = PurePosixPath(path).relative_to(SIM_PATH).as_posix()
        if any(PurePosixPath(path).is_relative_to(directory) for directory in locked_dirs):
            groups["locked"].append(path)
            continue
        owners = [
            wave for wave, patterns in OWNERSHIP.items()
            if any(relative.startswith(pattern) if pattern.endswith("/") else
                   (relative.count("/") == pattern.count("/") and fnmatchcase(relative, pattern))
                   for pattern in patterns)
        ]
        if len(owners) > 1:
            raise ValueError(f"multiple closure waves for {path}: {owners}")
        groups[owners[0] if owners else "unmapped"].append(path)
    return groups


def schedule() -> dict[str, list[str]]:
    tracked = git(ROOT, "ls-files", "-z", "--", f"{SIM_PATH}/*.py").decode().split("\0")
    return partition([path for path in tracked if path and (ROOT / path).is_file()], LOCKED_TOTAL_TYPED_DIRS)


class _WitnessReports:
    """Read the actual differential receipts from the same pytest nodes CI uses."""

    def __init__(self) -> None:
        self.values: dict[str, dict] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            for line in report.capstdout.splitlines():
                if line.startswith("CLOSURE_WITNESS "):
                    inv_id, observed, _ = json.loads(line.removeprefix("CLOSURE_WITNESS "))
                    if inv_id in self.values:
                        raise ValueError(f"duplicate witness {inv_id}")
                    self.values[inv_id] = observed


def refresh_manifest() -> int:
    """The prep introduction commit's parent is the production base after a rebase."""
    intro = git(ROOT, "log", "--diff-filter=A", "-1", "--format=%H", "--",
                MANIFEST.relative_to(ROOT).as_posix()).decode().strip()
    if not intro:
        raise ValueError("commit the prep manifest before refreshing its base")
    baseline = git_commit(ROOT, f"{intro}^")
    if git(ROOT, "diff", "--name-only", baseline, "--", "mindie_agent") or git(
        ROOT, "ls-files", "--others", "--exclude-standard", "--", "mindie_agent"
    ):
        raise ValueError(f"production tree differs from the measured baseline {baseline}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    reports = _WitnessReports()
    result = pytest.main(["-q", str(MANIFEST.with_name("test_closure_oracles.py"))], plugins=[reports])
    changed = {}
    for entry in manifest["invariants"]:
        inv_id = entry["inv_id"]
        if inv_id not in reports.values:
            changed[inv_id] = "missing receipt"
            continue
        value = reports.values[inv_id]
        if value != entry["baseline_prod_value"]:
            state = "green" if value == entry["expected_oracle_value"] else "unregistered drift"
            changed[inv_id] = {"state": state, "before": entry["baseline_prod_value"], "after": value}
            entry.update(baseline_prod_value=value, baseline_status=state)
    print(json.dumps({"baseline_git_sha": baseline, "state_changes": changed}, indent=2))
    if result != pytest.ExitCode.OK or set(reports.values) != {e["inv_id"] for e in manifest["invariants"]}:
        return 1
    manifest.update(baseline_git_sha=baseline, manifest_state="measured")
    with NamedTemporaryFile(mode="w", dir=MANIFEST.parent, encoding="utf-8", delete=False) as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
        out.write("\n")
    Path(out.name).replace(MANIFEST)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true")
    mode.add_argument("--refresh-manifest", action="store_true")
    args = parser.parse_args()
    groups = schedule()
    if args.json:
        print(json.dumps(groups, indent=2))
    else:
        print(" ".join(f"{key}={len(paths)}" for key, paths in groups.items()))
    if groups["unmapped"]:
        return 1
    return refresh_manifest() if args.refresh_manifest else 0


if __name__ == "__main__":
    raise SystemExit(main())
