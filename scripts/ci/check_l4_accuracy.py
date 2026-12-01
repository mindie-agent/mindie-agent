# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Replay sealed historical cases through the checked-out candidate Sim SDK.

The custodian's ``mindie-l4-replay/1`` lock contains ``archive_sha256`` and a
``cases`` index keyed by ``cohort:case_id``. Each index row seals the raw capture
and a normalized replay document (path relative to the lock and SHA-256).
Replay documents provide a candidate case, the original endpoint and reduction,
and ordered steps with the exact request/replay options, population weights,
baseline spans, graph IDs and structure-payload digests. DSH heldout rows also
seal their original extraction. Missing custody is a reportable unrun case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCHIVE_DIRECTORY = Path("acceptance-archives-20261030")
DEFAULT_DATA = Path("/Volumes/data/mindie-sim-data")
DEFAULT_PROFILER = Path.home() / "code/profiler"
DSH_REVISION = "22ed2cadff6656c0b26be8cc77ea2bf48a1c0d21"
PROFILER_EXAMPLES = "examples/structure"
KIMI_OLD_URI = "capture://local-tmp/tmp/mindie-body-profiling-kimi-op-summary.csv"
KIMI_CAPTURE = Path("a5/kimi_k3_w4a8_mxfp_dp4_tp8_ep32_p32k_20261030/kernel_details.csv")
KIMI_SHA256 = "ab1d44d3613ecb92d71af6d790ab9dfc72be5aabfe92bf4f99d584fbd0f9e648"
GOLDEN = {"a2": (565, "cases"), "a3": (580, "heldout_cases"), "a5": (508, "captures")}
DSH = {"decode": (280, 280), "prefill": (15, 15), "heldout": (561, 546)}
B4_1 = "Ascend910B4-1"
HBM_64_GIB = 68_719_476_736
REPLAY_TIMEOUT_S = 180
MAX_JSON_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CaseRow:
    cohort: str
    case_id: str
    source: str
    source_sha256: str | None
    observed_ms: float
    baseline_ms: float
    baseline_relative: float
    baseline_passed: bool
    limit: float
    boundary: str

    @property
    def key(self) -> str:
        return f"{self.cohort}:{self.case_id}"


class Unrun(ValueError):
    """Required replay input is unavailable."""


def read_json(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"JSON exceeds replay size limit: {path.name}")
    return json.loads(raw)


def relative_path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"custody locator escapes its root: {name}")
    return path


def git(cwd: Path, *args: str) -> bytes:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    result = run_owned(
        ProcessSpec(
            ("git", *args), Deadline.from_timeout(30), cwd=cwd, max_capture_bytes=MAX_JSON_BYTES
        )
    )
    if result.exit_code != 0 or result.stdout_truncated:
        raise Unrun(f"Git input unavailable for {args[0]} in {cwd.name}")
    return result.stdout


def candidate_identity(candidate: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", candidate):
        raise ValueError("--candidate requires a full Git commit SHA")
    if git(REPO, "rev-parse", "HEAD").decode().strip() != candidate:
        raise ValueError("candidate SHA differs from the checkout HEAD")
    if git(
        REPO,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        "mindie_agent",
        "pyproject.toml",
    ):
        raise ValueError("candidate package or build metadata has local changes")
    import mindie_agent

    if Path(mindie_agent.__file__).resolve() != REPO / "mindie_agent/__init__.py":
        raise ValueError("Sim import does not resolve inside the candidate checkout")
    return {"commit": candidate, "tree": git(REPO, "rev-parse", "HEAD^{tree}").decode().strip()}


def check_sha(actual: str, expected: str, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch")


def archive(raw: bytes, name: str, hashes: dict[str, str]) -> dict:
    if hashes:
        check_sha(hashlib.sha256(raw).hexdigest(), hashes[name], name)
    return json.loads(raw)


def flash_rows(data: Path, report: dict, cohort: str, field: str, limit: float) -> list[CaseRow]:
    rows = []
    for row in report[field]:
        source = Path(row["path"])
        marker = next((part for part in source.parents if part.name == "mindie-sim-data"), data)
        locator = source.relative_to(marker).as_posix()
        rows.append(
            CaseRow(
                cohort,
                locator,
                locator,
                None,
                row["observed_ms"],
                row["predicted_ms"],
                row["relative_error"],
                row[f"passed_{int(limit * 100)}pct"],
                limit,
                "archived_device_forward_populations",
            )
        )
    return rows


def step_rows(profiler: Path, phase: str, registry: dict[str, dict], hashes: dict) -> list[CaseRow]:
    name = f"{phase}.json"
    raw = git(profiler, "show", f"{DSH_REVISION}:{PROFILER_EXAMPLES}/results/{name}")
    report = archive(raw, name, hashes)
    if len(report["cases"]) != (280 if phase == "decode" else 26):
        raise ValueError(f"unexpected {phase} source population")
    selected = []
    for row in report["cases"]:
        comparison = row["comparison"]
        if comparison["status"] != "compared":
            continue
        entry = registry[row["id"]]
        source = row["source"]
        check_sha(entry["source"]["sha256"], source["sha256"], row["id"])
        selected.append(
            CaseRow(
                f"dsh-{phase}",
                row["id"],
                entry["source"]["path"],
                source["sha256"],
                comparison["observed_ms"]["mean"],
                comparison["predicted_ms"],
                comparison["relative_error"],
                comparison["passed"],
                comparison["tolerance"]["limit"] if phase == "decode" else comparison["threshold"],
                comparison["metric_boundary"] if phase == "decode" else comparison["scope"],
            )
        )
    return selected


def capture_path(data: Path, row: CaseRow) -> Path:
    if row.source == KIMI_OLD_URI:
        check_sha(row.source_sha256, KIMI_SHA256, "Kimi K3 registry capture")
        return relative_path(data, KIMI_CAPTURE.as_posix())
    if row.source.startswith("capture://mindie-sim-data/"):
        name = row.source.removeprefix("capture://mindie-sim-data/")
        return relative_path(data, name)
    if "://" in row.source:
        raise Unrun("capture URI has no approved local remap")
    return relative_path(data, row.source)


def sealed_json(root: Path, ref: dict) -> dict:
    from mindie_agent.core.io import sha256_file

    path = relative_path(root, ref["path"])
    check_sha(sha256_file(path), ref["sha256"], path.name)
    return read_json(path)


def finite_positive(value: float, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return value


def run_step(case: dict, step: dict, deadline: float) -> tuple[float, bool]:
    from mindie_agent.contracts.digest import canonical_sha256
    from mindie_agent.sim.api import evaluate_step, export_structure
    from mindie_agent.sim.schema.step import ReplayOptions, StepRequest, StructureRequest

    if time.monotonic() >= deadline:
        raise TimeoutError("historical replay reached its case deadline")
    request = StepRequest(**step["request"])
    evaluation = evaluate_step(
        case, request, replay=ReplayOptions(**step["replay"], deadline_mono=deadline)
    )
    structure = export_structure(case, StructureRequest(request, **step["structure"]))
    matches = (
        evaluation.graph_id == structure.graph_id == step["graph_id"]
        and canonical_sha256(structure.payload) == step["structure_sha256"]
    )
    prediction = finite_positive(evaluation.span_ms, "candidate span")
    matches &= (
        abs(prediction - finite_positive(step["baseline_ms"], "baseline span"))
        <= step["parity_atol_ms"]
    )
    return prediction, matches


def reduction(values: list[float], plan: dict) -> float:
    match plan["reduction"]:
        case "sum":
            return math.fsum(values)
        case "weighted_mean":
            weights = [
                finite_positive(step["weight"], "population weight") for step in plan["steps"]
            ]
            return math.fsum(
                value * weight for value, weight in zip(values, weights, strict=True)
            ) / math.fsum(weights)
        case "median":
            return statistics.median(values)
        case _:
            raise ValueError("unknown historical timing reduction")


def validate_plan(row: CaseRow, plan: dict, expected_sha: str) -> None:
    if plan["schema"] != "mindie-l4-case-replay/1" or plan["raw_sha256"] != expected_sha:
        raise ValueError("replay plan is not bound to the raw acquisition")
    if (plan["case_key"], plan["boundary"], plan["observed_ms"]) != (
        row.key,
        row.boundary,
        row.observed_ms,
    ):
        raise ValueError("replay case identity, timing boundary or recorded denominator changed")
    if not plan["steps"] or not plan["case"]:
        raise ValueError("empty candidate replay")
    for step in plan["steps"]:
        tolerance = step["parity_atol_ms"]
        if not math.isfinite(tolerance) or tolerance < 0 or not step["graph_id"]:
            raise ValueError("invalid frozen step parity tolerance")
        if not re.fullmatch(r"[a-f0-9]{64}", step["structure_sha256"]):
            raise ValueError("missing full topology and ABI seal")
        if "deadline_mono" in step["replay"]:
            raise ValueError("historical replay options cannot override the gate's deadline")
        finite_positive(step["baseline_ms"], "baseline step")
    baseline_reduced = reduction([step["baseline_ms"] for step in plan["steps"]], plan)
    if not math.isclose(baseline_reduced, row.baseline_ms, rel_tol=1e-6, abs_tol=0.00005):
        raise ValueError("step plan does not reproduce the archived baseline endpoint")


def score(row: CaseRow, plan: dict) -> dict:
    deadline = time.monotonic() + REPLAY_TIMEOUT_S
    predictions, matches = zip(
        *(run_step(plan["case"], step, deadline) for step in plan["steps"]), strict=True
    )
    observed = finite_positive(row.observed_ms, "recorded measurement")
    predicted = reduction(list(predictions), plan)
    relative = (predicted - observed) / observed
    baseline_relative = (row.baseline_ms - observed) / observed
    within = abs(relative) <= row.limit
    # Retain the identities of historical misses, as well as every historical pass.
    preserved = within == row.baseline_passed
    return {
        "state": "verified" if all(matches) and preserved else "failed",
        "topology_and_prediction_parity": all(matches),
        "predicted_ms": predicted,
        "observed_ms": observed,
        "baseline_ms": row.baseline_ms,
        "prediction_delta_ms": predicted - row.baseline_ms,
        "relative_error": relative,
        "recorded_relative_error": row.baseline_relative,
        "baseline_recomputed_error": baseline_relative,
        "ape_delta": abs(relative) - abs(baseline_relative),
        "ape": abs(relative),
        "within_limit": within,
        "baseline_within_limit": row.baseline_passed,
    }


def replay(row: CaseRow, args: argparse.Namespace, cases: dict) -> dict:
    from mindie_agent.core.io import sha256_file

    result = {
        "case_id": row.case_id,
        "source_uri": row.source,
        "limit": row.limit,
        "baseline_within_limit": row.baseline_passed,
    }
    try:
        raw = capture_path(args.data_root, row)
        if raw.stat().st_size == 0:
            raise Unrun("capture is empty")
        seal = cases.get(row.key)
        expected_sha = seal["raw_sha256"] if seal is not None else row.source_sha256
        if expected_sha is not None and (seal is not None or row.source == KIMI_OLD_URI):
            if row.source_sha256 is not None:
                check_sha(expected_sha, row.source_sha256, "historical source")
            result["raw_sha256"] = sha256_file(raw)
            check_sha(result["raw_sha256"], expected_sha, "raw capture")
        if seal is None:
            raise Unrun("missing custodian-sealed replay inputs and topology baseline")
        if row.cohort == "dsh-heldout":
            extracts = args.data_root / ARCHIVE_DIRECTORY / "dsh-full-generalization/extractions"
            ref = seal["extraction"]
            check_sha(
                sha256_file(relative_path(extracts, ref["path"])), ref["sha256"], "DSH extraction"
            )
        plan = sealed_json(args.baseline.parent, seal["replay"])
        validate_plan(row, plan, expected_sha)
        if args.smoke_sample is not None:
            return result | {
                "state": "unrun",
                "reason": "sealed input checked in smoke mode",
                "smoke_checked": True,
            }
        return result | score(row, plan)
    except (FileNotFoundError, ImportError, TimeoutError, Unrun) as exc:
        return result | {"state": "unrun", "reason": str(exc)}
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        return result | {"state": "failed", "reason": str(exc)}


def summary(rows: list[dict], expected: int, goal: int) -> dict:
    counts = Counter(row["state"] for row in rows)
    errors = sorted(row["ape"] for row in rows if "ape" in row)
    return {
        "expected": expected,
        "baseline_required_passes": goal,
        "verified": counts["verified"],
        "failed": counts["failed"],
        "unrun": expected - counts["verified"] - counts["failed"],
        "within_limit": sum(row.get("within_limit", False) for row in rows),
        "mean_ape": statistics.fmean(errors) if errors else None,
        "median_ape": statistics.median(errors) if errors else None,
        "p90_ape": errors[math.ceil(0.9 * len(errors)) - 1] if errors else None,
    }


def checked_cohort(rows: list[CaseRow], expected: int, goal: int) -> None:
    if len(rows) != expected or len({row.key for row in rows}) != expected:
        raise ValueError(f"historical case identities differ from frozen population of {expected}")
    if sum(row.baseline_passed for row in rows) != goal:
        raise ValueError(f"historical pass identities differ from {goal}/{expected}")


def cohorts(args: argparse.Namespace, hashes: dict):
    history = args.data_root / ARCHIVE_DIRECTORY / "wave5-eval"
    for chip, (expected, field) in GOLDEN.items():
        name = f"{chip}_wave5_eval.json"
        yield (
            f"golden-{chip}",
            expected,
            expected,
            lambda name=name, chip=chip, field=field: flash_rows(
                args.data_root,
                archive((history / name).read_bytes(), name, hashes),
                f"golden-{chip}",
                field,
                0.10,
            ),
        )
    for lane, (expected, goal) in DSH.items():
        yield f"dsh-{lane}", expected, goal, lambda lane=lane: dsh_rows(args, hashes, lane)


def dsh_rows(args: argparse.Namespace, hashes: dict, lane: str) -> list[CaseRow]:
    if lane == "heldout":
        name = "dsh_full_generalization.json"
        raw = git(args.profiler_repo, "show", f"{DSH_REVISION}:{PROFILER_EXAMPLES}/results/{name}")
        return flash_rows(
            args.data_root, archive(raw, name, hashes), "dsh-heldout", "heldout_cases", 0.15
        )
    path = args.profiler_repo / PROFILER_EXAMPLES / "cases.json"
    registry = archive(path.read_bytes(), "cases.json", hashes)
    rows = {row["id"]: row for row in registry["cases"]}
    if len(rows) != len(registry["cases"]):
        raise ValueError("duplicate case registry IDs")
    return step_rows(args.profiler_repo, lane, rows, hashes)


def sku_check() -> dict:
    from mindie_agent.sim.api import compose_case
    from mindie_agent.sim.compose.inputs import resolve_hardware_sku
    from mindie_agent.sim.prediction.capacity import Memory
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.public.workflow_facade import list_hardware_skus
    from mindie_agent.sim.schema.common import ModelingError

    aliases = (B4_1, "910b4-1", "910b4-64g", "a2-64g", "800i-a2-64g")
    resolved = {alias: resolve_hardware_sku(alias) for alias in (*aliases, "Ascend910B4", "a2")}
    capacities = {row["sku"]: row["memory_bytes"] for row in list_hardware_skus()}
    for alias in ("Ascend910B4-2", "a2-63g"):
        try:
            resolve_hardware_sku(alias)
        except ModelingError:
            continue
        raise ValueError(f"unsupported SKU alias accepted: {alias}")
    if any(resolved[alias] != B4_1 for alias in aliases) or any(
        resolved[alias] != "Ascend910B4" for alias in ("Ascend910B4", "a2")
    ):
        raise ValueError("B4 and B4-1 alias separation changed")
    if capacities[B4_1] != HBM_64_GIB or capacities["Ascend910B4"] >= HBM_64_GIB:
        raise ValueError("B4-1 SKU does not admit exactly 64 GiB of installed HBM")
    admission = {}
    for alias, expected in (("a2-64g", True), ("a2", False)):
        scenario = compose_case("qwen3-32b", alias, options={"deployment_mode": "colocated"})
        case = parse_case(scenario.to_dict())
        if (
            len(case.machine.dies) != 1
            or case.machine.dies[0].memory_bytes != capacities[resolved[alias]]
        ):
            raise ValueError(
                "composed and parsed SKU capacity differs from the physical SKU catalog"
            )
        decision = Memory(case).admission_decision(0, "l4-b4-1-admission", 128)
        if decision["ok"] is not expected:
            raise ValueError(f"Qwen3-32B memory admission differs on {resolved[alias]}")
        admission[resolved[alias]] = {"admitted": decision["ok"], "reason": decision["reason"]}
    return {
        "state": "verified",
        "sku": B4_1,
        "memory_bytes": capacities[B4_1],
        "aliases": resolved,
        "cpu_admission_qwen3_32b_tp1_128_tokens": admission,
    }


def write_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="external custodian evidence lock"
    )
    parser.add_argument("--candidate", required=True, help="full Git SHA of the candidate checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--profiler-repo", type=Path, default=DEFAULT_PROFILER)
    parser.add_argument(
        "--smoke-sample",
        type=int,
        metavar="N",
        help="validate up to N input seals per cohort without timing",
    )
    args = parser.parse_args()
    if args.smoke_sample is not None and args.smoke_sample < 1:
        parser.error("--smoke-sample must be positive")
    sys.path.insert(0, str(REPO))
    sys.dont_write_bytecode = True
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
    from mindie_agent.core.io import sha256_file
    from scripts.l4.live_verify import (
        DEFAULT_MATRIX,
        guard_truth_receipt,
        matrix,
        verify_hardware_truth,
    )

    try:
        guard_truth_receipt(args.out, args.data_root)
    except ValueError as exc:
        parser.error(str(exc))

    report = {
        "schema": "mindie-l4-historical-replay/1",
        "requested_candidate": args.candidate,
        "mode": "smoke" if args.smoke_sample is not None else "full",
        "cohorts": {},
        "issues": [],
    }
    lock, candidate = {}, None
    try:
        candidate = candidate_identity(args.candidate)
        report["candidate"] = candidate
        report["scorer_sha256"] = sha256_file(Path(__file__))
    except (Unrun, TimeoutError, OSError, ValueError, ImportError) as exc:
        report["issues"].append(str(exc))
    try:
        supplied = read_json(args.baseline)
        if (
            supplied["schema"] != "mindie-l4-replay/1"
            or not supplied["archive_sha256"]
            or not supplied["cases"]
        ):
            raise ValueError("invalid or empty custodian evidence lock")
        lock = supplied
        report["baseline_sha256"] = sha256_file(args.baseline)
    except (TimeoutError, OSError, KeyError, ValueError) as exc:
        report["issues"].append(f"evidence lock: {exc}")
    try:
        live_matrix, _ = matrix(DEFAULT_MATRIX)
        report["reusable_hardware_truth"] = verify_hardware_truth(live_matrix, args.data_root)
    except (FileNotFoundError, TimeoutError) as exc:
        report["reusable_hardware_truth"] = {"state": "unrun", "reason": str(exc)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["reusable_hardware_truth"] = {"state": "failed", "reason": str(exc)}
    try:
        report["sku_admission"] = sku_check() if candidate else {"state": "unrun"}
    except (ImportError, FileNotFoundError) as exc:
        report["sku_admission"] = {"state": "unrun", "reason": str(exc)}
    except (ValueError, KeyError) as exc:
        report["sku_admission"] = {"state": "failed", "reason": str(exc)}
    bad = (
        bool(report["issues"])
        or report["sku_admission"]["state"] != "verified"
        or report["reusable_hardware_truth"]["state"] != "verified"
    )
    population_keys = set()
    for name, expected, goal, load in cohorts(args, lock.get("archive_sha256", {})):
        rows, reason = [], None
        try:
            baseline = load()
            checked_cohort(baseline, expected, goal)
            population_keys.update(row.key for row in baseline)
            # Include the approved remap in even the smallest Decode smoke sample.
            selected = sorted(baseline, key=lambda row: (row.source != KIMI_OLD_URI, row.case_id))
            if candidate:
                rows = [
                    replay(row, args, lock.get("cases", {}))
                    for row in selected[: args.smoke_sample]
                ]
        except (FileNotFoundError, TimeoutError, Unrun) as exc:
            reason = str(exc)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            reason = f"baseline invalid: {exc}"
            bad = True
        counts = summary(rows, expected, goal)
        if args.smoke_sample is None:
            bad |= counts["verified"] != expected or counts["within_limit"] != goal
        else:
            bad |= sum(row.get("smoke_checked", False) for row in rows) != min(
                args.smoke_sample, expected
            )
        report["cohorts"][name] = counts | {"cases": rows, "reason": reason}
    extra = lock.get("cases", {}).keys() - population_keys
    if extra:
        report["issues"].append(f"evidence lock contains {len(extra)} unknown historical case keys")
        bad = True
    golden, dsh, heldout = (
        (report["cohorts"][f"golden-{chip}"] for chip in GOLDEN),
        (report["cohorts"][f"dsh-{lane}"] for lane in DSH),
        report["cohorts"]["dsh-heldout"],
    )
    report["population_totals"] = {
        "golden": [sum(row["within_limit"] for row in golden), 1653],
        "dsh": [sum(row["within_limit"] for row in dsh), 856],
        "dsh_heldout": [heldout["within_limit"], 561],
        "recorded": {"golden": [1653, 1653], "dsh": [841, 856], "dsh_heldout": [546, 561]},
    }
    report["verdict"] = (
        "fail" if bad else "smoke_inputs_checked" if args.smoke_sample is not None else "pass"
    )
    write_report(args.out, report)
    print(f"L4_ACCURACY_VERDICT={report['verdict']} receipt={args.out}")
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main())
