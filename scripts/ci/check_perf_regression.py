# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run the Ascend scenario gates and publish the structured regression report.

Usage: python3 scripts/ci/check_perf_regression.py --json perf_regression_report.json
Requires the repository's dev dependencies and a C11 toolchain.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ("L0", "L1", "L2", "L3", "L4")


def summarize(exit_code: int, events: list[dict], process_error: str | None) -> dict:
    levels = {}
    all_bottlenecks = []
    collection = next((event["levels"] for event in events if event["phase"] == "collection"), {})
    for level in LEVELS:
        rows = [event for event in events if event.get("level") == level]
        metrics = [{"nodeid": event["nodeid"], **metric}
                   for event in rows for metric in event["diagnostics"]]
        stages = sorted((metric for metric in metrics if metric["metric"] == "stage_ms"),
                        key=lambda metric: metric["expected_vs_actual"]["actual"], reverse=True)
        all_bottlenecks.extend(stages)
        failures = [metric for metric in metrics if metric["status"] == "failed"]
        statuses = {}
        for nodeid in collection.get(level, ()):
            phases = {row["phase"]: row["status"] for row in rows if row["nodeid"] == nodeid}
            if "failed" in phases.values():
                statuses[nodeid] = "failed"
            elif "skipped" in phases.values():
                statuses[nodeid] = "skipped"
            elif phases.keys() == {"setup", "call", "teardown"}:
                statuses[nodeid] = "passed"
            else:
                statuses[nodeid] = "incomplete"
        status = "passed" if statuses and set(statuses.values()) == {"passed"} else "failed"
        levels[level] = {
            "status": status, "test_outcomes": dict(Counter(statuses.values())),
            "execution_ms": round(sum(row["duration_ms"] for row in rows), 3),
            "stage_timings": stages, "pinpoint_diffs": failures,
            "pointwise_deltas": [row for row in metrics if row["metric"] == "top_operator_deltas"],
            "tests": rows,
        }
    passed = exit_code == 0 and all(level["status"] == "passed" for level in levels.values())
    return {
        "schema": "mindie-perf-regression/1", "status": "passed" if passed else "failed",
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "release": platform.release(), "machine": platform.machine()},
        "pytest_exit_code": exit_code, "process_error": process_error, "levels": levels,
        "top_bottlenecks": sorted(all_bottlenecks,
                                  key=lambda metric: metric["expected_vs_actual"]["actual"],
                                  reverse=True)[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("perf_regression_report.json"))
    parser.add_argument("--strict-cli-budget", action="store_true", help="CLI gates are always strict.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    with TemporaryDirectory(prefix="mindie-perf-") as workspace:
        events_path = Path(workspace) / "events.jsonl"
        result = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "tests/perf", "--strict-cli-budget", "--perf-events", str(events_path),
             "--basetemp", str(Path(workspace) / "pytest")),
            Deadline.from_timeout(300), cwd=ROOT,
            env_overrides=(("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1"),),
        ))
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        events = []
        if events_path.is_file():
            with events_path.open(encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream if line.endswith("\n")]
        error = None
        if result.exit_code != 0 and not any(event["phase"] == "call" for event in events):
            error = (result.stdout + result.stderr).decode(errors="replace")[-4000:]
        if result.timed_out:
            error = "pytest exceeded the 300 s suite deadline"
        report = summarize(result.exit_code if result.exit_code is not None else 1, events, error)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Performance regression report: {args.json}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
