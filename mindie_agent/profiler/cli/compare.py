# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Command-line entry for comparing two exported profile runs.

[Role]
Read C7 summaries or analyze two local roots with their own explicit step
windows, then produce the same comparison receipt as the Python API.
[Invariants]
Each run owns its timestamps and scene metadata. A missing workload identity
or incompatible measurement remains not_comparable in the receipt.  A receipt
whose declared p50 contradicts its own window rows is still emitted, but the
process exits 4 instead of reporting a clean success.
[Timeouts & Locks]
The analyzer applies its per-query budgets. No lock or network request is used.
[Side-Effect Policy]
Read source artifacts in place; atomically write only the requested output.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    InputPayloadError,
    emit_raw_json,
    load_json_input_file,
)
from mindie_agent.core.io import sha256_file_with_size
from mindie_agent.core.outcome import ExitCode

from ..analyze.analyze import analyze_profile
from ..analyze.module_trace import build_module_table
from ..analyze.segment import load_steps_file
from ..compare.compare import compare_profiles
from ..sources.assets import MAX_JSON_INPUT_BYTES
from ..sources.events import ProfilerError, ProfilerUsageError
from .main import write_json_report


def _json_object(path: str) -> dict:
    target = Path(path).absolute()
    # Existing comparison summaries can exceed the ordinary CLI input limit.
    limit = max(MAX_JSON_INPUT_BYTES, target.stat().st_size)
    try:
        value = load_json_input_file(target, max_bytes=limit)
    except InputPayloadError as exc:
        raise ProfilerUsageError(f"{path}: invalid JSON input: {exc}") from exc
    if not isinstance(value, dict):
        raise ProfilerUsageError(f"{path}: expected a JSON object")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler compare",
        description="Compare profiling summaries (mindie-profile-summary/1) or two roots with separate step and scene files.",
        allow_abbrev=False,
    )
    parser.add_argument("positional_reports", nargs="*", metavar="REPORT",
                        help="optional positional <baseline.json> <candidate.json>")
    for side, short in (("baseline", "base"), ("candidate", "cand")):
        source = parser.add_mutually_exclusive_group(required=False)
        source.add_argument(
            f"--{side}-summary", f"--{short}-summary", dest=f"{side}_summary",
            help="existing profiling summary JSON (mindie-profile-summary/1)",
        )
        source.add_argument(
            f"--{side}-root", f"--{short}-root", dest=f"{side}_root",
            help="profiling root, DB, or kernel_details.csv",
        )
        parser.add_argument(
            f"--{side}-steps-file", f"--{short}-steps-file", dest=f"{side}_steps_file",
            help="explicit step timestamps for this run",
        )
        parser.add_argument(
            f"--{side}-scene-file", f"--{short}-scene-file", dest=f"{side}_scene_file",
            help="scene metadata, including input_signature",
        )
        parser.add_argument(
            f"--{side}-structure-file", f"--{short}-structure-file", dest=f"{side}_structure_file",
            help="actual operator/module structure JSON",
        )
    parser.add_argument("--scene", choices=("auto",), default=None, help="infer scene fields when a scene file is omitted")
    parser.add_argument("--rank", action="append", default=None, help="rank filter for both roots")
    parser.add_argument("--source", choices=("auto", "db", "csv", "trace"), default="auto", help="preferred event source when analyzing raw roots (default: auto)")
    parser.add_argument("--unit", choices=("us", "ns", "ms"), default="us", help="timestamp unit for explicit steps files (default: us)")
    parser.add_argument("--max-rows", type=int, default=1_000_000, help="per-run event row cap when analyzing raw roots (default: 1000000)")
    parser.add_argument("--query-timeout-s", type=float, default=20.0, help="per-query SQLite deadline in seconds (default: 20.0)")
    parser.add_argument("--csv-timeout-s", type=float, default=30.0, help="per-file CSV scan deadline in seconds (default: 30.0)")
    parser.add_argument("--auto-step", action="store_true",
                        help="select post-warmup steady native steps for both raw roots")
    parser.add_argument("--full-range", action="store_true",
                        help="analyze each raw root's full captured range")
    parser.add_argument("--output", help="atomically write comparison JSON")
    return parser


def _file_ref(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    source = Path(path).expanduser()
    if not source.is_file():
        return {"path": str(source), "sha256": None, "size_bytes": None}
    digest, size = sha256_file_with_size(source)
    return {"path": str(source), "sha256": digest, "size_bytes": size}


def _input_evidence(args: argparse.Namespace, side: str, report: dict) -> dict[str, Any]:
    """Retain the raw inputs that produced this side of the comparison."""

    summary = getattr(args, f"{side}_summary")
    root = getattr(args, f"{side}_root")
    identity = report.get("source_identity") if isinstance(report.get("source_identity"), dict) else {}
    sources = identity.get("sources") if isinstance(identity.get("sources"), list) else []
    return {
        "kind": "summary" if summary else "root",
        "summary": _file_ref(summary),
        "root": str(Path(root).expanduser()) if root else None,
        "steps_file": _file_ref(getattr(args, f"{side}_steps_file")),
        "scene_file": _file_ref(getattr(args, f"{side}_scene_file")),
        "structure_file": _file_ref(getattr(args, f"{side}_structure_file")),
        "scene": dict(report.get("scene") or {}) if isinstance(report.get("scene"), dict) else {},
        "source_identity": {
            "source_kind": identity.get("source_kind"),
            "parser_version": identity.get("parser_version"),
            "exporter_schema_version": identity.get("exporter_schema_version"),
            "sources": [
                {
                    key: item.get(key)
                    for key in (
                        "rank_id", "kind", "basename", "path", "sha256",
                        "size_bytes", "mtime_ns", "schema_version",
                    )
                }
                for item in sources if isinstance(item, dict)
            ],
        },
    }


def _structure_object(path: str) -> dict:
    value = _json_object(path)
    structure = value.get("structure") if isinstance(value.get("structure"), dict) else value
    if not isinstance(structure, dict):
        raise ProfilerUsageError(f"{path}: expected a structure object")
    return structure


def _read_side(args: argparse.Namespace, side: str) -> dict:
    summary = getattr(args, f"{side}_summary")
    steps = getattr(args, f"{side}_steps_file")
    scene = getattr(args, f"{side}_scene_file")
    structure_file = getattr(args, f"{side}_structure_file")
    if summary:
        if steps or scene:
            raise ProfilerUsageError(f"--{side}-summary already contains its step and scene evidence")
        report = _json_object(summary)
    else:
        if steps and (args.auto_step or args.full_range):
            raise ProfilerUsageError(
                f"--{side}-steps-file cannot be combined with --auto-step/--full-range")
        if not steps and not (args.auto_step or args.full_range):
            raise ProfilerUsageError(
                f"--{side}-root requires --{side}-steps-file, --auto-step, or --full-range")
        report = analyze_profile(
            getattr(args, f"{side}_root"),
            ranks=args.rank,
            windows=load_steps_file(steps, unit=args.unit) if steps else None,
            full_range=bool(args.full_range),
            auto_step=bool(args.auto_step),
            source=args.source,
            scene=_json_object(scene) if scene else ({"mode": "auto"} if args.scene == "auto" else None),
            max_rows=args.max_rows,
            query_timeout_s=args.query_timeout_s,
            csv_timeout_s=args.csv_timeout_s,
        )
    if structure_file:
        report["structure"] = _structure_object(structure_file)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    positional = list(args.positional_reports or ())
    if positional:
        if len(positional) > 2:
            print("mindie profiler compare: at most two positional reports are accepted",
                  file=sys.stderr)
            return int(ExitCode.USAGE_ERROR)
        for side, value in zip(("baseline", "candidate"), positional, strict=False):
            if getattr(args, f"{side}_summary") or getattr(args, f"{side}_root"):
                print(f"mindie profiler compare: positional {value} conflicts with "
                      f"--{side}-summary/--{side}-root", file=sys.stderr)
                return int(ExitCode.USAGE_ERROR)
            setattr(args, f"{side}_summary", value)
    for side in ("baseline", "candidate"):
        if not getattr(args, f"{side}_summary") and not getattr(args, f"{side}_root"):
            print(f"mindie profiler compare: --{side}-summary or --{side}-root is required",
                  file=sys.stderr)
            return int(ExitCode.USAGE_ERROR)
    try:
        baseline = _read_side(args, "baseline")
        candidate = _read_side(args, "candidate")
        auto_scene = bool(
            args.scene == "auto" and not args.baseline_scene_file and not args.candidate_scene_file
        )
        result = compare_profiles(
            baseline,
            candidate,
            auto_scene=auto_scene,
        )
        baseline_structure = baseline.get("structure")
        candidate_structure = candidate.get("structure")
        if isinstance(baseline_structure, dict) and isinstance(candidate_structure, dict):
            module_table = build_module_table(baseline_structure, candidate_structure)
            # Keep the table visible even when the structure files contain no
            # modules; silently omitting it would turn a missing mapping into a
            # clean-looking comparison.
            result.setdefault("tables", {})["modules"] = module_table
            result["module_scope"] = module_table["scope"]
            if module_table["status"] != "comparable":
                result.setdefault("limitations", []).append({
                    "code": "module_table_not_comparable",
                    "message": "module structure table is present but not fully comparable",
                    "source": "module_table",
                    "details": {
                        "status": module_table["status"],
                        "module_count": len(module_table["modules"]),
                    },
                })
                if result.get("comparable"):
                    result["partial"] = True
                    if result.get("status") == "comparable":
                        result["status"] = "comparable_with_limitations"
        result["input_evidence"] = {
            "baseline": _input_evidence(args, "baseline", baseline),
            "candidate": _input_evidence(args, "candidate", candidate),
        }
        result["generated_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        first_reason = None
        if not result.get("comparable"):
            first_reason = next(iter(result.get("reasons") or result.get("limitations") or ()),
                                {"code": "not_comparable", "message": "The reports do not have comparable evidence."})
            result["first_reason"] = first_reason
        if args.output:
            write_json_report(result, args.output)
            receipt = {"output": args.output, "status": result["status"]}
            if first_reason is not None:
                receipt["first_reason"] = first_reason
            emit_raw_json(receipt)
        else:
            emit_raw_json(result, indent=2)
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie profiler compare: {exc}", file=sys.stderr)
        return int(ExitCode.USAGE_ERROR)
    if not result.get("comparable"):
        return int(ExitCode.DOMAIN_GATE_3)
    if result.get("applicability", {}).get("report_integrity") == "failed":
        return int(ExitCode.DOMAIN_GATE_4)
    return int(ExitCode.OK)
