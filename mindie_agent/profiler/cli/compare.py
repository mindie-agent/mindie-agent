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
from dataclasses import asdict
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
from ..analyze.analyze_windows import NoAutoStepWindows, resolve_auto_step_windows
from ..analyze.module_trace import build_module_table
from ..analyze.scene_detector import capture_scene
from ..analyze.segment import RankSource, load_steps_file, resolve_capture
from ..compare.compare import COMPARISON_AXES, compare_profiles
from ..compare.compare_evidence import auto_window_basis
from ..sources.assets import MAX_JSON_INPUT_BYTES
from ..sources.capture_bundle import read_capture_evidence
from ..sources.events import ProfilerError, ProfilerUsageError
from .main import add_analysis_target, write_json_report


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
        description="Compare profiling summaries, two profile roots or client request JSONL logs.",
        allow_abbrev=False,
    )
    parser.add_argument("positional_reports", nargs="*", metavar="REPORT",
                        help="reports or, with --request-kind, two JSONL files or directories containing requests.jsonl")
    parser.add_argument("--request-kind", metavar="KIND",
                        help="compare timed client requests by stable key and prompt hash, retaining output drift")
    parser.add_argument("--guard-kind", metavar="KIND",
                        help="separate untimed checks from both request logs")
    parser.add_argument("--guard-logs", nargs=2, metavar=("BASE_JSONL", "CAND_JSONL"),
                        help="read --guard-kind exclusively from two separate baseline and candidate logs")
    parser.add_argument("--guard-reference", metavar="JSONL",
                        help="labelled guard records with key, prompt_sha256 and answer")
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
    parser.add_argument("--axis", action="append", choices=COMPARISON_AXES, default=[],
                        help="declare an experimental change (repeatable)")
    parser.add_argument("--diff-mode", choices=("strict", "quick"), default="strict",
                        help="quick mode permits missing binding and input-identity evidence")
    parser.add_argument("--output", help="atomically write comparison JSON")
    add_analysis_target(parser)
    return parser


def _file_ref(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    source = Path(path).expanduser()
    if not source.is_file():
        return {"path": source.name, "sha256": None, "size_bytes": None}
    digest, size = sha256_file_with_size(source)
    return {"path": source.name, "sha256": digest, "size_bytes": size}


def _input_evidence(args: argparse.Namespace, side: str, report: dict) -> dict[str, Any]:
    """Retain the raw inputs that produced this side of the comparison."""

    summary = vars(args)[f"{side}_summary"]
    root = vars(args)[f"{side}_root"]
    identity = report.get("source_identity")
    if not isinstance(identity, dict):
        identity = {}
    sources = identity.get("sources")
    if not isinstance(sources, list):
        sources = []
    return {
        "kind": "summary" if summary else "root",
        "summary": _file_ref(summary),
        "root": Path(root).name if root else None,
        "capture_evidence": report.get("capture_evidence"),
        "steps_file": _file_ref(vars(args)[f"{side}_steps_file"]),
        "scene_file": _file_ref(vars(args)[f"{side}_scene_file"]),
        "structure_file": _file_ref(vars(args)[f"{side}_structure_file"]),
        "scene": dict(report.get("scene") or {}) if isinstance(report.get("scene"), dict) else {},
        "source_identity": {
            "source_kind": identity.get("source_kind"),
            "parser_version": identity.get("parser_version"),
            "exporter_schema_version": identity.get("exporter_schema_version"),
            "sources": [
                {
                    key: item.get(key)
                    for key in (
                        "rank_id", "kind", "basename", "sha256",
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


def _bound_scene(archived: dict, provided: dict) -> dict:
    if not isinstance(provided, dict):
        raise ProfilerUsageError("expected a scene object")
    for field in archived.keys() & provided.keys():
        value = provided[field]
        if value not in (None, "", "unknown") and value != archived[field]:
            raise ProfilerUsageError(f"scene.{field} disagrees with saved capture evidence")
    if not archived and not provided:
        return {}
    return {**provided, **archived, "scene_source": "provided"}


def _selected_scope(sources: Sequence[RankSource], tp: int | None, dp: int | None) -> dict:
    replicas: dict[int, list[int]] = {}
    rank_ids: dict[str, list[str]] = {}
    if tp is not None:
        for rank in sources:
            if rank.local_rank is None or (rank.replica is None and dp != 1):
                continue
            replica = rank.replica if rank.replica is not None else 0
            replicas.setdefault(replica, []).append(rank.local_rank)
            rank_ids.setdefault(str(replica), []).append(rank.rank_id)
    complete = tp is not None and bool(replicas) and sum(map(len, replicas.values())) == len(sources) and all(
        sorted(members) == list(range(tp)) for members in replicas.values()
    )
    return {"complete_replicas": sorted(replicas) if complete else [],
            "participant_count": len(sources), "tensor_parallel_degree": tp,
            "rank_ids_by_replica": rank_ids if complete else {}}


def _rank_local_windows(root: str, sources: Sequence[RankSource], timeout_s: float):
    """Select independently observed windows without pairing inferred step IDs."""
    by_rank = {}
    basis_by_rank = {}
    table_by_rank = {}
    for source in sources:
        windows, provenance = resolve_auto_step_windows(root, (source,), timeout_s=timeout_s)
        by_rank[source.rank_id] = windows[source.rank_id]
        basis_by_rank[source.rank_id] = auto_window_basis(provenance)
        if (table := provenance.get("source_table")) is not None:
            table_by_rank[source.rank_id] = table
    bases = set(basis_by_rank.values())
    basis = bases.pop() if len(bases) == 1 else "mixed_rank_local_windows"
    return by_rank, {"selection_basis": basis, "source_tables": table_by_rank,
                     "selection_basis_by_rank": basis_by_rank,
                     "window_scope": "independent_rank_local_windows", "clock_alignment_declared": False}


def _read_side(args: argparse.Namespace, side: str) -> dict:
    summary = vars(args)[f"{side}_summary"]
    steps = vars(args)[f"{side}_steps_file"]
    scene = vars(args)[f"{side}_scene_file"]
    structure_file = vars(args)[f"{side}_structure_file"]
    root = vars(args)[f"{side}_root"]
    capture = read_capture_evidence(root or summary)
    archived_scene = capture_scene(capture)
    if summary:
        if steps or scene:
            raise ProfilerUsageError(f"--{side}-summary already contains its step and scene evidence")
        report = _json_object(summary)
        if archived_scene:
            report["scene"] = _bound_scene(archived_scene, report.get("scene") or {})
    else:
        if steps and (args.auto_step or args.full_range):
            raise ProfilerUsageError(
                f"--{side}-steps-file cannot be combined with --auto-step/--full-range")
        if not steps and not (args.auto_step or args.full_range or args.diff_mode == "quick"):
            raise ProfilerUsageError(
                f"--{side}-root requires --{side}-steps-file, --auto-step, or --full-range")
        declared_scene = _bound_scene(archived_scene, _json_object(scene) if scene else {})
        bundle = resolve_capture(root, ranks=args.rank, source=args.source) if "tp" in args.axis else None
        windows_by_rank, window_provenance = None, None
        try:
            if bundle is not None and args.auto_step:
                windows_by_rank, window_provenance = _rank_local_windows(root, bundle.ranks, args.query_timeout_s)
            report = analyze_profile(
                root, ranks=args.rank, windows_by_rank=windows_by_rank,
                windows=load_steps_file(steps, unit=args.unit) if steps else None,
                full_range=bool(args.full_range),
                auto_step=True if args.auto_step else None,
                source=args.source,
                scene=declared_scene or ({"mode": "auto"} if args.scene == "auto" else None),
                max_rows=args.max_rows,
                query_timeout_s=args.query_timeout_s,
                csv_timeout_s=args.csv_timeout_s,
            )
        except NoAutoStepWindows as exc:
            raise ProfilerUsageError(
                f"--{side}-root: use --{side}-steps-file or --full-range for capture windows"
            ) from exc
        if declared_scene:
            report["scene"] = {**report["scene"], **declared_scene}
        if args.full_range or steps:
            report["comparison_window_basis"] = "whole_capture" if args.full_range else "explicit_steps"
        if window_provenance is not None:
            report["window_provenance"] = window_provenance
        if bundle is not None:
            report["comparison_rank_scope"] = _selected_scope(
                bundle.ranks, capture.launch.tp if capture.launch else declared_scene.get("tp"),
                capture.launch.dp if capture.launch else declared_scene.get("dp"),
            )
    if capture.references:
        report["capture_evidence"] = {
            "capture_id": capture.capture_id, "model_type": capture.model_type,
            "sources": [asdict(ref) for ref in capture.references],
            "elapsed_s": capture.elapsed_s, "clock_mhz": capture.clock_mhz,
            "requests": [asdict(batch) for batch in capture.requests],
        }
    if structure_file:
        report["structure"] = _structure_object(structure_file)
    return report


def _compare_requests(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from ..compare.client_requests import compare_client_requests
    from ..sources.request_timings import client_log_path

    if len(args.positional_reports) != 2:
        raise ProfilerUsageError("Supply two positional client JSONL files or directories containing requests.jsonl "
                                 "with --request-kind")
    request_options = {
        "positional_reports", "request_kind", "guard_kind", "guard_logs", "guard_reference", "output", "target",
    }
    if any(value != parser.get_default(name) for name, value in vars(args).items() if name not in request_options):
        raise ProfilerUsageError("Do not combine --request-kind with device profile comparison options")
    if args.guard_reference is not None and args.guard_kind is None:
        raise ProfilerUsageError("--guard-reference requires --guard-kind")
    baseline, candidate = (client_log_path(path) for path in args.positional_reports)
    reference = Path(args.guard_reference).expanduser() if args.guard_reference is not None else None
    guards = None
    if args.guard_logs is not None:
        if args.guard_kind is None:
            raise ProfilerUsageError("--guard-logs requires --guard-kind")
        guards = (Path(args.guard_logs[0]).expanduser(), Path(args.guard_logs[1]).expanduser())
        if len({path.resolve() for path in (baseline, candidate, *guards)}) != 4:
            raise ProfilerUsageError("--guard-logs requires distinct baseline, candidate and guard logs")
    if args.output and Path(args.output).expanduser().resolve() in {
        path.resolve() for path in (baseline, candidate, reference, *(guards or ())) if path is not None
    }:
        raise ProfilerUsageError("Use an --output distinct from the logs and guard reference")
    result = compare_client_requests(baseline, candidate, args.request_kind, args.guard_kind, reference, guards)
    if args.output:
        write_json_report(result, args.output)
        emit_raw_json({"output": args.output, **{k: v for k, v in result.items() if k not in {"baseline", "candidate"}}})
    else:
        emit_raw_json(result, indent=2)
    return int(ExitCode.OK if result["matched_load"] else ExitCode.DOMAIN_GATE_3)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    positional = list(args.positional_reports or ())
    try:
        if args.target != "local":
            raise ProfilerUsageError("Use mindie-agent profiler compare to route to a data host")
        if args.request_kind is not None:
            return _compare_requests(parser, args)
        if args.guard_kind is not None or args.guard_logs is not None or args.guard_reference is not None:
            raise ProfilerUsageError("Use --guard-kind, --guard-logs and --guard-reference only with --request-kind")
        if len(positional) > 2:
            raise ProfilerUsageError("at most two positional reports are accepted")
        for side, value in zip(("baseline", "candidate")[:len(positional)], positional, strict=True):
            if vars(args)[f"{side}_summary"] or vars(args)[f"{side}_root"]:
                raise ProfilerUsageError(
                    f"positional {value} conflicts with --{side}-summary/--{side}-root")
            setattr(args, f"{side}_summary", value)
        for side in ("baseline", "candidate"):
            if not vars(args)[f"{side}_summary"] and not vars(args)[f"{side}_root"]:
                raise ProfilerUsageError(f"--{side}-summary or --{side}-root is required")
        baseline = _read_side(args, "baseline")
        candidate = _read_side(args, "candidate")
        auto_scene = bool(
            args.scene == "auto" and not args.baseline_scene_file and not args.candidate_scene_file
        )
        result = compare_profiles(
            baseline,
            candidate,
            auto_scene=auto_scene,
            diff_mode=args.diff_mode,
            axes=args.axis,
            require_binding=args.diff_mode == "strict",
            require_input_identity=args.diff_mode == "strict",
        )
        result["diff_mode"] = args.diff_mode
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
            observed = result["observed_quantities"]
            if all(row["device_window_basis"] == "request_overlap" for row in observed.values()):
                receipt["primary_interval_ms"] = {
                    side: row["device_window_span_ms"] for side, row in observed.items()
                }
            emit_raw_json(receipt)
        else:
            emit_raw_json(result, indent=2)
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie profiler compare: {exc}", file=sys.stderr)
        return int(ExitCode.USAGE_ERROR)
    if result.get("applicability", {}).get("report_integrity") == "failed":
        return int(ExitCode.DOMAIN_GATE_4)
    if not result.get("comparable"):
        if args.diff_mode == "quick" and args.axis and result["status"] == "diagnostic_only":
            return int(ExitCode.OK)
        return int(ExitCode.DOMAIN_GATE_3)
    return int(ExitCode.OK)
