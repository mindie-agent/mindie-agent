# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Product advisor commands: ``version`` and ``doctor``.

[Role]
  Publish machine-readable package and environment readiness for Ascend
  profiling capture and offline analysis.
[Invariants]
  * No command imports ``torch``/``torch_npu`` or initializes a CANN context.
[Timeouts & Locks]
  Bounded local metadata reads only; no locks, network or subprocesses.
[Side-Effect Policy]
  ``doctor`` and ``version`` write nothing.
"""
from __future__ import annotations

import argparse
import ast
import os
import platform
import shutil
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import emit_raw_json
from mindie_agent.core.outcome import ExitCode, normalize_exit_code
from mindie_agent.profiler.sources import _dfx_trace

from ..sources.assets import PROFILER_VERSION as __version__
from ..sources.events import ProfilerUsageError
from .main import _StreamArgumentParser

PACKAGE_NAME = "mindie-profiler"


def _host_ram_gib() -> float | None:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024.0 / 1024.0, 3)
        value = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(float(value) / 1024.0**3, 3)
    except TimeoutError:
        raise
    except (OSError, ValueError, AttributeError) as exc:
        _dfx_trace.record_degraded("advisor_host_memory_probe_failed", str(exc))
        return None


def _catalog_facts() -> dict[str, Any]:
    try:
        from ..abi.op_api_registry import catalog_summary

        summary = catalog_summary()
        return {
            "present": True,
            "schema": summary["schema"],
            "operator_count": summary["operator_count"],
            "builder_count": summary["builder_count"],
            "canonical_builder_count": summary["canonical_builder_count"],
            "total_count": summary["total_count"],
        }
    except TimeoutError:
        raise
    except Exception as exc:  # missing/invalid packaged registry is degraded
        return {"present": False, "operator_count": 0, "builder_count": 0, "error": type(exc).__name__}


def _static_init_version(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except TimeoutError:
        raise
    except (OSError, SyntaxError, ValueError) as exc:
        _dfx_trace.record_degraded("advisor_version_probe_failed", str(exc))
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if (
            isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            and any(isinstance(target, ast.Name) and target.id == "__version__" for target in targets)
        ):
            return node.value.value
    return None


def _sim_facts() -> dict[str, Any]:
    package = Path(__file__).absolute().parents[2] / "sim"
    installed = (package / "__init__.py").is_file()
    version = None
    version_source = None
    if installed:
        for dist_name in ("mindie-agent", "mindie-sim"):
            try:
                version = metadata.version(dist_name)
                version_source = f"{dist_name} distribution metadata"
                break
            except metadata.PackageNotFoundError:
                continue
        if version is None:
            for ver_file in (package / "public" / "version.py", package / "__init__.py"):
                parsed = _static_init_version(ver_file)
                if parsed:
                    version = parsed
                    version_source = f"{ver_file.name} AST"
                    break
    return {
        "installed": installed,
        "optional": True,
        "version": version if installed else None,
        "version_source": version_source if version and installed else None,
        "structure_api_ready": installed and (package / "public" / "structure.py").is_file(),
        "cohort_comparison_ready": installed and (package / "cohort_accuracy.py").is_file(),
    }

def _ijson_facts() -> dict[str, Any]:
    try:
        import ijson
    except ImportError:
        return {"installed": False, "backend": None}
    return {"installed": True, "backend": getattr(ijson, "backend", None)}


def version_report() -> dict[str, Any]:
    return {
        "package": PACKAGE_NAME,
        "version": __version__,
        "python": platform.python_version(),
    }


def doctor_report() -> dict[str, Any]:
    cpu_count = os.cpu_count()
    ram = _host_ram_gib()
    catalog = _catalog_facts()
    sim = _sim_facts()
    ijson_facts = _ijson_facts()
    sqlite_ok = tuple(int(part) for part in sqlite3.sqlite_version.split(".")) >= (3, 31, 0)
    advisory = None
    if (cpu_count or 1) <= 4 or (ram is not None and ram < 8.0):
        advisory = (
            "This host is small for multi-rank analysis: run inventory/analyze/"
            "export-sim-case in place on the remote Ascend host via remote-dev "
            "with --jobs auto, and keep multi-GB captures on their source host.")
    status = "ok" if catalog["present"] and sqlite_ok else "degraded"
    return {
        "status": status,
        "package": PACKAGE_NAME,
        "version": __version__,
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "sqlite_cte_ready": sqlite_ok,
        "cpu_count": cpu_count,
        "host_ram_gib": ram,
        "ijson_backend": ijson_facts,
        "op_api_catalog": catalog,
        "mindie_sim_bridge": sim,
        "cann_msprof_cli": {"msprof_on_path": bool(shutil.which("msprof"))},
        "recommended_jobs": max(1, min(8, cpu_count or 4)),
        "compute_placement_advisory": advisory,
        "device_context": "none: offline analysis never initializes NPU runtime",
    }


def _build_advisor_parser(
    command: str,
    description: str,
    *,
    out_stream: Any = None,
    err_stream: Any = None,
) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog=f"mindie profiler {command}",
        description=description,
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    return parser


def version_main(
    argv: Sequence[str] | None = None,
    *,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    raw = list(argv or ())
    parser = _build_advisor_parser(
        "version",
        "Print MindIE profiler version and package metadata.",
        out_stream=stdout,
        err_stream=stderr,
    )
    try:
        args = parser.parse_args(raw)
    except ProfilerUsageError:
        return int(ExitCode.USAGE_ERROR)
    except SystemExit as exc:
        return normalize_exit_code(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
    report = version_report()
    if args.json:
        emit_raw_json(dict(sorted(report.items())), stdout=stdout, flush=True)
    else:
        target = sys.stdout if stdout is None else stdout
        target.write(f"{PACKAGE_NAME} {__version__}\n")
        target.flush()
    return 0


def doctor_main(
    argv: Sequence[str] | None = None,
    *,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    raw = list(argv or ())
    parser = _build_advisor_parser(
        "doctor",
        "Inspect profiler environment readiness (zero torch/NPU context).",
        out_stream=stdout,
        err_stream=stderr,
    )
    try:
        args = parser.parse_args(raw)
    except ProfilerUsageError:
        return int(ExitCode.USAGE_ERROR)
    except SystemExit as exc:
        return normalize_exit_code(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
    report = doctor_report()
    if args.json:
        emit_raw_json(dict(sorted(report.items())), stdout=stdout, flush=True)
    else:
        target = sys.stdout if stdout is None else stdout
        target.write(
            f"MindIE Profiler {report['version']} — {report['status']}\n"
            f"Python {report['python_version']}\n"
            f"SQLite {report['sqlite_version']}\n"
            f"CPU count: {report['cpu_count']}\n"
            f"Device context: {report['device_context']}\n"
        )
        target.flush()
    return 0


def emit_advice(report: Mapping[str, Any], output: str | None, *, stdout: Any = None) -> int:
    """Publish the rules evaluated by the profiler analysis pipeline."""
    from .main import emit_report
    from .workflow_analysis import advisor_preview

    rules = report["advisor_rules"]
    summary = {"output": output, "findings_count": len(rules["findings"]), "suggestions": advisor_preview(report)}
    skipped = [item for item in report["limitations"] if item.get("code") == "db_pmu_skipped"]
    if skipped:
        rules = {**rules, "limitations": skipped}
        summary["db_pmu_skipped"] = True
    if "decode" in report:
        summary["decode"] = report["decode"]
    return emit_report(rules, output, summary=summary, stdout=stdout)


__all__ = [
    "doctor_main", "doctor_report",
    "version_main", "version_report",
]
