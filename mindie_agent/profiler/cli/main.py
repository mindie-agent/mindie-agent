# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Progressive CLI for the compact MindIE profiler core.

[Role]
  Parse profiler commands, ranks, windows, sources and query limits. Write
  reports on the data host and return bounded summaries via the CLI adapter.

[Invariants]
  * Auto-selection prefers native steps. Complete primary forwards can give
    local time intervals without asserting scheduler step IDs or steady state.
  * ``analyze`` computes content SHA256 only with ``--hash``; the default
    identity is path+size_bytes+mtime_ns+schema_version.
  * ``sql`` is read-only and bounded; a limit overflow is an error, never a
    silent truncation.
  * Errors are reported with a non-zero exit code and an actionable message.

[Timeouts & Locks]
  Delegates bounded budgets to ``analyze_profile``, ``inventory_profile``,
  ``correlate_profile``, and ``run_sql``.

[Side-Effect Policy]
  Reads parsed sources and writes requested report files. Analysis of a raw-only
  capture and ``export-raw`` invoke vendor tools that write into the capture. No network.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import (
    SPILL_THRESHOLD_BYTES,
    AgentArgumentParser,
    InputPayloadError,
    emit_error_result,
    emit_raw_json,
    load_json_input_file,
    scan_cli_modes,
    write_parser_schema,
)
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError

from ..sources.assets import MAX_JSON_INPUT_BYTES as _MAX_JSON_INPUT_BYTES
from ..sources.assets import PROFILER_VERSION as __version__
from ..sources.assets import knowledge_file
from ..sources.errors import (
    ProfilerError,
    ProfilerLockTimeoutError,
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
)


def _dfx():
    from ..sources import _dfx_trace

    return _dfx_trace

SUBCOMMANDS = (
    "inventory",
    "analyze",
    "correlate",
    "compare",
    "reconcile",
    "comm",
    "advisor",
    "sql",
    "kernels",
    "op-pipe",
    "export-sim-case",
    "export-raw",
    "capture",
    "build-shim",
    "inspect-op",
    "inspect-op-abi",
    "fabric-probe",
    "aclgraph",
    "version",
    "doctor",
    "bench",
)
_PRIMARY_COMMANDS = ("capture", "analyze", "compare", "reconcile", "inventory", "export-sim-case", "doctor")
EXPLICIT_STREAM_COMMANDS = frozenset({"version", "doctor", "inventory", "analyze", "correlate", "sql", "op-pipe"})
_HIDDEN_SUBCOMMANDS = ("profile",)
_INSPECT_COMMANDS = frozenset({"inspect-op", "inspect-op-abi"})
_REMOTE_REPORTS = frozenset({"advisor", "compare", "correlate", "sql"})
_DATA_HOST_COMMANDS = _REMOTE_REPORTS | {"analyze", "inventory", "kernels", "export-raw", "op-pipe"}


def _unknown_command_message(command: str, *, include_choices: bool = False) -> str:
    message = f"mindie profiler: unknown command {command!r}"
    if command in {"sim_export", "sim-export"}:
        return f"{message}. Run 'mindie profiler export-sim-case'."
    if include_choices:
        return f"{message} (choose from {', '.join(SUBCOMMANDS)})"
    return message


@functools.lru_cache(maxsize=1)
def load_cli_contracts() -> Mapping[str, Any]:
    return load_json_input_file(knowledge_file("cli_contracts.json"), max_bytes=_MAX_JSON_INPUT_BYTES)


def write_json_report(payload: Mapping[str, Any], output: str | Path) -> None:
    from mindie_agent.core.io import atomic_write_text

    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(Path(output).expanduser(), text)


def emit_report(
    payload: Mapping[str, Any], output: str | None, *,
    summary: Mapping[str, Any] | None = None, stdout: Any = None,
) -> int:
    if output:
        write_json_report(payload, output)
        emit_raw_json(dict(sorted((summary or {"output": output}).items())), stdout=stdout, allow_nan=True, flush=True)
    else:
        emit_raw_json(dict(sorted(payload.items())), stdout=stdout, indent=2, allow_nan=True, flush=True)
    return int(ExitCode.OK)


class _StreamArgumentParser(AgentArgumentParser):
    """ArgumentParser that routes help/usage output to explicit streams when provided."""

    def __init__(self, *args: Any, out_stream: Any = None, err_stream: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, stdout=out_stream, stderr=err_stream, **kwargs)
        self._out_stream = out_stream
        self._err_stream = err_stream

    def _print_message(self, message: str, file: Any = None) -> None:
        if not message:
            return
        if file is sys.stdout or file is None:
            target = self._out_stream if self._out_stream is not None else sys.stdout
        else:
            target = self._err_stream if self._err_stream is not None else file
        target.write(message)
        target.flush()

    def error(self, message: str) -> Any:
        if self._err_stream is not None:
            self.print_usage(self._err_stream)
            self._err_stream.write(f"{self.prog}: error: {message}\n")
            self._err_stream.flush()
            raise ProfilerUsageError(message)
        return super().error(message)


def _configure_standalone_stdio() -> None:
    """Reconfigure inherited stdout/stderr to UTF-8 on standalone CLI entry (prevents Windows CP936 crashes)."""
    for name, stream in (("stdout", sys.stdout), ("stderr", sys.stderr)):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except TimeoutError:
                raise
            except (AttributeError, OSError, ValueError) as exc:
                _dfx().record_degraded(f"{name}_utf8_reconfigure_failed", str(exc))


def _remaining_budget(deadline_monotonic: float | None, default_s: float) -> float:
    if not math.isfinite(default_s) or default_s <= 0.0:
        raise ProfilerUsageError(f"timeout must be finite and > 0, got {default_s}")
    if deadline_monotonic is None:
        return default_s
    rem = Deadline.from_monotonic(deadline_monotonic).remaining_s()
    if rem <= 0.0:
        raise TimeoutError("profiler cooperative deadline exceeded")
    return min(default_s, rem)


def _check_deadline(deadline_monotonic: float | None) -> None:
    if deadline_monotonic is not None and Deadline.from_monotonic(deadline_monotonic).is_expired():
        raise TimeoutError("profiler cooperative deadline exceeded")


def _parse_max_rss_mib_env() -> float | None:
    raw = os.environ.get("MINDIE_PROFILER_MAX_RSS_MIB", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if val > 0.0 else None


def _peak_rss_bytes() -> int | None:
    from ..sources._host_exec import peak_rss_bytes

    try:
        return peak_rss_bytes()
    except TimeoutError:
        raise
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        _dfx().record_degraded("peak_rss_unavailable", str(exc))
        return None


def _enforce_standalone_rss_ceiling(max_rss_mib: float | None) -> None:
    if max_rss_mib is None:
        return
    limit_bytes = int(max_rss_mib * 1024.0 * 1024.0)
    peak = _peak_rss_bytes()
    if peak is not None and peak > limit_bytes:
        peak_mib = peak / (1024.0 * 1024.0)
        raise ProfilerQueryError(
            f"profiler peak RSS {peak_mib:.1f} MiB exceeded max_rss_mib={max_rss_mib:g}"
        )


def _apply_linux_heap_rlimit(max_rss_mib: float | None) -> None:
    if max_rss_mib is None or not sys.platform.startswith("linux"):
        return
    try:
        import resource

        limit_bytes = int(max_rss_mib * 1024.0 * 1024.0)
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        if (
            (hard == resource.RLIM_INFINITY or limit_bytes <= hard)
            and (soft == resource.RLIM_INFINITY or limit_bytes < soft)
        ):
            resource.setrlimit(resource.RLIMIT_DATA, (limit_bytes, hard))
    except TimeoutError:
        raise
    except (OSError, ValueError, ImportError) as exc:
        _dfx().record_degraded("rss_rlimit_unavailable", str(exc))


def _jobs_value(raw: str) -> int | None:
    if raw is None or str(raw).strip().lower() == "auto":
        return None
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--jobs must be a positive integer or 'auto'") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("--jobs must be a positive integer or 'auto'")
    return value


def _add_analyze_arguments(parser: argparse.ArgumentParser) -> None:
    from ..capture.offline_export import DEFAULT_EXPORT_TIMEOUT_S

    parser.add_argument(
        "--root", "--remote-root", dest="root", required=True,
        help="profiling root, rank dir, DB, or kernel_details.csv",
    )
    parser.add_argument("--rank", action="append", default=None, help="rank id or numeric rank index (repeatable)")
    parser.add_argument(
        "--step-window", "--step", dest="step_window", action="append", default=[],
        metavar="STEP=START:END", help="explicit step window in --unit (repeatable)",
    )
    parser.add_argument(
        "--window", "--time-window", dest="window", action="append", default=[],
        metavar="START:END", help="unlabelled explicit time window in --unit (repeatable)",
    )
    parser.add_argument("--steps-file", default=None, help="JSON steps file with explicit step windows")
    parser.add_argument("--capture-evidence", help="framework capture receipt with verifiable DB step windows")
    parser.add_argument("--graph-task-time", help="task-time CSV with graph execute/wait markers")
    parser.add_argument("--graph-op-summary", help="operator CSV to correlate with graph marker envelopes")
    parser.add_argument("--full-range", action="store_true", help="explicitly analyze each source's full captured range")
    parser.add_argument("--auto-step", action="store_true", default=None,
                        help="select post-warmup native steps or complete primary forwards per rank")
    parser.add_argument(
        "--decode-requests", metavar="PATH",
        help="select complete single-rank primary and draft cycles during concurrent streaming. "
             "Use the directory containing profile-requests.json and clock-pairs.json on the trace host, "
             "or either of those files",
    )
    parser.add_argument("--jobs", type=_jobs_value, default=None,
                        help="bounded rank-parallel jobs (an integer, or 'auto')")
    parser.add_argument("--unit", choices=("us", "ns", "ms"), default="us", help="unit for window bounds (default us)")
    parser.add_argument("--source", choices=("auto", "db", "csv", "trace"), default="auto", help="source preference")
    parser.add_argument("--output", default=None, help="write JSON here (atomic); otherwise print to stdout")
    report_mode = parser.add_mutually_exclusive_group()
    report_mode.add_argument("--rollup", action="store_true", help="print the bounded workflow analysis rollup")
    report_mode.add_argument("--full-report", action="store_true", help="print the full C7 report if no --output is supplied")
    parser.add_argument("--top", type=int, default=8, help="number of hotspot rows (default 8)")
    parser.add_argument(
        "--group-by", choices=("variant", "kernel"), default="variant",
        help="hotspot grouping: shape/dtype/format variant (default) or kernel name",
    )
    parser.add_argument("--max-rows", type=int, default=1_000_000, help="per-window row budget")
    parser.add_argument(
        "--skip-db-pmu", action="store_true",
        help="keep task timing and shapes without loading DB PMU counters (reported as a limitation)",
    )
    parser.add_argument("--query-timeout-s", type=float, default=20.0, help="sqlite query deadline")
    parser.add_argument("--csv-timeout-s", type=float, default=30.0, help="CSV scan deadline")
    parser.add_argument("--offline-export-timeout-s", type=float, default=DEFAULT_EXPORT_TIMEOUT_S,
                        help="Offline export deadline for raw-only captures")
    parser.add_argument("--hash", action="store_true", help="compute content SHA256 for source identity")
    parser.add_argument("--no-hash", dest="hash", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--request-wall-ms", type=float, default=None, help="external request wall time (measured)")
    parser.add_argument(
        "--aic-count",
        type=int,
        default=None,
        help="declared physical AIC count (for example 32); not inferred from sampled Block Num",
    )
    parser.add_argument(
        "--deployment-image-id",
        default=None,
        help=(
            "exact deployment OCI image digest for source classification; "
            "a same-capture status.json prepare record takes precedence"
        ),
    )
    parser.add_argument(
        "--sparse-geometry",
        default=None,
        help=(
            "JSON geometry binding for the saturated sparse SFA MTE1 service "
            "(q_len/context/kv_len/causal/owners/g/dq/dv/s2_tile/hardware)"
        ),
    )
    parser.add_argument("--mode", choices=("inference", "training", "rl"), default=None, help="explicit workload mode")
    parser.add_argument("--framework", default=None, help="scene framework, e.g. vllm-ascend")
    parser.add_argument("--phase", default=None, help="scene phase, e.g. prefill/decode")
    parser.add_argument("--tp", type=int, default=None, help="tensor parallel size")
    parser.add_argument("--dp", type=int, default=None, help="data parallel size")
    parser.add_argument("--graph-mode", default=None, help="graph mode, e.g. piecewise_graph")
    parser.add_argument("--clock-domain", default=None, help="clock domain, e.g. syscnt_aligned")
    parser.add_argument("--input-signature", default=None, help="identity of the profiled workload and inputs")
    parser.add_argument("--scene-file", help="JSON scene binding for strict comparison")
    parser.add_argument("--hardware", default=None,
                        help="declared Ascend SKU/alias (a2/a3/a5 or exact SKU) for Roofline modeling")
    parser.add_argument("--sim-case", default=None,
                        help="mindie-sim five-key Case JSON for structure/cohort ingress")
    parser.add_argument("--tokens", type=int, default=None,
                        help="explicit structure execution tokens per sequence")
    parser.add_argument("--sequences", type=int, default=None,
                        help="explicit structure execution sequences")
    parser.add_argument("--context", type=int, default=None,
                        help="explicit structure execution decode context")
    parser.add_argument("--structure", help="sim mindie-model-structure/1 JSON; attaches measured mapping")
    parser.add_argument("--bindings", help="explicit occurrence/Host scope bindings for --structure")
    parser.add_argument("--correlation", action="append", default=[],
                        help="correlate JSON for Host-evidence mapping (repeatable)")
    parser.add_argument("--module-trace", action="append", default=[],
                        help="hash-linked synchronized leaf-module trace (repeatable)")
    parser.add_argument("--mapping-limit", type=int, default=200, help="mapping rows retained in JSON")
    parser.add_argument("--max-mapping-events", type=int, default=100_000,
                        help="total event-window budget for structural mapping")


def _export_raw_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    from ..capture.offline_export import DEFAULT_EXPORT_TIMEOUT_S

    parser = _StreamArgumentParser(
        prog="mindie profiler export-raw",
        description="Export unparsed Ascend profiling traces in place.",
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument("--root", required=True, help="Raw capture directory or bundle root")
    add_analysis_target(parser)
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_EXPORT_TIMEOUT_S, help="Export deadline")
    parser.add_argument("--max-process-number", type=int, default=4, help="Maximum PyTorch parser workers")
    parser.add_argument("--db-only", action="store_true", help="request only DB output for raw torch_npu captures")
    parser.add_argument("--cpu-only", action="store_true", help="use the CANN toolkit offline libraries without an NPU")
    return parser


def _analyze_parser(
    *, out_stream: Any = None, err_stream: Any = None, command: str = "analyze",
) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog=f"mindie profiler {command}", description="Explicit-step Ascend profiler accounting with C7 JSON output.",
        allow_abbrev=False, out_stream=out_stream, err_stream=err_stream,
    )
    _add_analyze_arguments(parser)
    if command in {"analyze", "advisor"}:
        add_analysis_target(parser)
    return parser


def add_analysis_target(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--target", default="local", metavar="HOST",
        help="With mindie-agent, run on the data host (defaults to MINDIE_TASK_TARGET, otherwise local). "
        "All paths including --output are on HOST. "
        "Use auto only for shared paths.",
    )


def _inventory_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog="mindie profiler inventory",
        description="List ranks, source candidates, tables, native step/MSTX windows, and capture span.",
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument(
        "--root", "--remote-root", dest="root", required=True,
        help="profiling root, rank dir, or source file",
    )
    add_analysis_target(parser)
    parser.add_argument("--json", action="store_true", help="emit a mindie.result/1 envelope")
    parser.add_argument("--output", default=None, help="write JSON here (atomic); otherwise print to stdout")
    parser.add_argument("--max-dirs", type=int, default=4096, help="bounded directory walk (default 4096)")
    parser.add_argument("--phases", action="store_true", help=(
        "read workload and load intervals from DB, with replay inputs and repeated compute sequences "
        "for single-rank device intervals. Stable shapes alone leave the workload unknown"
    ))
    parser.add_argument("--request-kind", metavar="KIND",
                        help="use --root FILE.jsonl or --root DIR containing requests.jsonl for per-group throughput")
    parser.add_argument("--rank", action="append", help="--phases rank id or index (repeatable)")
    parser.add_argument("--decode-requests", metavar="PATH",
                        help="--phases timing directory or its profile-requests.json or clock-pairs.json")
    parser.add_argument("--max-rows", type=int, help="--phases projection row budget per DB")
    parser.add_argument("--timeout-s", type=float, help="per-DB deadline (20s with --phases, otherwise 5s)")
    parser.add_argument("--jobs", type=_jobs_value, default=None,
                        help="bounded rank-parallel jobs (an integer, or 'auto')")
    parser.add_argument(
        "--verify-bundles",
        action="store_true",
        help=(
            "run fail-closed bundle integrity checks (non-empty kernel_details.csv, positive durations, "
            "SHA256SUMS, npu-smi precheck, driver consistency, PipeUtilization/AICORE_FREQ telemetry)"
        ),
    )
    parser.add_argument(
        "--write-index",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="write deterministic HARVEST_INDEX.json (defaults to <root>/HARVEST_INDEX.json when PATH is omitted)",
    )
    parser.add_argument(
        "--require-pipe-utilization",
        action="store_true",
        help="fail bundles missing PipeUtilization PMU columns during --verify-bundles",
    )
    parser.add_argument(
        "--require-aicore-freq",
        action="store_true",
        help="fail bundles missing observed AICORE_FREQ / AI Core Freq telemetry during --verify-bundles",
    )
    parser.add_argument(
        "--no-require-precheck",
        action="store_true",
        help="allow bundles without npu-smi precheck evidence during --verify-bundles",
    )
    return parser


def _correlate_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog="mindie profiler correlate",
        description="Join Host/Runtime stacks to device TASKs and inspect device gaps.",
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument(
        "--root", "--remote-root", dest="root", required=True,
        help="profiling root or rank dir with a DB",
    )
    parser.add_argument("--rank", action="append", default=None, help="rank id or numeric rank index")
    parser.add_argument(
        "--step-window", "--step", dest="step_window", action="append", default=[],
        metavar="STEP=START:END", help="explicit step window in --unit",
    )
    parser.add_argument("--window", default=None, metavar="START:END", help="explicit correlation window in --unit")
    parser.add_argument("--steps-file", default=None, help="JSON steps file with explicit step windows")
    parser.add_argument("--full-range", action="store_true", help="use the DB's full TASK span")
    parser.add_argument("--auto-step", action="store_true",
                        help="correlate the first selected native step or complete primary forward")
    parser.add_argument("--unit", choices=("us", "ns", "ms"), default="us")
    parser.add_argument("--kernel-name", default=None, help="case-insensitive hotspot kernel name pattern")
    parser.add_argument("--min-gap-ms", type=float, default=None, help="only report device gaps at least this large")
    parser.add_argument("--max-rows", type=int, default=5000, help="per-table row cap")
    parser.add_argument("--limit", type=int, default=200, help="correlated call output cap")
    parser.add_argument("--timeout-s", type=float, default=20.0, help="sqlite deadline")
    parser.add_argument("--output", default=None, help="write JSON here (atomic); otherwise print to stdout")
    add_analysis_target(parser)
    return parser


def _sql_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    from ..sources.sql import _DEFAULT_LIMIT as sql_default_limit

    parser = _StreamArgumentParser(
        prog="mindie profiler sql",
        description="Read-only, row/timeout bounded SQL against one profiler DB.",
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument(
        "--db", "--remote-root", "--root", dest="db", required=True,
        help="profiler .db path or capture root directory",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", "-q", help="one read-only SELECT/WITH/EXPLAIN/VALUES statement")
    group.add_argument("--query-file", help="file containing one read-only SQL statement")
    parser.add_argument(
        "--limit", "--max-rows", dest="limit", type=int, default=sql_default_limit,
        help="maximum rows; overflow is an error",
    )
    parser.add_argument("--timeout-s", type=float, default=10.0, help="query deadline")
    parser.add_argument("--no-resolve-strings", dest="resolve_strings", action="store_false", help="skip STRING_IDS companions")
    parser.add_argument("--output", default=None, help="write JSON here (atomic); otherwise print to stdout")
    add_analysis_target(parser)
    return parser


def _op_pipe_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    from ..op_pipe import (
        DEFAULT_COLLECT_TIMEOUT_S,
        VALID_NPU_COMPUTE_SECTIONS,
        VALID_NPU_COMPUTE_SETS,
    )
    from ..sources.op_pipe_sources import DEFAULT_MAX_BIU_ROWS

    parser = _StreamArgumentParser(
        prog="mindie profiler op-pipe",
        description=(
            "Operator-level Ascend hardware pipe analysis (--biu-db, --profile-dir, --npu-rep, "
            "--ablation-json, --cycle-ring) and isolated active collection (--collect npu-compute -- <cmd>)."
        ),
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument("--biu-db", default=None, help="read-only msprof biu_perf.db SQLite file")
    parser.add_argument("--profile-dir", default=None, help="PROF_* capture directory for strict BIU alignment")
    parser.add_argument("--biu-timeline", default=None, help="msprof_*.json timeline paired with --biu-db")
    parser.add_argument("--npu-rep", default=None, help=".npu-rep archive or unpacked npu-compute directory")
    parser.add_argument(
        "--run-id",
        default=None,
        help="run ID to stamp on --collect npu-compute provenance or enforce on --npu-rep analysis (fails closed on mismatch)",
    )
    parser.add_argument(
        "--expected-sku",
        default=None,
        help="expected Ascend SKU to stamp on --collect or enforce on --npu-rep analysis (fails closed on mismatch)",
    )
    parser.add_argument(
        "--expected-artifact-sha256",
        default=None,
        help="expected 64-hex kernel artifact SHA-256 to stamp on --collect or enforce on --npu-rep analysis",
    )
    parser.add_argument(
        "--expected-binary-sha256",
        default=None,
        help="expected 64-hex binary SHA-256 to stamp on --collect or enforce on --npu-rep analysis",
    )
    parser.add_argument(
        "--provenance",
        default=None,
        help="explicit mindie-npu-compute-provenance/1 sidecar JSON for --npu-rep anti-stale verification",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="target binary path to hash into provenance sidecar during --collect npu-compute",
    )
    parser.add_argument("--ablation-json", default=None, help="5-PIPE ablation measurement JSON (preserves signed delta_drop)")
    parser.add_argument("--cycle-ring", default=None, help="24B cycle_timer.hpp or 32B MCR1 CycleRing artifact")
    parser.add_argument(
        "--cycle-format",
        choices=("auto", "mcr1_32b", "timer_24b"),
        default="auto",
        help="explicit CycleRing wire format (strictly separates 24B timer_24b from 32B mcr1_32b)",
    )
    parser.add_argument("--cycle-meta", default=None, help="mindie-cycle-timer-meta/1 sidecar JSON for 24B buffers")
    parser.add_argument(
        "--expected-lane",
        action="append",
        default=[],
        help="expected lane (GROUP:CORE for BIU, integer lane_id for CycleRing; repeatable)",
    )
    parser.add_argument("--window-ns", default=None, metavar="START:END", help="strict BIU alignment window in nanoseconds")
    parser.add_argument("--hwts-freq-mhz", type=float, default=None, help="HWTS clock frequency in MHz for strict BIU alignment")
    parser.add_argument("--device", type=int, default=None, help="target device ID for BIU timeline / PROF_* alignment")
    parser.add_argument("--overlap", action="store_true", help="mark overlapping tasks in window (fails strict attribution)")
    parser.add_argument(
        "--pmu-join-key",
        action="append",
        default=[],
        help="PMU correlation key(s) to audit (rejects globalTaskId-only joins)",
    )
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_BIU_ROWS, help="bounded BIU SQLite row cap")
    parser.add_argument(
        "--collect",
        choices=("npu-compute",),
        default=None,
        help="run isolated active hardware collection (mutually exclusive with read-only inputs)",
    )
    parser.add_argument(
        "--set",
        dest="metric_set",
        choices=VALID_NPU_COMPUTE_SETS,
        default=None,
        help="npu-compute metric set for --collect npu-compute",
    )
    parser.add_argument(
        "--section",
        action="append",
        choices=VALID_NPU_COMPUTE_SECTIONS,
        default=[],
        help="npu-compute metric section (repeatable; requires --collect npu-compute)",
    )
    parser.add_argument("--output-dir", default=None, help="directory for active --collect npu-compute artifacts")
    parser.add_argument("--lease-file", default=None, help="mindie-lease-receipt/1 JSON file for --collect")
    parser.add_argument("--lease-json", default=None, help="inline mindie-lease-receipt/1 JSON for --collect")
    parser.add_argument("--devices", default=None, help="device IDs checked against lease receipt for --collect")
    parser.add_argument("--allowed-phy-ids", default=None, help="allowed physical device IDs checked against lease receipt")
    parser.add_argument("--fence-token", default=None, help="lease fence token checked against lease receipt")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_COLLECT_TIMEOUT_S, help="operation deadline in seconds")
    parser.add_argument("--output", default=None, help="write full mindie-op-pipe-report/1 JSON here (atomic)")
    report_mode = parser.add_mutually_exclusive_group()
    report_mode.add_argument("--summary-only", action="store_true", help="emit bounded mindie-op-pipe-receipt/1 summary")
    report_mode.add_argument("--full-report", action="store_true", help="emit full report on local stdout")
    parser.add_argument("--json", action="store_true", help="emit structured JSON output")
    parser.add_argument("--schema", action="store_true", help="print the command schema as JSON and exit")
    add_analysis_target(parser)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="target workload command after '--' for --collect")
    return parser


def _collect_windows(args: argparse.Namespace):
    from ..analyze.segment import load_steps_file, parse_step_windows, parse_windows

    windows = []
    windows.extend(parse_step_windows(args.step_window, unit=args.unit))
    windows.extend(parse_windows(args.window, unit=args.unit))
    if args.steps_file:
        windows.extend(load_steps_file(args.steps_file, unit=args.unit))
    seen: set[int] = set()
    for window in windows:
        if window.step is None:
            continue
        if window.step in seen:
            raise ProfilerUsageError(f"step {window.step} supplied more than once across CLI/file")
        seen.add(window.step)
    return windows


def _scene(args: argparse.Namespace) -> dict:
    scene = {
        "mode": args.mode,
        "framework": args.framework,
        "phase": args.phase,
        "tp": args.tp,
        "dp": args.dp,
        "graph_mode": args.graph_mode,
        "clock_domain": args.clock_domain,
        "input_signature": args.input_signature,
    }
    return {key: value for key, value in scene.items() if value is not None}


def _analysis_scene(args: argparse.Namespace) -> dict:
    from ..analyze.scene_detector import capture_scene
    from ..sources.capture_bundle import read_capture_evidence

    scene = capture_scene(read_capture_evidence(args.root))
    if args.scene_file:
        scene.update(_json_file(args.scene_file))
    if args.hardware:
        scene.setdefault("device", args.hardware)
    scene.update(_scene(args))
    return scene


def _json_file(path: str | None) -> Mapping[str, Any] | None:
    if not path:
        return None
    target = Path(path)
    try:
        payload = load_json_input_file(target.absolute(), max_bytes=_MAX_JSON_INPUT_BYTES)
    except InputPayloadError as exc:
        raise ProfilerUsageError(f"{target}: invalid JSON input: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ProfilerUsageError(f"{target}: expected a JSON object")
    return payload


def _analyze_failed_hard(report: Mapping[str, Any]) -> bool:
    limitation_codes = {
        str(item.get("code") or "")
        for item in (report.get("limitations") or ())
        if isinstance(item, Mapping)
    }
    if limitation_codes & {"query_timeout", "csv_timeout", "empty_source"}:
        return True
    windows = report.get("window_accounting")
    return bool(
        isinstance(windows, list)
        and windows
        and all(
            int(row.get("event_count") or 0) == 0
            for row in windows
            if isinstance(row, Mapping)
        )
    )


def _return_budget(ceiling: int) -> int:
    raw = os.environ.get("MINDIE_PROFILER_MAX_RETURN_BYTES")
    if raw is None:
        return ceiling
    try:
        budget = min(ceiling, int(raw))
    except ValueError as exc:
        raise ProfilerUsageError("MINDIE_PROFILER_MAX_RETURN_BYTES must be a positive integer") from exc
    if budget <= 0:
        raise ProfilerUsageError("MINDIE_PROFILER_MAX_RETURN_BYTES must be a positive integer")
    return budget


def _run_analyze(
    argv: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
    command: str = "analyze",
) -> int:
    from ..analyze.analyze import analyze_profile
    from .workflow_analysis import (
        MAX_ANALYSIS_RETURN_BYTES,
        ROLLUP_PREVIEWS,
        bounded_analysis_json,
        summarize_profiler_report_to_rollup,
    )

    args = _analyze_parser(out_stream=stdout, err_stream=stderr, command=command).parse_args(argv)
    if command in {"analyze", "advisor"} and args.target != "local":
        raise ProfilerUsageError(f"Use mindie-agent profiler {command} to route to a data host")
    return_budget = MAX_ANALYSIS_RETURN_BYTES
    if not args.full_report:
        return_budget = _return_budget(return_budget)
    windows = _collect_windows(args)
    if args.capture_evidence:
        if windows or args.full_range or args.auto_step or args.decode_requests is not None:
            raise ProfilerUsageError("--capture-evidence supplies its own step windows")
        from ..capture.collector_evidence import verified_capture_windows

        windows = verified_capture_windows(
            _json_file(args.capture_evidence), args.root,
            _remaining_budget(deadline_monotonic, float(args.query_timeout_s)),
        )
    if args.graph_op_summary and not args.graph_task_time:
        raise ProfilerUsageError("--graph-op-summary requires --graph-task-time")
    graph = None
    if args.graph_task_time:
        from ..analyze.graph_execution import graph_execution_envelopes

        graph = graph_execution_envelopes(
            args.graph_task_time, operator_path=args.graph_op_summary, max_rows=args.max_rows,
            timeout_s=_remaining_budget(deadline_monotonic, float(args.csv_timeout_s)),
        )
    from ..sources.request_timings import timing_directory

    report = analyze_profile(
        args.root,
        ranks=args.rank,
        windows=windows,
        full_range=args.full_range,
        auto_step=args.auto_step,
        decode_requests=timing_directory(args.decode_requests, args.output),
        jobs=args.jobs,
        source=args.source,
        top_n=args.top,
        hash_sources=bool(args.hash),
        skip_db_pmu=args.skip_db_pmu,
        max_rows=args.max_rows,
        query_timeout_s=_remaining_budget(deadline_monotonic, float(args.query_timeout_s)),
        csv_timeout_s=_remaining_budget(deadline_monotonic, float(args.csv_timeout_s)),
        offline_export_timeout_s=_remaining_budget(deadline_monotonic, args.offline_export_timeout_s),
        group_by=args.group_by,
        request_wall_ms=args.request_wall_ms,
        aic_count=args.aic_count,
        deployment_image_id=args.deployment_image_id,
        sparse_geometry=_json_file(args.sparse_geometry),
        scene=_analysis_scene(args),
        modeling_sku=(args.hardware or None),
        structure=args.structure,
        sim_case=args.sim_case,
        structure_tokens=args.tokens,
        structure_sequences=args.sequences,
        structure_context=args.context,
        structure_bindings=args.bindings,
        structure_correlations=args.correlation,
        structure_module_traces=args.module_trace,
        mapping_limit=args.mapping_limit,
        max_mapping_events=args.max_mapping_events,
        output=args.output if graph is None and command != "advisor" else None,
    )
    if graph is not None:
        report["graph_execution"] = graph
    _check_deadline(deadline_monotonic)
    dfx_trace = _dfx()
    if dfx_trace.is_active():
        dfx_trace.record_integrity(
            kernels_parsed=sum(row["event_count"] for row in report["window_accounting"]),
        )
        for reason in report.get("degradation_reasons", ()):
            dfx_trace.record_degraded(reason["code"], reason["detail"])
    exit_code = 1 if _analyze_failed_hard(report) else 0
    if command == "advisor":
        from .advisor import emit_advice

        emit_advice(report, args.output, stdout=stdout)
        return exit_code
    if args.full_report and not args.output:
        emit_report(report, None, stdout=stdout)
        return exit_code
    if args.output and graph is not None:
        from ..analyze.report import write_report

        write_report(report, args.output)
    target = sys.stdout if stdout is None else stdout
    profile_sha256 = None
    if args.hash and args.output:
        from mindie_agent.core.io import sha256_file

        profile_sha256 = sha256_file(Path(args.output).expanduser())
    if args.rollup or not args.output:
        rollup = summarize_profiler_report_to_rollup(
            report, trace_dir=args.root, host="local", location="local", top_n=args.top,
        )
        rollup["ok"] = exit_code == 0
        if profile_sha256:
            rollup["profile_sha256"] = profile_sha256
        target.write(bounded_analysis_json(
            rollup, return_budget, preview_fields=ROLLUP_PREVIEWS,
        ))
        target.flush()
        return exit_code
    _emit_analyze_receipt(report, args.output, args.top, return_budget, target, profile_sha256)
    return exit_code


def _emit_analyze_receipt(
    report: Mapping[str, Any], output: str, top_n: int, return_budget: int, target: Any,
    profile_sha256: str | None,
) -> None:
    from dataclasses import asdict

    from mindie_agent.contracts.trace_structure import ProfileWindow

    from .workflow_analysis import (
        bounded_analysis_json,
        hotspot_preview,
        primary_forward_preview,
        simulation_lineage,
    )

    summary = {
        "output": output,
        "schema_version": report["schema_version"],
        "ranks": list(report["step_accounting"]["rank_scope"]),
        "steady_steps": list(report["step_accounting"]["steady_steps"]),
        "window": asdict(ProfileWindow.from_summary(report)),
        "components": list(report["components"]),
        "primary_forward_preview": primary_forward_preview(report),
        "query_elapsed_ms": report["source_identity"]["query_elapsed_ms"],
        "hotspot_grouping": report.get("hotspot_grouping"),
        "hotspot_count": len(report["top_hotspot_kernels"]),
        "degraded": bool(report.get("degraded", False)),
        "limitations_count": len(report["limitations"]),
        "aggregate_only": bool(report.get("aggregate_only")),
        "top_kernels": hotspot_preview(report, top_n),
        **simulation_lineage(report),
    }
    if report.get("unsliceable_reason"):
        summary["unsliceable_reason"] = report["unsliceable_reason"]
    if any(item.get("code") == "db_pmu_skipped" for item in report["limitations"]):
        summary["db_pmu_skipped"] = True
    if profile_sha256:
        summary["profile_sha256"] = profile_sha256
    if "decode" in report:
        summary["decode"] = report["decode"]
    if "structure_mapping" in report:
        mapping = report["structure_mapping"]
        summary["structure_mapping"] = {
            key: mapping[key] for key in ("graph_id", "status", "event_window_count", "status_counts")
        }
    for key in ("sim_cohort_comparison", "sim_graph_summary_comparison"):
        if key in report:
            summary[key] = {"status": report[key].get("status")}
    target.write(bounded_analysis_json(
        summary, return_budget,
        preview_fields=(("primary_forward_preview", "top_kernels") if "decode" in report
                        else ("top_kernels", "primary_forward_preview")) + ("ranks", "steady_steps", "components"),
    ))
    target.flush()


def _oversized_inventory(report: Mapping[str, Any], budget: int) -> bool:
    # Stop at the wire limit even for a long trace with continuously changing batches.
    for piece in json.JSONEncoder(ensure_ascii=False, indent=2).iterencode(report):
        budget -= len(piece.encode("utf-8"))
        if budget <= 0:
            return True
    return False


def _run_inventory(
    argv: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
) -> int:
    from ..analyze.inventory import DEFAULT_INVENTORY_TIMEOUT_S, INVENTORY_SCHEMA, inventory_profile

    parser = _inventory_parser(out_stream=stdout, err_stream=stderr)
    if list(argv) == ["--schema"]:
        return _print_schema(parser, stdout)
    args = parser.parse_args(argv)
    if args.target != "local":
        raise ProfilerUsageError("Use mindie-agent profiler inventory to route to a data host")
    if args.request_kind is not None:
        from ..sources.request_timings import client_log_path, summarize_client_waves
        from .workflow_analysis import bounded_analysis_json

        if (args.phases or args.verify_bundles or args.write_index is not None or args.rank
                or args.decode_requests is not None or args.max_rows is not None or args.require_pipe_utilization
                or args.require_aicore_freq or args.no_require_precheck):
            raise ProfilerUsageError("--request-kind reads a client JSONL file separately from ranks and bundles")
        path = client_log_path(args.root)
        if args.output and Path(args.output).expanduser().resolve() == path.resolve():
            raise ProfilerUsageError("Use an --output distinct from the request JSONL file")
        summary = summarize_client_waves(path, args.request_kind)
        summary["schema_version"] = INVENTORY_SCHEMA
        _check_deadline(deadline_monotonic)
        if args.output:
            write_json_report(summary, args.output)
            summary["output"] = args.output
        text = bounded_analysis_json(summary, _return_budget(SPILL_THRESHOLD_BYTES), preview_fields=("waves",))
        if args.json:
            return _emit_readonly_result(summary, stdout)
        (stdout if stdout is not None else sys.stdout).write(text)
        return int(ExitCode.OK)
    if args.phases and (args.verify_bundles or args.write_index is not None):
        raise ProfilerUsageError("--phases reads existing DBs only. Run bundle verification separately.")
    if not args.phases and (args.rank or args.decode_requests is not None or args.max_rows is not None):
        raise ProfilerUsageError("inventory --rank, --decode-requests and --max-rows require --phases")
    if args.verify_bundles or args.write_index is not None:
        from ..capture.bundle_verify import verify_bundles_root, write_harvest_index

        verified = verify_bundles_root(
            args.root,
            require_precheck=not bool(args.no_require_precheck),
            require_pipe_utilization=bool(args.require_pipe_utilization),
            require_aicore_freq=bool(args.require_aicore_freq),
            max_dirs=args.max_dirs,
        )
        _check_deadline(deadline_monotonic)
        payload = verified.to_dict()
        if args.write_index is not None:
            index_path = (
                Path(args.root).resolve() / "HARVEST_INDEX.json"
                if args.write_index == ""
                else Path(args.write_index)
            )
            write_harvest_index(verified, index_path)
            payload["index_path"] = str(index_path)
        summary = {
            "output": args.output,
            "schema_version": verified.schema_version,
            "total_bundles": verified.total_bundles,
            "verified_count": verified.verified_count,
            "rejected_count": verified.rejected_count,
            "index_path": payload.get("index_path"),
        }
        if args.output:
            if args.json:
                write_json_report(payload, args.output)
                _emit_readonly_result(summary, stdout)
            else:
                emit_report(payload, args.output, summary=summary, stdout=stdout)
        elif args.json:
            _emit_readonly_result(payload, stdout)
        else:
            emit_report(payload, None, stdout=stdout)
        return 0 if verified.total_bundles > 0 and verified.rejected_count == 0 else 1
    if args.phases:
        from ..analyze.phases import DEFAULT_PHASE_TIMEOUT_S, inventory_phases
        from ..sources.request_timings import timing_directory

        limit = DEFAULT_PHASE_TIMEOUT_S if args.timeout_s is None else args.timeout_s
        timeout_s = _remaining_budget(deadline_monotonic, limit)
        report = inventory_phases(
            args.root, ranks=args.rank, max_dirs=args.max_dirs,
            decode_requests=timing_directory(args.decode_requests, args.output),
            timeout_s=timeout_s, jobs=args.jobs, **({"max_rows": args.max_rows} if args.max_rows is not None else {}),
        )
    else:
        limit = DEFAULT_INVENTORY_TIMEOUT_S if args.timeout_s is None else args.timeout_s
        timeout_s = _remaining_budget(deadline_monotonic, limit)
        report = inventory_profile(args.root, max_dirs=args.max_dirs, timeout_s=timeout_s, jobs=args.jobs)
    _check_deadline(deadline_monotonic)
    summary = {
        "output": args.output,
        "schema_version": report["schema_version"],
        "rank_count": report["rank_count"],
        "limitations_count": len(report["limitations"]),
        "aggregate_only": bool(report.get("aggregate_only")),
    }
    if args.phases and (args.output or "MINDIE_PROFILER_MAX_RETURN_BYTES" in os.environ):
        from ..analyze.phases import phase_preview
        from .workflow_analysis import bounded_analysis_json

        budget = _return_budget(SPILL_THRESHOLD_BYTES)
        if args.output or _oversized_inventory(report, budget):
            summary.update(phase_preview(report))
            if not args.output:
                summary["hint"] = "Use --output on the data host for all intervals, or select a single --rank."
            text = bounded_analysis_json(
                summary, budget, preview_fields=("phase_preview", "top_variants", "repeated_sequences"),
            )
            if args.output:
                write_json_report(report, args.output)
            if args.json:
                return _emit_readonly_result(summary, stdout)
            (stdout if stdout is not None else sys.stdout).write(text)
            return int(ExitCode.OK)
    if args.output:
        if args.json:
            write_json_report(report, args.output)
            return _emit_readonly_result(summary, stdout)
        return emit_report(report, args.output, summary=summary, stdout=stdout)
    if args.json:
        return _emit_readonly_result(report, stdout)
    return emit_report(report, None, stdout=stdout)


def _run_correlate(
    argv: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
) -> int:
    from ..analyze.correlate import correlate_profile
    from ..analyze.segment import load_steps_file, parse_step_windows, parse_windows

    args = _correlate_parser(out_stream=stdout, err_stream=stderr).parse_args(argv)
    if args.target != "local":
        raise ProfilerUsageError("Use mindie-agent profiler correlate to route to a data host")
    windows = []
    if args.step_window:
        windows.extend(parse_step_windows(args.step_window, unit=args.unit))
    if args.window:
        windows.extend(parse_windows([args.window], unit=args.unit))
    if args.steps_file:
        windows.extend(load_steps_file(args.steps_file, unit=args.unit))
    if len(windows) > 1:
        raise ProfilerUsageError("correlate accepts one explicit window")
    timeout_s = _remaining_budget(deadline_monotonic, float(args.timeout_s))
    report = correlate_profile(
        args.root,
        window=windows[0] if windows else None,
        full_range=args.full_range,
        auto_step=bool(args.auto_step),
        ranks=args.rank,
        kernel_name=args.kernel_name,
        min_gap_ms=args.min_gap_ms,
        max_rows=args.max_rows,
        timeout_s=timeout_s,
        call_limit=args.limit,
    )
    _check_deadline(deadline_monotonic)
    summary = {
        "output": args.output,
        "schema_version": report["schema_version"],
        "rank_id": report["rank_id"],
        "selected_task_count": report["host"]["selected_task_count"],
        "matched_task_count": report["host"]["matched_task_count"],
        "unmatched_ratio": report["host"]["unmatched_ratio"],
        "ambiguous_global_task_ids": report["aclgraph"]["ambiguous_count"],
    }
    if args.output:
        return emit_report(report, args.output, summary=summary, stdout=stdout)
    return emit_report(report, None, stdout=stdout)


def _resolve_sql_db(raw_path: str) -> str:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_dir():
        return raw_path
    from ..analyze.segment import discover_rank_sources

    sources = [item for item in discover_rank_sources(candidate, source="db") if item.db_path]
    if not sources:
        raise ProfilerUsageError(f"no profiler .db found under {candidate}")
    if len(sources) > 1:
        ranks = ", ".join(item.rank_id for item in sources)
        raise ProfilerUsageError(
            f"multiple profiler .db files found under {candidate} ({ranks}); pass --db <file.db> explicitly"
        )
    return str(sources[0].db_path)


def _run_sql(
    argv: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
) -> int:
    from ..sources.sql import run_sql

    args = _sql_parser(out_stream=stdout, err_stream=stderr).parse_args(argv)
    if args.target != "local":
        raise ProfilerUsageError("Use mindie-agent profiler sql to route to a data host")
    query = args.query
    if args.query_file:
        try:
            query = Path(args.query_file).read_text(encoding="utf-8-sig")
        except TimeoutError:
            raise
        except OSError as exc:
            raise ProfilerUsageError(f"cannot read query file: {exc}") from exc
    timeout_s = _remaining_budget(deadline_monotonic, float(args.timeout_s))
    result = run_sql(
        _resolve_sql_db(args.db),
        str(query),
        limit=args.limit,
        timeout_s=timeout_s,
        resolve_strings=bool(args.resolve_strings),
    )
    _check_deadline(deadline_monotonic)
    summary = {
        "output": args.output,
        "row_count": result["row_count"],
        "row_limit": result["row_limit"],
        "elapsed_ms": result["elapsed_ms"],
    }
    if args.output:
        return emit_report(result, args.output, summary=summary, stdout=stdout)
    return emit_report(result, None, stdout=stdout)


def _op_pipe_exit_code(verdict: str) -> int:
    if verdict == "pass":
        return int(ExitCode.OK)
    if verdict == "attribution_unknown":
        return int(ExitCode.DOMAIN_GATE_3)
    if verdict == "tool_unavailable":
        return int(ExitCode.PRECONDITION_DENIED)
    return int(ExitCode.RUNTIME_ERROR)


def _run_op_pipe(
    argv: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
) -> int:
    from mindie_agent.core.cli_validators import validate_profiler_op_pipe_args

    from ..op_pipe import analyze_op_pipe, build_op_pipe_receipt
    from ..sources._host_exec import which_native
    from .workflow_analysis import MAX_ANALYSIS_RETURN_BYTES

    parser = _op_pipe_parser(out_stream=stdout, err_stream=stderr)
    args = parser.parse_args(argv)
    try:
        need_local_collect_lease = bool(
            args.collect == "npu-compute" and which_native("npu-compute") is not None
        )
        validate_profiler_op_pipe_args(args, require_collect_lease=need_local_collect_lease)
    except ValueError as exc:
        raise ProfilerUsageError(str(exc)) from exc
    if args.target != "local":
        raise ProfilerUsageError("Use mindie-agent profiler op-pipe to route to a data host")
    timeout_s = _remaining_budget(deadline_monotonic, float(args.timeout_s))
    report = analyze_op_pipe(
        biu_db=args.biu_db,
        profile_dir=args.profile_dir,
        biu_timeline=args.biu_timeline,
        npu_rep=args.npu_rep,
        ablation_json=args.ablation_json,
        cycle_ring=args.cycle_ring,
        cycle_format=args.cycle_format,
        cycle_meta=args.cycle_meta,
        expected_lanes=tuple(args.expected_lane),
        window_ns=args.window_ns,
        hwts_freq_mhz=args.hwts_freq_mhz,
        device=0 if args.device is None else int(args.device),
        overlap=bool(args.overlap),
        max_rows=int(args.max_rows),
        timeout_s=timeout_s,
        pmu_join_keys=tuple(args.pmu_join_key) if args.pmu_join_key else None,
        collect=args.collect,
        metric_set=args.metric_set,
        sections=tuple(args.section),
        command=tuple(args.command),
        output_dir=args.output_dir,
        lease_file=args.lease_file,
        lease_json=args.lease_json,
        allowed_phy_ids=args.allowed_phy_ids,
        fence_token=args.fence_token,
        devices=args.devices,
        run_id=args.run_id,
        expected_sku=args.expected_sku,
        expected_artifact_sha256=args.expected_artifact_sha256,
        expected_binary_sha256=args.expected_binary_sha256,
        provenance_path=args.provenance,
        binary_path=args.binary,
    )
    _check_deadline(deadline_monotonic)
    exit_code = _op_pipe_exit_code(str(report.get("verdict") or "fail"))
    emit_bounded = bool(args.output or args.summary_only or "MINDIE_PROFILER_MAX_RETURN_BYTES" in os.environ)
    if args.output:
        write_json_report(report, args.output)
    if emit_bounded and not (args.full_report and not args.output and "MINDIE_PROFILER_MAX_RETURN_BYTES" not in os.environ):
        receipt = build_op_pipe_receipt(report, output=args.output, output_dir=args.output_dir)
        budget = _return_budget(MAX_ANALYSIS_RETURN_BYTES)
        encoded = (json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        if len(encoded) > budget:
            raise ProfilerQueryError(
                f"op-pipe receipt ({len(encoded)} bytes) exceeds return budget ({budget} bytes); write full output with --output"
            )
        target = sys.stdout if stdout is None else stdout
        target.write(encoded.decode("utf-8"))
        target.flush()
        return exit_code
    emit_report(report, None, stdout=stdout)
    return exit_code


def _root_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog="mindie profiler",
        description="Ascend profiler accounting. Option-first invocation runs analyze.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        out_stream=out_stream,
        err_stream=err_stream,
    )
    parser.add_argument("-V", "--version", action="store_true", help="print version and exit")
    parser.usage = "mindie profiler <command> [options]"
    parser.add_argument("--schema", action="store_true", help="print the command schema as JSON and exit")
    primary = parser.add_argument_group("Primary commands")
    advanced = parser.add_argument_group("Advanced/Debug commands")
    primary.description = "  ".join(_PRIMARY_COMMANDS)
    advanced.description = "  ".join(name for name in SUBCOMMANDS if name not in _PRIMARY_COMMANDS)
    parser.epilog = "Use '<command> --help' for command options."
    return parser


class _RouteParser(_StreamArgumentParser):
    def error(self, message: str) -> None:
        raise ProfilerUsageError(message)


def _build_shim_parser(**streams: Any) -> argparse.ArgumentParser:
    parser = _StreamArgumentParser(
        prog="mindie profiler build-shim",
        description="Check packaged capture shim sources and the installed CANN ABI offline.",
        allow_abbrev=False,
        **streams,
    )
    parser.add_argument("--check", action="store_true", required=True, help="run the read-only shim check")
    parser.add_argument("--gear", choices=("fast", "deep"), default="fast")
    parser.add_argument("--cann-root", help="explicit CANN toolkit root for the ABI probe")
    parser.add_argument("--json", action="store_true", help="emit the check receipt as JSON")
    parser.add_argument("--schema", action="store_true", help="print the command schema as JSON and exit")
    return parser


def _fabric_placement_parser() -> argparse.ArgumentParser:
    parser = _RouteParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--target", default="auto")
    parser.add_argument("--outer-timeout-s", type=float)
    return parser


def _fabric_probe_parser(*, out_stream: Any = None, err_stream: Any = None) -> argparse.ArgumentParser:
    from ..bench.fabric_probe import build_fabric_probe_parser

    return _RouteParser(
        prog="mindie profiler fabric-probe",
        description="Plan or measure multi-tier Ascend fabric performance.",
        parents=[build_fabric_probe_parser(), _fabric_placement_parser()],
        add_help=False, allow_abbrev=False, out_stream=out_stream, err_stream=err_stream,
    )


def _dispatch_command(
    command: str,
    rest: Sequence[str],
    *,
    stdout: Any = None,
    stderr: Any = None,
    deadline_monotonic: float | None = None,
) -> int:
    use_explicit = stdout is not None or stderr is not None or deadline_monotonic is not None
    if command == "version":
        from .advisor import version_main

        return version_main(rest, stdout=stdout, stderr=stderr)
    if command == "doctor":
        from .advisor import doctor_main

        return doctor_main(rest, stdout=stdout, stderr=stderr)
    if command == "comm":
        from .comm import main as comm_main

        return comm_main([token for token in rest if token != "--json"])
    if command == "capture":
        from .capture import main as capture_main

        return capture_main(rest)
    if command == "build-shim":
        from ..capture.cann_abi import check_capture_shim

        args = _build_shim_parser(out_stream=stdout, err_stream=stderr).parse_args(rest)
        result = check_capture_shim(args.cann_root, gear=args.gear)
        emit_report(result, None, stdout=stdout)
        return 0 if result["ok"] else 1
    if command in _INSPECT_COMMANDS:
        from ..abi.op_api_registry import main as inspect_main

        return inspect_main(rest)
    if command == "aclgraph":
        from .aclgraph import main as aclgraph_main

        return aclgraph_main(rest)
    if command == "fabric-probe":
        return run_cli([command, *rest], stdout=stdout, stderr=stderr)
    if command == "bench":
        from ..bench import main as bench_main
        from ..bench import usage as bench_usage

        if rest[:1] == ["acceptance"]:
            from ..compare.compare_acceptance import main as acceptance_main

            return acceptance_main(rest[1:])
        if not rest or rest[0] in {"-h", "--help"}:
            print(bench_usage(), "  acceptance compare matched exported evidence", sep="\n", file=stdout)
            return 0 if rest else 2
        return bench_main(rest)
    if command == "export-raw":
        from ..capture.offline_export import export_raw_trace_dirs

        args = _export_raw_parser(out_stream=stdout, err_stream=stderr).parse_args(rest)
        if args.target != "local":
            raise ProfilerUsageError("Use mindie-agent profiler export-raw to route to a data host")
        result = export_raw_trace_dirs(
            args.root, timeout_s=_remaining_budget(deadline_monotonic, args.timeout_s),
            max_process_number=args.max_process_number, db_only=args.db_only, cpu_only=args.cpu_only,
        )
        return emit_report(result, None, stdout=stdout)
    if command == "export-sim-case":
        from ..sim_export.sim_bridge import main as export_sim_case_main

        return export_sim_case_main(rest)
    if command == "kernels":
        from .kernels import main as kernels_main

        return kernels_main(rest)
    if command == "compare":
        from .compare import main as compare_main

        return compare_main(rest)
    if command == "reconcile":
        return _run_reconciliation(rest, stdout=stdout, stderr=stderr)
    if command == "inventory":
        return (
            _run_inventory(rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic)
            if use_explicit
            else _run_inventory(rest)
        )
    if command == "correlate":
        return (
            _run_correlate(rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic)
            if use_explicit
            else _run_correlate(rest)
        )
    if command == "sql":
        return (
            _run_sql(rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic)
            if use_explicit
            else _run_sql(rest)
        )
    if command == "op-pipe":
        return (
            _run_op_pipe(rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic)
            if use_explicit
            else _run_op_pipe(rest)
        )
    if command in {"profile", "advisor"}:
        return _run_analyze(
            rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic, command=command,
        )
    return (
        _run_analyze(rest, stdout=stdout, stderr=stderr, deadline_monotonic=deadline_monotonic)
        if use_explicit
        else _run_analyze(rest)
    )


def _print_schema(parser: argparse.ArgumentParser, stdout: Any, *, commands: Sequence[str] = ()) -> int:
    write_parser_schema(
        parser, stdout=stdout, overrides={"subcommands": list(commands)} if commands else None,
    )
    return 0


def _schema_request(argv: Sequence[str], stdout: Any, stderr: Any) -> int | None:
    head = list(argv[:argv.index("--")]) if "--" in argv else list(argv)
    if "--schema" not in head:
        return None
    args = [token for token in head if token not in {"--schema", "--json"}]
    if not args or args[0] in {"-h", "--help", "-V", "--version"}:
        return _print_schema(_root_parser(out_stream=stdout, err_stream=stderr), stdout, commands=SUBCOMMANDS)
    command, *rest = args
    if command.startswith("-"):
        command = "analyze"
    if command in {"analyze", "profile", "advisor"}:
        return _print_schema(_analyze_parser(out_stream=stdout, err_stream=stderr, command=command), stdout)
    if command not in SUBCOMMANDS:
        print(_unknown_command_message(command), file=stderr or sys.stderr)
        return 2
    builders = {
        "inventory": _inventory_parser, "correlate": _correlate_parser,
        "sql": _sql_parser, "fabric-probe": _fabric_probe_parser,
        "export-raw": _export_raw_parser, "build-shim": _build_shim_parser,
        "op-pipe": _op_pipe_parser,
    }
    if command in builders:
        return _print_schema(builders[command](out_stream=stdout, err_stream=stderr), stdout)
    try:
        parser, commands = _subcommand_schema_parser(command, rest)
    except (argparse.ArgumentError, ProfilerUsageError) as exc:
        return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"),
                                 as_json="--json" in head, stdout=stdout, stderr=stderr)
    return _print_schema(parser, stdout, commands=commands)


def _subcommand_schema_parser(
    command: str, rest: Sequence[str],
) -> tuple[argparse.ArgumentParser, Sequence[str]]:
    from importlib import import_module

    if command == "aclgraph":
        from .aclgraph import _schema_parser

        return _checked_group_schema(command, rest, *_schema_parser(rest))

    if command == "capture":
        return _capture_schema(rest)

    if command == "op-pipe":
        return _op_pipe_parser(), ()

    parsers = {
        "comm": (".comm", "_parser"),
        "compare": (".compare", "_parser"), "kernels": (".kernels", "_parser"),
        "export-sim-case": ("..sim_export.sim_bridge", "_parser"),
        "reconcile": (".reconcile", "build_reconcile_parser"),
    }
    parser = (getattr(import_module(parsers[command][0], __package__), parsers[command][1])()
              if command in parsers else argparse.ArgumentParser(prog=f"mindie profiler {command}"))
    from mindie_agent.core.cli_kit import resolve_subparser

    if command == "bench":
        from ..bench import SUBCOMMANDS as bench_commands

        bench_commands = (*bench_commands, "acceptance")
        if rest and rest[0] in bench_commands:
            subcommand = rest[0]
            bench_parsers = {
                "abi": ("..bench.abi", "_abi_parser"),
                "run-plan": ("..bench.campaign_runner", "_run_plan_parser"),
                "sku": ("..bench.campaign_runner", "_sku_alias_parser"),
                "suite": ("..bench", "_suite_parser"),
                "subgraph": ("..bench.campaign_runner", "_subgraph_parser"),
                "acceptance": ("..compare.compare_acceptance", "_parser"),
            }
            module, factory = bench_parsers[subcommand]
            parser = getattr(import_module(module, __package__), factory)()
            parser.prog = f"mindie profiler bench {subcommand}"
            return parser, ()
        return _checked_group_schema(command, rest, parser, bench_commands)
    if command in {"version", "doctor"}:
        parser.add_argument("--json", action="store_true")
    if command in _INSPECT_COMMANDS:
        from ..abi.op_api_registry import _parser as inspect_parser

        parser = inspect_parser(parser)
    return resolve_subparser(parser, rest, strict=True), ()


def _checked_group_schema(
    command: str, rest: Sequence[str], parser: argparse.ArgumentParser, choices: Sequence[str],
) -> tuple[argparse.ArgumentParser, Sequence[str]]:
    if choices and rest and not rest[0].startswith("-") and rest[0] not in choices:
        raise ProfilerUsageError(f"Unknown profiler {command} command {rest[0]!r}; choose from {', '.join(choices)}")
    return parser, choices


def _capture_schema(rest: Sequence[str]) -> tuple[argparse.ArgumentParser, Sequence[str]]:
    from .capture import (
        _build_http_capture_parser,
        build_capture_parser,
        build_capture_summary_parser,
        build_http_reconcile_parser,
    )

    match list(rest[:2]):
        case ["http", "reconcile"]:
            return build_http_reconcile_parser(), ()
        case ["http", *_]:
            parser = _build_http_capture_parser()
            actions = parser._get_positional_actions()[0].choices
            _checked_group_schema("capture http", rest[1:], parser, actions)
            return parser, ("reconcile",)
        case ["summarize", *_]:
            return build_capture_summary_parser(), ()
        case _:
            return _checked_group_schema("capture", rest, build_capture_parser(), ("http", "summarize"))



def _emit_readonly_result(
    payload: Mapping[str, Any], stdout: Any, *, spill_threshold_bytes: int = SPILL_THRESHOLD_BYTES,
) -> int:
    from mindie_agent.core.cli_kit import emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import OutcomeState, SubmissionState
    from mindie_agent.core.result import ToolResult

    return emit_tool_result(ToolResult(
        outcome=OutcomeState.SUCCEEDED, op_id=generate_op_id(), payload=payload,
        submission=SubmissionState.NOT_SENT, reportable=False,
    ), as_json=True, stdout=stdout, spill_threshold_bytes=spill_threshold_bytes)


def _run_reconciliation(
    rest: Sequence[str], *, stdout: Any, stderr: Any,
    guard_write: Callable[[str], Path] | None = None,
) -> int:
    from .reconcile import build_reconcile_parser, run_reconcile

    as_json, _ = scan_cli_modes(rest, honor_env=False)
    try:
        args = build_reconcile_parser(stdout=stdout, stderr=stderr).parse_args(rest)
        if args.output and guard_write is not None:
            guard_write(args.output)
        result = run_reconcile(args)
        if args.json:
            if args.output:
                write_json_report(result, args.output)
                result = {"output": args.output}
            return _emit_readonly_result(result, stdout)
        return emit_report(result, args.output, stdout=stdout)
    except (ProfilerUsageError, ValueError, FileNotFoundError) as exc:
        error = InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS")
        return emit_error_result(error, as_json=as_json, stdout=stdout, stderr=stderr, read_only=True)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=stdout, stderr=stderr, read_only=True)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(ExitCode.RUNTIME_ERROR)


def _run_inspect_json(command: str, rest: Sequence[str], *, stdout: Any, stderr: Any) -> int:
    from ..abi.op_api_registry import main as inspect_main

    parser = _RouteParser(prog=f"mindie profiler {command}", out_stream=stdout, err_stream=stderr)
    try:
        return inspect_main(rest, parser=parser, emit=lambda payload: _emit_readonly_result(payload, stdout))
    except ProfilerUsageError as exc:
        message = str(exc)
    except SystemExit as exc:
        if exc.code == ExitCode.OK:
            return int(ExitCode.OK)
        if exc.code != ExitCode.USAGE_ERROR:
            raise
        message = f"Invalid arguments for '{parser.prog}'."
    return emit_error_result(
        InputPayloadError(message, error_code="INVALID_ARGUMENTS", remediation=f"Run '{parser.prog} --help'."),
        as_json=True, stdout=stdout, stderr=stderr,
    )


def _version_or_doctor_route(command: str, rest: Sequence[str], *, as_json: bool, stdout: Any, stderr: Any) -> int:
    parser = _RouteParser(prog=f"mindie profiler {command}", out_stream=stdout, err_stream=stderr)
    parser.parse_args(rest)
    from .advisor import doctor_main, doctor_report, version_main, version_report

    if as_json:
        return _emit_readonly_result(version_report() if command == "version" else doctor_report(), stdout)
    handler = version_main if command == "version" else doctor_main
    return handler(rest, stdout=stdout, stderr=stderr)


def _emit_fabric_dry_run(args: argparse.Namespace, stdout: Any) -> int:
    from contextlib import redirect_stdout
    from io import StringIO

    from mindie_agent.core.outcome import MindieCoreError, normalize_exit_code

    from ..bench.fabric_probe import _execute_fabric_probe_cli
    from ..sources.assets import guard_packaged_resource_write

    for path in (args.output, args.plan, args.campaign_dir, args.emit_bench_plan, args.script, args.output_dir):
        if path:
            guard_packaged_resource_write(path)
    args.lease_file = args.lease_json = args.fence_token = None
    with redirect_stdout(StringIO()) as captured:
        rc = _execute_fabric_probe_cli(args)
    if rc:
        error = MindieCoreError("Fabric probe dry run failed.", error_code="FABRIC_PROBE_FAILED",
                                exit_code=ExitCode(normalize_exit_code(rc)))
        return emit_error_result(error, as_json=True, stdout=stdout)
    if args.output:
        from mindie_agent.core.io import read_text_utf8

        raw_plan = read_text_utf8(args.output)
    else:
        raw_plan = captured.getvalue()
    plan = json.loads(raw_plan)
    return _emit_readonly_result({**plan, "lease_check_skipped": True}, stdout, spill_threshold_bytes=sys.maxsize)


def _fabric_route(
    args: argparse.Namespace, rest: Sequence[str], *, as_json: bool, stdout: Any,
    guard_write: Callable[[str], Path] | None, run_remote: Callable[..., int] | None,
) -> int:

    from ..bench.fabric_probe import main as fabric_main

    if guard_write is not None:
        for path in (args.output, args.plan, args.campaign_dir, args.emit_bench_plan, args.script, args.output_dir):
            if path:
                guard_write(path)
    if as_json and args.dry_run:
        return _emit_fabric_dry_run(args, stdout)
    _, forwarded = _fabric_placement_parser().parse_known_args(rest)
    if args.dry_run:
        host = None
    else:
        from mindie_agent.core.task_target import resolve_task_target

        host = resolve_task_target(args.target)
    if host and host not in {"local", "auto"}:
        if run_remote is None:
            raise ProfilerUsageError("Use `mindie profiler fabric-probe` to route to a named target")
        return run_remote(tuple(forwarded), host, args.outer_timeout_s, as_json=as_json, stdout=stdout)
    if stdout is None:
        return fabric_main(forwarded)
    from contextlib import redirect_stdout

    with redirect_stdout(stdout):
        return fabric_main(forwarded)


def _run_public_route(
    command: str, rest: Sequence[str], *, as_json: bool, stdout: Any, stderr: Any,
    guard_write: Callable[[str], Path] | None, run_remote: Callable[..., int] | None,
) -> int:
    if command in {"version", "doctor"}:
        return _version_or_doctor_route(command, rest, as_json=as_json, stdout=stdout, stderr=stderr)
    parser = _fabric_probe_parser(out_stream=stdout, err_stream=stderr)
    args = parser.parse_args(rest)
    return _fabric_route(args, rest, as_json=as_json, stdout=stdout, guard_write=guard_write, run_remote=run_remote)


def _route_profile_data(
    command: str, rest: Sequence[str], *, as_json: bool, stdout: Any, stderr: Any,
    run_analysis: Callable[..., int] | None,
) -> int | None:
    rest_list = list(rest)
    sep_idx = rest_list.index("--") if "--" in rest_list else len(rest_list)
    rest_head = rest_list[:sep_idx]
    rest_tail = rest_list[sep_idx:]

    placement = _StreamArgumentParser(add_help=False, allow_abbrev=False, out_stream=stdout, err_stream=stderr)
    add_analysis_target(placement)
    placement.set_defaults(target=None)
    target, forwarded_head = placement.parse_known_args(rest_head)
    forwarded = [*forwarded_head, *rest_tail]
    from mindie_agent.core.task_target import resolve_task_target

    host = resolve_task_target(target.target)
    if host is None or host == "local":
        return None
    if not host.strip():
        raise ProfilerUsageError("Provide a nonempty data host")
    if run_analysis is None:
        raise ProfilerUsageError("Use mindie-agent profiler to dispatch analysis to the task host")
    if command in {"analyze", "advisor"}:
        parser = _analyze_parser(command=command, out_stream=stdout, err_stream=stderr)
    elif command == "inventory":
        parser = _inventory_parser(out_stream=stdout, err_stream=stderr)
    elif command == "export-raw":
        parser = _export_raw_parser(out_stream=stdout, err_stream=stderr)
    elif command == "correlate":
        parser = _correlate_parser(out_stream=stdout, err_stream=stderr)
    elif command == "sql":
        parser = _sql_parser(out_stream=stdout, err_stream=stderr)
    elif command == "op-pipe":
        parser = _op_pipe_parser(out_stream=stdout, err_stream=stderr)
    else:
        parser, _ = _subcommand_schema_parser(command, forwarded)
    options = parser.parse_args(forwarded)
    if command == "op-pipe":
        from mindie_agent.core.cli_validators import validate_profiler_op_pipe_args

        try:
            validate_profiler_op_pipe_args(options)
        except ValueError as exc:
            raise ProfilerUsageError(str(exc)) from exc
        if options.full_report:
            raise ProfilerUsageError("Remote op-pipe returns a bounded summary. Use --output on the data host.")
        if options.collect is not None:
            if options.lease_file is None and options.lease_json is None:
                raise ProfilerUsageError(
                    "Remote op-pipe --collect requires --lease-file or --lease-json on the leased target host"
                )
            if options.output_dir is None and options.output is None:
                raise ProfilerUsageError(
                    "Remote op-pipe --collect requires an absolute --output-dir or --output path on the target host"
                )
    if command in {"analyze", "advisor"} and options.full_report:
        raise ProfilerUsageError("Remote analysis returns a summary. Use --output on the data host.")
    if command in _REMOTE_REPORTS and not options.output:
        raise ProfilerUsageError(f"Remote {command} requires --output on the data host")
    if command == "inventory" and (options.verify_bundles or options.write_index is not None):
        raise ProfilerUsageError("Run bundle verification and indexing on the data host")
    return run_analysis((command, *forwarded), host, options, as_json=as_json, stdout=stdout)


def run_cli(
    argv: Sequence[str], *, stdout: Any = None, stderr: Any = None,
    guard_write: Callable[[str], Path] | None = None, run_remote: Callable[..., int] | None = None,
    run_analysis: Callable[..., int] | None = None,
) -> int:
    """Unified product entry point with native parser ownership."""
    raw = list(argv)
    head = raw[:raw.index("--")] if "--" in raw else raw
    as_json = "--json" in head
    schema_exit = _schema_request(raw, stdout, stderr)
    if schema_exit is not None:
        return schema_exit
    args = [token for token in head if token != "--json"] + raw[len(head):]
    if not args or args[0] in {"-h", "--help"}:
        parser = _root_parser(out_stream=stdout, err_stream=stderr)
        parser.print_help()
        return 0
    command, *rest = args
    rest_head = rest[:rest.index("--")] if "--" in rest else rest
    if command in _DATA_HOST_COMMANDS and not {"-h", "--help"}.intersection(rest_head):
        try:
            from mindie_agent.core.task_target import task_target

            if task_target() or any(token.partition("=")[0] == "--target" for token in rest_head):
                result = _route_profile_data(
                    command, rest, as_json=as_json, stdout=stdout, stderr=stderr, run_analysis=run_analysis,
                )
                if result is not None:
                    return result
        except InputPayloadError as exc:
            return emit_error_result(exc, as_json=as_json, stdout=stdout, stderr=stderr)
        except ProfilerUsageError as exc:
            return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"),
                                     as_json=as_json, stdout=stdout, stderr=stderr)
    if as_json and command in _INSPECT_COMMANDS:
        return _run_inspect_json(command, rest, stdout=stdout, stderr=stderr)
    if as_json and command == "inventory":
        return main([command, "--json", *rest], stdout=stdout, stderr=stderr)
    if command == "reconcile":
        if as_json:
            rest = ["--json", *rest]
        return _run_reconciliation(rest, stdout=stdout, stderr=stderr, guard_write=guard_write)
    if command == "op-pipe" and as_json:
        try:
            return _run_op_pipe(["--json", *rest], stdout=stdout, stderr=stderr)
        except ProfilerUsageError as exc:
            return emit_error_result(
                InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"),
                as_json=True, stdout=stdout, stderr=stderr, read_only=True,
            )
        except (ProfilerSchemaError, ProfilerQueryError, ProfilerError, FileNotFoundError) as exc:
            err = MindieCoreError(
                str(exc),
                error_code="OP_PIPE_SCHEMA_ERROR" if isinstance(exc, ProfilerSchemaError) else "OP_PIPE_FAILED",
                exit_code=ExitCode.RUNTIME_ERROR,
                reportable=False,
            )
            return emit_error_result(err, as_json=True, stdout=stdout, stderr=stderr, read_only=True)
    if command not in {"fabric-probe", "version", "doctor"}:
        return main(args, stdout=stdout, stderr=stderr)
    try:
        return _run_public_route(command, rest, as_json=as_json, stdout=stdout, stderr=stderr, guard_write=guard_write, run_remote=run_remote)
    except InputPayloadError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=stdout, stderr=stderr)
    except ProfilerUsageError as exc:
        return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"),
                                 as_json=as_json, stdout=stdout, stderr=stderr)


def run_embedded(
    argv: Sequence[str],
    *,
    stdout: Any,
    stderr: Any,
    op_id: str | None = None,
    dfx_trace: bool = True,
    deadline_monotonic: float | None = None,
) -> int:
    """Execute explicit-stream profiler commands in-process with zero global stdio/env/cwd mutation."""
    return main(
        argv,
        stdout=stdout,
        stderr=stderr,
        op_id=op_id,
        dfx_trace=dfx_trace,
        deadline_monotonic=deadline_monotonic,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: Any = None,
    stderr: Any = None,
    op_id: str | None = None,
    dfx_trace: bool | None = None,
    deadline_monotonic: float | None = None,
) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    schema_exit = _schema_request(raw, stdout, stderr)
    if schema_exit is not None:
        return schema_exit
    standalone_cli = argv is None and stdout is None and stderr is None
    dfx_trace_mod = _dfx()
    dfx_trace_mod.reset(op_id=op_id, active=dfx_trace)
    if standalone_cli:
        _configure_standalone_stdio()
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    max_rss_mib = _parse_max_rss_mib_env() if standalone_cli else None
    command = ""
    exit_code = 0
    try:
        if raw and raw[0] in {"--version", "-V"}:
            command = "version"
            out_stream.write(f"MindIE Profiler {__version__}\n")
            out_stream.flush()
            exit_code = 0
            return exit_code
        if raw and raw[0] in {"-h", "--help"}:
            command = "help"
            _root_parser(out_stream=out_stream, err_stream=err_stream).print_help()
            exit_code = 0
            return exit_code
        known_commands = set(SUBCOMMANDS) | set(_HIDDEN_SUBCOMMANDS)
        if raw and not raw[0].startswith("-") and raw[0] not in known_commands:
            command = raw[0]
            err_stream.write(_unknown_command_message(command, include_choices=True) + "\n")
            err_stream.flush()
            exit_code = 2
            return exit_code
        command = raw[0] if raw and raw[0] in known_commands else "analyze"
        rest = raw[1:] if raw and raw[0] in known_commands else raw
        try:
            rest_head = rest[:rest.index("--")] if "--" in rest else rest
            if command in _DATA_HOST_COMMANDS and not {"-h", "--help"}.intersection(rest_head) and os.environ.get(
                "MINDIE_TASK_TARGET",
            ):
                raise ProfilerUsageError("Use mindie-agent profiler to dispatch analysis to the task host")
            _check_deadline(deadline_monotonic)
            if max_rss_mib is not None:
                _apply_linux_heap_rlimit(max_rss_mib)
                _enforce_standalone_rss_ceiling(max_rss_mib)
            exit_code = int(
                _dispatch_command(
                    command,
                    rest,
                    stdout=stdout,
                    stderr=stderr,
                    deadline_monotonic=deadline_monotonic,
                )
            )
            if max_rss_mib is not None:
                _enforce_standalone_rss_ceiling(max_rss_mib)
            return exit_code
        except ProfilerUsageError as exc:
            exit_code = 2
            from ..sources.events import remote_guide_hint

            dfx_trace_mod.emit_child_error(exc, exit_code=2, stream=err_stream, message=remote_guide_hint(exc))
            return 2
        except (
            ProfilerLockTimeoutError,
            ProfilerQueryError,
            ProfilerSchemaError,
            ProfilerError,
        ) as exc:
            exit_code = 1
            dfx_trace_mod.record_degraded(type(exc).__name__, str(exc))
            from ..sources.events import remote_guide_hint

            dfx_trace_mod.emit_child_error(exc, exit_code=1, stream=err_stream, message=remote_guide_hint(exc))
            return 1
        except TimeoutError as exc:
            exit_code = 1
            dfx_trace_mod.record_degraded("timeout", f"{type(exc).__name__}: {exc}")
            raise
        except OSError as exc:
            exit_code = 1
            dfx_trace_mod.record_degraded("os_error", f"{type(exc).__name__}: {exc}")
            dfx_trace_mod.emit_child_error(exc, exit_code=1, stream=err_stream, message=f"filesystem error: {exc}")
            return 1
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
        raise
    finally:
        dfx_trace_mod.emit_sentinel(stream=err_stream, command=command, exit_code=exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
