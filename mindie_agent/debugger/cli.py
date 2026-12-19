# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-torch control-plane CLI for `mindie-agent debug {decode-code, triage, slim-moe, compare-traces, watch}`.

[Role] Dispatch control-plane debugging subcommands on `core/cli_kit.py` with strictly zero
`torch`/`torch_npu` imports, canonical `mindie.result/1` envelopes, bounded 4 MiB `--stdin`
streaming (`PERF-028`), and safe Windows `pythonw.exe` (`sys.stdin is None`) guards.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports anywhere in this module.
- Uses `core/cli_kit.py` (`AgentArgumentParser`, `--schema`, `--input-file`, `emit_tool_result`,
  `emit_error_result`) with zero raw stderr under `--json`.
- Unified exit codes `{0, 1, 2, 3, 4, 10, 11, 130}`: `0`=success, `2`=usage/validation/conflicting
  flags, `3`=domain gate (`UnsupportedExpertLayoutError`, `TraceSizeLimitExceededError`), `1`=I/O error.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure thin CLI dispatch.
[Side-Effect Policy] Writes to stdout/stderr (plus caller-specified `--output` / `slim-moe` output dir).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.contracts.kernel import require_sha256, resolve_scaffold_sku
from mindie_agent.contracts.sanitizer import (
    VALID_EXECUTION_MODES,
    VALID_SANITIZER_BACKENDS,
    VALID_SANITIZER_TOOLS,
    SanitizerBackend,
    SanitizerExecutionMode,
    SanitizerImageIdentity,
    SanitizerTool,
)
from mindie_agent.core.cli_kit import (
    EXIT_USAGE_ERROR,
    AgentArgumentParser,
    InputPayloadError,
    apply_input_file_defaults,
    emit_error_result,
    emit_tool_result,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    scan_cli_modes,
    to_json_compatible,
    write_parser_schema,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult
from mindie_agent.debugger.aclgraph import (
    inspect_capture_operations,
    inspect_graph_replay,
    inspect_kernel_replay_csv,
)
from mindie_agent.debugger.api import CapsuleOperationReport, ErrorCodeDecodeResult, TriageReport
from mindie_agent.debugger.capsule import CapsuleError, redact_capsule, save_capsule
from mindie_agent.debugger.error_codes import decode_cann_error_code
from mindie_agent.debugger.exception_dump import (
    FaultDiagnosisReport,
    diagnose_fault_log_file,
)
from mindie_agent.debugger.sanitize import (
    SanitizerRunConfig,
    SanitizerRunReport,
    run_isolated_sanitizer,
)
from mindie_agent.debugger.slim_moe import (
    SlimMoeReport,
    UnsupportedExpertLayoutError,
    slim_moe_checkpoint,
)
from mindie_agent.debugger.storage_graph import (
    inspect_archived_memory,
    inspect_memory_evidence,
    parse_storage_evidence,
)
from mindie_agent.debugger.trace_compare import (
    TensorInput,
    TraceCompareReport,
    TraceSizeLimitExceededError,
    WatchSummaryReport,
    compare_artifacts,
    read_evidence_json,
    read_evidence_text,
    read_tensors,
    summarize_watch_json,
)
from mindie_agent.debugger.triage import (
    DEFAULT_LATEST_FILES,
    DEFAULT_WINDOW_SEC,
    MAX_STDIN_BYTES,
    audit_proc_pid,
    redact_triage_report,
    triage_ascend_plog,
    triage_bounded_stream,
    verify_triage_payload_contract,
)
from mindie_agent.debugger.watchpoint import (
    inspect_archived_watchpoint,
    inspect_watchpoint_evidence,
)

__all__ = (
    "ResolvedExceptionRequest",
    "ResolvedSanitizeRequest",
    "cmd_compare_traces",
    "cmd_decode_code",
    "cmd_exception",
    "cmd_sanitize",
    "cmd_slim_moe",
    "cmd_triage",
    "cmd_watch",
    "main",
    "resolve_exception_request",
    "resolve_sanitize_request",
)


def _format_decode_text(result: ErrorCodeDecodeResult) -> str:
    lines = [
        f"{result.normalized_code or result.code} [{result.subsystem}] "
        f"(recognized={result.recognized}, documented={result.documented})",
        f"  summary: {result.summary}",
    ]
    if result.symbol is not None:
        lines.append(f"  definition: {result.symbol} ({result.source_version})")
    if result.next_actions:
        lines.append("  next_actions:")
        for action in result.next_actions:
            lines.append(f"    - {action}")
    return "\n".join(lines) + "\n"


def _format_triage_text(report: TriageReport) -> str:
    lines = [
        f"triage: status={report.status} files={report.files_scanned} bytes={report.bytes_scanned}",
        (
            f"  root_cause={report.root_cause_category} code={report.root_cause_code} "
            f"rank={report.root_cause_rank} domain={report.domain}"
        ),
    ]
    for ev in report.top_events[:5]:
        lines.append(
            f"  [{ev.severity.upper()}] {ev.category} ({ev.source_file}:{ev.line_number}): {ev.summary}"
        )
    if report.proc_audit is not None:
        pa = report.proc_audit
        lines.append(
            f"  proc_audit: pid={pa.pid} ascend_env={len(pa.ascend_env)} "
            f"libs={len(pa.loaded_ascend_libs)} warnings={len(pa.env_drift_warnings)}"
        )
        for warn in pa.env_drift_warnings:
            lines.append(f"    [WARN] {warn}")
    if report.next_actions:
        lines.append("  next_actions:")
        for action in report.next_actions:
            lines.append(f"    - {action}")
    if report.remote_execution_guide:
        lines.append(report.remote_execution_guide)
    return "\n".join(lines) + "\n"


def _format_slim_text(report: SlimMoeReport) -> str:
    return (
        f"slim-moe: {report.input_dir} -> {report.output_dir}\n"
        f"  experts: {report.original_routed_experts} -> {report.target_routed_experts}\n"
        f"  shards: {report.shards_written}/{report.shards_processed} "
        f"tensors: kept={report.tensors_kept} sliced={report.tensors_sliced} dropped={report.tensors_dropped}\n"
        f"  bytes: {report.original_weight_bytes} -> {report.output_weight_bytes}\n"
    )


def _format_compare_text(report: TraceCompareReport) -> str:
    lines = [
        f"comparison: status={report.status} compared={report.total_compared} diverged={report.diverged_count}",
        f"  first_divergent={report.first_divergent_name} ({report.first_divergent_issue})",
        f"  max_delta={report.max_delta} median_delta={report.median_delta}",
    ]
    for diff in report.diffs[:5]:
        lines.append(
            f"  {diff.name}[{diff.ordinal}] {diff.status}: "
            f"{diff.baseline_dtype} {diff.baseline_shape} -> {diff.target_dtype} {diff.target_shape}"
        )
    return "\n".join(lines) + "\n"


def _format_watch_text(report: WatchSummaryReport) -> str:
    return (
        f"watch: records={report.total_records} nonfinite={report.nonfinite_records} "
        f"first_bad={report.first_bad_name}@{report.first_bad_step} ({report.first_bad_issue})\n"
    )


def _format_exception_text(report: FaultDiagnosisReport) -> str:
    lines = [
        f"exception: status={report.status} binary={report.binary_path} "
        f"codes={','.join(report.error_codes) or 'none'} "
        f"incomplete={report.symbolization_incomplete}",
    ]
    if report.register_decode is not None:
        rd = report.register_decode
        subs = ",".join(rd.decoded_subunits) or "none"
        lines.append(
            f"  registers: family={rd.decoder_family} basis={rd.dispatch_basis} "
            f"subunits={subs} degraded={rd.degraded}"
        )
    for fault in report.faults[:10]:
        loc = f"{fault.frames[0].file}:{fault.frames[0].line}:{fault.frames[0].column}" if fault.frames else fault.detail
        lines.append(f"  pc={fault.pc_hex} ({fault.status}, core={fault.core_type or 'unknown'}): {loc}")
    if report.remediation_hints:
        lines.append("  hints:")
        for hint in report.remediation_hints:
            lines.append(f"    - {hint}")
    return "\n".join(lines) + "\n"


def _format_sanitize_text(report: SanitizerRunReport) -> str:
    reasons = ",".join(report.failure_reasons) if report.failure_reasons else "none"
    lines = [
        f"sanitize: {report.verdict.value.upper()} backend={report.backend} tool={report.tool} "
        f"scope={report.qualification_scope} "
        f"rc={report.exit_code} timed_out={report.timed_out} hits={report.verified_kernel_hits} "
        f"errors={report.error_count} warnings={report.warning_count} "
        f"elapsed_s={report.elapsed_s:.3f} reasons={reasons}",
    ]
    for finding in report.findings[:10]:
        loc = f" at {finding.source_location}" if finding.source_location else ""
        pc = f" pc={finding.pc_hex}" if finding.pc_hex else ""
        lines.append(f"  - [{finding.severity}] {finding.category}{pc}{loc}: {finding.raw_line}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class ResolvedExceptionRequest:
    """Validated zero-I/O request for `mindie dbg exception`."""

    fault_log: Path
    binary: Path
    pc_start: int | None
    core_type: str | None
    entry_name: str | None
    expected_sha256: str | None
    symbolizer: str
    objdump: str
    timeout_s: float
    product: str | None = None
    tool_version: str | None = None
    tool_exit_code: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedSanitizeRequest:
    """Validated zero-I/O request for `mindie dbg sanitize`."""

    config: SanitizerRunConfig
    log_dir: Path | None
    report_out: Path | None
    sanitizer_bin: str | None
    symbolizer_bin: str
    objdump_bin: str


def resolve_exception_request(ns: argparse.Namespace) -> ResolvedExceptionRequest:
    """Pure zero-I/O validator for `mindie dbg exception` argument combinations."""
    fault_log = ns.fault_log
    binary = ns.binary
    if fault_log is None or binary is None:
        raise ValueError("dbg exception requires both --fault-log and --binary")
    raw_pc_start = ns.pc_start
    pc_start: int | None = None
    if raw_pc_start is not None:
        text = str(raw_pc_start).strip()
        if not text:
            raise ValueError("--pc-start must not be empty")
        try:
            pc_start = int(text, 0)
        except ValueError as exc:
            raise ValueError(f"invalid --pc-start address {raw_pc_start!r}") from exc
        if pc_start < 0:
            raise ValueError("--pc-start must be non-negative")
    core_type = ns.core_type
    if core_type is not None and core_type not in ("AIC", "AIV", "MIX"):
        raise ValueError(f"unsupported --core-type {core_type!r}; expected AIC, AIV, or MIX")
    expected_sha = ns.expected_sha256
    if expected_sha is not None:
        require_sha256(str(expected_sha))
    timeout_s = float(ns.timeout)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("--timeout must be finite and positive")
    entry_raw = ns.entry
    entry_name = str(entry_raw).strip() if entry_raw is not None and str(entry_raw).strip() else None
    raw_product = vars(ns).get("product")
    product = str(raw_product).strip() if raw_product is not None and str(raw_product).strip() else None
    raw_tool_ver = vars(ns).get("tool_version")
    tool_version = str(raw_tool_ver).strip() if raw_tool_ver is not None and str(raw_tool_ver).strip() else None
    raw_tool_exit = vars(ns).get("tool_exit_code")
    tool_exit_code: int | None = None
    if raw_tool_exit is not None:
        if type(raw_tool_exit) is bool:
            raise ValueError("--tool-exit-code must be an integer")
        try:
            tool_exit_code = int(raw_tool_exit)
        except ValueError as exc:
            raise ValueError(f"invalid --tool-exit-code {raw_tool_exit!r}") from exc
    return ResolvedExceptionRequest(
        fault_log=Path(fault_log),
        binary=Path(binary),
        pc_start=pc_start,
        core_type=core_type,
        entry_name=entry_name,
        expected_sha256=str(expected_sha) if expected_sha is not None else None,
        symbolizer=str(ns.symbolizer),
        objdump=str(ns.objdump),
        timeout_s=timeout_s,
        product=product,
        tool_version=tool_version,
        tool_exit_code=tool_exit_code,
    )


def resolve_sanitize_request(ns: argparse.Namespace) -> ResolvedSanitizeRequest:
    """Pure zero-I/O validator for `mindie dbg sanitize` argument combinations."""
    raw_backend = ns.backend
    if raw_backend == "mssanitizer":
        backend: SanitizerBackend = "mssanitizer"
    elif raw_backend == "npu-check":
        backend = "npu-check"
    else:
        raise ValueError(
            f"unsupported --backend {raw_backend!r}; expected one of {sorted(VALID_SANITIZER_BACKENDS)}"
        )
    raw_tool = ns.tool
    if raw_tool == "memcheck":
        tool: SanitizerTool = "memcheck"
    elif raw_tool == "synccheck":
        tool = "synccheck"
    elif raw_tool == "racecheck":
        tool = "racecheck"
    else:
        raise ValueError(f"unsupported --tool {raw_tool!r}; expected one of {sorted(VALID_SANITIZER_TOOLS)}")

    raw_mode = ns.execution_mode
    if raw_mode == "direct_elf":
        execution_mode: SanitizerExecutionMode = "direct_elf"
    elif raw_mode == "standalone_binary":
        execution_mode = "standalone_binary"
    elif raw_mode == "python_script":
        execution_mode = "python_script"
    elif raw_mode == "pytorch_process":
        execution_mode = "pytorch_process"
    elif raw_mode == "unknown":
        execution_mode = "unknown"
    else:
        raise ValueError(
            f"unsupported --execution-mode {raw_mode!r}; expected one of {sorted(VALID_EXECUTION_MODES)}"
        )

    raw_cmd = list(ns.command or [])
    if raw_cmd and raw_cmd[0] == "--":
        raw_cmd = raw_cmd[1:]
    if not raw_cmd:
        raise ValueError("command to run under sanitizer is required after '--'")

    env_pairs: list[tuple[str, str]] = []
    for raw_env in ns.env or []:
        key, sep, val = str(raw_env).partition("=")
        if not sep or not key.strip():
            raise ValueError(f"invalid --env value {raw_env!r}; expected KEY=VALUE")
        env_pairs.append((key, val))

    raw_sku = ns.sku
    canonical_sku = resolve_scaffold_sku(str(raw_sku)) if raw_sku is not None else None

    target_kernel = ns.target_kernel
    entry = ns.entry or target_kernel
    inst_flags = tuple(ns.instrumentation_flag or ())
    has_identity = any(
        val is not None
        for val in (
            ns.variant,
            entry,
            ns.artifact_sha256,
            ns.release_artifact_sha256,
            ns.source_sha256,
            ns.headers_sha256,
            ns.gen_params_sha256,
            ns.abi_sha256,
            canonical_sku,
            ns.toolchain,
            ns.numeric_layout_policy,
            ns.case_id,
            ns.worker_id,
            ns.run_id,
            ns.backend_kind,
        )
    ) or bool(inst_flags)
    identity: SanitizerImageIdentity | None = None
    if has_identity:
        identity = SanitizerImageIdentity(
            variant=ns.variant,
            entry=entry,
            artifact_sha256=ns.artifact_sha256,
            release_artifact_sha256=ns.release_artifact_sha256,
            source_sha256=ns.source_sha256,
            headers_sha256=ns.headers_sha256,
            gen_params_sha256=ns.gen_params_sha256,
            abi_sha256=ns.abi_sha256,
            sku=canonical_sku,
            toolchain=ns.toolchain,
            numeric_layout_policy=ns.numeric_layout_policy,
            instrumentation_delta=inst_flags,
            case_id=ns.case_id,
            worker_id=ns.worker_id,
            run_id=ns.run_id,
            backend_kind=ns.backend_kind,
        )

    binary = ns.binary
    if ns.artifact_sha256 is not None and binary is None:
        from mindie_agent.debugger.sanitize import _is_known_interpreter

        cmd0_path = Path(str(raw_cmd[0]))
        if (
            execution_mode in ("direct_elf", "standalone_binary")
            and cmd0_path.is_file()
            and not _is_known_interpreter(cmd0_path)
        ):
            binary = cmd0_path
        else:
            raise ValueError(
                "--artifact-sha256 requires --binary <path> so the actual executed binary SHA-256 can be measured and verified"
            )
    cwd = ns.cwd
    log_dir = ns.log_dir
    report_out = ns.report_out
    config = SanitizerRunConfig(
        backend=backend,
        tool=tool,
        command=tuple(str(part) for part in raw_cmd),
        target_kernel=str(target_kernel) if target_kernel is not None else None,
        min_expected_hits=int(ns.min_hits),
        expected_calls=int(ns.expected_calls) if ns.expected_calls is not None else None,
        timeout_s=float(ns.timeout),
        binary_path=Path(binary) if binary is not None else None,
        cwd=Path(cwd) if cwd is not None else None,
        env_overrides=tuple(env_pairs),
        execution_mode=execution_mode,
        sku=canonical_sku,
        identity=identity,
    )
    return ResolvedSanitizeRequest(
        config=config,
        log_dir=Path(log_dir) if log_dir is not None else None,
        report_out=Path(report_out) if report_out is not None else None,
        sanitizer_bin=ns.sanitizer_bin,
        symbolizer_bin=str(ns.symbolizer_bin),
        objdump_bin=str(ns.objdump_bin),
    )


DEBUGGER_COMBO_VALIDATORS = {
    ("dbg", "exception"): resolve_exception_request,
    ("dbg", "sanitize"): resolve_sanitize_request,
    ("debug", "exception"): resolve_exception_request,
    ("debug", "sanitize"): resolve_sanitize_request,
}


def _build_exception_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie dbg exception",
        description="Read-only device fault PC extraction, ELF64 offset mapping, and fat-binary symbolization.",
    )
    parser.add_argument(
        "--fault-log",
        type=Path,
        default=None,
        help="Crash/plog/sanitizer log containing 507015/507035 or device PC offsets.",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Compiled Direct-ELF or fat .so binary with -lineinfo for PcSourceMapper.",
    )
    parser.add_argument("--pc-start", default=None, help="Optional load base PC (hex or int) for subtraction.")
    parser.add_argument("--core-type", choices=("AIC", "AIV", "MIX"), default=None, help="Core filter for fat .so.")
    parser.add_argument("--entry", default=None, help="Logical/physical kernel entry filter for fat .so.")
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Expected binary SHA-256; rejects symbolization if binary was rebuilt.",
    )
    parser.add_argument(
        "--product",
        "--sku",
        dest="product",
        default=None,
        help="Target Ascend product/SKU for versioned register decoding (e.g. Ascend950DT_9582, Ascend910B4, Ascend910_9362).",
    )
    parser.add_argument(
        "--tool-version",
        default=None,
        help="Optional exception tool version namespace (e.g. msaicerr/cann-9.3.0) for version-scoped conclusion codes.",
    )
    parser.add_argument(
        "--tool-exit-code",
        type=int,
        default=None,
        help="Optional raw tool exit code preserved separately from runtime error codes and msaicerr conclusions.",
    )
    parser.add_argument("--symbolizer", default="llvm-symbolizer", help="Path or name of llvm-symbolizer.")
    parser.add_argument("--objdump", default="msobjdump", help="Path or name of msobjdump for fat .so extraction.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Bounded tool timeout in seconds.")
    _add_output_modes(parser)
    return parser


def _build_sanitize_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie dbg sanitize",
        description="Timeout-isolated Ascend sanitizer runner (`mssanitizer` | `npu-check`) emitting canonical reports.",
    )
    parser.add_argument(
        "--backend",
        choices=("mssanitizer", "npu-check"),
        default="mssanitizer",
        help="Sanitizer backend (zero silent fallback between backends).",
    )
    parser.add_argument(
        "--tool",
        choices=("memcheck", "synccheck", "racecheck"),
        default="memcheck",
        help="Sanitizer checking mode.",
    )
    parser.add_argument("--target-kernel", default=None, help="Expected kernel name to verify hits against.")
    parser.add_argument("--min-hits", type=int, default=1, help="Minimum verified kernel hits required to pass.")
    parser.add_argument("--expected-calls", type=int, default=None, help="Exact expected kernel invocation count.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Hard wall-clock deadline in seconds.")
    parser.add_argument("--binary", type=Path, default=None, help="Optional ELF/.so for PC symbolization and SHA binding.")
    parser.add_argument("--cwd", type=Path, default=None, help="Optional working directory for target command.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory to persist raw sanitizer logs.")
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Output path to write canonical mindie.sanitizer-run-report/2 JSON.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("direct_elf", "standalone_binary", "python_script", "pytorch_process", "unknown"),
        default="unknown",
        help="Execution mode for backend capability & Direct-ELF strictness checks.",
    )
    parser.add_argument("--sku", default=None, help="Exact target SKU or alias (e.g. Ascend950DT_9582).")
    parser.add_argument("--variant", default=None, help="Variant identifier for cross-image identity binding.")
    parser.add_argument("--entry", default=None, help="Physical kernel entry name for cross-image identity binding.")
    parser.add_argument("--artifact-sha256", default=None, help="Sanitizer-instrumented binary SHA-256.")
    parser.add_argument("--release-artifact-sha256", default=None, help="Paired release binary SHA-256.")
    parser.add_argument("--source-sha256", default=None, help="Source+headers SHA-256 shared with release build.")
    parser.add_argument("--headers-sha256", default=None, help="Header closure SHA-256 shared with release build.")
    parser.add_argument("--gen-params-sha256", default=None, help="Generator parameter SHA-256 shared with release.")
    parser.add_argument("--abi-sha256", default=None, help="ParameterABI digest shared with release build.")
    parser.add_argument("--toolchain", default=None, help="Compiler/SDK toolchain identity shared with release.")
    parser.add_argument("--numeric-layout-policy", default=None, help="Numeric/layout policy shared with release.")
    parser.add_argument(
        "--instrumentation-flag",
        action="append",
        default=[],
        help="Explicit instrumentation-only compile flag delta (repeatable).",
    )
    parser.add_argument("--case-id", default=None, help="Test case identifier bound to this sanitizer run.")
    parser.add_argument("--worker-id", default=None, help="Worker identifier bound to this sanitizer run.")
    parser.add_argument("--run-id", default=None, help="Run identifier bound to this sanitizer run.")
    parser.add_argument("--backend-kind", default=None, help="Kernel artifact kind (direct_elf, shared_lib, triton, etc.).")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="Environment override (repeatable).")
    parser.add_argument("--sanitizer-bin", default=None, help="Explicit sanitizer executable path or name.")
    parser.add_argument("--symbolizer-bin", default="llvm-symbolizer", help="Path or name of llvm-symbolizer.")
    parser.add_argument("--objdump-bin", default="msobjdump", help="Path or name of msobjdump.")
    _add_output_modes(parser)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Target command to run after '--'.")
    return parser


def _build_decode_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug decode-code",
        description="Decode Ascend CANN / RTS error codes in O(1) time (zero torch).",
    )
    parser.add_argument(
        "code",
        nargs="?",
        default=None,
        help="CANN (e.g. EZ9999, EL0004) or RTS (e.g. 507015) error code.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


class _TriageArgumentParser(AgentArgumentParser):
    def parse_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        argv = list(sys.argv[1:] if args is None else args)
        ns = super().parse_args(argv, namespace)
        try:
            if ns.input_file is not None:
                apply_input_file_defaults(self, ns, ns.input_file, cli_argv=argv)
                ns.input_file = None  # Defaults are resolved here for both triage entry points.
            sources = [
                label
                for label, present in (
                    ("--stdin", ns.stdin),
                    ("--text", ns.text is not None),
                    ("positional target", ns.target is not None),
                    ("--file", ns.files),
                    ("--root", ns.root is not None),
                )
                if present
            ]
            if len(sources) > 1 and (ns.stdin or ns.text is not None):
                raise InputPayloadError(
                    f"Conflicting triage log sources: {', '.join(sources)}.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Use --stdin or --text alone, or supply a log path.",
                )
        except InputPayloadError as exc:
            as_json = bool(ns.as_json or scan_cli_modes(argv)[0])
            raise SystemExit(emit_error_result(exc, as_json=as_json)) from exc
        return ns


def _build_triage_parser() -> AgentArgumentParser:
    parser = _TriageArgumentParser(
        prog="mindie-agent debug triage",
        description="Single-pass O(1)-memory streaming Ascend plog fault triage.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional local path, <target>, or <target>:<remote_path> (pair bare <target> with --root/--file).",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        dest="files",
        help="Log file(s) (local, or remote path(s) when paired with <target>).",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Log directory root (local, or remote directory when paired with <target>).",
    )
    parser.add_argument("--text", default=None, help="Inline log text to triage.")
    parser.add_argument("--stdin", action="store_true", help="Read log text from stdin (4 MiB cap).")
    parser.add_argument("--pid", type=int, default=None, help="Filter logs by PID and audit /proc/<pid>.")
    parser.add_argument("--tid", type=int, default=None, help="Filter logs by thread ID (TID).")
    parser.add_argument(
        "--latest",
        type=int,
        default=DEFAULT_LATEST_FILES,
        help="Maximum recent log files to scan (default 32, hard cap 128).",
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        default=DEFAULT_WINDOW_SEC,
        help="Time window relative to newest log file in seconds (default 600).",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Explicitly include remote NPU execution guide.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_slim_moe_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug slim-moe",
        description="Pure-stdlib 1 MiB streaming safetensors MoE checkpoint slicer.",
    )
    parser.add_argument("input_spec", nargs="?", default=None, help="Local dir or <target>:<remote_dir>.")
    parser.add_argument("output_dir", nargs="?", default=None, help="Destination directory for slimmed checkpoint.")
    parser.add_argument(
        "--experts",
        type=int,
        default=None,
        help="Target number of routed experts (must be <= original).",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _add_output_modes(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")


def _build_compare_traces_parser(*, precision: bool = False) -> AgentArgumentParser:
    command = "precision" if precision else "compare-traces"
    parser = AgentArgumentParser(
        prog=f"mindie dbg {command}",
        description="Compare tensor values from JSON, NumPy .npy, safetensors or verified Safe Capsules."
        if precision else "Compare numerical traces, tensors or verified Safe Capsule members.",
    )
    parser.add_argument("baseline", nargs="?", help="Baseline artifact.")
    parser.add_argument("target", nargs="?", help="Target artifact.")
    for side in ("baseline", "target"):
        parser.add_argument(f"--{side}-member", help="Tensor name or canonical capsule tree path (e.g. $.output).")
        parser.add_argument(f"--{side}-phase", choices=("pre", "post"), default="pre", help="Capsule tree to compare.")
    parser.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance.")
    parser.add_argument("--rtol", type=float, default=1e-2, help="Relative tolerance against the baseline value.")
    parser.add_argument("--fail-on-divergence", action="store_true", help="Report a divergent comparison with exit code 4.")
    parser.add_argument("--output", help="Optional full JSON report file.")
    parser.add_argument("--input-file", help="JSON input file (or '-') supplying option defaults.")
    _add_output_modes(parser)
    return parser


def _build_evidence_parser(command: str) -> AgentArgumentParser:
    parser = AgentArgumentParser(prog=f"mindie dbg {command}")
    _add_output_modes(parser)
    if command == "aclgraph":
        subparsers = parser.add_subparsers(dest="action", required=True)
        guard = subparsers.add_parser("guard", help="Check restrictions against recorded capture operations.")
        guard.add_argument("source", type=Path, help="Launch configuration or JSON with recorded capture operations.")
        replay = subparsers.add_parser("replay", help="Report archived graph events and available pointer comparisons.")
        replay.add_argument("source", type=Path, help="JSON event trace, profiler kernel CSV, or a launch configuration if followed by a trace.")
        replay.add_argument("trace", type=Path, nargs="?", help="Trace to inspect alongside the recorded launch configuration.")
        for leaf in (guard, replay):
            _add_output_modes(leaf)
    elif command == "capsule":
        subparsers = parser.add_subparsers(dest="action", required=True)
        create = subparsers.add_parser("create", help="Write a Safe Capsule from tensor values.")
        create.add_argument("source", type=Path, nargs="?", help="Typed JSON, NumPy .npy or safetensors input.")
        create.add_argument("--file", type=Path, help="Capture a UTF-8 log. Supply the destination with --output.")
        create.add_argument("--member", help="Select a named tensor.")
        create.add_argument("--post", type=Path, help="Optional second tensor file for the post snapshot.")
        create.add_argument("--metadata", type=Path, help="Optional nested JSON metadata.")
        create.add_argument("--compression", choices=("auto", "none", "zlib", "zstd"), default="zlib")
        redact = subparsers.add_parser("redact", help="Verify, scrub and reseal a Safe Capsule.")
        redact.add_argument("source", type=Path, help="Input Safe Capsule directory or archive.")
        for leaf in (create, redact):
            leaf.add_argument("destination", type=Path, nargs="?", help="Output capsule directory or .tar archive.")
            leaf.add_argument("--output", type=Path, help="Output capsule directory or .tar archive.")
            _add_output_modes(leaf)
    else:
        parser.add_argument("before", type=Path, help="Storage snapshot JSON, .npy, safetensors or a Safe Capsule.")
        parser.add_argument("after", type=Path, nargs="?", help="Later observation in the same evidence format.")
        parser.epilog = (
            "Storage JSON contains scope and tensors. Each tensor records name, device, data_ptr, "
            "and nbytes, with optional allocation_id and sha256."
        )
        if command == "watchpoint":
            parser.add_argument("--name", help="Select a tensor from the before snapshot.")
    return parser


def _build_watch_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug watch",
        description="Summarize watch-ring JSON records (<=50 MiB bounded read).",
    )
    parser.add_argument("records", nargs="?", default=None, help="Watch records JSON file.")
    parser.add_argument("--latch", action="store_true", help="Stop at first nonfinite record.")
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_root_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie dbg",
        description="Inspect Ascend faults, tensor precision, storage and graph evidence.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    sub = parser.add_subparsers(dest="subcommand")
    sub.add_parser("decode-code", help="Decode Ascend CANN / RTS error codes.")
    sub.add_parser("triage", help="Streaming Ascend plog fault triage.")
    sub.add_parser("exception", help="Read-only device fault PC extraction and ELF64/fat-.so symbolization.")
    sub.add_parser("sanitize", help="Run timeout-isolated mssanitizer or npu-check and emit canonical reports.")
    sub.add_parser("slim-moe", help="Streaming safetensors MoE expert slicer.")
    sub.add_parser("precision", help="Compare tensor values with dtype and shape evidence.")
    sub.add_parser("compare-traces", help="Compare numerical traces, tensors or verified capsule members.")
    sub.add_parser("aclgraph", help="Evaluate capture restrictions or inspect archived replay.")
    sub.add_parser("capsule", help="Create or redact a verified Safe Capsule.")
    sub.add_parser("memory", help="Inspect captured storage aliases and changes.")
    sub.add_parser("watchpoint", help="Compare before and after storage observations.")
    sub.add_parser("watch", help="Summarize watch-ring JSON records.")
    return parser


def cmd_decode_code(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie dbg decode-code <code> [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_decode_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if ns.code is None or not str(ns.code).strip():
            raise InputPayloadError(
                "debug decode-code error: error code must not be empty",
                error_code="INVALID_ARGUMENTS",
                remediation="Provide a CANN or RTS error code (e.g. EZ9999, 507015).",
                input_repair=(
                    InputRepairHint(
                        field="code",
                        problem="Error code is missing or empty",
                        expected="Non-empty CANN (EZ9999) or RTS (507015) code",
                        suggestion="Pass an error code positionally or via --input-file.",
                        example="mindie-agent debug decode-code 507015 --json",
                    ),
                ),
            )
        result = decode_cann_error_code(str(ns.code))
    except TimeoutError:
        raise
    except (MindieCoreError, ValueError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=result,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_decode_text)


def _record_triage_diagnostics(report: TriageReport) -> tuple[str | None, str | None]:
    """Best-effort record of a redacted triage report into the local diagnostics ring buffer."""
    try:
        from mindie_agent.core.runtime import write_triage_evidence

        return write_triage_evidence(
            status=report.status,
            root_cause_category=report.root_cause_category,
            root_cause_code=report.root_cause_code,
            root_cause_rank=report.root_cause_rank,
            root_cause_timestamp=report.root_cause_timestamp,
            domain=report.domain,
            files_scanned=report.files_scanned,
            bytes_scanned=report.bytes_scanned,
            executed_remotely=report.executed_remotely,
            top_events_count=len(report.top_events),
            top_event_summary=(report.top_events[0].summary if report.top_events else None),
            next_action=(report.next_actions[0] if report.next_actions else None),
        )
    except TimeoutError:
        raise
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        return None, f"diagnostics ring record failed ({type(exc).__name__}: {exc})"


def cmd_triage(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug triage` with bounded 4 MiB `--stdin` streaming (`PERF-028`)."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_triage_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.stdin:
            if sys.stdin is None:
                raise MindieCoreError(
                    "debug triage error: stdin is unavailable (pythonw / detached stream)",
                    error_code="STDIN_UNAVAILABLE",
                    remediation="Pass --file, --root, or --text instead of --stdin.",
                    reportable=False,
                    exit_code=ExitCode.RUNTIME_ERROR,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
            proc_audit = audit_proc_pid(ns.pid) if ns.pid is not None else None
            report = triage_bounded_stream(
                sys.stdin,
                max_bytes=MAX_STDIN_BYTES,
                source_name="<stdin>",
                include_guide=bool(ns.guide),
                proc_audit=proc_audit,
                tid=ns.tid,
            )
        else:
            report = triage_ascend_plog(
                target_spec=ns.target,
                files=ns.files,
                root=ns.root,
                text=ns.text,
                pid=ns.pid,
                tid=ns.tid,
                latest=int(ns.latest),
                window_sec=int(ns.window_sec),
                include_guide=bool(ns.guide),
            )
        report = redact_triage_report(report)
        verify_triage_payload_contract(report)
    except TimeoutError:
        raise
    except (MindieCoreError, FileNotFoundError, PermissionError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    diag_id, diag_warn = _record_triage_diagnostics(report)
    payload_obj: object = report
    if diag_id is not None:
        compat = to_json_compatible(report)
        if isinstance(compat, dict):
            compat["diagnostics_incident_id"] = diag_id
            payload_obj = compat

    is_err = report.status == "error"
    res = ToolResult(
        outcome=OutcomeState.FAILED if is_err else OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=payload_obj,
        submission=SubmissionState.COMMITTED,
        is_error=is_err,
        exit_code=ExitCode.RUNTIME_ERROR if is_err else ExitCode.OK,
        error_code="TRIAGE_ERROR" if is_err else None,
        message=(report.next_actions[0] if (is_err and report.next_actions) else None),
        remediation=(report.next_actions[0] if (is_err and report.next_actions) else None),
        reportable=False,
        receipt_unconfirmed=bool(diag_warn),
        receipt_warning=diag_warn,
        effect_state=EffectState.FAILED if is_err else EffectState.COMPLETED,
    )
    if not as_json and diag_warn:
        sys.stderr.write(f"dbg triage diagnostics warning: {diag_warn}\n")
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=lambda _p: _format_triage_text(report),
    )


def cmd_slim_moe(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug slim-moe <in> <out> --experts <K> [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_slim_moe_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.input_spec or not ns.output_dir or ns.experts is None:
            raise InputPayloadError(
                "Missing required arguments: input_spec, output_dir, and --experts",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent debug slim-moe --schema'.",
            )
        report = slim_moe_checkpoint(
            ns.input_spec,
            ns.output_dir,
            target_routed_experts=int(ns.experts),
        )
    except TimeoutError:
        raise
    except UnsupportedExpertLayoutError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="UNSUPPORTED_EXPERT_LAYOUT",
                remediation="Ensure stacked expert tensors place routed experts on dim-0.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, ValueError, RuntimeError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_slim_text)


def _emit_debug_report(
    report: object, *, as_json: bool, text_renderer: Callable[..., str] | None = None, divergence: bool = False,
    artifact_path: str | None = None,
) -> int:
    result = ToolResult(
        outcome=OutcomeState.FAILED if divergence else OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=divergence,
        exit_code=ExitCode.DOMAIN_GATE_4 if divergence else ExitCode.OK,
        error_code="NUMERICAL_DIVERGENCE" if divergence else None,
        message="Numerical divergence detected." if divergence else None,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        result, as_json=as_json, text_renderer=text_renderer or _format_evidence_text,
        artifact_path=artifact_path,
    )


def _format_evidence_text(report: object) -> str:
    return json.dumps(to_json_compatible(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def cmd_compare_traces(argv: Sequence[str] | None = None, *, precision: bool = False) -> int:
    """Compare supported tensor and trace artifacts with optional divergence gating."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_compare_traces_parser(precision=precision)
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.baseline or not ns.target:
            raise InputPayloadError(
                "Missing required arguments: baseline and target artifacts",
                error_code="INVALID_ARGUMENTS", remediation=f"Run '{parser.prog} --help'.",
            )
        report = compare_artifacts(
            TensorInput(Path(ns.baseline), ns.baseline_member, ns.baseline_phase),
            TensorInput(Path(ns.target), ns.target_member, ns.target_phase),
            atol=float(ns.atol), rtol=float(ns.rtol), precision=precision,
        )
        if ns.output:
            atomic_write_text(ns.output, _format_evidence_text(report))
    except TimeoutError:
        raise
    except TraceSizeLimitExceededError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="TRACE_SIZE_LIMIT_EXCEEDED",
                remediation="Trim or filter the compared artifacts to the 50 MiB comparison budget.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (CapsuleError, MindieCoreError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)
    except ValueError as exc:
        return emit_error_result(InputPayloadError(
            str(exc), error_code="INVALID_COMPARISON_INPUT", remediation=f"Run '{parser.prog} --help'.",
        ), as_json=as_json)

    divergence = ns.fail_on_divergence and report.status == "diverged"
    if divergence and not as_json:
        sys.stdout.write(_format_compare_text(report))
    return _emit_debug_report(
        report, as_json=as_json, text_renderer=_format_compare_text, divergence=divergence,
        artifact_path=ns.output,
    )


def _storage_json_path(path: Path) -> bool:
    return path.suffix.lower() == ".json" and not path.is_dir()


def _run_storage_command(command: str, ns: argparse.Namespace) -> object:
    recorded = _storage_json_path(ns.before)
    if ns.after is not None and recorded != _storage_json_path(ns.after):
        raise ValueError("Compare two storage JSON snapshots or two archived tensor artifacts.")
    if recorded:
        baseline = parse_storage_evidence(read_evidence_json(ns.before))
        target = parse_storage_evidence(read_evidence_json(ns.after)) if ns.after else None
        if command == "memory":
            return inspect_memory_evidence(baseline, target)
        return inspect_watchpoint_evidence(baseline, target, name=ns.name)

    before = read_tensors(TensorInput(ns.before))
    after = read_tensors(TensorInput(ns.after)) if ns.after else None
    if command == "memory":
        return inspect_archived_memory(before, after)
    return inspect_archived_watchpoint(before, after, name=ns.name)


def _run_evidence_command(command: str, argv: Sequence[str]) -> int:
    parser = _build_evidence_parser(command)
    as_json = scan_cli_modes(argv)[0]
    ns = parse_with_exit_guard(parser, argv)
    if isinstance(ns, int):
        return ns

    artifact_path = None
    try:
        report: object
        if command == "capsule":
            if (ns.destination is None) == (ns.output is None):
                raise InputPayloadError(
                    "Supply one output capsule path, as the destination or using --output.",
                    error_code="INVALID_ARGUMENTS", remediation=f"Run '{parser.prog} {ns.action} --help'.",
                )
            output = ns.output if ns.output is not None else ns.destination
            if ns.action == "redact":
                manifest = redact_capsule(ns.source, output)
            else:
                if (ns.source is None) == (ns.file is None):
                    raise InputPayloadError(
                        "Supply a tensor source or a log with --file.",
                        error_code="INVALID_ARGUMENTS", remediation=f"Run '{parser.prog} create --help'.",
                    )
                post = None
                if ns.file is not None:
                    if ns.post is not None or ns.member is not None:
                        raise ValueError("Log capsules do not accept --post or --member.")
                    before = {"log": read_evidence_text(ns.file)}
                else:
                    before = {"tensors": read_tensors(TensorInput(ns.source, ns.member))}
                    if ns.post is not None:
                        post = {"tensors": read_tensors(TensorInput(ns.post, ns.member))}
                if ns.metadata is not None:
                    before["metadata"] = read_evidence_json(ns.metadata)
                manifest = save_capsule(output, before, post_tree=post, compression=ns.compression)
            artifact_path = str(output)
            report = CapsuleOperationReport(
                artifact_path, manifest.schema, len(manifest.pre_storage_index), len(manifest.post_storage_index),
            )
        elif command == "aclgraph":
            if ns.action == "guard":
                report = inspect_capture_operations(read_evidence_json(ns.source))
            else:
                trace = ns.trace if ns.trace is not None else ns.source
                config = read_evidence_json(ns.source) if ns.trace is not None else None
                report = (
                    inspect_kernel_replay_csv(trace, configuration=config)
                    if trace.suffix.lower() == ".csv"
                    else inspect_graph_replay(read_evidence_json(trace), configuration=config)
                )
        else:
            report = _run_storage_command(command, ns)
    except TimeoutError:
        raise
    except (CapsuleError, MindieCoreError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)
    return _emit_debug_report(report, as_json=as_json, artifact_path=artifact_path)


def cmd_watch(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug watch <records.json> [--latch] [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_watch_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.records:
            raise InputPayloadError(
                "Missing required argument: records JSON file",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent debug watch --schema'.",
            )
        report = summarize_watch_json(ns.records, latch=bool(ns.latch))
    except TimeoutError:
        raise
    except TraceSizeLimitExceededError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="TRACE_SIZE_LIMIT_EXCEEDED",
                remediation="Filter or trim watch-ring JSON file to <= 50 MiB.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_watch_text)


def cmd_exception(argv: Sequence[str] | None = None) -> int:
    """Execute read-only `mindie dbg exception --fault-log L --binary B [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_exception_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        req = resolve_exception_request(ns)
        report = diagnose_fault_log_file(
            req.binary,
            req.fault_log,
            pc_start=req.pc_start,
            core_type=req.core_type,
            entry_name=req.entry_name,
            expected_binary_sha256=req.expected_sha256,
            product=req.product,
            tool_version=req.tool_version,
            tool_exit_code=req.tool_exit_code,
            symbolizer=req.symbolizer,
            objdump=req.objdump,
            timeout_s=req.timeout_s,
        )
    except TimeoutError:
        raise
    except ValueError as exc:
        return emit_error_result(
            InputPayloadError(
                str(exc),
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie dbg exception --schema'.",
            ),
            as_json=as_json,
            read_only=True,
        )
    except (MindieCoreError, FileNotFoundError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json, read_only=True)

    ok = report.status in {"resolved", "partial"} and not report.binary_identity_mismatch
    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED if ok else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=not ok,
        exit_code=ExitCode.OK if ok else ExitCode.DOMAIN_GATE_3,
        error_code=None if ok else "EXCEPTION_SYMBOLIZATION_INCOMPLETE",
        message=None if ok else f"Device fault symbolization status={report.status}.",
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_exception_text, read_only=True)


def cmd_sanitize(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie dbg sanitize --backend mssanitizer|npu-check [opts] -- prog args`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_sanitize_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        req = resolve_sanitize_request(ns)
        report = run_isolated_sanitizer(
            req.config,
            log_dir=req.log_dir,
            report_out=req.report_out,
            sanitizer_bin=req.sanitizer_bin,
            symbolizer_bin=req.symbolizer_bin,
            objdump_bin=req.objdump_bin,
        )
    except TimeoutError:
        raise
    except ValueError as exc:
        return emit_error_result(
            InputPayloadError(
                str(exc),
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie dbg sanitize --schema'.",
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED if report.passed else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=report.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=not report.passed,
        exit_code=ExitCode.OK if report.passed else ExitCode.DOMAIN_GATE_3,
        error_code=None if report.passed else "SANITIZER_GATE_FAILED",
        message=(
            None
            if report.passed
            else f"Sanitizer {report.backend}/{report.tool} verdict={report.verdict.value}: "
            f"{', '.join(report.failure_reasons) or 'failed'}"
        ),
        reportable=False,
        effect_state=EffectState.COMPLETED if report.passed else EffectState.FAILED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=lambda _p: _format_sanitize_text(report),
        artifact_path=str(req.report_out) if req.report_out is not None else None,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch the public debugger command group."""
    reconfigure_stdio_utf8()
    args = list(sys.argv[1:] if argv is None else argv)

    idx = next((i for i, token in enumerate(args) if token not in ("--json", "--schema")), len(args))
    remaining = args[idx:]
    as_json, has_schema = scan_cli_modes(args)
    if remaining and remaining[0] in ("-h", "--help"):
        _build_root_parser().print_help()
        return 0
    if has_schema and not remaining:
        write_parser_schema(_build_root_parser())
        return 0

    if not remaining:
        if as_json:
            return emit_error_result(
                InputPayloadError(
                    "Missing debug subcommand.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie-agent debug --schema'.",
                ),
                as_json=True,
            )
        _build_root_parser().print_help()
        return 0

    sub, rest = remaining[0], args[:idx] + remaining[1:]

    dispatch = {
        "decode-code": cmd_decode_code,
        "triage": cmd_triage,
        "exception": cmd_exception,
        "sanitize": cmd_sanitize,
        "slim-moe": cmd_slim_moe,
        "compare-traces": cmd_compare_traces,
        "watch": cmd_watch,
    }
    if sub in {"aclgraph", "capsule", "memory", "watchpoint"}:
        return _run_evidence_command(sub, rest)
    if sub == "precision":
        return cmd_compare_traces(rest, precision=True)
    handler = dispatch.get(sub)
    if handler is None:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem=f"Unknown debug subcommand: {sub!r}",
                expected=", ".join(dispatch),
                suggestion="Run 'mindie-agent debug --schema'.",
                example="mindie-agent debug triage --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"mindie-agent debug: unknown subcommand: {sub}",
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Choose one of: {', '.join(dispatch)}.",
                    input_repair=(hint,),
                ),
                as_json=True,
            )
        sys.stderr.write(f"mindie-agent debug: unknown subcommand: {sub}\n")
        return EXIT_USAGE_ERROR
    return handler(rest)
