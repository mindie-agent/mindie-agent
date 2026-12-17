# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI entrypoints for `mindie-agent check {checkpoint, comm, env, fabric, preflight}` on `core/cli_kit.py`.

[Role] Parse command-line options for zero-NPU checkpoint, environment, and combined preflight
checks and emit canonical `mindie.result/1` JSON envelopes or compact human text.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports.
- Uses `core/cli_kit.py` (`AgentArgumentParser`, `--schema`, `--input-file`, `emit_tool_result`,
  `emit_error_result`) with zero raw stderr under `--json`.
- Unified exit codes `{0, 1, 2, 3, 4, 10, 11, 130}`: `0`=valid/ok/warning, `3`=domain conflict/invalid,
  `2`=CLI usage/input error, `1`=I/O or scan failure.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure thin CLI dispatch.
[Side-Effect Policy] Writes only to stdout/stderr (plus optional >16 KiB spill via `cli_kit`).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace

from mindie_agent.check.api import (
    CheckpointPreflightReport,
    CommCheckReport,
    EnvCheckReport,
    PreflightCombinedReport,
)
from mindie_agent.check.checkpoint import check_checkpoint, parse_target_and_path
from mindie_agent.check.env_check import ENV_VALIDATORS, check_comm, check_env
from mindie_agent.check.fabric import DEFAULT_PORT, check_fabric
from mindie_agent.check.hccl_shm import DEFAULT_SHM_DIR
from mindie_agent.contracts.fabric import FabricPreflightResult
from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    InputPayloadError,
    apply_input_file_defaults,
    emit_error_result,
    emit_tool_result,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    resolve_subparser,
    scan_cli_modes,
)
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult, build_error_result
from mindie_agent.remote.api import RemoteError

__all__ = (
    "cmd_checkpoint",
    "cmd_comm",
    "cmd_env",
    "cmd_fabric",
    "cmd_preflight",
    "main",
)


def _format_checkpoint_text(report: CheckpointPreflightReport) -> str:
    lines = [
        f"checkpoint: {report.model_dir} ({'VALID' if report.valid else 'INVALID'})",
        f"  weight totals {'complete' if report.weight_totals_complete else 'incomplete'}",
        (
            f"  shards={report.shard_count} total={report.total_weight_gib:.2f} GiB "
            f"per_die={report.estimated_per_die_weight_gib:.2f} GiB "
            f"(tp={report.tp_size}, ep={report.ep_size})"
        ),
    ]
    if report.hardware_arch is not None or report.quantization_schemes:
        schemes = ",".join(report.quantization_schemes[:4]) if report.quantization_schemes else "-"
        arch_txt = (
            f"{report.hardware_arch} ({report.hardware_arch_source})"
            if report.hardware_arch is not None
            else "auto-undetected"
        )
        compat = {True: "yes", False: "NO", None: "unchecked"}[report.hardware_compatible]
        lines.append(
            f"  quant_family={report.quantization_family} schemes=[{schemes}] "
            f"hardware={arch_txt} compatible={compat}"
        )
    if report.hbm_weight_limit_bytes is not None:
        fit = {True: "fits", False: "exceeds", None: "undetermined"}[report.fits_hbm]
        lines.append(f"  HBM fit {fit} (95% limit {report.hbm_weight_limit_bytes:,} B)")
    if report.head_dim is not None:
        lines.append(
            f"  head_dim={report.head_dim} elem_bytes={report.head_dim_elem_bytes} "
            f"ub_32b_aligned={report.ub_32b_aligned}"
        )
    for issue in report.issues:
        lines.append(f"  [{issue.severity.upper()}] {issue.code}: {issue.detail}")
        if issue.remediation:
            lines.append(f"    -> {issue.remediation}")
    return "\n".join(lines) + "\n"


def _format_env_text(report: EnvCheckReport) -> str:
    target_label = report.target or "local"
    lines = [
        f"env ({report.framework} @ {target_label}): {report.status.upper()}",
    ]
    if report.stack_inventory is not None:
        stack = report.stack_inventory
        lines.append(f"  python={stack.python_version} ({stack.python_executable})")
        if stack.packages:
            pkg_tokens = [
                f"{p.name}=={p.version}"
                + (f"[editable@{p.git_head}]" if p.editable and p.git_head else ("[editable]" if p.editable else (f"@{p.git_head}" if p.git_head else "")))
                for p in stack.packages
            ]
            lines.append("  packages: " + ", ".join(pkg_tokens))
        if stack.toolchains:
            lines.append("  toolchains: " + ", ".join(name for name, _ in stack.toolchains))
        if stack.pip_index_url:
            lines.append(f"  pip_index: {stack.pip_index_url}")
    if report.network_probe is not None:
        net = report.network_probe
        if net.offline:
            lines.append("  network: OFFLINE (MINDIE_OFFLINE enabled)")
        else:
            lines.append(f"  network ({net.elapsed_ms} ms):")
            for ep in net.endpoints:
                lat = f" {ep.latency_ms}ms" if ep.latency_ms is not None else ""
                lines.append(f"    {ep.name} ({ep.host}:{ep.port}): {ep.status}{lat}")
            if net.recommended_mirrors:
                lines.append(
                    "  recommended_mirrors: "
                    + ", ".join(f"{k}={v}" for k, v in net.recommended_mirrors)
                )
    for issue in (*report.conflicts, *report.warnings):
        lines.append(f"  [{issue.severity.upper()}] {issue.code}: {issue.detail}")
        if issue.remediation:
            lines.append(f"    -> {issue.remediation}")
    if report.recommended_env:
        lines.append("  recommended_env:")
        for key, val in report.recommended_env:
            lines.append(f"    export {key}={val}")
    return "\n".join(lines) + "\n"


def _format_preflight_text(report: PreflightCombinedReport) -> str:
    parts = [_format_env_text(report.env)]
    if report.checkpoint is not None:
        parts.append(_format_checkpoint_text(report.checkpoint))
    return "".join(parts)


def _build_checkpoint_parser(
    parser: AgentArgumentParser | None = None,
) -> AgentArgumentParser:
    if parser is None:
        parser = AgentArgumentParser(
            prog="mindie-agent check checkpoint",
            description="Zero-NPU 8-byte safetensors header checkpoint preflight.",
        )
    parser.add_argument(
        "model_spec",
        nargs="?",
        default=None,
        help="Local checkpoint dir or <target>:<remote_dir>.",
    )
    parser.add_argument("--target", default=None, help="Optional remote target alias.")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size (>=1).")
    parser.add_argument("--ep", type=int, default=1, help="Expert parallel size (>=1).")
    parser.add_argument("--dtype", default=None, help="Override activation/attention dtype.")
    parser.add_argument(
        "--per-die-hbm-gb",
        type=float,
        default=None,
        help="Per-die HBM capacity in decimal GB for the fit check.",
    )
    parser.add_argument(
        "--arch",
        "--hardware",
        dest="hardware_arch",
        default=None,
        help="Override target Ascend family or SoC (e.g. A2, A3, A5, Ascend950DT; auto-detected via machines.json or npu-smi info).",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_env_parser(
    parser: AgentArgumentParser | None = None,
) -> AgentArgumentParser:
    if parser is None:
        parser = AgentArgumentParser(
            prog="mindie-agent check env",
            description="Zero-NPU Ascend runtime environment & /dev/shm/hccl* preflight.",
        )
    parser.add_argument("target", nargs="?", default=None, help="Optional remote target alias.")
    parser.add_argument(
        "--target",
        dest="target_flag",
        default=None,
        help="Optional remote target alias (alternative to positional target).",
    )
    parser.add_argument(
        "--framework",
        default="vllm-ascend",
        choices=tuple(sorted(ENV_VALIDATORS)),
        help="Target inference framework ruleset.",
    )
    parser.add_argument("--pid", type=int, default=None, help="Inspect /proc/<pid>/environ.")
    parser.add_argument(
        "--check-shm",
        action="store_true",
        help="Perform read-only /dev/shm/hccl* hygiene scan.",
    )
    parser.add_argument(
        "--shm-dir",
        default=DEFAULT_SHM_DIR,
        help="Override shared-memory directory (read-only).",
    )
    parser.add_argument("--enforce-eager", action="store_true", help="Mark eager mode active.")
    parser.add_argument(
        "--enable-custom-ops", action="store_true", help="Mark AscendC custom ops active."
    )
    parser.add_argument("--multi-node", action="store_true", help="Mark multi-node deployment.")
    parser.add_argument(
        "--enable-sleep-mode", action="store_true", help="Mark CaMem sleep mode active."
    )
    parser.add_argument(
        "--dynamic-shape-or-moe",
        action="store_true",
        help="Mark dynamic-shape or MoE workload active.",
    )
    parser.add_argument(
        "--network",
        action="store_true",
        dest="check_network",
        help="Run fast bounded parallel reachability probe for git, model hubs, and pip mirrors.",
    )
    parser.add_argument(
        "--network-timeout",
        type=float,
        default=1.5,
        help="Per-endpoint timeout in seconds for --network (0.2-10.0, default 1.5).",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_comm_parser(parser: AgentArgumentParser | None = None) -> AgentArgumentParser:
    if parser is None:
        parser = AgentArgumentParser(
            prog="mindie-agent check comm",
            description="Read-only Ascend communication readiness checks.",
        )
    parser.add_argument("--target", help="Optional remote target alias.")
    parser.add_argument("--pid", type=int, help="Inspect the environment of a live process.")
    parser.add_argument("--rank", type=int, help="Override RANK.")
    parser.add_argument("--local-rank", type=int, help="Override LOCAL_RANK.")
    parser.add_argument("--world-size", type=int, help="Override WORLD_SIZE.")
    parser.add_argument("--master-addr", help="Override MASTER_ADDR.")
    parser.add_argument("--master-port", type=int, help="Override MASTER_PORT.")
    parser.add_argument("--interface", "--nic", help="Override HCCL_SOCKET_IFNAME.")
    parser.add_argument("--multi-node", action="store_true", help="Require non-loopback communication settings.")
    parser.add_argument("--input-file", help="JSON input file (or '-') supplying option defaults.")
    parser.add_argument("--no-shm", action="store_true", help="Skip shared-memory inspection.")
    parser.add_argument("--shm-dir", default=DEFAULT_SHM_DIR, help="Shared-memory directory to inspect.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_fabric_parser(parser: AgentArgumentParser | None = None) -> AgentArgumentParser:
    if parser is None:
        parser = AgentArgumentParser(prog="mindie-agent check fabric")
    parser.description = "Inspect the local Ascend 950 fabric, host resources and TCP port pair."
    parser.add_argument("--rootinfo", help="Explicit HCCL rootinfo v2 path. A missing file fails.")
    parser.add_argument("--device-id", type=int, default=0, help="Physical device ID (default 0).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Check local TCP port and port+2 (default {DEFAULT_PORT}).")
    parser.add_argument("--input-file", help="JSON input file (or '-') supplying option defaults.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_preflight_parser(
    parser: AgentArgumentParser | None = None,
) -> AgentArgumentParser:
    if parser is None:
        parser = AgentArgumentParser(
            prog="mindie-agent check preflight",
            description="Combined zero-NPU Ascend environment and optional checkpoint preflight.",
        )
    parser.add_argument("--target", default=None, help="Optional remote target alias.")
    parser.add_argument("--model", default=None, help="Optional model checkpoint directory.")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size (>=1).")
    parser.add_argument("--ep", type=int, default=1, help="Expert parallel size (>=1).")
    parser.add_argument("--dtype", default=None, help="Override activation/attention dtype.")
    parser.add_argument(
        "--per-die-hbm-gb",
        type=float,
        default=None,
        help="Per-die HBM capacity in decimal GB for the fit check.",
    )
    parser.add_argument(
        "--arch",
        "--hardware",
        dest="hardware_arch",
        default=None,
        help="Override target Ascend family or SoC (e.g. A2, A3, A5, Ascend950DT; auto-detected via machines.json or npu-smi info).",
    )
    parser.add_argument(
        "--framework",
        default="vllm-ascend",
        choices=tuple(sorted(ENV_VALIDATORS)),
        help="Target inference framework ruleset.",
    )
    parser.add_argument("--pid", type=int, default=None, help="Inspect /proc/<pid>/environ.")
    parser.add_argument(
        "--check-shm",
        action="store_true",
        help="Perform read-only /dev/shm/hccl* hygiene scan.",
    )
    parser.add_argument(
        "--shm-dir",
        default=DEFAULT_SHM_DIR,
        help="Override shared-memory directory (read-only).",
    )
    parser.add_argument("--enforce-eager", action="store_true", help="Mark eager mode active.")
    parser.add_argument(
        "--enable-custom-ops", action="store_true", help="Mark AscendC custom ops active."
    )
    parser.add_argument("--multi-node", action="store_true", help="Mark multi-node deployment.")
    parser.add_argument(
        "--enable-sleep-mode", action="store_true", help="Mark CaMem sleep mode active."
    )
    parser.add_argument(
        "--dynamic-shape-or-moe",
        action="store_true",
        help="Mark dynamic-shape or MoE workload active.",
    )
    parser.add_argument(
        "--network",
        action="store_true",
        dest="check_network",
        help="Run fast bounded parallel reachability probe for git, model hubs, and pip mirrors.",
    )
    parser.add_argument(
        "--network-timeout",
        type=float,
        default=1.5,
        help="Per-endpoint timeout in seconds for --network (0.2-10.0, default 1.5).",
    )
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
        prog="mindie-agent check",
        description="Zero-NPU Ascend checkpoint, environment, and communication readiness checks.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    sub = parser.add_subparsers(dest="subcommand")
    _build_checkpoint_parser(sub.add_parser("checkpoint", help="8-byte safetensors header checkpoint preflight.", description="8-byte safetensors header checkpoint preflight."))
    _build_env_parser(sub.add_parser("env", help="Ascend runtime environment & /dev/shm/hccl* preflight.", description="Ascend runtime environment & /dev/shm/hccl* preflight."))
    _build_comm_parser(sub.add_parser("comm", help="Read-only communication readiness."))
    _build_fabric_parser(sub.add_parser("fabric", help="Local Ascend 950 physical fabric preflight."))
    _build_preflight_parser(sub.add_parser("preflight", help="Combined environment + optional checkpoint preflight.", description="Combined environment + optional checkpoint preflight."))
    return parser


_PRECONNECT_SSH_255_NEEDLES: tuple[str, ...] = (
    "ssh_255_preconnect",
    "ssh_255_non_pubkey",
    "ssh_connect_refused",
    "ssh_connect_uncertain",
    "tcp_unreachable",
    "ssh_name_resolution_failed",
    "ssh_host_key_verification_failed",
    "connection refused",
    "connection timed out",
    "operation timed out",
    "could not resolve hostname",
    "name or service not known",
    "no route to host",
    "network is unreachable",
    "host key verification failed",
    "permission denied (publickey",
    "pubkey_auth_failed",
    "ssh_255",
)


def _emit_check_exception(exc: BaseException, *, as_json: bool) -> int:
    """Emit check CLI exceptions honestly; pre-connect ssh_255 never reports submission='uncertain'."""
    if isinstance(exc, (MindieCoreError, ValueError, OSError, KeyboardInterrupt)):
        return emit_error_result(exc, as_json=as_json)

    if not isinstance(exc, RemoteError):
        raise exc

    code = str(exc.code or "REMOTE_ERROR")
    details = exc.details if isinstance(exc.details, dict) else {}
    reason = str(details.get("reason", ""))
    combined_low = f"{code} {reason} {exc}".lower()
    is_ssh_255 = (
        details.get("exit_code") == 255
        or "ssh_255" in combined_low
        or code.lower().startswith("ssh_connect_")
    )
    is_post_ready = "post_ready" in combined_low
    is_preconnect_not_sent = (
        exc.submission_state is SubmissionState.NOT_SENT
        or (
            is_ssh_255
            and not is_post_ready
            and any(needle in combined_low for needle in _PRECONNECT_SSH_255_NEEDLES)
        )
    )

    remediation = ""
    reconcile = None
    retryable = False
    exit_code = ExitCode.RUNTIME_ERROR
    effect = EffectState.FAILED
    if is_preconnect_not_sent:
        effect = EffectState.NOT_APPLIED
        is_auth_fail = (
            "pubkey_auth" in combined_low
            or "pubkey_denied" in combined_low
            or "permission denied (publickey" in combined_low
            or "auth" in code.lower()
        )
        retryable = not is_auth_fail
        remediation = "Verify SSH host reachability, port, credentials, or run `mindie-agent remote auth`."
    elif exc.submission_state is SubmissionState.UNCERTAIN or exc.outcome is OutcomeState.UNKNOWN:
        exit_code = ExitCode.UNCERTAIN
        effect = EffectState.UNKNOWN
        remediation = "Inspect target state over native SSH before retrying."
        reconcile = getattr(exc, "reconcile_command", None)
        reconcile = (reconcile.strip() if isinstance(reconcile, str) else "") or remediation

    error = MindieCoreError(
        str(exc), error_code=code, exit_code=exit_code, reportable=False,
        remediation=remediation, effect_state=effect, retryable=retryable,
        reconcile_command=reconcile,
    )
    result = build_error_result(error, op_id=generate_op_id())
    if effect is EffectState.FAILED:
        result = replace(result, submission=exc.submission_state)
    return emit_tool_result(result, as_json=as_json)


def _combine_model_spec(model_spec: str, target: str | None) -> str:
    parsed_tgt, parsed_path = parse_target_and_path(model_spec)
    if target is None or not str(target).strip():
        return model_spec
    clean_target = str(target).strip()
    if clean_target == "local":
        if parsed_tgt is not None:
            raise InputPayloadError(
                f"Conflicting target selectors: --target 'local' conflicts with remote model "
                f"host {parsed_tgt!r} in {model_spec!r}.",
                error_code="CONFLICTING_TARGET_SELECTORS",
                remediation=(
                    f"Use a single target: either `--target {parsed_tgt} --model {parsed_path}` "
                    f"or `--model {parsed_tgt}:{parsed_path}` without `--target local`."
                ),
                input_repair=(
                    InputRepairHint(
                        field="target",
                        problem=f"--target local conflicts with {parsed_tgt}:{parsed_path}",
                        expected="A single matching target or omitted --target",
                        suggestion="Omit `--target local` or pass a local path with `--target local`.",
                        example=f"mindie-agent check preflight --target {parsed_tgt} --model {parsed_path} --json",
                    ),
                ),
            )
        return model_spec
    if parsed_tgt is not None:
        if parsed_tgt != clean_target:
            raise InputPayloadError(
                f"Conflicting target selectors: --target {clean_target!r} conflicts with model "
                f"host {parsed_tgt!r} in {model_spec!r}.",
                error_code="CONFLICTING_TARGET_SELECTORS",
                remediation=(
                    f"Specify one consistent host: `--target {clean_target} --model {parsed_path}` "
                    f"or `--target {parsed_tgt} --model {parsed_path}`."
                ),
                input_repair=(
                    InputRepairHint(
                        field="model",
                        problem=f"--target {clean_target!r} conflicts with --model {parsed_tgt!r}:...",
                        expected=f"Bare path or matching {clean_target}:{parsed_path}",
                        suggestion="Use one target across --target and --model.",
                        example=f"mindie-agent check preflight --target {clean_target} --model {parsed_path} --json",
                    ),
                ),
            )
        return model_spec
    return f"{clean_target}:{model_spec}"


def cmd_checkpoint(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent check checkpoint`."""
    return _run_check(_build_checkpoint_parser(), argv, _check_checkpoint)


def _check_checkpoint(ns: argparse.Namespace, as_json: bool) -> int:
    if not ns.model_spec:
        raise InputPayloadError(
            "Missing required argument: model_spec",
            error_code="INVALID_ARGUMENTS",
            remediation="Provide a local checkpoint dir or <target>:<remote_dir> (or set model_spec in --input-file).",
            input_repair=(
                InputRepairHint(
                    field="model_spec",
                    problem="Missing required model_spec",
                    expected="Local path or <target>:<remote_dir>",
                    suggestion="Pass model_spec positionally or via --input-file.",
                    example="mindie-agent check checkpoint /path/to/model --tp 2 --json",
                ),
            ),
        )
    effective_spec = _combine_model_spec(str(ns.model_spec), ns.target)
    report = check_checkpoint(
        effective_spec,
        tp_size=int(ns.tp),
        ep_size=int(ns.ep),
        dtype=ns.dtype,
        per_die_hbm_gb=ns.per_die_hbm_gb,
        hardware_arch=ns.hardware_arch,
    )

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED if report.valid else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=not report.valid,
        exit_code=ExitCode.OK if report.valid else ExitCode.DOMAIN_GATE_3,
        error_code=None if report.valid else "CHECKPOINT_PREFLIGHT_FAILED",
        message=(
            None if report.valid else
            f"Checkpoint preflight found {len(report.issues)} issue(s)." if as_json else
            _format_checkpoint_text(report).rstrip()
        ),
        remediation=(
            report.issues[0].remediation
            if (not report.valid and report.issues and report.issues[0].remediation)
            else None
        ),
        reportable=False,
        effect_state=EffectState.COMPLETED if report.valid else EffectState.FAILED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_checkpoint_text)


def cmd_comm(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent check comm`."""
    return _run_check(_build_comm_parser(), argv, _check_comm)


def _format_comm_text(report: CommCheckReport) -> str:
    lines = [f"comm ({report.target or 'local'}) {report.status.upper()}"]
    for observation in report.observations:
        lines.append(f"  {observation.item} [{observation.status}] {' '.join(observation.evidence)}")
        if observation.issue is not None:
            lines.append(f"    {observation.issue.detail} {observation.issue.remediation}")
    return "\n".join(lines)


def _check_comm(ns: argparse.Namespace, as_json: bool) -> int:
    overrides = {
        key: str(value) for key, value in (
            ("RANK", ns.rank), ("LOCAL_RANK", ns.local_rank), ("WORLD_SIZE", ns.world_size),
            ("MASTER_ADDR", ns.master_addr), ("MASTER_PORT", ns.master_port),
            ("HCCL_SOCKET_IFNAME", ns.interface),
        ) if value is not None
    }
    report = check_comm(
        target=ns.target, pid=ns.pid, multi_node=ns.multi_node,
        check_shm=not ns.no_shm, shm_dir=ns.shm_dir, env_overrides=overrides,
    )
    invalid = report.status == "invalid"
    result = ToolResult(
        outcome=OutcomeState.FAILED if invalid else OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=invalid,
        exit_code=ExitCode.DOMAIN_GATE_3 if invalid else ExitCode.OK,
        error_code="COMM_PREFLIGHT_FAILED" if invalid else None,
        message=(_format_comm_text(report) if not as_json else "Communication preflight found conflicts.") if invalid else None,
        reportable=False,
        effect_state=EffectState.FAILED if invalid else EffectState.COMPLETED,
    )
    return emit_tool_result(result, as_json=as_json, text_renderer=_format_comm_text, read_only=True)


def cmd_fabric(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent check fabric`."""
    return _run_check(_build_fabric_parser(), argv, _check_fabric)


def _format_fabric_text(result: FabricPreflightResult) -> str:
    evidence = result.topology.evidence
    lines = [
        f"fabric {result.topology.kind} {'READY' if result.valid else 'INVALID'}",
        f"  physical_device={evidence.physical_device_id} board={evidence.dcmi_board_id or 'unknown'}"
        f" graph={evidence.graph_kind} consensus={evidence.consensus}",
        f"  dcmi_stage={evidence.dcmi_stage} dcmi_return_code={evidence.dcmi_return_code}",
        f"  free_1g_hugepages={evidence.free_hugepages_1g} ports={result.port_pair}"
        f" occupied={result.occupied_ports} unverified={result.unverified_ports}",
        *(f"  {reason}" for reason in dict.fromkeys(evidence.reasons + result.reasons)),
    ]
    for advisory in result.advisories:
        lines.append(f"  [ADVISORY] {advisory}")
    if result.recommended_env:
        lines.append("  recommended_env:")
        for key, val in result.recommended_env:
            lines.append(f"    export {key}={val}")
    return "\n".join(lines)


def _check_fabric(ns: argparse.Namespace, as_json: bool) -> int:
    report = check_fabric(ns.rootinfo, port=ns.port, physical_device_id=ns.device_id)
    result = ToolResult(
        outcome=OutcomeState.SUCCEEDED if report.valid else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=not report.valid,
        exit_code=ExitCode.OK if report.valid else ExitCode.DOMAIN_GATE_3,
        error_code=None if report.valid else "FABRIC_PREFLIGHT_FAILED",
        message=None if report.valid else (
            ", ".join(report.reasons) if as_json else _format_fabric_text(report)
        ),
        reportable=False,
        effect_state=EffectState.COMPLETED if report.valid else EffectState.FAILED,
    )
    return emit_tool_result(result, as_json=as_json, text_renderer=_format_fabric_text, read_only=True)


def cmd_env(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent check env`."""
    return _run_check(_build_env_parser(), argv, _check_env)


def _check_env(ns: argparse.Namespace, as_json: bool) -> int:
    resolved_target = ns.target_flag if ns.target_flag is not None else ns.target
    if resolved_target == "local":
        resolved_target = None
    report = check_env(
        target=resolved_target,
        framework=str(ns.framework),
        pid=ns.pid,
        check_shm=bool(ns.check_shm),
        shm_dir=ns.shm_dir,
        enforce_eager=bool(ns.enforce_eager),
        enable_custom_ops=bool(ns.enable_custom_ops),
        multi_node=bool(ns.multi_node),
        enable_sleep_mode=bool(ns.enable_sleep_mode),
        dynamic_shape_or_moe=bool(ns.dynamic_shape_or_moe),
        check_network=bool(ns.check_network),
        network_timeout_s=float(ns.network_timeout),
    )

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED if report.valid else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=not report.valid,
        exit_code=ExitCode.OK if report.valid else ExitCode.DOMAIN_GATE_3,
        error_code=None if report.valid else "ENV_PREFLIGHT_FAILED",
        message=(
            None
            if report.valid
            else (
                f"Environment preflight found {len(report.conflicts)} conflict(s)."
                if as_json
                else _format_env_text(report).rstrip()
            )
        ),
        remediation=(
            report.conflicts[0].remediation
            if (not report.valid and report.conflicts and report.conflicts[0].remediation)
            else None
        ),
        reportable=False,
        effect_state=EffectState.COMPLETED if report.valid else EffectState.FAILED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_env_text)


def cmd_preflight(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent check preflight`."""
    return _run_check(_build_preflight_parser(), argv, _check_preflight)


def _check_preflight(ns: argparse.Namespace, as_json: bool) -> int:
    effective_model_spec: str | None = None
    if ns.model:
        effective_model_spec = _combine_model_spec(str(ns.model), ns.target)
    if ns.target == "local":
        resolved_target: str | None = None
    elif ns.target:
        resolved_target = str(ns.target)
    elif effective_model_spec is not None:
        resolved_target, _ = parse_target_and_path(effective_model_spec)
    else:
        resolved_target = None

    env_report = check_env(
        target=resolved_target,
        framework=str(ns.framework),
        pid=ns.pid,
        check_shm=bool(ns.check_shm),
        shm_dir=ns.shm_dir,
        enforce_eager=bool(ns.enforce_eager),
        enable_custom_ops=bool(ns.enable_custom_ops),
        multi_node=bool(ns.multi_node),
        enable_sleep_mode=bool(ns.enable_sleep_mode),
        dynamic_shape_or_moe=bool(ns.dynamic_shape_or_moe),
        check_network=bool(ns.check_network),
        network_timeout_s=float(ns.network_timeout),
    )
    ckpt_report: CheckpointPreflightReport | None = None
    if effective_model_spec is not None:
        ckpt_report = check_checkpoint(
            effective_model_spec,
            tp_size=int(ns.tp),
            ep_size=int(ns.ep),
            dtype=ns.dtype,
            per_die_hbm_gb=ns.per_die_hbm_gb,
            hardware_arch=ns.hardware_arch,
        )

    valid = env_report.valid and (ckpt_report.valid if ckpt_report is not None else True)
    combined = PreflightCombinedReport(
        schema="mindie-preflight/1",
        valid=valid,
        target=resolved_target,
        env=env_report,
        checkpoint=ckpt_report,
    )
    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED if valid else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=combined,
        submission=SubmissionState.COMMITTED,
        is_error=not valid,
        exit_code=ExitCode.OK if valid else ExitCode.DOMAIN_GATE_3,
        error_code=None if valid else "PREFLIGHT_FAILED",
        message=(
            None
            if valid
            else (
                "Combined preflight checks reported blocking errors."
                if as_json
                else _format_preflight_text(combined).rstrip()
            )
        ),
        reportable=False,
        effect_state=EffectState.COMPLETED if valid else EffectState.FAILED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_preflight_text)


_CHECK_HANDLERS = {
    "fabric": _check_fabric,
    "checkpoint": _check_checkpoint, "comm": _check_comm, "env": _check_env, "preflight": _check_preflight,
}


def _run_check(
    parser: AgentArgumentParser,
    argv: Sequence[str] | None,
    handler: Callable[[argparse.Namespace, bool], int] | None = None,
) -> int:
    reconfigure_stdio_utf8()
    args = list(sys.argv[1:] if argv is None else argv)
    as_json, _ = scan_cli_modes(args)
    leaf = resolve_subparser(parser, args)
    if isinstance(leaf, AgentArgumentParser):
        # Argparse passes child parsers only the arguments after the subcommand.
        leaf._agent_json_mode = as_json
    ns = parse_with_exit_guard(parser, args)
    if isinstance(ns, int):
        return ns
    as_json = as_json or ns.as_json
    if handler is None:
        handler = _CHECK_HANDLERS.get(ns.subcommand)
    try:
        if handler is None:
            if not as_json:
                parser.print_usage()
                return 0
            raise InputPayloadError(
                "Missing check subcommand (expected checkpoint, comm, env, fabric, or preflight).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent check --schema'.",
            )
        if ns.input_file is not None:
            apply_input_file_defaults(leaf, ns, ns.input_file, cli_argv=args)
        return handler(ns, as_json)
    except TimeoutError:
        raise
    except (MindieCoreError, RemoteError, ValueError, OSError, KeyboardInterrupt) as exc:
        return _emit_check_exception(exc, as_json=as_json)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch Check commands with the shared JSON and schema flags."""
    return _run_check(_build_root_parser(), argv)
