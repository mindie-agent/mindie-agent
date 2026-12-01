# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified Layer-3 CLI surface for `mindie[-agent] workflow <subcommand>`.

[Role] Exposes all 10 resumable workflow subcommands (`profile-capture`, `calibrate-stack`,
`model-advisor`, `model-ceiling`, `status`, `list`, `inspect`, `resume`, `reconcile`, `abort`)
on `core.cli_kit` with canonical `mindie.result/1` JSON output, zero-I/O `mindie-cli-schema/1`,
and standard structured exit codes `{0, 1, 2, 3, 4, 10, 11, 130}`.
[Invariants]
- Strictly lazy imports of sibling workflow runners (`profile_capture`, `calibrate_stack`,
  `model_advisor`, `model_ceiling`) and `mindie_profiler.abi.hardware_presets` inside `def`.
- Zero `torch` / `torch_npu` / `mindie_sim` imports; zero `_data/` mutations.
- `status`, `list`, `inspect`, `--dry-run`, `--schema`, and `--help` perform 0 disk writes
  (including zero spill file creation even when `$MINDIE_DATA_HOME/campaigns` does not exist).
- `--json` errors emit a single valid `mindie.result/1` line on stdout with empty stderr.
- Every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Thin CLI dispatch; delegates locking and cancellation to `CampaignKernel`.
[Side-Effect Policy] Read-only subcommands and `--dry-run`/`--schema`/`--help` never touch disk.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from mindie_agent.core.cli_kit import (
    EXIT_USAGE_ERROR,
    AgentArgumentParser,
    InputPayloadError,
    emit_error_result,
    emit_tool_result,
    normalize_exit_code,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    scan_cli_modes,
    write_parser_schema,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    CampaignNotFoundError,
    CampaignReconcileRequiredError,
    CampaignSpec,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    ReconcileResult,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    ValidatedModelTarget,
    abort_campaign,
    inspect_campaign,
    list_campaigns,
    reconcile_unit,
    resolve_campaigns_root,
    status_campaign,
    validate_workflow_model_target,
)

__all__ = (
    "SUBCOMMANDS",
    "build_root_parser",
    "main",
)

SUBCOMMANDS: tuple[str, ...] = (
    "profile-capture",
    "calibrate-stack",
    "model-advisor",
    "model-ceiling",
    "status",
    "list",
    "inspect",
    "resume",
    "reconcile",
    "abort",
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHAPE_PAIR_RE = re.compile(r"^\s*(\d+)\s*[xX:]\s*(\d+)\s*$")
_NO_SPILL_THRESHOLD: int = SUMMARY_MAX_BYTES + 4096
_PROFILE_CAPTURE_MODES: tuple[str, ...] = (
    "msprof",
    "offline_msprof",
    "framework_torch_npu",
    "cann9_mspti_fast",
    "cann9_aclprof_deep",
    "online_http",
)
_CALIBRATE_PROFILES: tuple[str, ...] = ("quick", "standard", "full")
_CEILING_DEPLOYMENT_MODES: tuple[str, ...] = (
    "colocated",
    "pd_disaggregated",
    "pd_prefill",
    "pd_decode",
    "compare_colocated_vs_pd",
)
_CEILING_STACKS: tuple[str, ...] = ("vllm-ascend", "mindie-llm", "sglang", "ideal-target")
_CEILING_SOLVE_MODES: tuple[str, ...] = ("analytical", "modeling", "simulation")
_WORKFLOW_TYPE_CHOICES: tuple[str, ...] = tuple(item.value for item in WorkflowType)
_CAMPAIGN_STATE_CHOICES: tuple[str, ...] = tuple(item.value for item in CampaignState)
_RESOLVED_STATE_MAP: Mapping[str, UnitState] = {
    "succeeded": UnitState.SUCCEEDED,
    "retryable": UnitState.FAILED_RETRYABLE,
    "failed_retryable": UnitState.FAILED_RETRYABLE,
    "terminal": UnitState.FAILED_TERMINAL,
    "failed_terminal": UnitState.FAILED_TERMINAL,
}
_SIM_UNAVAILABLE_REMEDIATION = (
    "Causal simulation engine (mindie_sim) is unavailable in this environment. "
    "Run `mindie workflow model-advisor` for analytical HBM/parallelism sizing, "
    "or pass explicit `--analytical-preview` / `--analytical-only` for standalone pure-CPU roofline lower bounds."
)
_ROOT_USAGE = (
    "usage: mindie-agent workflow <subcommand> [options]\n\n"
    "Resumable Ascend NPU engineering workflows.\n\n"
    "subcommands:\n"
    "  profile-capture  Resumable offline/CANN9/HTTP profiling capture and analysis\n"
    "  calibrate-stack  Resumable Framework x CANN x SKU calibration bundle pipeline\n"
    "  model-advisor    Zero-tensor-I/O safetensors scan, HBM budget, and launch sheets\n"
    "  model-ceiling    Pure-CPU theoretical roofline / causal SLA & PD Pareto ceiling\n"
    "  status           Read-only campaign status snapshot (0 disk writes)\n"
    "  list             Read-only list of campaigns under state-dir (0 disk writes)\n"
    "  inspect          Read-only campaign stages/units/attempts inspector (0 disk writes)\n"
    "  resume           Resume an interrupted or partial campaign with zero duplicate work\n"
    "  reconcile        Resolve an UNKNOWN_EXTERNAL unit with explicit operator evidence\n"
    "  abort            Abort a campaign cleanly while preserving completed receipts\n"
)


class _WorkflowArgumentParser(AgentArgumentParser):
    """AgentArgumentParser routing help and usage messages cleanly to injected stdio streams."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        if not message:
            return
        if file is sys.stderr:
            target = sys.stderr if self._agent_stderr is None else self._agent_stderr
        elif file is None or file is sys.stdout:
            target = sys.stdout if self._agent_stdout is None else self._agent_stdout
        else:
            target = file
        target.write(message)


def _has_explicit_flag(argv: Sequence[str], *flags: str) -> bool:
    """Return True if any of `flags` (or `<flag>=...`) was explicitly supplied before `--`."""
    flag_set = set(flags)
    prefixes = tuple(f"{flag}=" for flag in flags)
    for tok in argv:
        if tok == "--":
            break
        if tok in flag_set or tok.startswith(prefixes):
            return True
    return False


def _validate_identifier(value: str, *, field_name: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise InputPayloadError(
            f"Invalid {field_name}: {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Use an alphanumeric {field_name} containing only [A-Za-z0-9._-] without '..'.",
            input_repair=(
                InputRepairHint(
                    field=field_name,
                    problem=f"Invalid {field_name}: {value!r}",
                    expected="Alphanumeric identifier without path separators or '..'",
                    suggestion=f"Pass a valid {field_name}.",
                ),
            ),
        )
    return cleaned


def _validate_positive_int(value: int | None, *, flag: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or value < 1:
        raise InputPayloadError(
            f"{flag} must be an integer >= 1, got {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Pass a positive integer for {flag}.",
            input_repair=(
                InputRepairHint(
                    field=flag,
                    problem=f"Invalid value {value!r}",
                    expected="integer >= 1",
                    suggestion=f"Provide {flag} 1 or greater.",
                ),
            ),
        )
    return int(value)


def _validate_positive_float(value: float | None, *, flag: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise InputPayloadError(
            f"{flag} must be a finite number > 0, got {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Pass a positive finite number for {flag}.",
            input_repair=(
                InputRepairHint(
                    field=flag,
                    problem=f"Invalid value {value!r}",
                    expected="finite number > 0",
                    suggestion=f"Provide a positive value for {flag}.",
                ),
            ),
        )
    return float(value)


def _resolve_resume_option(
    raw_resume: bool | str,
    campaign_id: str | None,
) -> tuple[bool, str | None]:
    resolved_id = _validate_identifier(campaign_id, field_name="--campaign-id") if campaign_id else None
    if isinstance(raw_resume, str):
        resume_id = _validate_identifier(raw_resume, field_name="--resume")
        if resolved_id is not None and resolved_id != resume_id:
            raise InputPayloadError(
                f"Conflicting --campaign-id ({resolved_id!r}) and --resume ({resume_id!r}).",
                error_code="INVALID_ARGUMENTS",
                remediation="Specify the same campaign ID or omit one of the flags.",
            )
        return True, resume_id
    return bool(raw_resume), resolved_id


def _parse_shapes_arg(raw_shapes: str) -> list[dict[str, Any]]:
    text = raw_shapes.strip()
    if not text:
        raise InputPayloadError(
            "--shapes must not be empty.",
            error_code="INVALID_ARGUMENTS",
            remediation="Pass shapes as '1x1024,4x2048' or a JSON array of shape objects.",
        )
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InputPayloadError(
                f"Invalid JSON in --shapes: {exc.msg}",
                error_code="INVALID_ARGUMENTS",
                remediation="Pass valid JSON array (e.g. '[{\"batch\":1,\"seq\":1024}]') or '1x1024,4x2048'.",
            ) from exc
        if not isinstance(loaded, list) or not all(isinstance(item, dict) for item in loaded):
            raise InputPayloadError(
                "--shapes JSON payload must be a list of objects.",
                error_code="INVALID_ARGUMENTS",
                remediation="Pass a JSON list of shape dicts or comma-separated '<batch>x<seq>' pairs.",
            )
        return loaded

    parsed: list[dict[str, Any]] = []
    for part in text.split(","):
        match = _SHAPE_PAIR_RE.match(part)
        if match is None:
            raise InputPayloadError(
                f"Invalid shape token {part!r} in --shapes.",
                error_code="INVALID_ARGUMENTS",
                remediation="Use '<batch>x<seq>' comma-separated pairs (e.g. '1x1024,4x2048') or JSON.",
            )
        batch, seq = int(match.group(1)), int(match.group(2))
        if batch < 1 or seq < 1:
            raise InputPayloadError(
                f"Shape dimensions must be >= 1, got {part!r}.",
                error_code="INVALID_ARGUMENTS",
                remediation="Provide positive batch and sequence lengths.",
            )
        parsed.append({"batch": batch, "seq": seq})
    return parsed


def _parse_resolved_state(raw_value: str) -> UnitState:
    key = raw_value.strip().lower()
    mapped = _RESOLVED_STATE_MAP.get(key)
    if mapped is None:
        raise InputPayloadError(
            f"Invalid --resolved state: {raw_value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation="Use one of: succeeded, retryable, terminal (or SUCCEEDED, FAILED_RETRYABLE, FAILED_TERMINAL).",
            input_repair=(
                InputRepairHint(
                    field="--resolved",
                    problem=f"Unsupported resolved state {raw_value!r}",
                    expected="succeeded | retryable | terminal",
                    suggestion="Pass --resolved succeeded, --resolved retryable, or --resolved terminal.",
                    example="mindie-agent workflow reconcile <id> --unit <u1> --resolved retryable --evidence '...'",
                ),
            ),
        )
    return mapped


def _parse_state_filter(raw_value: str) -> str:
    upper = raw_value.strip().upper()
    if upper not in _CAMPAIGN_STATE_CHOICES:
        raise argparse.ArgumentTypeError(
            f"invalid campaign state: {raw_value!r} (choose from {', '.join(_CAMPAIGN_STATE_CHOICES)})"
        )
    return upper


def _resolve_summary_out_path(
    out_arg: Path | None,
    summary_out_arg: Path | None,
) -> Path | None:
    """Resolve kernel summary JSON path cleanly separated from bundle/report --out directories."""
    from mindie_agent.integrations.context import guard_resource_write

    if summary_out_arg is not None:
        return guard_resource_write(summary_out_arg)
    if out_arg is None:
        return None
    out_p = guard_resource_write(out_arg)
    if out_p.suffix.lower() == ".json":
        return out_p.parent / "summary.json"
    return out_p / "summary.json"


def _add_common_output_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-dir", type=Path, default=None, help="Override campaigns state directory.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit canonical mindie.result/1 JSON.")
    parser.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 manifest and exit.")


def _build_profile_capture_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow profile-capture",
        description="Resumable Ascend profiling capture (msprof, torch_npu, CANN 9.x MSPTI/aclprof, online HTTP).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--spec", default=None, help="Path to YAML/JSON mindie-profile-capture-spec/1 file.")
    p.add_argument("--mode", choices=_PROFILE_CAPTURE_MODES, default=None, help="Capture mode override.")
    p.add_argument("--host", "--target", dest="host", default=None, help="Target host alias or 'local'.")
    p.add_argument("--command", default=None, help="Workload command string to profile.")
    p.add_argument("--endpoint", default=None, help="Online server endpoint URL for online_http capture.")
    p.add_argument("--shapes", default=None, help="Shapes grid ('1x1024,4x2048' or JSON list).")
    p.add_argument("--out", "--output", dest="out", type=Path, default=None, help="Output directory for captured traces.")
    p.add_argument("--summary-out", type=Path, default=None, help="Explicit output path for campaign summary JSON.")
    p.add_argument("--campaign-id", "--campaign", dest="campaign_id", default=None, help="Explicit campaign identifier.")
    p.add_argument("--resume", nargs="?", const=True, default=False, help="Resume existing campaign.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed units (>=1).")
    p.add_argument("--dry-run", action="store_true", help="Validate plan and cache hits with 0 disk/NPU writes.")
    _add_common_output_flags(p)
    return p


def _build_calibrate_stack_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow calibrate-stack",
        description="Resumable Framework x CANN x SKU silicon calibration publishing user-space calibration_bundle/1.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--framework", default="vllm-ascend", help="Target inference framework (e.g. vllm-ascend@0.11).")
    p.add_argument("--cann", default="auto", help="CANN version tag or 'auto'.")
    p.add_argument("--sku", "--skus", dest="sku", default="auto", help="Target Ascend chip SKU or 'auto'.")
    p.add_argument("--host", "--target", dest="host", default="local", help="Target Ascend host alias or 'local'.")
    p.add_argument("--profile", choices=_CALIBRATE_PROFILES, default="quick", help="Calibration sweep depth.")
    p.add_argument("--out", "--output", dest="out", type=Path, default=None, help="Output directory for portable calibration bundle.")
    p.add_argument("--summary-out", type=Path, default=None, help="Explicit output path for campaign summary JSON.")
    p.add_argument(
        "--allow-cross-sku-overlay",
        action="store_true",
        help="Explicitly allow cross-SKU calibration overlay (emits warning provenance).",
    )
    p.add_argument(
        "--with-1layer",
        action="store_true",
        default=None,
        help="Enable Stage 4 1-layer subgraph capture (overrides profile default).",
    )
    p.add_argument(
        "--s4-capture-cmd",
        default=None,
        help="Workload capture command for Stage 4 1-layer alignment (supports {output_dir}, {plan_path}, {archetype}).",
    )
    p.add_argument(
        "--s4-trace-dir",
        type=Path,
        default=None,
        help="Existing profiler trace directory or alignment JSON file to ingest into Stage 4.",
    )
    p.add_argument(
        "--enable-phase-b",
        action="store_true",
        default=None,
        help="Enable Stage 5 simulation reconciliation (overrides profile default).",
    )
    p.add_argument(
        "--require-sim-alignment",
        action="store_true",
        default=False,
        help="Fail Stage 5 cleanly if zero matched baseline comparisons exist instead of falling back to empirical-only output.",
    )
    p.add_argument("--campaign-id", "--campaign", dest="campaign_id", default=None, help="Explicit campaign identifier.")
    p.add_argument("--resume", nargs="?", const=True, default=False, help="Resume existing campaign.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed units (>=1).")
    p.add_argument("--from-stage", default=None, help="Invalidate and re-run from the named stage ID.")
    p.add_argument("--dry-run", action="store_true", help="Validate calibration plan with 0 disk/NPU writes.")
    _add_common_output_flags(p)
    return p


def _build_model_advisor_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow model-advisor",
        description="Zero-tensor-I/O checkpoint inspection, per-rank HBM attribution, and deployment launch sheets.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--model", default=None, help="Local/remote model directory or config.json path.")
    p.add_argument("--host", default=None, help="Optional remote host alias for 1-RTT SSH checkpoint header scan.")
    p.add_argument(
        "--target",
        default="auto",
        help="Compute execution target for causal simulation: 'auto' (remote-first when available), 'local', or host alias.",
    )
    p.add_argument(
        "--force-local",
        "--local",
        dest="force_local",
        action="store_true",
        help="Override heavy local workload guard and run causal simulation locally (RAM/swap breaker still enforced).",
    )
    p.add_argument("--sku", "--skus", dest="sku", default="Ascend910B4-1", help="Target Ascend chip SKU or alias.")
    p.add_argument("--sku-memory-gb", type=float, default=None, help="Explicit per-die HBM capacity in GiB.")
    p.add_argument(
        "--num-cards",
        "--num-devices",
        dest="num_cards",
        type=int,
        default=8,
        help="Number of Ascend dies per node (>=1).",
    )
    p.add_argument("--num-nodes", type=int, default=1, help="Number of nodes (>=1).")
    p.add_argument("--max-model-len", type=int, default=4096, help="Maximum context length in tokens (>=1).")
    p.add_argument("--max-num-seqs", type=int, default=64, help="Maximum concurrent sequences (>=1).")
    p.add_argument("--dtype", default="auto", help="Weight/activation dtype or 'auto'.")
    p.add_argument("--quant", default="auto", help="Quantization recipe override or 'auto'.")
    p.add_argument(
        "--kv-dtype",
        "--kv-cache-dtype",
        dest="kv_dtype",
        default="auto",
        help="KV-cache dtype override or 'auto'.",
    )
    p.add_argument("--stack", default="vllm-ascend", help="Target serving stack (vllm-ascend, mindie-llm, sglang).")
    p.add_argument(
        "--calibration-bundle",
        type=Path,
        default=None,
        help="Optional user-space calibration_bundle.v1.json file or directory (auto-discovered if omitted).",
    )
    p.add_argument(
        "--no-auto-calibration",
        action="store_true",
        help="Disable automatic calibration bundle discovery under $MINDIE_DATA_HOME/calibrations/.",
    )
    p.add_argument(
        "--allow-cross-sku-overlay",
        action="store_true",
        help="Explicitly allow applying a mismatched-SKU calibration bundle (stamps warning provenance).",
    )
    p.add_argument(
        "--deployment-mode",
        default="colocated",
        help="Deployment topology mode (colocated, pd_disaggregated, pd_prefill, pd_decode).",
    )
    p.add_argument(
        "--analytical-only",
        "--analytical-preview",
        dest="analytical_only",
        action="store_true",
        help="Force fast analytical HBM/roofline ranking without running causal simulation.",
    )
    p.add_argument(
        "--allow-unverified-model",
        action="store_true",
        help="Explicitly allow an unverified bare model identifier not listed in the model catalog.",
    )
    p.add_argument(
        "--out",
        "--output",
        dest="out",
        type=Path,
        default=None,
        help="Output directory for advisor report & launch sheets.",
    )
    p.add_argument("--summary-out", type=Path, default=None, help="Explicit output path for campaign summary JSON.")
    p.add_argument("--campaign-id", "--campaign", dest="campaign_id", default=None, help="Explicit campaign identifier.")
    p.add_argument("--resume", nargs="?", const=True, default=False, help="Resume existing campaign.")
    p.add_argument("--dry-run", action="store_true", help="Validate plan with 0 disk/NPU writes.")
    _add_common_output_flags(p)
    return p


def _build_model_ceiling_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow model-ceiling",
        description="Pure-CPU theoretical roofline and causal SLA/PD Pareto ceiling evaluation.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--model", default=None, help="Model ID, local checkpoint/config.json, or model_blueprint.v1.json.")
    p.add_argument("--sku", default=None, help="Target Ascend chip SKU or alias (default: Ascend910B4-1 if --skus omitted).")
    p.add_argument("--skus", default=None, help="Comma-separated Ascend chip SKUs or aliases for multi-SKU Pareto comparison.")
    p.add_argument(
        "--target",
        "--host",
        dest="target",
        default="auto",
        help="Compute execution target: 'auto' (remote-first CPU pool when available), 'local', or host alias.",
    )
    p.add_argument(
        "--force-local",
        "--local",
        dest="force_local",
        action="store_true",
        help="Override heavy local workload guard and run multi-cell search locally (RAM/swap breaker still enforced).",
    )
    p.add_argument(
        "--deployment-mode",
        default="colocated",
        help="Explicit deployment mode: colocated, pd_disaggregated, pd_prefill, pd_decode, or compare_colocated_vs_pd ('auto' forbidden).",
    )
    p.add_argument(
        "--num-devices",
        "--num-cards",
        dest="num_devices",
        default="8",
        help="Comma-separated positive Ascend die counts (default: '8').",
    )
    p.add_argument("--contexts", default=None, help="Comma-separated 'PROMPT:OUTPUT' pairs (e.g. '4096:1024,32768:2048').")
    p.add_argument("--ttft-sla-ms", default=None, help="Comma-separated TTFT SLA targets in ms.")
    p.add_argument("--tpot-sla-ms", default=None, help="Comma-separated TPOT SLA targets in ms.")
    p.add_argument("--quant", default="from-blueprint", help="Weight quantization recipe override or 'from-blueprint'.")
    p.add_argument(
        "--kv-cache-dtype",
        "--kv-dtype",
        dest="kv_cache_dtype",
        default="auto",
        help="KV-cache dtype override or 'auto'.",
    )
    p.add_argument("--stack", choices=_CEILING_STACKS, default="vllm-ascend", help="Target serving stack.")
    p.add_argument(
        "--solve-mode",
        choices=_CEILING_SOLVE_MODES,
        default="modeling",
        help="Ceiling solver mode: analytical, modeling (default), or simulation.",
    )
    p.add_argument(
        "--calibration-bundle",
        type=Path,
        default=None,
        help="Optional user-space calibration_bundle.v1.json file or directory (auto-discovered if omitted).",
    )
    p.add_argument(
        "--no-auto-calibration",
        action="store_true",
        help="Disable automatic calibration bundle discovery under $MINDIE_DATA_HOME/calibrations/.",
    )
    p.add_argument(
        "--allow-cross-sku-overlay",
        action="store_true",
        help="Explicitly allow applying a mismatched-SKU calibration bundle (stamps warning provenance).",
    )
    p.add_argument(
        "--analytical-preview",
        "--analytical-only",
        dest="analytical_preview",
        action="store_true",
        help="Explicit opt-in for pure-CPU analytical roofline lower bounds (skips causal simulation).",
    )
    p.add_argument(
        "--allow-unverified-model",
        action="store_true",
        help="Explicitly allow an unverified bare model identifier not listed in the model catalog.",
    )
    p.add_argument(
        "--out",
        "--output",
        dest="out",
        type=Path,
        default=None,
        help="Output file or directory for ceiling report.",
    )
    p.add_argument("--summary-out", type=Path, default=None, help="Explicit output path for campaign summary JSON.")
    p.add_argument("--campaign-id", "--campaign", dest="campaign_id", default=None, help="Explicit campaign identifier.")
    p.add_argument("--resume", nargs="?", const=True, default=False, help="Resume existing model-ceiling campaign.")
    p.add_argument("--retry-failed", action="store_true", help="Re-queue FAILED_RETRYABLE cells when resuming.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed cells (>=1).")
    p.add_argument("--dry-run", action="store_true", help="Compute preview with 0 disk writes.")
    _add_common_output_flags(p)
    return p


def _build_status_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow status",
        description="Read-only campaign status snapshot (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to inspect.")
    _add_common_output_flags(p)
    return p


def _build_list_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow list",
        description="Read-only campaign listing under --state-dir or $MINDIE_DATA_HOME/campaigns (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--workflow-type", choices=_WORKFLOW_TYPE_CHOICES, default=None, help="Filter by workflow type.")
    p.add_argument(
        "--state",
        type=_parse_state_filter,
        choices=_CAMPAIGN_STATE_CHOICES,
        default=None,
        help="Filter by aggregate campaign state.",
    )
    p.add_argument("--limit", type=int, default=50, help="Maximum number of campaigns to return (>=1).")
    _add_common_output_flags(p)
    return p


def _build_inspect_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow inspect",
        description="Read-only detailed campaign stage, unit, attempt, and artifact inspection (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to inspect.")
    p.add_argument("--unit", default=None, help="Optional single work-unit ID filter.")
    p.add_argument("--stage", default=None, help="Optional stage ID filter.")
    p.add_argument("--failed-only", action="store_true", help="Return only failed or unknown units.")
    _add_common_output_flags(p)
    return p


def _build_resume_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow resume",
        description="Resume an existing campaign by ID with zero duplicate execution on cached units.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to resume.")
    p.add_argument("--retry-failed", action="store_true", help="Re-queue FAILED_RETRYABLE units.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed units (>=1).")
    p.add_argument("--from-stage", default=None, help="Invalidate and re-run from the named stage ID.")
    p.add_argument(
        "--reconcile-confirmed",
        action="store_true",
        help="Confirm operator reconciliation before resuming campaigns with reconciled external state.",
    )
    p.add_argument(
        "--target",
        default=None,
        help="Optional compute placement override for model-advisor/model-ceiling resume ('auto', 'local', or host alias).",
    )
    p.add_argument(
        "--force-local",
        "--local",
        dest="force_local",
        action="store_true",
        help="Override persisted placement to run locally on resume (model-advisor/model-ceiling).",
    )
    _add_common_output_flags(p)
    return p


def _build_reconcile_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow reconcile",
        description="Resolve an UNKNOWN_EXTERNAL unit with explicit operator evidence so --resume can proceed.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier containing the UNKNOWN_EXTERNAL unit.")
    p.add_argument("--unit", required=True, help="Work unit identifier in UNKNOWN_EXTERNAL state.")
    p.add_argument(
        "--resolved",
        required=True,
        help="Verified terminal/retryable state (succeeded|retryable|terminal).",
    )
    p.add_argument("--evidence", required=True, help="Non-empty audit evidence explaining verified external state.")
    _add_common_output_flags(p)
    return p


def _build_abort_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow abort",
        description="Abort a campaign cleanly while preserving completed receipts and artifacts.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to abort.")
    p.add_argument("--reason", default="aborted_by_user", help="Audit reason recorded on campaign abort.")
    _add_common_output_flags(p)
    return p


def build_root_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    """Build top-level parser exposing all 10 workflow subcommands for `--schema` and help."""
    root = _WorkflowArgumentParser(
        prog="mindie-agent workflow",
        description="Unified daemonless resumable Ascend NPU workflow CLI.",
        stdout=stdout,
        stderr=stderr,
    )
    root.add_argument("--json", action="store_true", dest="as_json", help="Emit canonical mindie.result/1 JSON.")
    root.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 manifest and exit.")
    subparsers = root.add_subparsers(dest="subcommand")
    for name in SUBCOMMANDS:
        subparsers.add_parser(name)
    return root


def _summary_to_tool_result(summary: CampaignSummary, *, op_id: str) -> ToolResult[dict[str, Any]]:
    payload = summary.to_dict()
    code = ExitCode(normalize_exit_code(summary.exit_code))
    if code is ExitCode.OK:
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.NOT_SENT if summary.dry_run else SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.NOT_APPLIED if summary.dry_run else EffectState.COMPLETED,
        )
    if summary.state is CampaignState.NEEDS_RECONCILE or code is ExitCode.UNCERTAIN:
        rec_cmd = (
            summary.reconcile_commands[0]
            if summary.reconcile_commands
            else f"mindie-agent workflow inspect {summary.campaign_id}"
        )
        return ToolResult(
            outcome=OutcomeState.UNKNOWN,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.UNCERTAIN,
            is_error=True,
            exit_code=ExitCode.UNCERTAIN,
            error_code=summary.error_code or "UNKNOWN_EXTERNAL_RECONCILE_REQUIRED",
            message=summary.message or f"Campaign {summary.campaign_id} requires external reconciliation.",
            remediation=f"Verify external state and reconcile before resuming: {rec_cmd}",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.UNKNOWN,
            reconcile_command=rec_cmd,
            retryable=False,
        )
    if code is ExitCode.DOMAIN_GATE_3:
        resume_hint = summary.resume_command or f"mindie-agent workflow resume {summary.campaign_id}"
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.COMMITTED,
            is_error=True,
            exit_code=ExitCode.DOMAIN_GATE_3,
            error_code=summary.error_code or "CAMPAIGN_PARTIAL_RETRYABLE",
            message=summary.message or f"Campaign {summary.campaign_id} stopped with retryable/pending units.",
            remediation=f"Resume with `{resume_hint} --retry-failed`.",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.FAILED,
            retryable=True,
        )
    if code is ExitCode.CANCELLED:
        resume_hint = summary.resume_command or f"mindie-agent workflow resume {summary.campaign_id}"
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.COMMITTED,
            is_error=True,
            exit_code=ExitCode.CANCELLED,
            error_code=summary.error_code or "CAMPAIGN_INTERRUPTED",
            message=summary.message or f"Campaign {summary.campaign_id} interrupted cleanly.",
            remediation=f"Resume cleanly with `{resume_hint}`.",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.NOT_APPLIED,
            retryable=True,
        )
    return ToolResult(
        outcome=OutcomeState.FAILED,
        op_id=op_id,
        payload=payload,
        submission=SubmissionState.COMMITTED,
        is_error=True,
        exit_code=code,
        error_code=summary.error_code or "CAMPAIGN_FAILED_TERMINAL",
        message=summary.message or f"Campaign {summary.campaign_id} failed ({summary.state.value}).",
        remediation=f"Inspect failure details with `mindie-agent workflow inspect {summary.campaign_id}`.",
        reportable=code is ExitCode.RUNTIME_ERROR,
        receipt_unconfirmed=summary.receipt_unconfirmed,
        receipt_warning=summary.receipt_warning,
        effect_state=EffectState.FAILED,
        retryable=False,
    )


def _format_summary_text(payload: Mapping[str, Any]) -> str:
    counts = payload.get("counts") or {}
    cid_label = payload.get("campaign_id") or "<ephemeral-dry-run>"
    lines = [
        f"campaign: {cid_label} ({payload.get('workflow_type')}) state={payload.get('state')}",
        (
            f"  units: total={counts.get('total', 0)} succeeded={counts.get('succeeded', 0)} "
            f"pending={counts.get('pending', 0)} skipped={counts.get('skipped', 0)} "
            f"retryable={counts.get('failed_retryable', 0)} terminal={counts.get('failed_terminal', 0)} "
            f"unknown={counts.get('unknown_external', 0)}"
        ),
    ]
    if payload.get("message"):
        lines.append(f"  message: {payload['message']}")
    if payload.get("resume_command"):
        lines.append(f"  resume: {payload['resume_command']}")
    for cmd in payload.get("reconcile_commands") or ():
        lines.append(f"  reconcile: {cmd}")
    return "\n".join(lines) + "\n"


def _format_list_text(payload: Mapping[str, Any]) -> str:
    items = payload.get("campaigns") or []
    if not items:
        return f"No campaigns found under {payload.get('state_dir')}.\n"
    lines = [f"campaigns ({payload.get('returned', len(items))}/{payload.get('total', len(items))}):"]
    for item in items:
        counts = item.get("counts") or {}
        corrupt_tag = "  [CORRUPT]" if item.get("corrupt") else ""
        lines.append(
            f"  {item.get('campaign_id')}  type={item.get('workflow_type')}  "
            f"state={item.get('state')}  ok={counts.get('succeeded', 0)}/{counts.get('total', 0)}{corrupt_tag}"
        )
    return "\n".join(lines) + "\n"


def _format_inspect_text(payload: Mapping[str, Any]) -> str:
    camp = payload.get("campaign") or {}
    units = payload.get("units") or []
    lines = [
        f"campaign: {camp.get('campaign_id')} ({camp.get('workflow_type')}) state={camp.get('state')}",
        f"  stages={len(payload.get('stages') or [])} units={len(units)}",
    ]
    for unit in units:
        lines.append(
            f"  - {unit.get('unit_id')} [{unit.get('stage_id')}] state={unit.get('state')} "
            f"attempts={unit.get('attempt_count', 0)}"
        )
    return "\n".join(lines) + "\n"


def _format_reconcile_text(payload: Mapping[str, Any]) -> str:
    return (
        f"reconciled: {payload.get('campaign_id')} unit={payload.get('unit_id')} "
        f"{payload.get('previous_state')} -> {payload.get('resolved_state')} "
        f"(campaign_state={payload.get('campaign_state')})\n"
    )


def _format_ceiling_preview_text(payload: Mapping[str, Any]) -> str:
    hw = payload.get("hardware") or {}
    rf = payload.get("roofline") or {}
    lines = [
        f"model-ceiling analytical preview (provenance={payload.get('provenance')}, causal_simulation=False)",
        f"  model: {payload.get('model', {}).get('model_id')} | sku: {hw.get('sku')} ({hw.get('arch')})",
        f"  hbm_bw_gbps={rf.get('hbm_bw_gbps')} | cube_tflops={rf.get('cube_tflops_by_dtype')}",
    ]
    for warn in payload.get("warnings") or ():
        lines.append(f"  warning: {warn}")
    return "\n".join(lines) + "\n"


def _bound_inspect_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Keep read-only inspect payloads strictly under SUMMARY_MAX_BYTES so zero spill writes occur."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) < SUMMARY_MAX_BYTES:
        return data

    bounded = dict(data)
    camp = dict(bounded.get("campaign") or {})
    if isinstance(camp.get("spec_canonical_json"), str) and len(camp["spec_canonical_json"]) > 1024:
        camp["spec_canonical_json"] = camp["spec_canonical_json"][:1024] + "...(truncated)"
    bounded["campaign"] = camp

    trimmed_units: list[dict[str, Any]] = []
    for unit in bounded.get("units") or []:
        item = dict(unit)
        for text_key in ("result_summary_json", "params_canonical_json", "last_error_message"):
            val = item.get(text_key)
            if isinstance(val, str) and len(val) > 512:
                item[text_key] = val[:512] + "...(truncated)"
        if "attempts" in item and isinstance(item["attempts"], list):
            item["attempts"] = [
                {
                    "attempt_id": att.get("attempt_id"),
                    "attempt_no": att.get("attempt_no"),
                    "state": att.get("state"),
                    "error_code": att.get("error_code"),
                    "duration_ms": att.get("duration_ms"),
                }
                for att in item["attempts"][-5:]
            ]
        trimmed_units.append(item)

    bounded["units"] = trimmed_units
    bounded["truncated"] = True
    while trimmed_units:
        encoded = json.dumps(bounded, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) < SUMMARY_MAX_BYTES - 1024:
            break
        trimmed_units.pop()
        bounded["units_omitted"] = int(bounded.get("units_omitted", 0)) + 1
    return bounded


def _import_workflow_callable(module_name: str, attr_name: str) -> Callable[..., CampaignSummary] | None:
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            return None
        raise
    fn = getattr(mod, attr_name, None)
    if not callable(fn):
        return None
    return fn


def _raise_module_unavailable(workflow_type: WorkflowType) -> None:
    raise PreconditionError(
        error_code="WORKFLOW_MODULE_UNAVAILABLE",
        message=f"Workflow implementation module for `{workflow_type.value}` is not installed.",
        remediation=(
            f"Ensure the `{workflow_type.value}` workflow module is present or register a runner in "
            "DEFAULT_WORKFLOW_REGISTRY."
        ),
    )


def _load_and_validate_calibration_bundle(
    bundle_path: Path,
    *,
    target_sku: str,
    allow_cross_sku_overlay: bool,
) -> tuple[dict[str, Any], list[str]]:
    from mindie_agent.workflows.calibrate_stack import admit_calibration_bundle

    overlay = admit_calibration_bundle(
        bundle_path, target_sku=target_sku, allow_cross_sku_overlay=allow_cross_sku_overlay,
    )
    overlay["cross_sku_warning"] = overlay["cross_sku_overlay"]
    overlay["overlay_provenance"] = "sim-builtin-baseline"
    return overlay, list(overlay["warnings"])


def _read_model_analytical_context(
    model_arg: str,
    *,
    validated: ValidatedModelTarget | None = None,
) -> dict[str, Any]:
    """Read-only zero-tensor-I/O inspection of optional local config.json or model_blueprint.v1.json."""
    if validated is not None and validated.source_kind in ("catalog", "remote_path", "unverified_identifier"):
        est_params: int | None = None
        est_flops: int | None = None
        if validated.source_kind == "catalog" and isinstance(validated.catalog_entry, Mapping):
            raw_b = validated.catalog_entry.get("active_params_b") or validated.catalog_entry.get("total_params_b")
            if isinstance(raw_b, (int, float)) and raw_b > 0:
                est_params = int(round(float(raw_b) * 1_000_000_000.0))
                est_flops = 2 * est_params
        return {
            "model_id": model_arg,
            "source_kind": validated.source_kind,
            "estimated_active_params": est_params,
            "estimated_flops_per_token": est_flops,
            "note": (
                "Validated model catalog identifier."
                if validated.source_kind == "catalog"
                else (
                    "Remote model path specification; reporting pure hardware roofline peaks without remote I/O."
                    if validated.source_kind == "remote_path"
                    else "Explicitly allowed unverified model identifier; reporting pure hardware roofline peaks."
                )
            ),
        }

    candidate = validated.resolved_path if (validated is not None and validated.resolved_path is not None) else Path(model_arg)
    if candidate.is_dir():
        bp_file = candidate / "model_blueprint.v1.json"
        cfg_file = candidate / "config.json"
        target = bp_file if bp_file.is_file() else (cfg_file if cfg_file.is_file() else None)
    elif candidate.is_file():
        target = candidate
    else:
        target = None

    if target is None:
        return {
            "model_id": model_arg,
            "source_kind": "identifier",
            "estimated_active_params": None,
            "estimated_flops_per_token": None,
            "note": "Symbolic model identifier; reporting pure hardware roofline peaks without fabricating model weights.",
        }

    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise InputPayloadError(
            f"Failed to read model metadata from {target}: {exc}",
            error_code="MODEL_METADATA_INVALID",
            remediation="Provide a readable config.json, model_blueprint.v1.json, or symbolic model ID.",
        ) from exc

    if not isinstance(data, dict):
        raise InputPayloadError(
            f"Model metadata file {target} must contain a JSON object.",
            error_code="MODEL_METADATA_INVALID",
        )

    schema = data.get("schema_version") or data.get("schema")
    if schema in ("mindie-model-blueprint/1", "mindie-workflow.model-blueprint/1"):
        wa = data.get("weight_accounting") if isinstance(data.get("weight_accounting"), Mapping) else {}
        active_params = wa.get("active_params_per_token") or wa.get("total_params")
        flops_per_tok = (2 * int(active_params)) if isinstance(active_params, (int, float)) and active_params > 0 else None
        return {
            "model_id": str(data.get("model_id") or model_arg),
            "source_kind": "model_blueprint",
            "metadata_path": str(target),
            "estimated_active_params": int(active_params) if active_params else None,
            "estimated_flops_per_token": flops_per_tok,
        }

    hidden = int(data.get("hidden_size") or 0)
    layers = int(data.get("num_hidden_layers") or 0)
    inter = int(data.get("intermediate_size") or (4 * hidden))
    if hidden > 0 and layers > 0:
        # Standard transformer linear-projection parameter estimate (attention QKVO + 3-matrix SwiGLU FFN).
        est_params = layers * (4 * hidden * hidden + 3 * hidden * inter)
        est_flops = 2 * est_params
        return {
            "model_id": str(data.get("model_type") or candidate.name or model_arg),
            "source_kind": "config_json",
            "metadata_path": str(target),
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "estimated_active_params": est_params,
            "estimated_flops_per_token": est_flops,
        }
    return {
        "model_id": str(data.get("model_type") or model_arg),
        "source_kind": "config_json",
        "metadata_path": str(target),
        "estimated_active_params": None,
        "estimated_flops_per_token": None,
    }


def _run_model_ceiling_analytical_preview(
    ns: argparse.Namespace,
    *,
    op_id: str,
) -> ToolResult[dict[str, Any]]:
    """Pure-CPU analytical roofline preview supporting single or multi-SKU `--skus A,B` (never claims causal simulation)."""
    if not ns.model or not str(ns.model).strip():
        raise InputPayloadError(
            "Missing required --model for `workflow model-ceiling --analytical-preview`.",
            error_code="INVALID_ARGUMENTS",
            remediation="Pass --model <model_id|model_dir|config.json|model_blueprint.v1.json>.",
            input_repair=(
                InputRepairHint(
                    field="--model",
                    problem="Missing required --model argument",
                    expected="Model identifier or local metadata path",
                    suggestion="Specify --model <path-or-id>.",
                    example="mindie-agent workflow model-ceiling --model demo-7b --sku Ascend910_9392 --analytical-preview --json",
                ),
            ),
        )

    validated_model = validate_workflow_model_target(
        str(ns.model),
        allow_unverified_model=bool(getattr(ns, "allow_unverified_model", False)),
        error_factory=lambda msg, *, error_code, remediation=None: InputPayloadError(
            msg, error_code=error_code, remediation=remediation
        ),
    )

    from mindie_agent.integrations.profiler_adapter import (
        calibration_chip_topology,
    )

    discover_fn = _import_workflow_callable(
        "mindie_agent.workflows.calibrate_stack",
        "discover_calibration_bundle",
    )

    raw_skus: list[str] = []
    if getattr(ns, "sku", None) and str(ns.sku).strip():
        raw_skus.extend(tok.strip() for tok in str(ns.sku).split(",") if tok.strip())
    if getattr(ns, "skus", None) and str(ns.skus).strip():
        raw_skus.extend(tok.strip() for tok in str(ns.skus).split(",") if tok.strip())
    if not raw_skus:
        raw_skus = ["Ascend910B4-1"]

    topos: list[Any] = []
    seen_canonical: set[str] = set()
    for raw_sku in raw_skus:
        try:
            resolved_topo = calibration_chip_topology(raw_sku)
        except ValueError as exc:
            raise InputPayloadError(
                str(exc),
                error_code="INVALID_SKU",
                remediation="Pass a supported Ascend SKU or alias (e.g. Ascend910B4-1, Ascend910_9392, Ascend950DT_9582).",
                input_repair=(
                    InputRepairHint(
                        field="--sku",
                        problem=str(exc),
                        expected="Declared Ascend SKU or alias (a2, a3, a5, Ascend910_9392, ...)",
                        suggestion="Use a declared Ascend SKU from ascend_hardware_presets.",
                    ),
                ),
            ) from exc
        if resolved_topo.sku not in seen_canonical:
            seen_canonical.add(resolved_topo.sku)
            topos.append(resolved_topo)

    model_info = _read_model_analytical_context(str(ns.model), validated=validated_model)
    est_flops = model_info.get("estimated_flops_per_token")
    est_params = model_info.get("estimated_active_params")
    auto_cal_enabled = not bool(getattr(ns, "no_auto_calibration", False))
    stack_name = str(getattr(ns, "stack", "vllm-ascend") or "vllm-ascend")

    warnings: list[str] = []
    per_sku_entries: list[dict[str, Any]] = []
    for cur_topo in topos:
        cur_bundle_path: Path | None = Path(ns.calibration_bundle) if ns.calibration_bundle is not None else None
        cur_auto = False
        if cur_bundle_path is None and auto_cal_enabled and discover_fn is not None:
            discovered = discover_fn(cur_topo.sku, framework=stack_name)
            if discovered is not None:
                cur_bundle_path = discovered
                cur_auto = True
        if cur_bundle_path is not None:
            cur_overlay, overlay_warnings = _load_and_validate_calibration_bundle(
                cur_bundle_path,
                target_sku=cur_topo.sku,
                allow_cross_sku_overlay=bool(ns.allow_cross_sku_overlay),
            )
            cur_overlay["auto_discovered"] = cur_auto
            if cur_auto:
                auto_msg = f"auto_calibration_bundle_loaded:{cur_bundle_path}"
                cur_overlay["warnings"] = [auto_msg, *list(cur_overlay.get("warnings") or ())]
                warnings.append(auto_msg)
            warnings.extend(overlay_warnings)
        else:
            cur_overlay = {
                "applied": False,
                "admitted": False,
                "auto_discovered": False,
                "bundle_path": None,
                "bundle_sku": None,
                "target_sku": cur_topo.sku,
                "cross_sku_warning": False,
                "overlay_provenance": None,
                "covered_families": [],
                "baseline_fallback_families": [],
                "warnings": [],
            }

        hbm_bytes_per_s = cur_topo.hbm_gbps * 1_000_000_000.0
        ridge_points = {
            dtype: round((tflops * 1e12) / hbm_bytes_per_s, 2)
            for dtype, tflops in sorted(cur_topo.cube_tflops_by_dtype.items())
            if hbm_bytes_per_s > 0.0 and tflops > 0.0
        }
        bf16_tflops = cur_topo.cube_tflops_by_dtype.get("bf16") or cur_topo.cube_tflops_by_dtype.get("fp16")
        ideal_token_compute_ms = (
            round((float(est_flops) / (bf16_tflops * 1e12)) * 1000.0, 4)
            if est_flops and bf16_tflops
            else None
        )
        ideal_token_hbm_bf16_ms = (
            round(((float(est_params) * 2.0) / hbm_bytes_per_s) * 1000.0, 4)
            if est_params and hbm_bytes_per_s > 0.0
            else None
        )
        per_sku_entries.append(
            {
                "sku": cur_topo.sku,
                "hardware": {
                    "sku": cur_topo.sku,
                    "arch": cur_topo.arch,
                    "dies_per_package": cur_topo.dies_per_package,
                    "aic_cores": cur_topo.aic_cores,
                    "aiv_cores": cur_topo.aiv_cores,
                    "clock_mhz": cur_topo.clock_mhz,
                    "l2_bytes_per_die": cur_topo.l2_bytes_per_die,
                    "source": cur_topo.source,
                },
                "roofline": {
                    "hbm_bw_gbps": cur_topo.hbm_gbps,
                    "cube_tflops_by_dtype": dict(sorted(cur_topo.cube_tflops_by_dtype.items())),
                    "vector_tflops_bf16": cur_topo.vector_tflops_bf16,
                    "ridge_point_flops_per_byte": ridge_points,
                    "ideal_single_die_compute_ms_per_token_bf16": ideal_token_compute_ms,
                    "ideal_single_die_hbm_ms_per_token_bf16": ideal_token_hbm_bf16_ms,
                },
                "calibration_overlay": cur_overlay,
            }
        )

    primary = per_sku_entries[0]
    report: dict[str, Any] = {
        "schema": "mindie-workflow.ceiling-analytical-preview/1",
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "provenance": "analytical-roofline",
        "engine_tier": "phase_a_analytical_preview",
        "confidence_tier": "analytical_lower_bound",
        "causal_simulation": False,
        "dev_zero_ctx_verified": True,
        "dry_run": bool(ns.dry_run),
        "model": model_info,
        "skus": [entry["sku"] for entry in per_sku_entries],
        "hardware": primary["hardware"],
        "roofline": primary["roofline"],
        "calibration_overlay": primary["calibration_overlay"],
        "per_sku": per_sku_entries,
        "warnings": warnings,
        "note": (
            "Analytical roofline lower bound only (NOT causal operator/graph simulation). "
            "Run without `--analytical-preview` for causal 4D efficiency and SLA/PD Pareto modeling."
        ),
    }

    if ns.dry_run:
        report["campaign_id"] = None
        report["persisted"] = False
        report["ephemeral_dry_run"] = True
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=report,
            submission=SubmissionState.NOT_SENT,
            is_error=False,
            exit_code=ExitCode.OK,
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )

    return _persist_analytical_preview(ns, report, sku=primary["sku"], op_id=op_id)


def _persist_analytical_preview(
    ns: argparse.Namespace,
    report: dict[str, Any],
    *,
    sku: str,
    op_id: str,
) -> ToolResult[dict[str, Any]]:
    """Persist non-dry-run analytical preview through CampaignKernel and optional --out."""
    campaign_id = _validate_identifier(ns.campaign_id, field_name="--campaign-id") if ns.campaign_id else None
    spec = CampaignSpec(
        workflow_type=WorkflowType.MODEL_CEILING,
        campaign_id=campaign_id,
        env_fingerprint_id=f"env-{sku.lower()}-analytical",
        stages=(StageSpec(stage_id="S1_ANALYTICAL_PREVIEW", stage_order=0),),
        units=(
            WorkUnitSpec(
                unit_id="analytical_roofline_preview",
                stage_id="S1_ANALYTICAL_PREVIEW",
                unit_order=0,
                params={
                    "model": str(ns.model),
                    "sku": sku,
                    "calibration_bundle": str(ns.calibration_bundle) if ns.calibration_bundle else None,
                    "allow_cross_sku_overlay": bool(ns.allow_cross_sku_overlay),
                },
            ),
        ),
    )

    def _exec_preview(ctx: UnitContext) -> UnitExecutionResult:
        out_art = ctx.work_dir / "ceiling_analytical_preview.json"
        atomic_write_text(out_art, json.dumps(report, indent=2, sort_keys=True) + "\n", mode=0o600)
        art = ctx.register_artifact(
            name="ceiling_analytical_preview",
            path=out_art,
            kind="ceiling_analytical_preview",
            schema_version="mindie-workflow.ceiling-analytical-preview/1",
        )
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={"provenance": "analytical-roofline", "sku": sku},
        )

    opts = WorkflowRunOptions(state_dir=ns.state_dir, campaign_id=campaign_id, dry_run=False)
    summary = CampaignKernel(state_dir=ns.state_dir).run(
        spec,
        _exec_preview,
        options=opts,
        install_signal_handlers=False,
    )
    report["campaign"] = summary.to_dict()

    receipt_warning = summary.receipt_warning
    receipt_unconfirmed = summary.receipt_unconfirmed
    if ns.out is not None:
        out_path = Path(ns.out)
        target_out = out_path if out_path.suffix.lower() == ".json" else out_path / "ceiling_analytical_preview.json"
        try:
            atomic_write_text(target_out, json.dumps(report, indent=2, sort_keys=True) + "\n", mode=0o600)
            report["output_path"] = str(target_out)
        except TimeoutError:
            raise
        except OSError as exc:
            warn = f"Failed to write --out mirror {target_out}: {type(exc).__name__}: {exc}"
            receipt_warning = f"{receipt_warning}; {warn}" if receipt_warning else warn
            receipt_unconfirmed = True

    return ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        receipt_unconfirmed=receipt_unconfirmed,
        receipt_warning=receipt_warning,
        effect_state=EffectState.COMPLETED,
    )


def _cmd_profile_capture(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_profile_capture_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        resume_flag, campaign_id = _resolve_resume_option(parsed.resume, parsed.campaign_id)
        if resume_flag and campaign_id is None:
            raise InputPayloadError(
                "--resume requires an explicit campaign ID (pass `--resume <campaign_id>` or `--campaign-id <id>`).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run `mindie-agent workflow list` and pass `--resume <campaign_id>`.",
            )
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")
        summary_out = _resolve_summary_out_path(parsed.out, parsed.summary_out)
        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=resume_flag,
            max_failures=max_failures,
            dry_run=bool(parsed.dry_run),
            out_path=summary_out,
        )
        kwargs: dict[str, Any] = {}
        if parsed.mode is not None:
            kwargs["mode"] = "msprof" if parsed.mode == "offline_msprof" else str(parsed.mode)
        if parsed.host is not None:
            kwargs["host"] = str(parsed.host)
        if parsed.command is not None:
            kwargs["command"] = str(parsed.command)
        if parsed.endpoint is not None:
            kwargs["endpoint"] = str(parsed.endpoint)
        if parsed.shapes is not None:
            kwargs["shapes"] = _parse_shapes_arg(str(parsed.shapes))
        if parsed.out is not None:
            kwargs["output_dir"] = str(parsed.out)

        has_explicit_spec_inputs = parsed.spec is not None or any(
            k in kwargs for k in ("mode", "host", "command", "endpoint", "shapes")
        )
        if resume_flag and campaign_id is not None and not has_explicit_spec_inputs:
            cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
            existing = status_campaign(cdir)
            if existing is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            if existing.workflow_type is not WorkflowType.PROFILE_CAPTURE:
                raise CampaignSpecMismatchError(
                    campaign_id,
                    f"existing campaign has workflow_type={existing.workflow_type.value!r}, expected 'profile-capture'",
                    error_code="CAMPAIGN_WORKFLOW_MISMATCH",
                )
            resumer = _import_workflow_callable("mindie_agent.workflows.profile_capture", "resume_profile_capture")
            if resumer is not None:
                summary = resumer(campaign_id, options=options)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.PROFILE_CAPTURE):
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.PROFILE_CAPTURE)(
                    options, {"campaign_id": campaign_id, "resume": True}
                )
            else:
                _raise_module_unavailable(WorkflowType.PROFILE_CAPTURE)
                raise AssertionError("unreachable")
        else:
            runner = _import_workflow_callable("mindie_agent.workflows.profile_capture", "run_profile_capture")
            if runner is not None:
                summary = runner(parsed.spec, options=options, **kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.PROFILE_CAPTURE):
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.PROFILE_CAPTURE)(
                    options, {"spec": parsed.spec, **kwargs}
                )
            else:
                _raise_module_unavailable(WorkflowType.PROFILE_CAPTURE)
                raise AssertionError("unreachable")
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=threshold,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_calibrate_stack(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_calibrate_stack_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        resume_flag, campaign_id = _resolve_resume_option(parsed.resume, parsed.campaign_id)
        if resume_flag and campaign_id is None:
            raise InputPayloadError(
                "--resume requires an explicit campaign ID (pass `--resume <campaign_id>` or `--campaign-id <id>`).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run `mindie-agent workflow list` and pass `--resume <campaign_id>`.",
            )
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")
        from_stage = _validate_identifier(parsed.from_stage, field_name="--from-stage") if parsed.from_stage else None
        summary_out = _resolve_summary_out_path(parsed.out, parsed.summary_out)
        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=resume_flag,
            max_failures=max_failures,
            from_stage=from_stage,
            dry_run=bool(parsed.dry_run),
            allow_cross_sku_overlay=bool(parsed.allow_cross_sku_overlay),
            out_path=summary_out,
        )
        call_kwargs: dict[str, Any] = {
            "framework": str(parsed.framework),
            "cann": str(parsed.cann),
            "sku": str(parsed.sku),
            "host": str(parsed.host),
            "profile": str(parsed.profile),
            "out_dir": parsed.out,
            "allow_cross_sku_overlay": bool(parsed.allow_cross_sku_overlay),
        }
        if parsed.with_1layer is not None:
            call_kwargs["with_1layer"] = bool(parsed.with_1layer)
        if parsed.s4_capture_cmd is not None:
            call_kwargs["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
        if parsed.s4_trace_dir is not None:
            call_kwargs["s4_trace_dir"] = parsed.s4_trace_dir
        if parsed.enable_phase_b is not None:
            call_kwargs["enable_phase_b"] = bool(parsed.enable_phase_b)
        if parsed.require_sim_alignment:
            call_kwargs["require_sim_alignment"] = True
        if resume_flag and campaign_id is not None:
            cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
            existing = status_campaign(cdir)
            if existing is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            if existing.workflow_type is not WorkflowType.CALIBRATE_STACK:
                raise CampaignSpecMismatchError(
                    campaign_id,
                    f"existing campaign has workflow_type={existing.workflow_type.value!r}, expected 'calibrate-stack'",
                    error_code="CAMPAIGN_WORKFLOW_MISMATCH",
                )
            resumer = _import_workflow_callable("mindie_agent.workflows.calibrate_stack", "resume_calibrate_stack")
            if resumer is not None:
                res_kwargs: dict[str, Any] = {"options": options}
                if parsed.out is not None:
                    res_kwargs["out_dir"] = parsed.out
                if parsed.with_1layer is not None:
                    res_kwargs["with_1layer"] = bool(parsed.with_1layer)
                if parsed.s4_capture_cmd is not None:
                    res_kwargs["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
                if parsed.s4_trace_dir is not None:
                    res_kwargs["s4_trace_dir"] = parsed.s4_trace_dir
                if parsed.enable_phase_b is not None:
                    res_kwargs["enable_phase_b"] = bool(parsed.enable_phase_b)
                if parsed.require_sim_alignment:
                    res_kwargs["require_sim_alignment"] = True
                summary = resumer(campaign_id, **res_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.CALIBRATE_STACK):
                reg_params: dict[str, Any] = {"campaign_id": campaign_id, "resume": True, "out_dir": parsed.out}
                if parsed.with_1layer is not None:
                    reg_params["with_1layer"] = bool(parsed.with_1layer)
                if parsed.s4_capture_cmd is not None:
                    reg_params["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
                if parsed.s4_trace_dir is not None:
                    reg_params["s4_trace_dir"] = parsed.s4_trace_dir
                if parsed.enable_phase_b is not None:
                    reg_params["enable_phase_b"] = bool(parsed.enable_phase_b)
                if parsed.require_sim_alignment:
                    reg_params["require_sim_alignment"] = True
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.CALIBRATE_STACK)(options, reg_params)
            else:
                _raise_module_unavailable(WorkflowType.CALIBRATE_STACK)
                raise AssertionError("unreachable")
        else:
            runner = _import_workflow_callable("mindie_agent.workflows.calibrate_stack", "run_calibrate_stack")
            if runner is not None:
                summary = runner(options=options, **call_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.CALIBRATE_STACK):
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.CALIBRATE_STACK)(options, call_kwargs)
            else:
                _raise_module_unavailable(WorkflowType.CALIBRATE_STACK)
                raise AssertionError("unreachable")
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=threshold,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_model_advisor(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_model_advisor_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        resume_flag, campaign_id = _resolve_resume_option(parsed.resume, parsed.campaign_id)
        if resume_flag and campaign_id is None:
            raise InputPayloadError(
                "--resume requires an explicit campaign ID (pass `--resume <campaign_id>` or `--campaign-id <id>`).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run `mindie-agent workflow list` and pass `--resume <campaign_id>`.",
            )
        sku_mem_gb = _validate_positive_float(parsed.sku_memory_gb, flag="--sku-memory-gb")
        num_cards = _validate_positive_int(parsed.num_cards, flag="--num-cards") or 8
        num_nodes = _validate_positive_int(parsed.num_nodes, flag="--num-nodes") or 1
        max_model_len = _validate_positive_int(parsed.max_model_len, flag="--max-model-len") or 4096
        max_num_seqs = _validate_positive_int(parsed.max_num_seqs, flag="--max-num-seqs") or 64

        if not parsed.model and not (resume_flag and campaign_id):
            raise InputPayloadError(
                "Missing required --model for `workflow model-advisor`.",
                error_code="INVALID_ARGUMENTS",
                remediation="Pass --model <local_dir|config.json|host:/remote/dir>.",
                input_repair=(
                    InputRepairHint(
                        field="--model",
                        problem="Missing required --model option",
                        expected="Local/remote model directory or config.json path",
                        suggestion="Specify --model <path>.",
                        example="mindie-agent workflow model-advisor --model /models/qwen3 --sku Ascend910B4-1 --json",
                    ),
                ),
            )

        summary_out = _resolve_summary_out_path(parsed.out, parsed.summary_out)
        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=resume_flag,
            dry_run=bool(parsed.dry_run),
            allow_cross_sku_overlay=bool(parsed.allow_cross_sku_overlay),
            out_path=summary_out,
        )
        call_kwargs: dict[str, Any] = {
            "model": parsed.model,
            "host": parsed.host,
            "target": str(parsed.target),
            "force_local": bool(parsed.force_local),
            "sku": str(parsed.sku),
            "sku_memory_gb": sku_mem_gb,
            "num_cards": num_cards,
            "num_nodes": num_nodes,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "dtype": str(parsed.dtype),
            "quant": str(parsed.quant),
            "kv_dtype": str(parsed.kv_dtype),
            "stack": str(parsed.stack),
            "calibration_bundle": parsed.calibration_bundle,
            "auto_calibration": not bool(parsed.no_auto_calibration),
            "allow_cross_sku_overlay": bool(parsed.allow_cross_sku_overlay),
            "deployment_mode": str(parsed.deployment_mode),
            "allow_unverified_model": bool(parsed.allow_unverified_model),
            "out_dir": parsed.out,
        }
        if parsed.analytical_only:
            call_kwargs["use_sim"] = False
        if resume_flag and campaign_id and not parsed.model:
            cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
            existing = status_campaign(cdir)
            if existing is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            if existing.workflow_type is not WorkflowType.MODEL_ADVISOR:
                raise CampaignSpecMismatchError(
                    campaign_id,
                    f"existing campaign has workflow_type={existing.workflow_type.value!r}, expected 'model-advisor'",
                    error_code="CAMPAIGN_WORKFLOW_MISMATCH",
                )
            resumer = _import_workflow_callable("mindie_agent.workflows.model_advisor", "resume_model_advisor")
            explicit_target = _has_explicit_flag(argv, "--target")
            explicit_local = _has_explicit_flag(argv, "--force-local", "--local")
            if resumer is not None:
                res_kwargs: dict[str, Any] = {
                    "options": options,
                }
                if explicit_target:
                    res_kwargs["target"] = str(parsed.target)
                if explicit_local:
                    res_kwargs["force_local"] = True
                if parsed.out is not None:
                    res_kwargs["out_dir"] = parsed.out
                if parsed.calibration_bundle is not None:
                    res_kwargs["calibration_bundle"] = parsed.calibration_bundle
                if parsed.no_auto_calibration:
                    res_kwargs["auto_calibration"] = False
                if parsed.allow_cross_sku_overlay:
                    res_kwargs["allow_cross_sku_overlay"] = True
                if parsed.analytical_only:
                    res_kwargs["use_sim"] = False
                if _has_explicit_flag(argv, "--deployment-mode"):
                    res_kwargs["deployment_mode"] = str(parsed.deployment_mode)
                summary = resumer(campaign_id, **res_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.MODEL_ADVISOR):
                reg_params: dict[str, Any] = {"campaign_id": campaign_id, "resume": True}
                if explicit_target:
                    reg_params["target"] = str(parsed.target)
                if explicit_local:
                    reg_params["force_local"] = True
                if parsed.out is not None:
                    reg_params["out_dir"] = parsed.out
                if parsed.calibration_bundle is not None:
                    reg_params["calibration_bundle"] = parsed.calibration_bundle
                if parsed.no_auto_calibration:
                    reg_params["auto_calibration"] = False
                if parsed.allow_cross_sku_overlay:
                    reg_params["allow_cross_sku_overlay"] = True
                if parsed.analytical_only:
                    reg_params["use_sim"] = False
                if _has_explicit_flag(argv, "--deployment-mode"):
                    reg_params["deployment_mode"] = str(parsed.deployment_mode)
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.MODEL_ADVISOR)(options, reg_params)
            else:
                _raise_module_unavailable(WorkflowType.MODEL_ADVISOR)
                raise AssertionError("unreachable")
        else:
            runner = _import_workflow_callable("mindie_agent.workflows.model_advisor", "run_model_advisor")
            if runner is not None:
                summary = runner(options=options, **call_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.MODEL_ADVISOR):
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.MODEL_ADVISOR)(options, call_kwargs)
            else:
                _raise_module_unavailable(WorkflowType.MODEL_ADVISOR)
                raise AssertionError("unreachable")
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    if as_json and res.payload is not None:
        report = next((artifact for artifact in summary.artifacts if artifact.kind == "advisor_report"), None)
        if report is not None:
            content = json.loads(Path(report.path).read_text(encoding="utf-8"))
            res.payload["calibration_overlay"] = content["calibration_overlay"]
    threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=threshold,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_model_ceiling(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_model_ceiling_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()

    try:
        if parsed.analytical_preview:
            res = _run_model_ceiling_analytical_preview(parsed, op_id=op_id)
            threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
            return emit_tool_result(
                res,
                as_json=as_json,
                text_renderer=_format_ceiling_preview_text,
                spill_threshold_bytes=threshold,
                stdout=stdout,
                stderr=stderr,
            )

        dep_mode = str(parsed.deployment_mode).strip().lower()
        if dep_mode not in _CEILING_DEPLOYMENT_MODES:
            problem = (
                "Explicit --deployment-mode='auto' is forbidden; model-ceiling never guesses deployment topology."
                if dep_mode == "auto"
                else f"Unsupported --deployment-mode={parsed.deployment_mode!r}."
            )
            raise InputPayloadError(
                problem,
                error_code="INVALID_DEPLOYMENT_MODE",
                remediation=f"Pass --deployment-mode with one of: {', '.join(_CEILING_DEPLOYMENT_MODES)}.",
                input_repair=(
                    InputRepairHint(
                        field="--deployment-mode",
                        problem=problem,
                        expected=" | ".join(_CEILING_DEPLOYMENT_MODES),
                        suggestion="Specify an explicit deployment mode such as --deployment-mode colocated.",
                    ),
                ),
            )

        resume_flag, campaign_id = _resolve_resume_option(parsed.resume, parsed.campaign_id)
        if resume_flag and campaign_id is None:
            raise InputPayloadError(
                "--resume requires an explicit campaign ID (pass `--resume <campaign_id>` or `--campaign-id <id>`).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run `mindie-agent workflow list` and pass `--resume <campaign_id>`.",
            )
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")

        def _emit_sim_unavailable() -> int:
            fail_res: ToolResult[None] = ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                payload=None,
                submission=SubmissionState.NOT_SENT,
                is_error=True,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="SIM_ENGINE_UNAVAILABLE",
                message="Causal simulation engine (`mindie_sim`) is required for `workflow model-ceiling`.",
                remediation=_SIM_UNAVAILABLE_REMEDIATION,
                reportable=False,
                effect_state=EffectState.NOT_APPLIED,
                original_error="SIM_ENGINE_UNAVAILABLE",
                retryable=False,
            )
            return emit_tool_result(
                fail_res,
                as_json=as_json,
                spill_threshold_bytes=_NO_SPILL_THRESHOLD,
                stdout=stdout,
                stderr=stderr,
            )

        summary_out = _resolve_summary_out_path(parsed.out, parsed.summary_out)
        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=resume_flag,
            retry_failed=bool(parsed.retry_failed),
            max_failures=max_failures,
            dry_run=bool(parsed.dry_run),
            allow_cross_sku_overlay=bool(parsed.allow_cross_sku_overlay),
            out_path=summary_out,
        )

        # Dispatch causal engine when installed; fail closed with exit 10 SIM_ENGINE_UNAVAILABLE if absent.
        if resume_flag and campaign_id is not None and not parsed.model:
            resumer = _import_workflow_callable("mindie_agent.workflows.model_ceiling", "resume_model_ceiling")
            if resumer is None:
                return _emit_sim_unavailable()
            cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
            existing = status_campaign(cdir)
            if existing is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            if existing.workflow_type is not WorkflowType.MODEL_CEILING:
                raise CampaignSpecMismatchError(
                    campaign_id,
                    f"existing campaign has workflow_type={existing.workflow_type.value!r}, expected 'model-ceiling'",
                    error_code="CAMPAIGN_WORKFLOW_MISMATCH",
                )
            res_kwargs: dict[str, Any] = {
                "options": options,
                "out_dir": parsed.out,
            }
            if _has_explicit_flag(argv, "--target", "--host"):
                res_kwargs["target"] = str(parsed.target)
            if _has_explicit_flag(argv, "--force-local", "--local"):
                res_kwargs["force_local"] = True
            summary = resumer(campaign_id, **res_kwargs)
        else:
            runner = _import_workflow_callable("mindie_agent.workflows.model_ceiling", "run_model_ceiling")
            if runner is None:
                return _emit_sim_unavailable()
            if not parsed.model or not str(parsed.model).strip():
                raise InputPayloadError(
                    "Missing required --model for `workflow model-ceiling`.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Pass --model <model_id|model_dir|config.json|model_blueprint.v1.json>.",
                    input_repair=(
                        InputRepairHint(
                            field="--model",
                            problem="Missing required --model argument",
                            expected="Model identifier or local metadata path",
                            suggestion="Specify --model <path-or-id>.",
                        ),
                    ),
                )
            sku_arg = str(parsed.sku) if parsed.sku is not None else (None if parsed.skus else "Ascend910B4-1")
            raw_quant = str(parsed.quant).strip()
            quant_val = None if raw_quant.lower() in ("", "from-blueprint", "auto", "none") else raw_quant
            raw_kv = str(parsed.kv_cache_dtype).strip()
            kv_cache_val = None if raw_kv.lower() in ("", "auto", "none") else raw_kv
            call_kwargs: dict[str, Any] = {
                "model": parsed.model,
                "sku": sku_arg,
                "skus": parsed.skus,
                "target": str(parsed.target),
                "force_local": bool(parsed.force_local),
                "deployment_mode": dep_mode,
                "num_devices": str(parsed.num_devices),
                "contexts": parsed.contexts,
                "quant": quant_val,
                "kv_cache_dtype": kv_cache_val,
                "stack": str(parsed.stack),
                "solve_mode": str(parsed.solve_mode),
                "calibration_bundle": parsed.calibration_bundle,
                "auto_calibration": not bool(parsed.no_auto_calibration),
                "allow_cross_sku_overlay": bool(parsed.allow_cross_sku_overlay),
                "allow_unverified_model": bool(parsed.allow_unverified_model),
                "out_dir": parsed.out,
                "options": options,
            }
            if parsed.ttft_sla_ms is not None:
                call_kwargs["ttft_sla_ms"] = str(parsed.ttft_sla_ms)
            if parsed.tpot_sla_ms is not None:
                call_kwargs["tpot_sla_ms"] = str(parsed.tpot_sla_ms)
            summary = runner(**call_kwargs)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=threshold,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_status(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_status_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        summary = status_campaign(cdir)
        if summary is None:
            raise CampaignNotFoundError(campaign_id, cdir)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=summary.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_list(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_list_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        limit = _validate_positive_int(parsed.limit, flag="--limit") or 50
        root = resolve_campaigns_root(parsed.state_dir)
        summaries = list_campaigns(
            parsed.state_dir,
            workflow_type=parsed.workflow_type,
            state=parsed.state,
        )
        sliced = [s.to_dict() for s in summaries[:limit]]
        payload: dict[str, Any] = {
            "schema": "mindie-workflow-list/1",
            "state_dir": str(root),
            "total": len(summaries),
            "returned": len(sliced),
            "truncated": len(summaries) > len(sliced),
            "campaigns": sliced,
        }
        while sliced:
            if len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) < SUMMARY_MAX_BYTES:
                break
            sliced.pop()
            payload["returned"] = len(sliced)
            payload["truncated"] = True
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=payload,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_list_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_inspect(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_inspect_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        unit_filter = _validate_identifier(parsed.unit, field_name="--unit") if parsed.unit else None
        stage_filter = _validate_identifier(parsed.stage, field_name="--stage") if parsed.stage else None
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        data = inspect_campaign(cdir, unit_id=unit_filter, include_attempts=True)
        if data is None:
            raise CampaignNotFoundError(campaign_id, cdir)
        if unit_filter is not None and not data["units"]:
            raise InputPayloadError(
                f"Work unit {unit_filter!r} not found in campaign {campaign_id!r}.",
                error_code="UNIT_NOT_FOUND",
                remediation=f"Run `mindie-agent workflow inspect {campaign_id}` without --unit to list units.",
            )
        units = list(data["units"])
        if stage_filter is not None:
            units = [u for u in units if u.get("stage_id") == stage_filter]
        if parsed.failed_only:
            units = [
                u
                for u in units
                if u.get("state") in ("FAILED_RETRYABLE", "FAILED_TERMINAL", "UNKNOWN_EXTERNAL")
            ]
        data["units"] = units
        bounded = _bound_inspect_payload(data)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=bounded,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_inspect_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_resume(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_resume_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")
        from_stage = _validate_identifier(parsed.from_stage, field_name="--from-stage") if parsed.from_stage else None
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        current = status_campaign(cdir)
        if current is None:
            raise CampaignNotFoundError(campaign_id, cdir)
        if current.unknown_unit_ids and not parsed.reconcile_confirmed:
            raise CampaignReconcileRequiredError(
                campaign_id,
                current.unknown_unit_ids,
                reconcile_command=current.reconcile_commands[0] if current.reconcile_commands else None,
            )

        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=True,
            retry_failed=bool(parsed.retry_failed),
            max_failures=max_failures,
            from_stage=from_stage,
            reconcile_confirmed=bool(parsed.reconcile_confirmed),
        )
        resume_routes: Mapping[WorkflowType, tuple[str, str]] = {
            WorkflowType.PROFILE_CAPTURE: ("mindie_agent.workflows.profile_capture", "resume_profile_capture"),
            WorkflowType.CALIBRATE_STACK: ("mindie_agent.workflows.calibrate_stack", "resume_calibrate_stack"),
            WorkflowType.MODEL_ADVISOR: ("mindie_agent.workflows.model_advisor", "resume_model_advisor"),
            WorkflowType.MODEL_CEILING: ("mindie_agent.workflows.model_ceiling", "resume_model_ceiling"),
        }
        mod_name, attr_name = resume_routes[current.workflow_type]
        resumer = _import_workflow_callable(mod_name, attr_name)
        explicit_target = _has_explicit_flag(argv, "--target")
        explicit_local = _has_explicit_flag(argv, "--force-local", "--local")
        placement_kwargs: dict[str, Any] = {}
        if explicit_target or explicit_local:
            if current.workflow_type not in (WorkflowType.MODEL_ADVISOR, WorkflowType.MODEL_CEILING):
                raise InputPayloadError(
                    f"Placement override flags (--target/--local/--force-local) on `workflow resume` are only "
                    f"supported for model-advisor and model-ceiling campaigns (got {current.workflow_type.value!r}).",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Remove --target/--local/--force-local when resuming non-simulation workflows.",
                )
            if explicit_target:
                placement_kwargs["target"] = str(parsed.target)
            if explicit_local:
                placement_kwargs["force_local"] = True
        if resumer is not None:
            summary = resumer(campaign_id, options=options, **placement_kwargs)
        elif DEFAULT_WORKFLOW_REGISTRY.has(current.workflow_type):
            summary = DEFAULT_WORKFLOW_REGISTRY.resolve(current.workflow_type)(
                options, {"campaign_id": campaign_id, "resume": True, **placement_kwargs}
            )
        elif current.workflow_type is WorkflowType.MODEL_CEILING:
            raise PreconditionError(
                error_code="SIM_ENGINE_UNAVAILABLE",
                message="Causal simulation engine (`mindie_sim`) is required to resume `model-ceiling`.",
                remediation=_SIM_UNAVAILABLE_REMEDIATION,
            )
        else:
            _raise_module_unavailable(current.workflow_type)
            raise AssertionError("unreachable")
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_reconcile(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_reconcile_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        unit_id = _validate_identifier(str(parsed.unit), field_name="--unit")
        resolved_state = _parse_resolved_state(str(parsed.resolved))
        evidence = str(parsed.evidence).strip()
        if not evidence:
            raise InputPayloadError(
                "--evidence must be a non-empty audit explanation.",
                error_code="INVALID_ARGUMENTS",
                remediation="Provide verified evidence explaining the external unit outcome.",
            )
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        rec: ReconcileResult = reconcile_unit(cdir, unit_id, resolved_state, evidence)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=rec.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        receipt_unconfirmed=rec.receipt_unconfirmed,
        receipt_warning=rec.receipt_warning,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_reconcile_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_abort(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_abort_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        summary = abort_campaign(cdir, reason=str(parsed.reason))
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=summary.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        receipt_unconfirmed=summary.receipt_unconfirmed,
        receipt_warning=summary.receipt_warning,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


_DISPATCH: Mapping[str, Callable[..., int]] = {
    "profile-capture": _cmd_profile_capture,
    "calibrate-stack": _cmd_calibrate_stack,
    "model-advisor": _cmd_model_advisor,
    "model-ceiling": _cmd_model_ceiling,
    "status": _cmd_status,
    "list": _cmd_list,
    "inspect": _cmd_inspect,
    "resume": _cmd_resume,
    "reconcile": _cmd_reconcile,
    "abort": _cmd_abort,
}


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entrypoint for `mindie[-agent] workflow <subcommand> [options]`."""
    reconfigure_stdio_utf8(skip=(stdout is not None or stderr is not None))
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    args = list(sys.argv[1:] if argv is None else argv)

    idx = next((i for i, token in enumerate(args) if token not in ("--json", "--schema")), len(args))
    remaining = args[idx:]
    as_json, has_schema = scan_cli_modes(args)
    if remaining and remaining[0] in ("-h", "--help"):
        out.write(_ROOT_USAGE)
        return 0
    if has_schema and not remaining:
        write_parser_schema(build_root_parser(stdout=out, stderr=err), stdout=out)
        return 0

    if not remaining:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem="Missing workflow subcommand.",
                expected=", ".join(SUBCOMMANDS),
                suggestion="Run 'mindie-agent workflow --schema'.",
                example="mindie-agent workflow list --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"Missing workflow subcommand (expected one of: {', '.join(SUBCOMMANDS)}).",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie-agent workflow --schema'.",
                    input_repair=(hint,),
                ),
                as_json=True,
                stdout=out,
                stderr=err,
            )
        out.write(_ROOT_USAGE)
        return 0

    sub, rest = remaining[0], args[:idx] + remaining[1:]

    handler = _DISPATCH.get(sub)
    if handler is None:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem=f"Unknown workflow subcommand: {sub!r}",
                expected=", ".join(SUBCOMMANDS),
                suggestion="Run 'mindie-agent workflow --schema'.",
                example="mindie-agent workflow list --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"mindie-agent workflow: unknown subcommand: {sub}",
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Choose one of: {', '.join(SUBCOMMANDS)}.",
                    input_repair=(hint,),
                ),
                as_json=True,
                stdout=out,
                stderr=err,
            )
        err.write(
            f"mindie-agent workflow: unknown subcommand: {sub}\n"
            "Run 'mindie-agent workflow --help' for usage.\n"
        )
        return EXIT_USAGE_ERROR

    try:
        return normalize_exit_code(handler(rest, stdout=out, stderr=err))
    except KeyboardInterrupt as exc:
        return emit_error_result(exc, as_json=as_json, stdout=out, stderr=err)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=out, stderr=err)
