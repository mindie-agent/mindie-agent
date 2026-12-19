# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure, zero-side-effect CLI argument-combination validators shared by runtime and CI.

[Role]
  Enforce mutual exclusions and conditional flag dependencies that ``argparse``
  alone cannot express (for example rejecting ``kernel build --kind shared
  --ablate-all``), without touching the filesystem, probing SDKs, opening
  ledgers, or accessing devices.

[Invariants]
  * Pure Python stdlib only; zero imports of higher ``mindie_agent`` layers.
  * Every validator takes a parsed ``argparse.Namespace`` and either returns
    ``None`` or raises ``ValueError`` with a clear, actionable message.
  * Shared between runtime CLI dispatch and ``scripts/ci/check_surface_alignment.py``.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable, Mapping

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
OP_PIPE_OUTER_LEASE_ENV_VARS: tuple[str, ...] = ("MINDIE_ACTIVE_LEASE_JSON", "MINDIE_LEASE_RECEIPT")

CommandComboValidator = Callable[[argparse.Namespace], None]

__all__ = (
    "CommandComboValidator",
    "DEFAULT_COMMAND_COMBO_VALIDATORS",
    "OP_PIPE_OUTER_LEASE_ENV_VARS",
    "has_op_pipe_collect_lease_source",
    "validate_command_combo",
    "validate_kernel_build_args",
    "validate_kernel_scaffold_args",
    "validate_kernel_verify_args",
    "validate_profiler_analyze_args",
    "validate_profiler_compare_args",
    "validate_profiler_inventory_args",
    "validate_profiler_op_pipe_args",
)


def _attr(ns: argparse.Namespace, name: str, default: object = None) -> object:
    values = vars(ns)
    if name not in values:
        return default
    return values[name]


def _truthy_seq(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return len(value) > 0
    return bool(value)


def validate_kernel_build_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie kernel build`` (zero I/O, zero SDK probe)."""
    explain_log = _attr(ns, "explain_log")
    source = _attr(ns, "source")
    kind = str(_attr(ns, "kind", "elf") or "elf")
    mode = str(_attr(ns, "mode", "release") or "release")
    output = _attr(ns, "output")
    entries = _attr(ns, "entry")
    abi = _attr(ns, "abi")
    sdk = _attr(ns, "sdk")
    ablate = _attr(ns, "ablate")
    ablate_all = bool(_attr(ns, "ablate_all", False))
    syntax_only = bool(_attr(ns, "syntax_only", False))
    lease_host = _attr(ns, "lease_host")
    checkout = _attr(ns, "checkout")
    purpose = _attr(ns, "purpose")
    debug_trace = bool(_attr(ns, "debug_trace", False))
    defines = _attr(ns, "define")

    if explain_log is not None:
        if source is not None:
            raise ValueError("--explain-log is strictly read-only offline and mutually exclusive with --source")
        if (
            output is not None
            or kind != "elf"
            or _truthy_seq(ablate)
            or ablate_all
            or syntax_only
            or lease_host
            or checkout
            or debug_trace
        ):
            raise ValueError(
                "--explain-log cannot be combined with build flags (--output, --kind shared, --ablate, --ablate-all, --syntax-only, --lease-host, --debug-trace)"
            )
        return

    if source is None:
        raise ValueError("kernel build requires --source (or --explain-log when supported)")

    if debug_trace:
        if mode != "release":
            raise ValueError("--debug-trace cannot be combined with --mode sanitizer")
        if _truthy_seq(ablate) or ablate_all:
            raise ValueError("--debug-trace cannot be combined with --ablate or --ablate-all")
        if purpose is not None and str(purpose) != "debug_trace":
            raise ValueError(
                f"--debug-trace cannot be combined with --purpose {purpose}; omit --purpose or use --purpose debug_trace"
            )
        if isinstance(defines, (list, tuple)):
            for raw_def in defines:
                name, sep, val = str(raw_def).partition("=")
                if name.strip() == "MINDIE_DEBUG_TRACE" and sep and val.strip().lower() in {"0", "false", "off", "no"}:
                    raise ValueError("--debug-trace conflicts with --define MINDIE_DEBUG_TRACE=0")

    if bool(lease_host) != bool(checkout):
        raise ValueError("--lease-host and --checkout must be used together")
    if lease_host:
        if syntax_only or kind != "elf" or _truthy_seq(ablate) or ablate_all:
            raise ValueError("--lease-host currently supports standard Direct-ELF builds only")
        if not _truthy_seq(entries) or not abi or not sdk or not output:
            raise ValueError("leased Direct-ELF build requires --entry, --abi, --sdk, and --output")
        return

    if syntax_only:
        if kind != "elf" or _truthy_seq(ablate) or ablate_all:
            raise ValueError("--syntax-only cannot be combined with --kind shared, --ablate, or --ablate-all")
        if mode != "release":
            raise ValueError("--syntax-only cannot be combined with --mode sanitizer")
        return

    if output is None:
        raise ValueError("--output is required unless --syntax-only is set")

    if kind == "shared":
        if _truthy_seq(ablate) or ablate_all:
            raise ValueError("--kind shared cannot be combined with --ablate or --ablate-all")
        if _truthy_seq(entries) or abi is not None:
            raise ValueError("--kind shared does not take Direct-ELF --entry or --abi flags")
        return

    if not _truthy_seq(entries) or abi is None:
        raise ValueError("Direct-ELF build requires --entry and --abi (or use --kind shared / --syntax-only)")


def validate_kernel_scaffold_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie kernel scaffold``."""
    if bool(_attr(ns, "no_quant_desc", False)) and _truthy_seq(_attr(ns, "quant_desc")):
        raise ValueError("--no-quant-desc cannot be combined with explicit --quant-desc")


def validate_kernel_verify_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie kernel verify``."""
    bundle = _attr(ns, "bundle")
    universal_bench = _attr(ns, "universal_bench")
    bench_mode = _attr(ns, "bench_mode")
    timings = _attr(ns, "timings")
    baseline_trace = _attr(ns, "baseline_trace")
    candidate_trace = _attr(ns, "candidate_trace")
    target_op_pattern = _attr(ns, "target_op_pattern")
    baseline_steps = _attr(ns, "baseline_steps")
    candidate_steps = _attr(ns, "candidate_steps")
    require_service_trace = bool(_attr(ns, "require_service_trace", False))
    candidate_hit_receipt = _attr(ns, "candidate_hit_receipt")
    artifact_sha256 = _attr(ns, "artifact_sha256")
    service_run_id = _attr(ns, "service_run_id")
    service_overlay_sha256 = _attr(ns, "service_overlay_sha256")

    if universal_bench is not None:
        if bundle is not None:
            raise ValueError("specify either --bundle or --universal-bench, not both")
        incompatible: list[str] = []
        if bench_mode is not None:
            incompatible.append("--bench-mode")
        if timings is not None:
            incompatible.append("--timings")
        if incompatible:
            raise ValueError(
                f"flags {', '.join(incompatible)} apply to Direct-ELF --bundle verification only, not --universal-bench"
            )
        if (baseline_trace is None) != (candidate_trace is None):
            raise ValueError("--baseline-trace and --candidate-trace must be supplied together")
        if target_op_pattern is not None and baseline_trace is None:
            raise ValueError("--target-op-pattern requires --baseline-trace and --candidate-trace")
        if (baseline_steps is not None or candidate_steps is not None) and baseline_trace is None:
            raise ValueError("--baseline-steps and --candidate-steps require --baseline-trace and --candidate-trace")
        if (
            candidate_hit_receipt is not None
            or artifact_sha256 is not None
            or service_run_id is not None
            or service_overlay_sha256 is not None
        ) and baseline_trace is None:
            raise ValueError(
                "--candidate-hit-receipt, --artifact-sha256, --service-run-id, and --service-overlay-sha256 "
                "require --baseline-trace and --candidate-trace"
            )
        if (service_run_id is not None or service_overlay_sha256 is not None) and candidate_hit_receipt is None:
            raise ValueError("--service-run-id and --service-overlay-sha256 require --candidate-hit-receipt")
        return

    if bundle is None:
        raise ValueError("verify requires --bundle (Direct-ELF) or --universal-bench (format-agnostic receipt)")

    if (
        baseline_trace is not None
        or candidate_trace is not None
        or target_op_pattern is not None
        or baseline_steps is not None
        or candidate_steps is not None
        or require_service_trace
        or candidate_hit_receipt is not None
        or artifact_sha256 is not None
        or service_run_id is not None
        or service_overlay_sha256 is not None
    ):
        raise ValueError(
            "--baseline-trace, --candidate-trace, --target-op-pattern, --baseline-steps, --candidate-steps, "
            "--candidate-hit-receipt, --artifact-sha256, --service-run-id, --service-overlay-sha256, "
            "and --require-service-trace apply to --universal-bench verification only, not Direct-ELF --bundle"
        )


def has_op_pipe_collect_lease_source(
    ns: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when active ``profiler op-pipe --collect`` has an explicit receipt or outer lease env."""
    if _attr(ns, "lease_file") is not None or _attr(ns, "lease_json") is not None:
        return True
    active_env = os.environ if env is None else env
    return any(
        bool(active_env[key].strip())
        for key in OP_PIPE_OUTER_LEASE_ENV_VARS
        if key in active_env
    )


def validate_profiler_op_pipe_args(
    ns: argparse.Namespace,
    *,
    require_collect_lease: bool = False,
) -> None:
    """Validate pure flag combinations for ``mindie profiler op-pipe`` (zero I/O)."""
    biu_db = _attr(ns, "biu_db")
    profile_dir = _attr(ns, "profile_dir")
    biu_timeline = _attr(ns, "biu_timeline")
    npu_rep = _attr(ns, "npu_rep")
    ablation_json = _attr(ns, "ablation_json")
    cycle_ring = _attr(ns, "cycle_ring")
    cycle_meta = _attr(ns, "cycle_meta")
    cycle_format = str(_attr(ns, "cycle_format", "auto") or "auto")
    collect = _attr(ns, "collect")
    metric_set = _attr(ns, "metric_set")
    sections = _attr(ns, "section")
    command = _attr(ns, "command")
    expected_lanes = _attr(ns, "expected_lane")
    window_ns = _attr(ns, "window_ns")
    hwts_freq_mhz = _attr(ns, "hwts_freq_mhz")
    device = _attr(ns, "device")
    overlap = bool(_attr(ns, "overlap", False))
    lease_file = _attr(ns, "lease_file")
    lease_json = _attr(ns, "lease_json")
    allowed_phy_ids = _attr(ns, "allowed_phy_ids")
    fence_token = _attr(ns, "fence_token")
    devices = _attr(ns, "devices")
    output_dir = _attr(ns, "output_dir")
    run_id = _attr(ns, "run_id")
    expected_sku = _attr(ns, "expected_sku")
    expected_artifact_sha256 = _attr(ns, "expected_artifact_sha256")
    expected_binary_sha256 = _attr(ns, "expected_binary_sha256")
    provenance = _attr(ns, "provenance")
    binary = _attr(ns, "binary")

    for sha_flag, sha_val in (
        ("--expected-artifact-sha256", expected_artifact_sha256),
        ("--expected-binary-sha256", expected_binary_sha256),
    ):
        if sha_val is not None and _SHA256_HEX_RE.fullmatch(str(sha_val).strip()) is None:
            raise ValueError(f"{sha_flag} must be a 64-character hex SHA-256 digest")

    readonly_sources = [
        flag
        for flag, val in (
            ("--biu-db", biu_db),
            ("--profile-dir", profile_dir),
            ("--npu-rep", npu_rep),
            ("--ablation-json", ablation_json),
            ("--cycle-ring", cycle_ring),
        )
        if val is not None
    ]

    if lease_file is not None and lease_json is not None:
        raise ValueError("--lease-file and --lease-json are mutually exclusive")

    has_lease_flag = any(v is not None for v in (lease_file, lease_json, allowed_phy_ids, fence_token, devices))

    if collect is not None:
        if readonly_sources:
            raise ValueError(
                f"--collect {collect} cannot be combined with read-only analysis inputs: {', '.join(readonly_sources)}"
            )
        cmd_seq = command if isinstance(command, (list, tuple)) else ()
        cleaned_cmd = [str(tok) for tok in cmd_seq if str(tok)]
        if cleaned_cmd and cleaned_cmd[0] == "--":
            cleaned_cmd = cleaned_cmd[1:]
        if not cleaned_cmd:
            raise ValueError("--collect npu-compute requires a target command after '--'")
        if cycle_meta is not None or cycle_format != "auto":
            raise ValueError("--cycle-format and --cycle-meta apply only to --cycle-ring read-only analysis")
        if biu_timeline is not None or window_ns is not None or hwts_freq_mhz is not None or _truthy_seq(expected_lanes) or overlap:
            raise ValueError("BIU alignment options cannot be combined with --collect")
        if provenance is not None:
            raise ValueError("--provenance applies only to read-only --npu-rep analysis")
        has_override_flag = any(v is not None for v in (allowed_phy_ids, fence_token, devices))
        has_lease_source = has_op_pipe_collect_lease_source(ns)
        if has_override_flag and not has_lease_source:
            raise ValueError(
                "active --collect npu-compute device/fence flags (--devices/--allowed-phy-ids/--fence-token) "
                "require a validated hardware lease receipt (--lease-file, --lease-json, or verified outer env "
                "MINDIE_ACTIVE_LEASE_JSON / MINDIE_LEASE_RECEIPT)"
            )
        if require_collect_lease and not has_lease_source:
            raise ValueError(
                "active local `profiler op-pipe --collect npu-compute` requires a validated hardware lease "
                "allocation (--lease-file, --lease-json, or verified outer env "
                "MINDIE_ACTIVE_LEASE_JSON / MINDIE_LEASE_RECEIPT)"
            )
        return

    if not readonly_sources:
        raise ValueError(
            "op-pipe requires one read-only source (--biu-db, --profile-dir, --npu-rep, --ablation-json, or --cycle-ring) "
            "or active collection (--collect npu-compute -- <cmd...>)"
        )
    if len(readonly_sources) > 1:
        raise ValueError(
            f"op-pipe analyzes one source at a time by default; got multiple sources: {', '.join(readonly_sources)}"
        )

    if metric_set is not None or _truthy_seq(sections):
        raise ValueError("--set and --section require --collect npu-compute")
    if has_lease_flag:
        raise ValueError("lease flags (--lease-file/--lease-json/--devices/--allowed-phy-ids/--fence-token) require --collect")
    if output_dir is not None:
        raise ValueError("--output-dir is only used with --collect npu-compute; use --output for read-only reports")
    if _truthy_seq(command):
        raise ValueError("positional target command after '--' requires --collect npu-compute")
    if binary is not None:
        raise ValueError("--binary applies only to --collect npu-compute")

    has_rep_provenance_flag = any(
        v is not None
        for v in (run_id, expected_sku, expected_artifact_sha256, expected_binary_sha256, provenance)
    )
    if has_rep_provenance_flag and npu_rep is None:
        raise ValueError(
            "--run-id, --expected-sku, --expected-artifact-sha256, --expected-binary-sha256, and --provenance "
            "require --npu-rep (or --collect npu-compute)"
        )

    if (cycle_meta is not None or cycle_format != "auto") and cycle_ring is None:
        raise ValueError("--cycle-format and --cycle-meta require --cycle-ring")

    has_biu_source = biu_db is not None or profile_dir is not None
    if (biu_timeline is not None or window_ns is not None or hwts_freq_mhz is not None or overlap) and not has_biu_source:
        raise ValueError("--biu-timeline, --window-ns, --hwts-freq-mhz, and --overlap require --biu-db or --profile-dir")
    if device is not None and not has_biu_source:
        raise ValueError("--device requires --biu-db or --profile-dir")
    if _truthy_seq(expected_lanes) and not (has_biu_source or cycle_ring is not None):
        raise ValueError("--expected-lane requires --biu-db, --profile-dir, or --cycle-ring")
    if profile_dir is not None and window_ns is None:
        raise ValueError("--profile-dir strict BIU analysis requires --window-ns START:END")
    if biu_timeline is not None and (window_ns is None or hwts_freq_mhz is None):
        raise ValueError("--biu-timeline strict BIU alignment requires --window-ns and --hwts-freq-mhz")


def validate_profiler_inventory_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie profiler inventory``."""
    request_kind = _attr(ns, "request_kind")
    phases = bool(_attr(ns, "phases", False))
    verify_bundles = bool(_attr(ns, "verify_bundles", False))
    write_index = _attr(ns, "write_index")
    rank = _attr(ns, "rank")
    decode_requests = _attr(ns, "decode_requests")
    max_rows = _attr(ns, "max_rows")
    req_pipe = bool(_attr(ns, "require_pipe_utilization", False))
    req_freq = bool(_attr(ns, "require_aicore_freq", False))
    no_precheck = bool(_attr(ns, "no_require_precheck", False))

    if request_kind is not None:
        if (
            phases
            or verify_bundles
            or write_index is not None
            or _truthy_seq(rank)
            or decode_requests is not None
            or max_rows is not None
            or req_pipe
            or req_freq
            or no_precheck
        ):
            raise ValueError("--request-kind reads a client JSONL file separately from ranks and bundles")
        return
    if phases and (verify_bundles or write_index is not None):
        raise ValueError("--phases reads existing DBs only. Run bundle verification separately.")
    if not phases and (_truthy_seq(rank) or decode_requests is not None or max_rows is not None):
        raise ValueError("inventory --rank, --decode-requests and --max-rows require --phases")


def validate_profiler_analyze_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie profiler analyze`` and ``advisor``."""
    if _attr(ns, "graph_op_summary") and not _attr(ns, "graph_task_time"):
        raise ValueError("--graph-op-summary requires --graph-task-time")
    if _attr(ns, "capture_evidence") and (
        _truthy_seq(_attr(ns, "step_window"))
        or _truthy_seq(_attr(ns, "window"))
        or _attr(ns, "steps_file")
        or bool(_attr(ns, "full_range", False))
        or bool(_attr(ns, "auto_step", False))
        or _attr(ns, "decode_requests") is not None
    ):
        raise ValueError("--capture-evidence supplies its own step windows")


def validate_profiler_compare_args(ns: argparse.Namespace) -> None:
    """Validate pure flag combinations for ``mindie profiler compare``."""
    if _attr(ns, "guard_reference") is not None and _attr(ns, "guard_kind") is None:
        raise ValueError("--guard-reference requires --guard-kind")


DEFAULT_COMMAND_COMBO_VALIDATORS: Mapping[tuple[str, ...], CommandComboValidator] = {
    ("kernel", "build"): validate_kernel_build_args,
    ("kernel", "scaffold"): validate_kernel_scaffold_args,
    ("kernel", "verify"): validate_kernel_verify_args,
    ("profiler", "op-pipe"): validate_profiler_op_pipe_args,
    ("profiler", "inventory"): validate_profiler_inventory_args,
    ("profiler", "analyze"): validate_profiler_analyze_args,
    ("profiler", "advisor"): validate_profiler_analyze_args,
    ("profiler", "compare"): validate_profiler_compare_args,
}


def validate_command_combo(
    command_path: tuple[str, ...],
    ns: argparse.Namespace,
    *,
    extra_validators: Mapping[tuple[str, ...], CommandComboValidator] | None = None,
) -> None:
    """Run all registered pure combo validators for ``command_path``."""
    key = tuple(command_path)
    ran: set[int] = set()
    if extra_validators is not None and key in extra_validators:
        fn = extra_validators[key]
        ran.add(id(fn))
        fn(ns)
    default_fn = DEFAULT_COMMAND_COMBO_VALIDATORS.get(key)
    if default_fn is not None and id(default_fn) not in ran:
        default_fn(ns)
