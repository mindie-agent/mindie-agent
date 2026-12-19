# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified facade for ``mindie profiler op-pipe`` (read-only analysis & isolated collection).

[Role]
  Expose a single cohesive package boundary for operator-level hardware pipe
  analysis (BIU DB, ``.npu-rep``, 24B ``cycle_timer.hpp`` vs 32B ``MCR1``
  CycleRing, 5-PIPE signed ablation) and strictly isolated active
  ``npu-compute`` collection.

[Invariants]
  * Imports only ``contracts/``, ``core/``, and ``profiler/``.
  * Read-only analysis never invokes NPU hardware; active ``--collect npu-compute``
    requires a validated current lease allocation, checks ``npu-compute: report=``,
    and never silently falls back to another tool.
  * Emits versioned ``mindie-op-pipe-report/1`` and ``mindie-op-pipe-receipt/1``.

[Timeouts & Locks]
  Bounded ``Deadline`` per subprocess via ``core.process.run_owned``; zero
  persistent locks held by this module.

[Side-Effect Policy]
  Read-only analysis writes only to explicit ``--output``; active collection
  writes strictly inside explicit ``output_dir`` and persists provenance only
  after verified unpack.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mindie_agent.contracts.op_pipe import (
    CYCLE_TIMER_24B_META_SCHEMA,
    NPU_COMPUTE_PROVENANCE_SCHEMA,
    OP_PIPE_RECEIPT_SCHEMA,
    OP_PIPE_SCHEMA,
    BiuAnalysisResult,
    CycleAnalysisResult,
    NpuComputeCollectionResult,
    NpuRepAnalysisResult,
    NpuRepProvenance,
    OpPipeMode,
    PipeAblationAnalysisResult,
)
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

from .analyze.op_pipe_analyze import (
    ABLATION_PIPES,
    analyze_biu_db,
    analyze_biu_profile_dir,
    analyze_biu_strict,
    analyze_cycle_artifact,
    analyze_npu_rep,
    analyze_pipe_ablation_v2,
    parse_expected_cycle_lanes,
    parse_expected_lane_spec,
    parse_window_ns,
    validate_pmu_correlation_scope,
    verify_pmu_join_coherence,
)
from .capture.lease_receipt import (
    apply_lease_env,
    load_lease_file,
    load_lease_json,
    parse_phy_id_list,
    resolve_lease_overlay,
    validate_lease_target_binding,
)
from .sources._host_exec import which_native
from .sources.errors import ProfilerQueryError, ProfilerUsageError
from .sources.op_pipe_sources import (
    DEFAULT_MAX_BIU_ROWS,
    DEFAULT_UNPACK_TIMEOUT_S,
    CycleFormatMismatchError,
    compute_file_sha256,
    detect_npu_compute_version,
    iter_biu_timeline_starts,
    provenance_sidecar_path,
    read_npu_compute_provenance,
    write_npu_compute_provenance,
)

DEFAULT_COLLECT_TIMEOUT_S = 180.0
MAX_RECEIPT_METRICS_PREVIEW = 16
MAX_RECEIPT_HINTS_PREVIEW = 8
MAX_RECEIPT_LIMITATIONS_PREVIEW = 8
MAX_ERROR_EXCERPT_CHARS = 400
COLLECT_RUN_DIR_PREFIX = "npu_compute_run_"
MAX_FRESH_REPORT_HARDLINKS = 1
OUTER_LEASE_JSON_ENV = "MINDIE_ACTIVE_LEASE_JSON"
OUTER_LEASE_RECEIPT_ENV = "MINDIE_LEASE_RECEIPT"
LOAD_RECEIPT_OUT_ENV = "MINDIE_LOAD_RECEIPT_OUT"

_INTERPRETER_NAMES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "dash",
        "zsh",
        "env",
        "python",
        "python3",
        "python.exe",
        "python3.exe",
        "pwsh",
        "powershell",
        "cmd.exe",
    }
)
_PYTHON_VERSIONED_RE = re.compile(r"^python3(?:\.\d+)+(?:\.exe)?$", re.IGNORECASE)
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")

VALID_NPU_COMPUTE_SETS: tuple[str, ...] = ("basic", "full")
VALID_NPU_COMPUTE_SECTIONS: tuple[str, ...] = (
    "ArithmeticUtilization",
    "Communication",
    "L2Cache",
    "Memory",
    "MemoryL0",
    "MemoryUB",
    "Occupancy",
    "Pipeline",
    "PipeUtilization",
    "PmSampling",
    "ResourceConflictRatio",
    "Roofline",
    "SourceCounter",
)
_NPU_COMPUTE_REPORT_RE = re.compile(r"npu-compute:\s*report=\s*(\S+)")

__all__ = (
    "ABLATION_PIPES",
    "CYCLE_TIMER_24B_META_SCHEMA",
    "NPU_COMPUTE_PROVENANCE_SCHEMA",
    "OP_PIPE_RECEIPT_SCHEMA",
    "OP_PIPE_SCHEMA",
    "VALID_NPU_COMPUTE_SECTIONS",
    "VALID_NPU_COMPUTE_SETS",
    "CycleFormatMismatchError",
    "analyze_biu_db",
    "analyze_biu_profile_dir",
    "analyze_biu_strict",
    "analyze_cycle_artifact",
    "analyze_npu_rep",
    "analyze_op_pipe",
    "analyze_pipe_ablation_v2",
    "build_op_pipe_receipt",
    "collect_npu_compute",
    "detect_npu_compute_version",
    "read_npu_compute_provenance",
    "validate_pmu_correlation_scope",
    "verify_pmu_join_coherence",
    "write_npu_compute_provenance",
)


def _dedupe_sections(sections: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in sections:
        name = raw.strip()
        if not name:
            continue
        if name not in VALID_NPU_COMPUTE_SECTIONS:
            raise ProfilerUsageError(
                f"unsupported --section {name!r}; expected one of {', '.join(VALID_NPU_COMPUTE_SECTIONS)}"
            )
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def _validate_active_collect_lease_overlay(
    overlay: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    local_hostname: str | None = None,
) -> None:
    """Enforce current, active, host/container/epoch-bound, non-expired hardware lease ownership."""
    active_env = os.environ if env is None else env
    if overlay.get("receipt_unconfirmed") is True:
        raise ProfilerUsageError("active hardware collection rejected: lease receipt is unconfirmed")
    if overlay.get("resources_released") is True:
        raise ProfilerUsageError("active hardware collection rejected: lease resources were already released")
    raw_state = overlay.get("state")
    if raw_state is not None and str(raw_state).strip().lower() != "active":
        raise ProfilerUsageError(
            f"active hardware collection rejected: lease state is {raw_state!r}, expected 'active'"
        )
    allowed_ids = overlay.get("allowed_phy_ids")
    if not isinstance(allowed_ids, list) or not allowed_ids:
        raise ProfilerUsageError("active hardware collection rejected: lease receipt has empty allowed_phy_ids")

    raw_expires = overlay.get("expires_at")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        raise ProfilerUsageError(
            "active hardware collection rejected: lease receipt missing ISO-8601 expires_at timestamp"
        )
    try:
        expires_dt = datetime.fromisoformat(raw_expires.strip())
    except ValueError as exc:
        raise ProfilerUsageError(
            f"active hardware collection rejected: invalid lease expires_at timestamp {raw_expires!r}"
        ) from exc
    if expires_dt.tzinfo is None or expires_dt <= datetime.now(UTC):
        raise ProfilerUsageError(
            f"active hardware collection rejected: hardware lease expired or lacks timezone ({raw_expires!r})"
        )

    validate_lease_target_binding(overlay, env=active_env, local_hostname=local_hostname)

    outer_lease_id = active_env["MINDIE_LEASE_ID"].strip() if "MINDIE_LEASE_ID" in active_env else ""
    if outer_lease_id and outer_lease_id != str(overlay["lease_id"]):
        raise ProfilerUsageError(
            f"active hardware collection rejected: lease_id {overlay['lease_id']!r} conflicts with "
            f"outer MINDIE_LEASE_ID={outer_lease_id!r}"
        )
    outer_fence = active_env["MINDIE_FENCE_TOKEN"].strip() if "MINDIE_FENCE_TOKEN" in active_env else ""
    if outer_fence and outer_fence != str(overlay["fence_token"]):
        raise ProfilerUsageError(
            f"active hardware collection rejected: fence_token {overlay['fence_token']!r} conflicts with "
            f"outer MINDIE_FENCE_TOKEN={outer_fence!r}"
        )
    leased_ids = tuple(int(d) for d in allowed_ids)
    for env_key in ("ASCEND_RT_VISIBLE_DEVICES", "MINDIE_ALLOWED_PHY_IDS"):
        raw_vis = active_env[env_key].strip() if env_key in active_env else ""
        if raw_vis:
            try:
                env_ids = parse_phy_id_list(raw_vis, field_name=env_key, allow_ranges=False)
            except ValueError as exc:
                raise ProfilerUsageError(
                    f"active hardware collection rejected: invalid outer {env_key}={raw_vis!r}"
                ) from exc
            if env_ids != leased_ids:
                raise ProfilerUsageError(
                    f"active hardware collection rejected: lease allowed_phy_ids={list(leased_ids)} "
                    f"conflicts with outer {env_key}={list(env_ids)}"
                )


def _resolve_required_collect_lease(
    *,
    lease_file: str | None,
    lease_json: str | None,
    allowed_phy_ids: str | None,
    fence_token: str | None,
    devices: str | None,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Resolve and strictly validate a current hardware lease allocation from CLI flags or verified outer env."""
    eff_lease_file = lease_file
    eff_lease_json = lease_json
    if eff_lease_file is None and eff_lease_json is None:
        env_json = os.environ[OUTER_LEASE_JSON_ENV].strip() if OUTER_LEASE_JSON_ENV in os.environ else ""
        env_receipt = os.environ[OUTER_LEASE_RECEIPT_ENV].strip() if OUTER_LEASE_RECEIPT_ENV in os.environ else ""
        if env_json and env_receipt:
            ov_json = load_lease_json(env_json)
            ov_rcpt = load_lease_json(env_receipt) if env_receipt.startswith("{") else load_lease_file(env_receipt)
            if (
                ov_json["lease_id"] != ov_rcpt["lease_id"]
                or ov_json["fence_token"] != ov_rcpt["fence_token"]
                or ov_json["allowed_phy_ids"] != ov_rcpt["allowed_phy_ids"]
                or str(ov_json.get("coordination_epoch")) != str(ov_rcpt.get("coordination_epoch"))
                or ov_json.get("host") != ov_rcpt.get("host")
                or ov_json.get("container") != ov_rcpt.get("container")
            ):
                raise ProfilerUsageError(
                    f"conflicting outer lease context between {OUTER_LEASE_JSON_ENV} and {OUTER_LEASE_RECEIPT_ENV}"
                )
            eff_lease_json = env_json
        elif env_json:
            eff_lease_json = env_json
        elif env_receipt:
            if env_receipt.startswith("{"):
                eff_lease_json = env_receipt
            else:
                eff_lease_file = env_receipt

    lease_args = {
        "lease_file": eff_lease_file,
        "lease_json": eff_lease_json,
        "allowed_phy_ids": allowed_phy_ids,
        "fence_token": fence_token,
        "devices": devices,
    }
    overlay = resolve_lease_overlay(lease_args)
    if overlay is None:
        raise ProfilerUsageError(
            "active local `profiler op-pipe --collect npu-compute` requires a validated hardware lease receipt "
            f"via --lease-file, --lease-json, or verified outer env {OUTER_LEASE_JSON_ENV} / {OUTER_LEASE_RECEIPT_ENV}"
        )
    _validate_active_collect_lease_overlay(overlay)
    merged_env = apply_lease_env(os.environ, overlay)
    return str(overlay["lease_id"]), tuple(sorted(merged_env.items()))


def _is_known_interpreter(path: Path) -> bool:
    for candidate in (path.name, path.resolve().name):
        low = candidate.lower()
        if low in _INTERPRETER_NAMES or _PYTHON_VERSIONED_RE.match(low) is not None:
            return True
    return False


def _norm_receipt_sha256(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().removeprefix("sha256:").lower()
    return cleaned if _SHA64_RE.fullmatch(cleaned) is not None else None


def _verify_wrapper_load_receipt(receipt_path: Path, expected_sha256: str) -> tuple[str, str] | None:
    """Validate an independently measured wrapper/Direct-ELF load receipt; returns `(status, error)` on failure."""
    if not receipt_path.exists():
        return (
            "missing_wrapper_load_receipt",
            f"wrapper invocation did not emit required load/submission receipt at {receipt_path}",
        )
    if receipt_path.is_symlink():
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt {receipt_path} is a symlink; refusing to accept unverified link",
        )
    try:
        st = receipt_path.stat()
    except TimeoutError:
        raise
    except OSError as exc:
        return (
            "wrapper_load_receipt_mismatch",
            f"failed inspecting wrapper load receipt {receipt_path}: {exc}",
        )
    if not receipt_path.is_file() or st.st_nlink > MAX_FRESH_REPORT_HARDLINKS:
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt {receipt_path} is not a fresh regular file (nlink={st.st_nlink})",
        )
    bounded = safe_read_bounded(receipt_path, root=receipt_path.absolute().parent, max_bytes=4 * 1024 * 1024)
    if bounded.truncated:
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt {receipt_path} exceeds 4 MiB bound",
        )
    try:
        doc = json.loads(bounded.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt {receipt_path} contains invalid JSON: {exc}",
        )

    def _visit(item: Mapping[str, object], depth: int = 0) -> tuple[frozenset[str], tuple[str, str] | None]:
        if depth > 16:
            return (
                frozenset(),
                ("wrapper_load_receipt_mismatch", "wrapper load receipt exceeds maximum nesting depth"),
            )
        for unattr_key in ("unattributed_hits", "unattributed_runtime_exec_hits"):
            raw_unattr = item.get(unattr_key)
            if raw_unattr is not None and (type(raw_unattr) is not int or raw_unattr != 0):
                return (
                    frozenset(),
                    (
                        "wrapper_load_receipt_mismatch",
                        f"wrapper load receipt has invalid or non-zero {unattr_key}={raw_unattr!r}",
                    ),
                )
        local_shas: set[str] = set()
        for key in ("loaded_artifact_sha256", "loaded_elf_sha256"):
            if key in item and item[key] is not None:
                norm = _norm_receipt_sha256(item[key])
                if norm is None:
                    return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt has invalid {key}")
                local_shas.add(norm)
        for list_key in ("loaded_artifact_sha256s", "loaded_elf_sha256s"):
            raw_list = item.get(list_key)
            if raw_list is not None:
                if not isinstance(raw_list, list):
                    return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt {list_key} must be a list")
                if not raw_list:
                    return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt {list_key} must be non-empty")
                for elem in raw_list:
                    norm = _norm_receipt_sha256(elem)
                    if norm is None:
                        return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt has invalid {list_key} item")
                    local_shas.add(norm)
        for nested_key in ("submissions", "submission_events", "dispatch_slices"):
            nested = item.get(nested_key)
            if nested is not None:
                if not isinstance(nested, list):
                    return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt {nested_key} must be a list")
                if not nested:
                    return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt {nested_key} must be non-empty")
                for sub in nested:
                    if not isinstance(sub, Mapping):
                        return frozenset(), ("wrapper_load_receipt_mismatch", f"wrapper load receipt {nested_key} item must be an object")
                    sub_shas, err = _visit(sub, depth + 1)
                    if err is not None:
                        return frozenset(), err
                    if not sub_shas:
                        return (
                            frozenset(),
                            ("wrapper_load_receipt_mismatch", f"wrapper load receipt {nested_key} item missing loaded_artifact_sha256"),
                        )
                    local_shas.update(sub_shas)
        kernels = item.get("kernels")
        if kernels is not None:
            if not isinstance(kernels, Mapping):
                return frozenset(), ("wrapper_load_receipt_mismatch", "wrapper load receipt kernels must be an object")
            if not kernels:
                return frozenset(), ("wrapper_load_receipt_mismatch", "wrapper load receipt kernels must be non-empty")
            for k_val in kernels.values():
                if not isinstance(k_val, Mapping):
                    return frozenset(), ("wrapper_load_receipt_mismatch", "wrapper load receipt kernels entry must be an object")
                k_shas, err = _visit(k_val, depth + 1)
                if err is not None:
                    return frozenset(), err
                if not k_shas:
                    return (
                        frozenset(),
                        ("wrapper_load_receipt_mismatch", "wrapper load receipt kernels entry missing loaded_artifact_sha256"),
                    )
                local_shas.update(k_shas)
        return frozenset(local_shas), None

    shas: set[str] = set()
    if isinstance(doc, Mapping):
        root_shas, err = _visit(doc)
        if err is not None:
            return err
        shas.update(root_shas)
    elif isinstance(doc, list):
        if not doc:
            return ("wrapper_load_receipt_mismatch", "wrapper load receipt list is empty")
        for elem in doc:
            if not isinstance(elem, Mapping):
                return ("wrapper_load_receipt_mismatch", "wrapper load receipt list items must be objects")
            elem_shas, err = _visit(elem)
            if err is not None:
                return err
            if not elem_shas:
                return ("wrapper_load_receipt_mismatch", "wrapper load receipt list item missing loaded_artifact_sha256")
            shas.update(elem_shas)
    else:
        return ("wrapper_load_receipt_mismatch", "wrapper load receipt must be a JSON object or list")

    if not shas:
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt {receipt_path} missing loaded_artifact_sha256",
        )
    if shas != {expected_sha256}:
        return (
            "wrapper_load_receipt_mismatch",
            f"wrapper load receipt loaded_artifact_sha256={sorted(shas)} does not match measured binary sha256={expected_sha256}",
        )
    return None


def collect_npu_compute(
    command: Sequence[str],
    *,
    metric_set: str | None = None,
    sections: Sequence[str] = (),
    output_dir: Path | None = None,
    timeout_s: float = DEFAULT_COLLECT_TIMEOUT_S,
    lease_file: str | None = None,
    lease_json: str | None = None,
    allowed_phy_ids: str | None = None,
    fence_token: str | None = None,
    devices: str | None = None,
    unpack: bool = True,
    run_id: str | None = None,
    sku: str | None = None,
    artifact_sha256: str | None = None,
    binary_path: Path | None = None,
    binary_sha256: str | None = None,
    load_receipt_path: Path | None = None,
) -> NpuComputeCollectionResult:
    """Run active ``npu-compute`` collection isolated from read-only analysis."""
    cleaned_cmd = tuple(str(tok) for tok in command if str(tok))
    if cleaned_cmd and cleaned_cmd[0] == "--":
        cleaned_cmd = cleaned_cmd[1:]
    if not cleaned_cmd:
        raise ProfilerUsageError("--collect npu-compute requires a target command after '--'")
    if metric_set is not None and metric_set not in VALID_NPU_COMPUTE_SETS:
        raise ProfilerUsageError(f"unsupported --set {metric_set!r}; expected one of {', '.join(VALID_NPU_COMPUTE_SETS)}")
    deduped_sections = _dedupe_sections(sections)
    effective_set = metric_set if (metric_set is not None or deduped_sections) else "basic"

    lease_id: str | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()
    has_explicit_lease_args = any(
        val is not None
        for val in (lease_file, lease_json, allowed_phy_ids, fence_token, devices)
    )
    if has_explicit_lease_args:
        lease_id, env_overrides = _resolve_required_collect_lease(
            lease_file=lease_file,
            lease_json=lease_json,
            allowed_phy_ids=allowed_phy_ids,
            fence_token=fence_token,
            devices=devices,
        )

    binary = which_native("npu-compute")
    if binary is None:
        return NpuComputeCollectionResult(
            verdict="tool_unavailable",
            status="tool_unavailable",
            error="npu-compute binary not found on PATH; never falling back silently to another profiler",
            tool_version="npu-compute/missing",
            command=cleaned_cmd,
            metric_set=effective_set,
            sections=deduped_sections,
            exit_code=None,
            report_path=None,
            output_dir=str(output_dir) if output_dir is not None else None,
            lease_id=lease_id,
            unpacked_analysis=None,
            limitations=("npu-compute_unavailable_on_target_host",),
            run_id=run_id,
            sku=sku,
            artifact_sha256=artifact_sha256,
        )

    # NEVER reach run_owned() for active hardware collection without verified current lease ownership!
    if lease_id is None:
        lease_id, env_overrides = _resolve_required_collect_lease(
            lease_file=lease_file,
            lease_json=lease_json,
            allowed_phy_ids=allowed_phy_ids,
            fence_token=fence_token,
            devices=devices,
        )

    detected_tool_ver = detect_npu_compute_version(Path(binary))
    norm_artifact_sha = artifact_sha256.strip().lower() if artifact_sha256 else None
    expected_bin_sha = binary_sha256.strip().lower() if binary_sha256 else None
    norm_run_id = run_id.strip() if run_id and run_id.strip() else None
    norm_sku = sku.strip() if sku and sku.strip() else None

    def _fail_result(
        *,
        status: str,
        error: str,
        limitation: str,
        exit_code: int | None = None,
        report_path: str | None = None,
        work_dir: Path | None = None,
        measured_sha: str | None = None,
        report_sha: str | None = None,
    ) -> NpuComputeCollectionResult:
        return NpuComputeCollectionResult(
            verdict="fail",
            status=status,
            error=error,
            tool_version=detected_tool_ver,
            command=cleaned_cmd,
            metric_set=effective_set,
            sections=deduped_sections,
            exit_code=exit_code,
            report_path=report_path,
            output_dir=str(work_dir) if work_dir is not None else (str(output_dir) if output_dir is not None else None),
            lease_id=lease_id,
            unpacked_analysis=None,
            limitations=(limitation,),
            run_id=norm_run_id,
            sku=norm_sku,
            binary_sha256=measured_sha,
            artifact_sha256=norm_artifact_sha,
            report_sha256=report_sha,
            provenance_path=None,
        )

    # Measure executed binary SHA-256 independently; NEVER copy expected_binary_sha256 into identity
    # and NEVER accept a wrapper merely because --binary appears somewhere in command arguments!
    resolved_bin_path: Path | None = None
    requires_load_receipt = False
    cmd0 = Path(cleaned_cmd[0]).expanduser()
    if cmd0.is_file():
        resolved_cmd0: Path | None = cmd0.resolve()
    else:
        which_cmd0 = which_native(cleaned_cmd[0])
        resolved_cmd0 = Path(which_cmd0).resolve() if which_cmd0 is not None and Path(which_cmd0).is_file() else None
    cmd0_is_file = resolved_cmd0 is not None
    cmd0_is_interpreter = resolved_cmd0 is not None and _is_known_interpreter(resolved_cmd0)
    explicit_receipt_path = Path(load_receipt_path).expanduser() if load_receipt_path is not None else None

    if binary_path is not None:
        expanded_bin = Path(binary_path).expanduser()
        if not expanded_bin.is_file():
            return _fail_result(
                status="missing_binary",
                error=f"target --binary path does not exist on disk: {expanded_bin}",
                limitation="collection_gate_missing_binary",
            )
        resolved_bin_path = expanded_bin.resolve()
        exact_exe_match = (
            resolved_cmd0 is not None and resolved_bin_path == resolved_cmd0 and not cmd0_is_interpreter
        )
        if not exact_exe_match:
            if cmd0_is_file and not cmd0_is_interpreter and explicit_receipt_path is None:
                return _fail_result(
                    status="binary_command_mismatch",
                    error=(
                        f"target --binary ({resolved_bin_path}) contradicts executed command[0] ({resolved_cmd0}); "
                        "standalone mode requires exact executable match and wrapper invocations require a load receipt"
                    ),
                    limitation="collection_gate_binary_command_mismatch",
                )
            requires_load_receipt = True
    elif cmd0_is_file and not cmd0_is_interpreter:
        resolved_bin_path = resolved_cmd0

    if requires_load_receipt and explicit_receipt_path is not None and explicit_receipt_path.exists():
        return _fail_result(
            status="stale_or_preexisting_load_receipt",
            error=f"load receipt path already exists before collection: {explicit_receipt_path}",
            limitation="collection_gate_stale_load_receipt",
        )

    measured_bin_sha: str | None = (
        compute_file_sha256(resolved_bin_path) if resolved_bin_path is not None else None
    )
    if expected_bin_sha is not None:
        if measured_bin_sha is None:
            return _fail_result(
                status="binary_identity_unverifiable",
                error="expected_binary_sha256 supplied but target binary cannot be measured on disk; pass --binary <path>",
                limitation="collection_gate_binary_identity_unverifiable",
            )
        if measured_bin_sha != expected_bin_sha:
            return _fail_result(
                status="binary_sha256_mismatch",
                error=(
                    f"measured binary sha256 ({measured_bin_sha}) does not match "
                    f"expected_binary_sha256 ({expected_bin_sha})"
                ),
                limitation="collection_gate_binary_sha256_mismatch",
                measured_sha=measured_bin_sha,
            )

    # ALWAYS collect into a brand-new, empty, run-specific directory to prevent stale-report relabeling!
    try:
        if output_dir is not None:
            base_dir = Path(output_dir).expanduser()
            base_dir.mkdir(parents=True, exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix=COLLECT_RUN_DIR_PREFIX, dir=str(base_dir))).resolve()
        else:
            run_dir = Path(tempfile.mkdtemp(prefix=COLLECT_RUN_DIR_PREFIX)).resolve()
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerQueryError(f"failed creating fresh run directory under {output_dir}: {exc}") from exc

    argv: list[str] = [binary]
    if effective_set is not None:
        argv.extend(["--set", effective_set])
    for sec in deduped_sections:
        argv.extend(["--section", sec])
    argv.append("--")
    argv.extend(cleaned_cmd)

    exec_env_dict = dict(env_overrides)
    active_receipt_path: Path | None = None
    if requires_load_receipt:
        active_receipt_path = (
            explicit_receipt_path.resolve()
            if explicit_receipt_path is not None
            else (run_dir / ".mindie_load_receipt.json")
        )
        exec_env_dict[LOAD_RECEIPT_OUT_ENV] = str(active_receipt_path)

    spec = ProcessSpec(
        argv=tuple(argv),
        deadline=Deadline.from_timeout(timeout_s),
        cwd=run_dir,
        env_overrides=tuple(sorted(exec_env_dict.items())),
    )
    proc = run_owned(spec)
    stdout_text = proc.stdout.decode("utf-8", errors="replace")
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    combined = f"{stdout_text}\n{stderr_text}"

    if proc.timed_out:
        return _fail_result(
            status="timed_out",
            error=f"npu-compute collection timed out after {timeout_s}s",
            limitation="collection_timeout",
            exit_code=proc.exit_code,
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )
    if proc.exit_code != 0:
        excerpt = (stderr_text or stdout_text).strip()[:MAX_ERROR_EXCERPT_CHARS]
        return _fail_result(
            status="collection_failed",
            error=f"npu-compute exited with code {proc.exit_code}: {excerpt}",
            limitation="collection_nonzero_exit",
            exit_code=proc.exit_code,
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    if (
        resolved_bin_path is not None
        and measured_bin_sha is not None
        and (not resolved_bin_path.is_file() or compute_file_sha256(resolved_bin_path) != measured_bin_sha)
    ):
        return _fail_result(
            status="binary_modified_during_collection",
            error=f"target binary {resolved_bin_path} changed or disappeared during npu-compute collection",
            limitation="collection_gate_binary_modified",
            exit_code=proc.exit_code,
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    if requires_load_receipt and active_receipt_path is not None and measured_bin_sha is not None:
        receipt_err = _verify_wrapper_load_receipt(active_receipt_path, measured_bin_sha)
        if receipt_err is not None:
            r_status, r_error = receipt_err
            return _fail_result(
                status=r_status,
                error=r_error,
                limitation=f"collection_gate_{r_status}",
                exit_code=proc.exit_code,
                work_dir=run_dir,
                measured_sha=measured_bin_sha,
            )

    match = _NPU_COMPUTE_REPORT_RE.search(combined)
    if match is None:
        return _fail_result(
            status="missing_report_marker",
            error="npu-compute exited 0 without required 'npu-compute: report= <path>' marker",
            limitation="collection_gate_missing_report_marker",
            exit_code=proc.exit_code,
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    raw_rep = Path(match.group(1).strip())
    cand_rep = raw_rep if raw_rep.is_absolute() else (run_dir / raw_rep)
    if not cand_rep.exists():
        return _fail_result(
            status="missing_report_file",
            error=f"npu-compute reported {cand_rep}, but file does not exist on disk",
            limitation="collection_gate_missing_report_file",
            exit_code=proc.exit_code,
            report_path=str(cand_rep),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    if cand_rep.is_symlink():
        return _fail_result(
            status="stale_or_external_report_rejected",
            error=f"npu-compute reported symlink path {cand_rep}; refusing to relabel potential stale artifact",
            limitation="collection_gate_external_or_stale_report_rejected",
            exit_code=proc.exit_code,
            report_path=str(cand_rep),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )
    try:
        rep_path = cand_rep.resolve(strict=True)
        rep_stat = rep_path.stat()
    except TimeoutError:
        raise
    except OSError as exc:
        return _fail_result(
            status="missing_report_file",
            error=f"failed inspecting reported path {cand_rep}: {exc}",
            limitation="collection_gate_missing_report_file",
            exit_code=proc.exit_code,
            report_path=str(cand_rep),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    if not rep_path.is_relative_to(run_dir) or rep_path == run_dir:
        return _fail_result(
            status="stale_or_external_report_rejected",
            error=f"npu-compute reported {rep_path}, which is outside fresh run directory {run_dir}",
            limitation="collection_gate_external_or_stale_report_rejected",
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )
    if rep_path.is_file() and rep_stat.st_nlink > MAX_FRESH_REPORT_HARDLINKS:
        return _fail_result(
            status="stale_or_hardlinked_report_rejected",
            error=f"npu-compute reported hardlinked file {rep_path} (nlink={rep_stat.st_nlink}); refusing stale link",
            limitation="collection_gate_hardlinked_report_rejected",
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    prov_path = provenance_sidecar_path(rep_path)
    if prov_path.exists():
        return _fail_result(
            status="stale_or_preexisting_provenance_rejected",
            error=f"pre-existing provenance sidecar already present at {prov_path}; refusing to overwrite",
            limitation="collection_gate_preexisting_provenance_rejected",
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
        )

    report_sha: str | None = compute_file_sha256(rep_path) if rep_path.is_file() else None
    collected_ns = time.time_ns()

    # Validate newly produced report BEFORE persisting any provenance sidecar!
    if not unpack:
        return NpuComputeCollectionResult(
            verdict="pass",
            status="collected_unverified",
            error="",
            tool_version=detected_tool_ver,
            command=cleaned_cmd,
            metric_set=effective_set,
            sections=deduped_sections,
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            output_dir=str(run_dir),
            lease_id=lease_id,
            unpacked_analysis=None,
            limitations=("provenance_not_persisted_unpack_disabled",),
            run_id=norm_run_id,
            sku=norm_sku,
            product=None,
            binary_sha256=measured_bin_sha,
            artifact_sha256=norm_artifact_sha,
            report_sha256=report_sha,
            provenance_path=None,
        )

    unpacked = analyze_npu_rep(
        rep_path,
        timeout_s=min(timeout_s, DEFAULT_UNPACK_TIMEOUT_S),
        expected_sku=norm_sku,
    )
    if unpacked.verdict != "pass":
        return NpuComputeCollectionResult(
            verdict=unpacked.verdict,
            status=f"collected_but_{unpacked.status}",
            error=unpacked.error,
            tool_version=(
                unpacked.tool_version
                if unpacked.tool_version not in {"npu-compute/unknown", "npu-compute"}
                else detected_tool_ver
            ),
            command=cleaned_cmd,
            metric_set=effective_set,
            sections=deduped_sections,
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            output_dir=str(run_dir),
            lease_id=lease_id,
            unpacked_analysis=unpacked,
            limitations=tuple(unpacked.limitations),
            run_id=norm_run_id,
            sku=unpacked.detected_sku or norm_sku,
            product=unpacked.product,
            binary_sha256=measured_bin_sha,
            artifact_sha256=norm_artifact_sha,
            report_sha256=report_sha,
            provenance_path=None,
        )

    if rep_path.is_file() and report_sha is not None and compute_file_sha256(rep_path) != report_sha:
        return _fail_result(
            status="report_modified_during_validation",
            error=f"report artifact {rep_path} changed while validating; refusing to persist provenance",
            limitation="collection_gate_report_modified",
            exit_code=proc.exit_code,
            report_path=str(rep_path),
            work_dir=run_dir,
            measured_sha=measured_bin_sha,
            report_sha=report_sha,
        )

    effective_sku = norm_sku or unpacked.detected_sku
    effective_product = unpacked.product
    effective_ver = (
        unpacked.tool_version
        if unpacked.tool_version not in {"npu-compute/unknown", "npu-compute"}
        else detected_tool_ver
    )
    final_prov = NpuRepProvenance(
        schema=NPU_COMPUTE_PROVENANCE_SCHEMA,
        tool_version=effective_ver,
        run_id=norm_run_id,
        sku=effective_sku,
        product=effective_product,
        artifact_sha256=norm_artifact_sha,
        binary_sha256=measured_bin_sha,
        binary_path=str(resolved_bin_path) if resolved_bin_path is not None else None,
        report_sha256=report_sha,
        command=cleaned_cmd,
        collected_at_ns=collected_ns,
    )
    write_npu_compute_provenance(prov_path, final_prov)
    unpacked = replace(unpacked, provenance=final_prov, provenance_verified=True)

    return NpuComputeCollectionResult(
        verdict="pass",
        status="collected",
        error="",
        tool_version=effective_ver,
        command=cleaned_cmd,
        metric_set=effective_set,
        sections=deduped_sections,
        exit_code=proc.exit_code,
        report_path=str(rep_path),
        output_dir=str(run_dir),
        lease_id=lease_id,
        unpacked_analysis=unpacked,
        limitations=(),
        run_id=final_prov.run_id,
        sku=effective_sku,
        product=effective_product,
        binary_sha256=measured_bin_sha,
        artifact_sha256=norm_artifact_sha,
        report_sha256=report_sha,
        provenance_path=str(prov_path),
    )


def analyze_op_pipe(
    *,
    biu_db: str | Path | None = None,
    profile_dir: str | Path | None = None,
    biu_timeline: str | Path | None = None,
    npu_rep: str | Path | None = None,
    ablation_json: str | Path | None = None,
    cycle_ring: str | Path | None = None,
    cycle_format: Literal["auto", "mcr1_32b", "timer_24b"] = "auto",
    cycle_meta: str | Path | None = None,
    expected_lanes: Sequence[str] = (),
    window_ns: str | None = None,
    hwts_freq_mhz: float | None = None,
    device: int = 0,
    overlap: bool = False,
    max_rows: int = DEFAULT_MAX_BIU_ROWS,
    timeout_s: float = DEFAULT_UNPACK_TIMEOUT_S,
    pmu_join_keys: Sequence[str] | None = None,
    collect: Literal["npu-compute"] | None = None,
    metric_set: str | None = None,
    sections: Sequence[str] = (),
    command: Sequence[str] = (),
    output_dir: str | Path | None = None,
    lease_file: str | None = None,
    lease_json: str | None = None,
    allowed_phy_ids: str | None = None,
    fence_token: str | None = None,
    devices: str | None = None,
    run_id: str | None = None,
    expected_sku: str | None = None,
    expected_artifact_sha256: str | None = None,
    expected_binary_sha256: str | None = None,
    provenance_path: str | Path | None = None,
    binary_path: str | Path | None = None,
    load_receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one ``mindie profiler op-pipe`` analysis or isolated active collection."""
    mode: OpPipeMode = "collect" if collect is not None else "analyze"

    if mode == "collect":
        if collect != "npu-compute":
            raise ProfilerUsageError(f"unsupported --collect backend: {collect!r}")
        coll = collect_npu_compute(
            command,
            metric_set=metric_set,
            sections=sections,
            output_dir=Path(output_dir) if output_dir is not None else None,
            timeout_s=timeout_s,
            lease_file=lease_file,
            lease_json=lease_json,
            allowed_phy_ids=allowed_phy_ids,
            fence_token=fence_token,
            devices=devices,
            run_id=run_id,
            sku=expected_sku,
            artifact_sha256=expected_artifact_sha256,
            binary_path=Path(binary_path) if binary_path is not None else None,
            binary_sha256=expected_binary_sha256,
            load_receipt_path=Path(load_receipt_path) if load_receipt_path is not None else None,
        )
        return {
            "schema_version": OP_PIPE_SCHEMA,
            "mode": "collect",
            "source_kind": "npu-compute",
            "ok": coll.verdict == "pass",
            "verdict": coll.verdict,
            "status": coll.status,
            "error": coll.error,
            "tool_version": coll.tool_version,
            "output_dir": coll.output_dir,
            "collection": asdict(coll),
            "limitations": list(coll.limitations),
        }

    if profile_dir is not None:
        if window_ns is None:
            raise ProfilerUsageError("--profile-dir requires --window-ns START:END")
        parsed_lanes = tuple(parse_expected_lane_spec(s) for s in expected_lanes)
        if not parsed_lanes:
            raise ProfilerUsageError("--profile-dir strict BIU analysis requires at least one --expected-lane GROUP:CORE")
        biu_res: BiuAnalysisResult = analyze_biu_profile_dir(
            Path(profile_dir),
            device=device,
            expected_lanes=parsed_lanes,
            window_ns=parse_window_ns(window_ns),
            overlap=overlap,
            max_rows=max_rows,
            pmu_join_keys=pmu_join_keys,
        )
        return _wrap_biu_report(biu_res)

    if biu_db is not None:
        parsed_lanes = tuple(parse_expected_lane_spec(s) for s in expected_lanes)
        if biu_timeline is not None:
            if window_ns is None or hwts_freq_mhz is None:
                raise ProfilerUsageError("--biu-timeline requires --window-ns and --hwts-freq-mhz")
            if not parsed_lanes:
                raise ProfilerUsageError("--biu-timeline strict BIU alignment requires at least one --expected-lane")
            starts = tuple(iter_biu_timeline_starts(Path(biu_timeline), device))
            biu_res = analyze_biu_strict(
                Path(biu_db),
                starts,
                expected_lanes=parsed_lanes,
                hwts_frequency_mhz=float(hwts_freq_mhz),
                window_ns=parse_window_ns(window_ns),
                overlap=overlap,
                max_rows=max_rows,
                pmu_join_keys=pmu_join_keys,
            )
        else:
            biu_res = analyze_biu_db(
                Path(biu_db),
                expected_lanes=parsed_lanes,
                max_rows=max_rows,
                pmu_join_keys=pmu_join_keys,
                overlap=overlap,
            )
        return _wrap_biu_report(biu_res)

    if npu_rep is not None:
        rep_res: NpuRepAnalysisResult = analyze_npu_rep(
            Path(npu_rep),
            timeout_s=timeout_s,
            expected_run_id=run_id,
            expected_sku=expected_sku,
            expected_artifact_sha256=expected_artifact_sha256,
            expected_binary_sha256=expected_binary_sha256,
            provenance_path=Path(provenance_path) if provenance_path is not None else None,
        )
        return {
            "schema_version": OP_PIPE_SCHEMA,
            "mode": "analyze",
            "source_kind": "npu_rep",
            "ok": rep_res.verdict == "pass",
            "verdict": rep_res.verdict,
            "status": rep_res.status,
            "error": rep_res.error,
            "tool_version": rep_res.tool_version,
            "npu_rep": asdict(rep_res),
            "limitations": list(rep_res.limitations),
        }

    if ablation_json is not None:
        ab_res: PipeAblationAnalysisResult = analyze_pipe_ablation_v2(Path(ablation_json))
        return {
            "schema_version": OP_PIPE_SCHEMA,
            "mode": "analyze",
            "source_kind": "pipe_ablation",
            "ok": ab_res.verdict == "pass",
            "verdict": ab_res.verdict,
            "status": ab_res.status,
            "error": ab_res.error,
            "tool_version": ab_res.tool_version,
            "pipe_ablation": asdict(ab_res),
            "limitations": list(ab_res.limitations),
        }

    if cycle_ring is not None:
        cycle_lanes = parse_expected_cycle_lanes(expected_lanes) if expected_lanes else ()
        cyc_res: CycleAnalysisResult = analyze_cycle_artifact(
            Path(cycle_ring),
            cycle_format=cycle_format,
            meta_path=Path(cycle_meta) if cycle_meta is not None else None,
            expected_lanes=cycle_lanes,
        )
        return {
            "schema_version": OP_PIPE_SCHEMA,
            "mode": "analyze",
            "source_kind": f"cycle_{cyc_res.format_kind}",
            "ok": cyc_res.verdict == "pass",
            "verdict": cyc_res.verdict,
            "status": cyc_res.status,
            "error": cyc_res.error,
            "tool_version": cyc_res.tool_version,
            "cycle_ring": asdict(cyc_res),
            "limitations": list(cyc_res.limitations),
        }

    raise ProfilerUsageError(
        "op-pipe requires one read-only source (--biu-db, --profile-dir, --npu-rep, --ablation-json, or --cycle-ring) "
        "or active collection (--collect npu-compute -- <cmd...>)"
    )


def _wrap_biu_report(biu_res: BiuAnalysisResult) -> dict[str, Any]:
    return {
        "schema_version": OP_PIPE_SCHEMA,
        "mode": "analyze",
        "source_kind": "biu_perf",
        "ok": biu_res.verdict == "pass",
        "verdict": biu_res.verdict,
        "status": biu_res.status,
        "error": biu_res.error,
        "tool_version": biu_res.tool_version,
        "biu_perf": asdict(biu_res),
        "limitations": list(biu_res.limitations),
    }


def build_op_pipe_receipt(
    report: Mapping[str, Any],
    *,
    output: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Build a bounded summary receipt for remote or ``--output`` op-pipe runs (never raw rows)."""
    receipt: dict[str, Any] = {
        "schema_version": OP_PIPE_RECEIPT_SCHEMA,
        "report_schema_version": str(report.get("schema_version") or OP_PIPE_SCHEMA),
        "mode": str(report.get("mode") or "analyze"),
        "source_kind": str(report.get("source_kind") or ""),
        "ok": bool(report.get("ok")),
        "verdict": str(report.get("verdict") or "fail"),
        "status": str(report.get("status") or ""),
        "tool_version": str(report.get("tool_version") or "unknown"),
        "output": output,
        "limitations_count": len(report.get("limitations") or ()),
        "limitations_preview": list(report.get("limitations") or ())[:MAX_RECEIPT_LIMITATIONS_PREVIEW],
    }
    if output_dir is not None:
        receipt["output_dir"] = output_dir
    if report.get("error"):
        receipt["error"] = str(report["error"])[:MAX_ERROR_EXCERPT_CHARS]

    if "biu_perf" in report and isinstance(report["biu_perf"], Mapping):
        biu = report["biu_perf"]
        receipt["summary"] = {
            "mode": biu.get("mode"),
            "total_events": biu.get("total_events"),
            "dominant_pipe": biu.get("dominant_pipe"),
            "expected_lanes": list(biu.get("expected_lanes") or ()),
            "observed_lanes": list(biu.get("observed_lanes") or ()),
            "missing_expected_lanes": list(biu.get("missing_expected_lanes") or ()),
            "pipes_preview": [
                {
                    "pipe": p.get("pipe"),
                    "event_count": p.get("event_count"),
                    "occupancy_state": (p.get("occupancy") or {}).get("state"),
                    "occupancy_value": (p.get("occupancy") or {}).get("value"),
                }
                for p in (biu.get("pipes") or ())[:MAX_RECEIPT_METRICS_PREVIEW]
            ],
            "hints_count": len(biu.get("hints") or ()),
        }
    elif "pipe_ablation" in report and isinstance(report["pipe_ablation"], Mapping):
        ab = report["pipe_ablation"]
        receipt["summary"] = {
            "dominant_pipe": ab.get("dominant_pipe"),
            "baseline_us": (ab.get("baseline_latency") or {}).get("value"),
            "measured_pipes": list(ab.get("measured_pipes") or ()),
            "overlap_derivable_from_ablation": False,
            "pipes_preview": [
                {
                    "pipe": p.get("pipe"),
                    "delta_drop_us": (p.get("delta_drop") or {}).get("value"),
                    "slower_when_ablated": p.get("slower_when_ablated"),
                }
                for p in (ab.get("pipes") or ())[:MAX_RECEIPT_METRICS_PREVIEW]
            ],
            "hints_count": len(ab.get("hints") or ()),
        }
    elif "cycle_ring" in report and isinstance(report["cycle_ring"], Mapping):
        cyc = report["cycle_ring"]
        receipt["summary"] = {
            "format_kind": cyc.get("format_kind"),
            "sampling_scope": cyc.get("sampling_scope"),
            "completeness": cyc.get("completeness"),
            "truncation_verifiable": cyc.get("truncation_verifiable"),
            "overflow_detected": cyc.get("overflow_detected"),
            "record_count": cyc.get("record_count"),
            "observed_lane_count": len(cyc.get("observed_lanes") or ()),
            "missing_expected_lanes": list(cyc.get("missing_expected_lanes") or ()),
            "overall_wait_share": (cyc.get("overall_wait_share") or {}).get("value"),
            "hints_count": len(cyc.get("hints") or ()),
        }
    elif "npu_rep" in report and isinstance(report["npu_rep"], Mapping):
        rep = report["npu_rep"]
        receipt["summary"] = {
            "product": rep.get("product"),
            "detected_sku": rep.get("detected_sku"),
            "report_sha256": rep.get("report_sha256"),
            "provenance_verified": rep.get("provenance_verified"),
            "sub_result_count": len(rep.get("sub_results") or ()),
            "sub_results_preview": [
                {
                    "sub_result_id": sr.get("sub_result_id"),
                    "kernel_name": sr.get("kernel_name"),
                    "core_type": sr.get("core_type"),
                    "sections": list(sr.get("sections") or ()),
                    "metric_count": len(sr.get("metrics") or ()),
                }
                for sr in (rep.get("sub_results") or ())[:MAX_RECEIPT_METRICS_PREVIEW]
            ],
        }
    elif "collection" in report and isinstance(report["collection"], Mapping):
        coll = report["collection"]
        receipt["summary"] = {
            "report_path": coll.get("report_path"),
            "provenance_path": coll.get("provenance_path"),
            "output_dir": coll.get("output_dir"),
            "lease_id": coll.get("lease_id"),
            "run_id": coll.get("run_id"),
            "sku": coll.get("sku"),
            "product": coll.get("product"),
            "binary_sha256": coll.get("binary_sha256"),
            "report_sha256": coll.get("report_sha256"),
            "exit_code": coll.get("exit_code"),
            "metric_set": coll.get("metric_set"),
            "sections": list(coll.get("sections") or ()),
        }
    return receipt
