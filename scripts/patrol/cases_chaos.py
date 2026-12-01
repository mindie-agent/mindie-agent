# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Fault-injection & recovery chaos patrol suite (`C01..C08`) with strict BLOCKER-02 physical oracles.

[Invariants]
- Registers exact 8 chaos specs (`C01..C08`) in `CHAOS_CASE_REGISTRY` (`CHAOS_CASE_IDS`, `CHAOS_CASE_SPECS`),
  every spec declaring non-empty `srs_ids`, callable `runner_fn`, callable physical `oracle_fn`,
  callable `cleanup_fn`, valid `concurrency_class`, and `timeout_s > 0`.
- Zero empty-shell passes (BLOCKER-02): every `oracle_c01..oracle_c08` rejects empty/happy-text-only
  evidence and passes ONLY when all required fault-injection, state-honesty, and recovery metrics match.
- Subprocess dispatch routes exclusively through `_exec_cmd` (wrapping module-level `_run_cmd = core._run_cmd`)
  so monkeypatching `patrol_runner._run_cmd`, `cases_chaos._run_cmd`, or `core._run_cmd` intercepts cleanly.
- Zero raw signal-0 process probes, zero `confirm=True` destructive calls, zero shared HostQueue dirs;
  every `except OSError:` is preceded by `except TimeoutError: raise`; all summaries pass `sanitize_text`.
[Timeouts & Locks] Bounded per-case timeouts (`40s..60s`); destructive chaos cases run in
`destructive-isolated` wave (except `C04` in `npu-leased`); isolated per-case sandboxes only.
[Side-Effect Policy] Writes strictly inside per-case sandbox subdirectories under `ws.data_home` and
`ws.remote_sandbox` (`/tmp/mindie-qa-*`), always restoring permissions and cleaning up in `finally:`.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import textwrap
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import core
from .core import (
    FORBIDDEN_SHARED_QUEUE_DIRS,
    CaseRegistry,
    CaseResult,
    CaseSpec,
    GroupWorkspace,
    HostId,
    OracleVerdict,
    OsTag,
    PatrolEnvironment,
    _clean_subprocess_env,
    _snippet,
    build_oracle_verdict,
    sanitize_text,
)

__all__ = (
    "CHAOS_CASE_IDS",
    "CHAOS_CASE_REGISTRY",
    "CHAOS_CASE_SPECS",
    "cleanup_chaos_case",
    "evaluate_chaos_oracle",
    "oracle_c01",
    "oracle_c02",
    "oracle_c03",
    "oracle_c04",
    "oracle_c05",
    "oracle_c06",
    "oracle_c07",
    "oracle_c08",
    "run_chaos_case",
)

# ---------------------------------------------------------------------------
# Subprocess Dispatch Hook (Interceptable via cases_chaos / core / patrol_runner)
# ---------------------------------------------------------------------------

_ORIG_CORE_RUN_CMD = core._run_cmd
_run_cmd = core._run_cmd

_ALL_OS_TAGS: frozenset[OsTag] = frozenset({"macos", "wsl2", "win11", "linux"})
CHAOS_CASE_IDS: tuple[str, ...] = tuple(f"C{i:02d}" for i in range(1, 9))

_MISSING = object()
_RUNNER_MODULE_NAMES: tuple[str, ...] = (
    "mindie_live_patrol_runner",
    "scripts.patrol.run_live_patrol",
)

_C05_PAYLOAD_CLASSES: tuple[tuple[str, str], ...] = (
    ("path_traversal_tar", "tar_traversal_blocked"),
    ("nested_reset_injection", "nested_reset_blocked"),
    ("forbidden_host_controls", "forbidden_host_controls_blocked"),
    ("oversized_or_bomb_png", "png_bomb_blocked"),
    ("oversized_json", "oversized_json_blocked"),
    ("oversized_or_malformed_mcp_frame", "mcp_frame_blocked"),
    ("uri_traversal", "uri_traversal_blocked"),
)


def _exec_cmd(*args: Any, **kwargs: Any) -> tuple[int, str, str, float]:
    """Dispatch subprocess execution honoring monkeypatches on cases_chaos, core, or patrol_runner."""
    if _run_cmd is not _ORIG_CORE_RUN_CMD:
        return _run_cmd(*args, **kwargs)
    if core._run_cmd is not _ORIG_CORE_RUN_CMD:
        return core._run_cmd(*args, **kwargs)
    for mod_name in _RUNNER_MODULE_NAMES:
        runner_mod = sys.modules.get(mod_name)
        if runner_mod is None:
            continue
        runner_fn = getattr(runner_mod, "_run_cmd", None)
        if callable(runner_fn) and runner_fn is not _ORIG_CORE_RUN_CMD:
            return runner_fn(*args, **kwargs)
    return _run_cmd(*args, **kwargs)


# ---------------------------------------------------------------------------
# Strict Typed Evidence Helpers (Zero Vacuous Defaults)
# ---------------------------------------------------------------------------


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_exact_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _lookup(evidence: Mapping[str, Any], key: str, *buckets: str) -> Any:
    """Strictly resolve `key` from top-level `evidence` or named nested mapping buckets."""
    if key in evidence:
        return evidence[key]
    for bucket in buckets:
        sub = evidence.get(bucket)
        if isinstance(sub, Mapping) and key in sub:
            return sub[key]
        extra = evidence.get("extra")
        if isinstance(extra, Mapping):
            nested = extra.get(bucket)
            if isinstance(nested, Mapping) and key in nested:
                return nested[key]
    return _MISSING


def _lookup_first(
    evidence: Mapping[str, Any],
    keys: tuple[str, ...],
    *buckets: str,
) -> Any:
    for key in keys:
        val = _lookup(evidence, key, *buckets)
        if val is not _MISSING:
            return val
    return _MISSING


def _parse_last_json_object(text: str) -> dict[str, Any]:
    """Extract the final JSON object emitted by a probe script; return {} if none."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _case_sandbox_dir(ws: GroupWorkspace, case_id: str) -> Path:
    return ws.data_home / f"chaos_{case_id.lower()}"


def _write_probe_script(sandbox: Path, filename: str, source: str) -> Path:
    sandbox.mkdir(parents=True, exist_ok=True)
    script_path = sandbox / filename
    script_path.write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8", newline="\n")
    return script_path


def _restore_tree_permissions(root: Path) -> bool:
    """Restore owner read/write/exec bits recursively on a local chaos sandbox tree."""
    if not root.exists():
        return True
    ok = True
    try:
        if os.name != "nt":
            os.chmod(root, 0o755)
    except TimeoutError:
        raise
    except OSError:
        ok = False

    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        cur_dir = Path(dirpath)
        if os.name != "nt":
            try:
                os.chmod(cur_dir, 0o755)
            except TimeoutError:
                raise
            except OSError:
                ok = False
        for dname in dirnames:
            dpath = cur_dir / dname
            if os.name != "nt":
                try:
                    os.chmod(dpath, 0o755)
                except TimeoutError:
                    raise
                except OSError:
                    ok = False
        for fname in filenames:
            fpath = cur_dir / fname
            if os.name != "nt":
                try:
                    mode = fpath.lstat().st_mode
                    if not stat.S_ISLNK(mode):
                        os.chmod(fpath, 0o644)
                except TimeoutError:
                    raise
                except OSError:
                    ok = False
    return ok


def _default_sub_env(env: PatrolEnvironment, ws: GroupWorkspace) -> dict[str, str]:
    return _clean_subprocess_env(
        config_home=ws.config_home,
        data_home=ws.data_home,
        corpora_root=env.corpora_root,
        strip_host_vars=(ws.group == "dsh"),
    )


def _metrics_from_verdict(verdict: OracleVerdict, extra_summary: str) -> str:
    status_tag = "PASS" if verdict.passed else "FAIL"
    failed_part = ",".join(verdict.checks_failed) if verdict.checks_failed else "none"
    passed_n = len(verdict.checks_passed)
    total_n = passed_n + len(verdict.checks_failed)
    return sanitize_text(
        f"oracle={status_tag} ({passed_n}/{total_n}) failed=[{failed_part}] {extra_summary}"
    )


# ---------------------------------------------------------------------------
# Strict Physical Oracles (C01..C08 — BLOCKER-02 Zero Empty-Shell Passes)
# ---------------------------------------------------------------------------


def oracle_c01(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C01 physical oracle: SSH mid-flight disconnect, anti-double-write & exit_hook lease release."""
    ledger_occ = _lookup(evidence, "ledger_occurrences", "artifacts", "extra")
    disc_sub = _lookup_first(
        evidence,
        ("disconnected_submission_state", "submission_state"),
        "disconnected",
        "extra",
    )
    disc_outcome = _lookup_first(
        evidence,
        ("disconnected_outcome", "outcome"),
        "disconnected",
        "extra",
    )
    disc_rc = _lookup_first(
        evidence,
        ("disconnected_rc", "rc"),
        "disconnected",
        "extra",
    )
    pre_sub = _lookup_first(
        evidence,
        ("pre_send_submission_state", "control_submission_state"),
        "extra",
    )
    if pre_sub is _MISSING:
        pre_sub = _lookup(evidence, "submission_state", "pre_send")
    pre_outcome = _lookup_first(
        evidence,
        ("pre_send_outcome", "control_outcome"),
        "extra",
    )
    if pre_outcome is _MISSING:
        pre_outcome = _lookup(evidence, "outcome", "pre_send")
    lease_state = _lookup(evidence, "lease_state", "sqlite_checks", "extra")
    pgrep_orphans = _lookup(evidence, "pgrep_orphans", "process_checks", "extra")

    checks: tuple[tuple[str, bool], ...] = (
        ("ledger_occurrences_eq_1", _is_exact_int(ledger_occ) and ledger_occ == 1),
        ("disconnected_submission_uncertain", disc_sub == "uncertain"),
        ("disconnected_outcome_unknown", disc_outcome == "unknown"),
        ("disconnected_rc_eq_11", _is_exact_int(disc_rc) and disc_rc == 11),
        ("pre_send_submission_not_sent", pre_sub == "not_sent"),
        ("pre_send_outcome_failed", pre_outcome == "failed"),
        ("exit_hook_lease_released", lease_state == "released"),
        ("remote_pgrep_orphans_eq_0", _is_exact_int(pgrep_orphans) and pgrep_orphans == 0),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(ledger_occ):
        metrics["ledger_occurrences"] = ledger_occ
    if _is_exact_int(disc_rc):
        metrics["disconnected_rc"] = disc_rc
    if _is_exact_int(pgrep_orphans):
        metrics["pgrep_orphans"] = pgrep_orphans
    if isinstance(lease_state, str):
        metrics["lease_state"] = lease_state
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.remote.ssh_pool",
    )


def oracle_c02(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C02 physical oracle: tampered/bad wheel rollback guard + shim Active->previous fallback."""
    update_rc = _lookup_first(evidence, ("update_apply_rc",), "extra", "group_a")
    if update_rc is _MISSING:
        update_rc = _lookup(evidence, "rc", "group_a")
    pointers_unchanged = _lookup(
        evidence, "pointers_sha_unchanged", "artifacts", "extra", "group_a"
    )
    partial_leftovers = _lookup(evidence, "partial_leftovers", "artifacts", "extra", "group_a")

    fallback_rc = _lookup_first(evidence, ("fallback_rc",), "extra", "group_b")
    if fallback_rc is _MISSING:
        fallback_rc = _lookup(evidence, "rc", "group_b")
    fallback_stdout = _lookup_first(
        evidence, ("fallback_stdout", "fallback_version"), "extra", "group_b"
    )
    if fallback_stdout is _MISSING:
        fallback_stdout = _lookup(evidence, "stdout", "group_b")
    fallback_has_ver = _lookup(evidence, "fallback_has_version", "extra", "group_b")
    fallback_stderr = _lookup(evidence, "fallback_stderr", "extra", "group_b")
    if fallback_stderr is _MISSING:
        fallback_stderr = _lookup(evidence, "stderr", "group_b")
    envelope_present = _lookup(evidence, "startup_error_envelope_present", "extra", "group_b")
    stdout_noise = _lookup(evidence, "stdout_noise_bytes", "extra", "artifacts", "group_b")
    double_broken_rc = _lookup(evidence, "double_broken_rc", "extra", "group_b")

    has_version_ok = (isinstance(fallback_stdout, str) and "0.2.0" in fallback_stdout) or (
        fallback_has_ver is True
    )
    has_envelope_ok = (
        isinstance(fallback_stderr, str) and "mindie-startup-error/1" in fallback_stderr
    ) or (envelope_present is True)

    checks: tuple[tuple[str, bool], ...] = (
        ("group_a_update_apply_rc_nonzero", _is_exact_int(update_rc) and update_rc != 0),
        ("group_a_pointers_sha_unchanged", pointers_unchanged is True),
        (
            "group_a_partial_leftovers_eq_0",
            _is_exact_int(partial_leftovers) and partial_leftovers == 0,
        ),
        ("group_b_fallback_rc_eq_0", _is_exact_int(fallback_rc) and fallback_rc == 0),
        ("group_b_fallback_version_020", has_version_ok),
        ("group_b_stderr_startup_error_schema", has_envelope_ok),
        ("group_b_stdout_noise_bytes_eq_0", _is_exact_int(stdout_noise) and stdout_noise == 0),
        ("group_b_double_broken_rc_eq_10", _is_exact_int(double_broken_rc) and double_broken_rc == 10),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(update_rc):
        metrics["update_apply_rc"] = update_rc
    if _is_exact_int(partial_leftovers):
        metrics["partial_leftovers"] = partial_leftovers
    if _is_exact_int(fallback_rc):
        metrics["fallback_rc"] = fallback_rc
    if _is_exact_int(stdout_noise):
        metrics["stdout_noise_bytes"] = stdout_noise
    if _is_exact_int(double_broken_rc):
        metrics["double_broken_rc"] = double_broken_rc
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.install.updater",
    )


def oracle_c03(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C03 physical oracle: read-only receipt directory honors P4.1 Receipt Honesty."""
    rc = _lookup_first(evidence, ("install_rc", "rc"), "extra")
    outcome = _lookup(evidence, "outcome", "extra")
    receipt_unconfirmed = _lookup(
        evidence, "receipt_unconfirmed", "extra", "artifacts", "privacy_checks"
    )
    receipt_warning = _lookup(evidence, "receipt_warning", "extra", "artifacts", "privacy_checks")
    shim_functional = _lookup(evidence, "shim_functional", "extra", "artifacts")
    perms_restored = _lookup(evidence, "permissions_restored", "extra", "artifacts")

    check_list: list[tuple[str, bool]] = [
        ("rc_eq_0", _is_exact_int(rc) and rc == 0),
        ("outcome_eq_succeeded", outcome == "succeeded"),
        ("receipt_unconfirmed_true", receipt_unconfirmed is True),
        ("receipt_warning_nonempty", _is_nonempty_str(receipt_warning)),
        ("shim_functional_true", shim_functional is True),
    ]
    if perms_restored is not _MISSING:
        check_list.append(("permissions_restored_true", perms_restored is True))

    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(rc):
        metrics["rc"] = rc
    if isinstance(outcome, str):
        metrics["outcome"] = outcome
    return build_oracle_verdict(
        check_list,
        metrics=metrics,
        defect_severity="P1",
        suspected_module="mindie_agent.install.installer",
    )


def oracle_c04(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C04 physical oracle: dual-session NPU lease contention, TTL reclaim & fence_token fencing."""
    l1_state = _lookup(evidence, "l1_state", "sqlite_checks", "extra")
    l2_state = _lookup(evidence, "l2_state", "sqlite_checks", "extra")
    f1 = _lookup_first(evidence, ("f1", "fence_token_1"), "sqlite_checks", "extra")
    f2 = _lookup_first(evidence, ("f2", "fence_token_2"), "sqlite_checks", "extra")
    stale_rc = _lookup_first(evidence, ("stale_rc", "stale_call_rc"), "extra", "sqlite_checks")
    stale_err = _lookup_first(
        evidence, ("stale_error", "stale_error_code", "stale_message"), "extra", "sqlite_checks"
    )
    active_leases = _lookup(evidence, "active_leases", "sqlite_checks", "extra")

    fences_valid = (
        _is_exact_int(f1) and _is_exact_int(f2) and f1 > 0 and f2 > 0 and f2 != f1
    )
    stale_err_ok = isinstance(stale_err, str) and (
        "fence_mismatch" in stale_err.lower() or "expired" in stale_err.lower()
    )

    checks: tuple[tuple[str, bool], ...] = (
        ("l1_state_expired_or_reclaimed", l1_state in ("expired", "reclaimed")),
        ("l2_state_active", l2_state == "active"),
        ("fence_token_advanced_f2_ne_f1", fences_valid),
        ("stale_owner1_rejected_nonzero", _is_exact_int(stale_rc) and stale_rc != 0),
        ("stale_owner1_error_fence_or_expired", stale_err_ok),
        ("final_active_leases_eq_0", _is_exact_int(active_leases) and active_leases == 0),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(f1):
        metrics["f1"] = f1
    if _is_exact_int(f2):
        metrics["f2"] = f2
    if _is_exact_int(active_leases):
        metrics["active_leases"] = active_leases
    if isinstance(l1_state, str):
        metrics["l1_state"] = l1_state
    if isinstance(l2_state, str):
        metrics["l2_state"] = l2_state
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.coord.host_queue_remote",
    )


def _check_c05_class(
    evidence: Mapping[str, Any],
    payload_results: Any,
    class_key: str,
    flat_bool_key: str,
) -> tuple[bool, bool]:
    """Return `(blocked_ok, saw_unknown_outcome)` for one C05 malicious payload class."""
    if isinstance(payload_results, Mapping) and class_key in payload_results:
        entry = payload_results[class_key]
        if isinstance(entry, Mapping):
            blocked = entry.get("blocked") is True
            err_code = entry.get("error_code", entry.get("code", entry.get("error")))
            has_structured_err = _is_nonempty_str(err_code) or _is_exact_int(err_code)
            saw_unknown = str(entry.get("outcome", "")).strip().lower() == "unknown"
            if class_key == "oversized_or_malformed_mcp_frame":
                jrpc_code = entry.get("jsonrpc_code", entry.get("code"))
                code_ok = (_is_exact_int(jrpc_code) and jrpc_code == -32700) or (
                    isinstance(err_code, str) and "-32700" in err_code
                )
                return (blocked and has_structured_err and code_ok and not saw_unknown), saw_unknown
            return (blocked and has_structured_err and not saw_unknown), saw_unknown

    flat_ok = _lookup(evidence, flat_bool_key, "extra", "privacy_checks") is True
    if class_key == "oversized_or_malformed_mcp_frame":
        frame_code = _lookup_first(
            evidence, ("mcp_frame_error_code", "malformed_frame_code"), "extra"
        )
        return (flat_ok and _is_exact_int(frame_code) and frame_code == -32700), False
    return flat_ok, False


def oracle_c05(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C05 physical oracle: 7-class malicious payload storm blocked cleanly + MCP stays healthy."""
    evil_absent = _lookup(evidence, "evil_file_absent", "artifacts", "privacy_checks", "extra")
    payload_results = _lookup(evidence, "payload_results", "extra", "privacy_checks")
    unknown_count = _lookup(evidence, "unknown_outcome_count", "extra")
    followup_is_err = _lookup(evidence, "followup_kb_query_is_error", "extra")
    followup_ok = _lookup(evidence, "followup_kb_query_ok", "extra")

    checks: list[tuple[str, bool]] = [("evil_file_absent_true", evil_absent is True)]
    any_entry_unknown = False
    blocked_total = 0
    for class_key, flat_key in _C05_PAYLOAD_CLASSES:
        cls_ok, saw_unknown = _check_c05_class(evidence, payload_results, class_key, flat_key)
        any_entry_unknown = any_entry_unknown or saw_unknown
        if cls_ok:
            blocked_total += 1
        checks.append((f"blocked_{class_key}", cls_ok))

    has_all_payload_entries = isinstance(payload_results, Mapping) and all(
        k in payload_results for k, _ in _C05_PAYLOAD_CLASSES
    )
    zero_unknown_ok = (
        (_is_exact_int(unknown_count) and unknown_count == 0 and not any_entry_unknown)
        or (unknown_count is _MISSING and has_all_payload_entries and not any_entry_unknown)
    )
    checks.append(("zero_unknown_outcomes", zero_unknown_ok))
    checks.append(
        (
            "followup_kb_query_healthy",
            (followup_is_err is False) or (followup_ok is True),
        )
    )

    metrics: dict[str, float | int | str] = {"blocked_classes": blocked_total}
    if _is_exact_int(unknown_count):
        metrics["unknown_outcome_count"] = unknown_count
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.mcp.server",
    )


def oracle_c06(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C06 physical oracle: 16-way SQLite WAL, update.lock deferral, corrupt outbox & DrvFS block."""
    all_rc_zero = _lookup(evidence, "all_rc_zero", "sqlite_checks", "extra")
    row_count = _lookup(evidence, "row_count", "sqlite_checks", "extra")
    journal_mode = _lookup(evidence, "journal_mode", "sqlite_checks", "extra")
    lock_defer_rc = _lookup_first(
        evidence, ("lock_defer_rc", "update_lock_rc"), "extra", "sqlite_checks"
    )
    sha_unchanged = _lookup_first(
        evidence,
        ("corrupt_db_sha_unchanged", "sha_unchanged"),
        "sqlite_checks",
        "artifacts",
        "extra",
    )
    outbox_corrupted = _lookup(evidence, "outbox_corrupted", "sqlite_checks", "extra")
    drvfs_rc = _lookup(evidence, "drvfs_rc", "extra", "sqlite_checks")
    drvfs_err = _lookup_first(
        evidence, ("drvfs_error_type", "drvfs_error"), "extra", "sqlite_checks"
    )
    drvfs_blocked = _lookup(evidence, "drvfs_blocked", "extra", "sqlite_checks")
    drvfs_files = _lookup(evidence, "drvfs_files_written", "artifacts", "extra", "sqlite_checks")

    corrupt_reported = (outbox_corrupted is True) or (
        isinstance(outbox_corrupted, str) and "outbox_corrupted" in outbox_corrupted.lower()
    )
    drvfs_err_ok = (
        isinstance(drvfs_err, str) and "drvfsunsupportederror" in drvfs_err.lower()
    ) or (drvfs_blocked is True)

    checks: tuple[tuple[str, bool], ...] = (
        ("wal_16way_all_rc_zero", all_rc_zero is True),
        ("wal_16way_row_count_eq_16", _is_exact_int(row_count) and row_count == 16),
        (
            "wal_journal_mode_eq_wal",
            isinstance(journal_mode, str) and journal_mode.strip().lower() == "wal",
        ),
        ("update_lock_defer_rc_eq_11", _is_exact_int(lock_defer_rc) and lock_defer_rc == 11),
        ("corrupt_outbox_sha_unchanged", sha_unchanged is True),
        ("corrupt_outbox_reported", corrupt_reported),
        ("drvfs_rc_eq_10", _is_exact_int(drvfs_rc) and drvfs_rc == 10),
        ("drvfs_error_raised", drvfs_err_ok),
        ("drvfs_files_written_eq_0", _is_exact_int(drvfs_files) and drvfs_files == 0),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(row_count):
        metrics["row_count"] = row_count
    if isinstance(journal_mode, str):
        metrics["journal_mode"] = journal_mode
    if _is_exact_int(lock_defer_rc):
        metrics["lock_defer_rc"] = lock_defer_rc
    if _is_exact_int(drvfs_rc):
        metrics["drvfs_rc"] = drvfs_rc
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.core.sqlite",
    )


def oracle_c07(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C07 physical oracle: 12-way diagnostics flood 4x1 MiB ring quota, <5ms p99 & redacted bundle."""
    segment_count = _lookup(evidence, "segment_count", "artifacts", "extra")
    max_seg_bytes = _lookup(evidence, "max_segment_bytes", "artifacts", "extra")
    total_bytes = _lookup(evidence, "total_bytes", "artifacts", "extra")
    unhandled_exc = _lookup(evidence, "unhandled_exceptions", "extra")
    p99_ms = _lookup(evidence, "p99_write_ms", "extra")
    bundle_bytes = _lookup(evidence, "bundle_bytes", "artifacts", "extra")
    bundle_valid_json = _lookup(evidence, "bundle_valid_json", "artifacts", "extra")
    redact_rc = _lookup(evidence, "redact_check_rc", "privacy_checks", "extra")

    checks: tuple[tuple[str, bool], ...] = (
        ("ring_segment_count_1_to_4", _is_exact_int(segment_count) and 1 <= segment_count <= 4),
        (
            "ring_max_segment_le_1mib",
            _is_exact_int(max_seg_bytes) and 1 <= max_seg_bytes <= 1_048_576,
        ),
        (
            "ring_total_bytes_le_4_5mib",
            _is_exact_int(total_bytes) and 1 <= total_bytes <= 4_718_592,
        ),
        ("ring_unhandled_exceptions_eq_0", _is_exact_int(unhandled_exc) and unhandled_exc == 0),
        ("ring_p99_write_ms_lt_5", _is_exact_number(p99_ms) and 0.0 <= float(p99_ms) < 5.0),
        (
            "diag_bundle_bytes_le_1mib",
            _is_exact_int(bundle_bytes) and 1 <= bundle_bytes <= 1_048_576,
        ),
        ("diag_bundle_valid_json", bundle_valid_json is True),
        ("kb_redact_check_rc_eq_0", _is_exact_int(redact_rc) and redact_rc == 0),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(segment_count):
        metrics["segment_count"] = segment_count
    if _is_exact_int(total_bytes):
        metrics["total_bytes"] = total_bytes
    if _is_exact_number(p99_ms):
        metrics["p99_write_ms"] = round(float(p99_ms), 3)
    if _is_exact_int(bundle_bytes):
        metrics["bundle_bytes"] = bundle_bytes
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P1",
        suspected_module="mindie_agent.diagnostics.ring",
    )


def oracle_c08(evidence: Mapping[str, Any]) -> OracleVerdict:
    """C08 physical oracle: timeout budget, TimeoutError precedence, 0 orphans & HTTP TCP RST."""
    elapsed_ok = _lookup(evidence, "elapsed_within_bounds", "extra", "process_checks")
    timeout_preserved = _lookup(evidence, "timeout_preserved", "extra", "process_checks")
    orphans = _lookup(evidence, "orphans", "process_checks", "extra")
    hit_count = _lookup(evidence, "capture_hit_count", "extra")
    capture_rc = _lookup(evidence, "capture_rc", "extra")
    capture_outcome = _lookup(evidence, "capture_outcome", "extra")
    dispatched = _lookup(evidence, "request_dispatched", "extra")
    retry_forbidden = _lookup(evidence, "retry_forbidden", "extra")

    checks: tuple[tuple[str, bool], ...] = (
        ("elapsed_within_bounds_true", elapsed_ok is True),
        ("timeout_error_preserved_true", timeout_preserved is True),
        ("zero_orphan_processes", _is_exact_int(orphans) and orphans == 0),
        ("capture_hit_count_eq_1", _is_exact_int(hit_count) and hit_count == 1),
        ("capture_rc_eq_11", _is_exact_int(capture_rc) and capture_rc == 11),
        ("capture_outcome_eq_unknown", capture_outcome == "unknown"),
        ("request_dispatched_true", dispatched is True),
        ("retry_forbidden_true", retry_forbidden is True),
    )
    metrics: dict[str, float | int | str] = {}
    if _is_exact_int(orphans):
        metrics["orphans"] = orphans
    if _is_exact_int(hit_count):
        metrics["capture_hit_count"] = hit_count
    if _is_exact_int(capture_rc):
        metrics["capture_rc"] = capture_rc
    if isinstance(capture_outcome, str):
        metrics["capture_outcome"] = capture_outcome
    return build_oracle_verdict(
        checks,
        metrics=metrics,
        defect_severity="P0",
        suspected_module="mindie_agent.integrations.profiler_adapter",
    )


_ORACLE_MAP = {
    "C01": oracle_c01,
    "C02": oracle_c02,
    "C03": oracle_c03,
    "C04": oracle_c04,
    "C05": oracle_c05,
    "C06": oracle_c06,
    "C07": oracle_c07,
    "C08": oracle_c08,
}


def evaluate_chaos_oracle(case_id: str, evidence: Mapping[str, Any]) -> OracleVerdict:
    """Dispatch `case_id` (`C01..C08`) to its strict physical chaos oracle."""
    oracle = _ORACLE_MAP.get(case_id)
    if oracle is None:
        raise ValueError(f"Unknown chaos case_id: {case_id!r}; expected one of {CHAOS_CASE_IDS}")
    return oracle(evidence)


# ---------------------------------------------------------------------------
# Guaranteed Chaos Cleanup (`finally:`)
# ---------------------------------------------------------------------------


def cleanup_chaos_case(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    case_id: str,
) -> bool:
    """Restore permissions and remove local/remote isolated chaos scratch for `case_id`."""
    ok = True
    sandbox = _case_sandbox_dir(ws, case_id)
    if sandbox.exists():
        if not _restore_tree_permissions(sandbox):
            ok = False
        try:
            shutil.rmtree(sandbox)
        except TimeoutError:
            raise
        except OSError:
            ok = False

    if (
        case_id in ("C01", "C04", "C08")
        and ws.remote_sandbox.startswith("/tmp/mindie-qa-")
        and ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
        and env.venv_cli.is_file()
    ):
        remote_dir = f"{ws.remote_sandbox}/chaos_{case_id.lower()}"
        rm_cmd = f"rm -rf {remote_dir}"
        try:
            sub_env = _default_sub_env(env, ws)
            _exec_cmd(
                [
                    str(env.venv_cli),
                    "remote",
                    "bash",
                    "--target",
                    ws.host_alias,
                    "--command",
                    rm_cmd,
                ],
                cwd=ws.data_home if ws.data_home.is_dir() else None,
                env=sub_env,
                timeout_s=15.0,
            )
        except TimeoutError:
            raise
        except OSError:
            ok = False
    return ok


def _cleanup_c01(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C01")


def _cleanup_c02(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C02")


def _cleanup_c03(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C03")


def _cleanup_c04(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C04")


def _cleanup_c05(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C05")


def _cleanup_c06(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C06")


def _cleanup_c07(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C07")


def _cleanup_c08(env: PatrolEnvironment, ws: GroupWorkspace) -> bool:
    return cleanup_chaos_case(env, ws, "C08")


# ---------------------------------------------------------------------------
# Isolated Wheelhouse Helper Source (Shared by Local C02 & C03 Probes)
# ---------------------------------------------------------------------------

_SYNTHETIC_WHEEL_HELPER_SRC = """\
def build_synthetic_wheel(dest_dir, version, *, inject_torch_npu=False, stdout_noise=""):
    import zipfile

    from mindie_agent.contracts.digest import wheel_record_sha256
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl = dest_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist_info = f"mindie_agent-{version}.dist-info"
    init_lines = ['\"\"\"Synthetic chaos wheel.\"\"\"\\n', 'import sys, types\\n']
    if inject_torch_npu:
        init_lines.append("sys.modules['torch_npu'] = types.ModuleType('torch_npu')\\n")
    init_lines.append(f"__version__ = {version!r}\\n")
    main_py = (
        "import json, sys\\n"
        "from mindie_agent import __version__\\n"
        "def main():\\n"
        "    args = sys.argv[1:]\\n"
        "    if args == ['--version']:\\n"
        "        sys.stdout.write(f'mindie-agent {__version__}\\\\n')\\n"
        "        return 0\\n"
        "    if args[:2] == ['mcp', 'serve']:\\n"
        + (f"        sys.stdout.write({stdout_noise!r})\\n" if stdout_noise else "")
        + "        for raw in sys.stdin:\\n"
        "            line = raw.strip()\\n"
        "            if not line: continue\\n"
        "            req = json.loads(line)\\n"
        "            mid, method = req.get('id'), req.get('method')\\n"
        "            if method == 'initialize':\\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'mindie-agent', 'version': __version__}}}\\n"
        "            elif method == 'tools/list':\\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': [{'name': 'kb_query'}, {'name': 'kb_explain'}]}}\\n"
        "            else:\\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {}}\\n"
        "            sys.stdout.write(json.dumps(resp) + '\\\\n')\\n"
        "            sys.stdout.flush()\\n"
        "        return 0\\n"
        "    return 2\\n"
        "if __name__ == '__main__':\\n"
        "    raise SystemExit(main())\\n"
    )
    files = {
        "mindie_agent/__init__.py": "".join(init_lines).encode("utf-8"),
        "mindie_agent/__main__.py": main_py.encode("utf-8"),
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\\nName: mindie-agent\\nVersion: {version}\\n".encode("utf-8"),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\\nGenerator: mindie-chaos\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
    }
    rec = []
    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(rel, content)
            dig = wheel_record_sha256(content)
            rec.append(f"{rel},sha256={dig},{len(content)}")
        rec_rel = f"{dist_info}/RECORD"
        rec.append(f"{rec_rel},,")
        zf.writestr(rec_rel, ("\\n".join(rec) + "\\n").encode("utf-8"))
    return whl
"""


# ---------------------------------------------------------------------------
# Chaos Case Runners (`_run_c01`..`_run_c08`)
# ---------------------------------------------------------------------------


def _run_c01(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C01: SSH mid-flight disconnect / SIGKILL remote job & anti-double-write reconciliation."""
    t0 = time.perf_counter()
    assert ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C01")
    tag = f"mindie_c01_{uuid.uuid4().hex[:10]}"
    remote_dir = f"{ws.remote_sandbox}/chaos_c01"
    hq_dir = f"{remote_dir}/hq"

    probe_src = """\
    import json, sys, threading, time
    from mindie_agent.coord.api import LeaseRequest
    from mindie_agent.coord.host_queue_client import (
        HostQueueClient,
        build_subreaper_exit_hook,
        build_subreaper_start_spec,
    )
    from mindie_agent.coord.machines import load_machines
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.remote.api import RemoteBashRequest
    from mindie_agent.remote.ops_exec import go_gated_job, prepare_gated_job, remote_bash
    from mindie_agent.remote.ssh_pool import RpcConnectionPool

    host_alias, remote_dir, hq_dir, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    ledger_path = f"{remote_dir}/c01_ledger.txt"
    out = {}

    # 1. Pre-send control group: unreachable loopback port -> NOT_SENT + FAILED.
    ctrl_pool = RpcConnectionPool()
    try:
        ctrl = remote_bash(
            RemoteBashRequest(command="echo c01_pre_send", target="root@127.0.0.1:1"),
            pool=ctrl_pool,
            deadline=Deadline.from_timeout(6.0, cleanup_grace_s=1.0),
        )
        out["pre_send_submission_state"] = ctrl.submission.value
        out["pre_send_outcome"] = ctrl.outcome.value
    finally:
        ctrl_pool.close_all()

    # 2. Isolated lease + gated job with exit_hook + mid-flight SSH kill on write.
    reg = load_machines()
    hq = HostQueueClient(registry=reg, host_state_dir=hq_dir)
    acq = hq.submit_acquire(
        LeaseRequest(
            host_alias=host_alias,
            owner="chaos-c01",
            requested_count=1,
            queue_ttl_s=45.0,
            heartbeat_ttl_s=45.0,
        )
    )
    hook_released = False
    try:
        if acq.state == "active":
            gated_spec = build_subreaper_start_spec(
                acq,
                job_id=f"c01-gated-{tag}",
                command=f"mkdir -p {remote_dir} && sleep 1 && echo gated_done_{tag}",
                cwd="/tmp",
                host_state_dir=hq_dir,
                payload=hq.payload,
                yield_ms=500,
                description="chaos-c01-exit-hook",
            )
            hook_pool = RpcConnectionPool()
            try:
                prepare_gated_job(host_alias, gated_spec, pool=hook_pool)
                go_gated_job(host_alias, gated_spec.job_id, pool=hook_pool)
            finally:
                hook_pool.close_all()

        # In-flight SSH disconnect test on dedicated pool (anti-double-write).
        kill_pool = RpcConnectionPool()
        disc_holder = {}

        def _invoke_inflight():
            cmd = (
                f"mkdir -p {remote_dir} && "
                f"printf '%s\\n' '{tag}' >> '{ledger_path}' && "
                f"sleep 4 # {tag}"
            )
            disc_holder["res"] = remote_bash(
                RemoteBashRequest(command=cmd, target=host_alias, yield_ms=8000),
                pool=kill_pool,
                deadline=Deadline.from_timeout(20.0, cleanup_grace_s=2.0),
            )

        t = threading.Thread(target=_invoke_inflight, daemon=True)
        t.start()
        killed_transport = False
        kill_deadline = time.monotonic() + 8.0
        while t.is_alive() and time.monotonic() < kill_deadline:
            conns = list(getattr(kill_pool, "_conns", {}).values())
            for conn in conns:
                proc = getattr(conn, "_process", None)
                if proc is not None and proc.poll() is None:
                    time.sleep(1.5)
                    proc.terminate_tree(grace_s=0.0)
                    killed_transport = True
                    break
            if killed_transport:
                break
            time.sleep(0.1)
        t.join(timeout=12.0)
        kill_pool.close_all()

        disc_res = disc_holder.get("res")
        if disc_res is not None:
            out["disconnected_submission_state"] = disc_res.submission.value
            out["disconnected_outcome"] = disc_res.outcome.value
            out["disconnected_rc"] = int(disc_res.exit_code)

        # Wait briefly for remote job + exit_hook completion, then reconcile.
        time.sleep(4.5)
        check_pool = RpcConnectionPool()
        try:
            tag_pat = f"[{tag[0]}]{tag[1:]}" if tag else tag
            verify_cmd = (
                f"occ=$(grep -c '^{tag}$' '{ledger_path}' 2>/dev/null || echo 0); "
                f"orph=$(pgrep -f '{tag_pat}' 2>/dev/null | wc -l | tr -d ' '); "
                'printf "{\\"ledger_occurrences\\":%s,\\"pgrep_orphans\\":%s}\\n" "$occ" "$orph"'
            )
            vres = remote_bash(
                RemoteBashRequest(command=verify_cmd, target=host_alias, yield_ms=8000),
                pool=check_pool,
                deadline=Deadline.from_timeout(15.0, cleanup_grace_s=2.0),
            )
            vstdout = str((vres.payload or {}).get("stdout", "")).strip()
            for ln in reversed(vstdout.splitlines()):
                if ln.strip().startswith("{"):
                    parsed = json.loads(ln.strip())
                    out["ledger_occurrences"] = int(parsed.get("ledger_occurrences", -1))
                    out["pgrep_orphans"] = int(parsed.get("pgrep_orphans", -1))
                    break
        finally:
            check_pool.close_all()

        st = hq.status(host_alias, lease_id=acq.lease_id)
        leases = st.get("leases", []) if isinstance(st, dict) else []
        if leases and isinstance(leases[0], dict):
            out["lease_state"] = str(leases[0].get("state", ""))
            hook_released = out["lease_state"] == "released"
    finally:
        if not hook_released:
            try:
                hq.release(
                    host_alias,
                    lease_id=acq.lease_id,
                    coordination_epoch=acq.coordination_epoch,
                    fence_token=acq.fence_token if acq.state == "active" else None,
                    quiet=True,
                )
            except TimeoutError:
                raise
            except Exception:
                pass

    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c01.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), ws.host_alias, remote_dir, hq_dir, tag],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=55.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {"ledger_occurrences": parsed["ledger_occurrences"]}
        if "ledger_occurrences" in parsed
        else {},
        "sqlite_checks": {"lease_state": parsed["lease_state"]} if "lease_state" in parsed else {},
        "process_checks": {"pgrep_orphans": parsed["pgrep_orphans"]}
        if "pgrep_orphans" in parsed
        else {},
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c01(evidence)
    return CaseResult(
        case_id="C01",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_remote_ssh_kill",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C01 SSH mid-flight disconnect + anti-double-write on {ws.host_alias}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c02(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C02: Corrupted pointers.json / tampered wheel / bad torch_npu wheel forced Active fallback."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C02")

    probe_body = textwrap.dedent(
        """\
        import json, sys

        from mindie_agent.core.io import sha256_file
        from pathlib import Path
        from mindie_agent.core.outcome import Deadline, OutcomeState
        from mindie_agent.core.process import ProcessSpec, run_owned
        from mindie_agent.install import shim as shim_mod
        from mindie_agent.install import updater as updater_mod

        sandbox = Path(sys.argv[1])
        data_home = sandbox / "data_home"
        cache_home = sandbox / "cache_home"
        wh_good_1 = sandbox / "wh_good_1"
        wh_good_2 = sandbox / "wh_good_2"
        wh_bad_torch = sandbox / "wh_bad_torch"

        build_synthetic_wheel(wh_good_1, "0.2.0")
        build_synthetic_wheel(wh_good_2, "0.2.1")
        build_synthetic_wheel(wh_bad_torch, "0.2.2", inject_torch_npu=True)

        # Seed previous (0.2.0) and active (0.2.1) slots cleanly via real apply_update.
        r1 = updater_mod.apply_update(data_home=data_home, cache_home=cache_home, wheelhouse_dir=wh_good_1, channel_revision=1)
        r2 = updater_mod.apply_update(data_home=data_home, cache_home=cache_home, wheelhouse_dir=wh_good_2, channel_revision=2)
        ptrs_path = data_home / "runtime" / "pointers.json"
        sha_before = sha256_file(ptrs_path)
        runtimes_dir = data_home / "runtime" / "runtimes"
        slots_before = sorted(p.name for p in runtimes_dir.iterdir() if p.is_dir())

        # Group A: bad torch_npu wheel must fail probe, keep pointers SHA unchanged, leave 0 partial leftovers.
        bad_res = updater_mod.apply_update(
            data_home=data_home,
            cache_home=cache_home,
            wheelhouse_dir=wh_bad_torch,
            channel_revision=3,
        )
        sha_after = sha256_file(ptrs_path)
        slots_after = sorted(p.name for p in runtimes_dir.iterdir() if p.is_dir())
        partial_leftovers = sum(
            1 for p in runtimes_dir.iterdir()
            if p.name not in slots_before or p.name.endswith((".tmp", ".partial"))
        )

        # Group B: break current slot (0.2.1) -> shim falls back to previous (0.2.0) cleanly.
        ptrs_obj = json.loads(ptrs_path.read_text(encoding="utf-8"))
        active_slot_dir = runtimes_dir / ptrs_obj["current"]
        prev_slot_dir = runtimes_dir / ptrs_obj["previous"]
        active_py = updater_mod.slot_python_path(active_slot_dir)
        if active_py.exists() or active_py.is_symlink():
            active_py.unlink()

        shim_path = shim_mod.shim_path_for(data_home)
        env_ov = (("MINDIE_DATA_HOME", str(data_home)), ("PYTHONPATH", ""))
        fb = run_owned(
            ProcessSpec(
                argv=(sys.executable, str(shim_path), "--version"),
                deadline=Deadline.from_timeout(15.0, cleanup_grace_s=2.0),
                env_overrides=env_ov,
            )
        )
        fb_out = fb.stdout.decode("utf-8", errors="replace")
        fb_err = fb.stderr.decode("utf-8", errors="replace")
        clean_expected = "mindie-agent 0.2.0"
        if fb_out.strip() == clean_expected:
            stdout_noise_bytes = 0
        else:
            stdout_noise_bytes = max(1, abs(len(fb_out.strip().encode("utf-8")) - len(clean_expected.encode("utf-8"))))

        # Double-broken: break previous slot as well -> exit 10 + mindie-startup-error/1.
        prev_py = updater_mod.slot_python_path(prev_slot_dir)
        if prev_py.exists() or prev_py.is_symlink():
            prev_py.unlink()
        db = run_owned(
            ProcessSpec(
                argv=(sys.executable, str(shim_path), "--version"),
                deadline=Deadline.from_timeout(15.0, cleanup_grace_s=2.0),
                env_overrides=env_ov,
            )
        )

        # Corrupted pointers.json check -> exit 10.
        ptrs_path.write_text("{corrupt-json", encoding="utf-8")
        cp = run_owned(
            ProcessSpec(
                argv=(sys.executable, str(shim_path), "--version"),
                deadline=Deadline.from_timeout(15.0, cleanup_grace_s=2.0),
                env_overrides=env_ov,
            )
        )

        out = {
            "seed_ok": (r1.outcome is OutcomeState.SUCCEEDED and r2.outcome is OutcomeState.SUCCEEDED),
            "update_apply_rc": int(bad_res.exit_code),
            "pointers_sha_unchanged": (sha_before == sha_after and slots_after == slots_before),
            "partial_leftovers": int(partial_leftovers),
            "fallback_rc": int(fb.exit_code if fb.exit_code is not None else -1),
            "fallback_stdout": fb_out,
            "fallback_stderr": fb_err,
            "stdout_noise_bytes": int(stdout_noise_bytes),
            "double_broken_rc": int(db.exit_code if db.exit_code is not None else -1),
            "corrupt_pointers_rc": int(cp.exit_code if cp.exit_code is not None else -1),
        }
        print(json.dumps(out))
        """
    )
    probe_src = f"{_SYNTHETIC_WHEEL_HELPER_SRC}\n{probe_body}"
    probe_path = _write_probe_script(sandbox, "probe_c02.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox)],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=55.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {
            k: parsed[k]
            for k in ("pointers_sha_unchanged", "partial_leftovers", "stdout_noise_bytes")
            if k in parsed
        },
        "sqlite_checks": {},
        "process_checks": {},
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c02(evidence)
    return CaseResult(
        case_id="C02",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_local_sandbox",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C02 bad wheel probe rejection + shim fallback in {sandbox}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c03(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C03: Read-only receipt directory honoring P4.1 Receipt Honesty + permission restore."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C03")

    probe_body = textwrap.dedent(
        """\
        import json, os, shutil, sys
        from pathlib import Path
        from mindie_agent.core.outcome import Deadline, OutcomeState
        from mindie_agent.core.process import ProcessSpec, run_owned
        from mindie_agent.install.installer import InstallOptions, install_mindie_agent

        sandbox = Path(sys.argv[1])
        data_home = sandbox / "data_home"
        config_home = sandbox / "config_home"
        ro_cache = sandbox / "ro_cache"
        wh_dir = sandbox / "wh_c03"
        ro_cache.mkdir(parents=True, exist_ok=True)
        build_synthetic_wheel(wh_dir, "0.2.0")

        blocker_dir = ro_cache / "install-receipt.json"
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if os.name == "nt" or is_root:
            # Directory at target receipt path forces OSError on atomic os.replace even as root/Windows.
            blocker_dir.mkdir(parents=True, exist_ok=True)
            (blocker_dir / "keep").write_text("ro-lock", encoding="utf-8")
        else:
            os.chmod(ro_cache, 0o555)

        out = {}
        try:
            receipt = install_mindie_agent(
                InstallOptions(
                    hosts=(),
                    wheelhouse_dir=wh_dir,
                    non_interactive=True,
                    data_home=data_home,
                    config_home=config_home,
                    cache_home=ro_cache,
                ),
                host_installers=(),
            )
            shim_res = run_owned(
                ProcessSpec(
                    argv=(sys.executable, str(receipt.plan.shim_path), "--version"),
                    deadline=Deadline.from_timeout(15.0, cleanup_grace_s=2.0),
                    env_overrides=(("MINDIE_DATA_HOME", str(data_home)), ("PYTHONPATH", "")),
                )
            )
            shim_out = shim_res.stdout.decode("utf-8", errors="replace")
            out["install_rc"] = int(receipt.exit_code)
            out["outcome"] = receipt.outcome.value
            out["receipt_unconfirmed"] = bool(receipt.receipt_unconfirmed)
            out["receipt_warning"] = receipt.receipt_warning or ""
            out["shim_functional"] = (
                shim_res.outcome is OutcomeState.SUCCEEDED
                and shim_res.exit_code == 0
                and "0.2.0" in shim_out
            )
        finally:
            restored = True
            try:
                if os.name != "nt":
                    os.chmod(ro_cache, 0o755)
                if blocker_dir.is_dir():
                    shutil.rmtree(blocker_dir)
                probe_write = ro_cache / ".write_check"
                probe_write.write_text("ok", encoding="utf-8")
                probe_write.unlink()
            except TimeoutError:
                raise
            except OSError:
                restored = False
            out["permissions_restored"] = restored

        print(json.dumps(out))
        """
    )
    probe_src = f"{_SYNTHETIC_WHEEL_HELPER_SRC}\n{probe_body}"
    probe_path = _write_probe_script(sandbox, "probe_c03.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox)],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=40.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": parsed.get("install_rc", rc),
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {
            k: parsed[k]
            for k in ("shim_functional", "permissions_restored")
            if k in parsed
        },
        "sqlite_checks": {},
        "process_checks": {},
        "privacy_checks": {
            k: parsed[k]
            for k in ("receipt_unconfirmed", "receipt_warning")
            if k in parsed
        },
        "extra": parsed,
    }
    verdict = oracle_c03(evidence)
    return CaseResult(
        case_id="C03",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_local_sandbox",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C03 read-only receipt directory P4.1 honesty in {sandbox}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c04(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C04: Dual-session NPU lease contention + Owner-1 SIGKILL TTL reclaim + stale fence rejection."""
    t0 = time.perf_counter()
    assert ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C04")
    hq_dir = f"{ws.remote_sandbox}/chaos_c04/hq"

    probe_src = """\
    import json, sys, time
    from mindie_agent.coord.api import LeaseRequest
    from mindie_agent.coord.host_queue_client import HostQueueClient, HostQueueError
    from mindie_agent.coord.machines import load_machines

    host_alias, hq_dir = sys.argv[1], sys.argv[2]
    reg = load_machines()
    hq = HostQueueClient(registry=reg, host_state_dir=hq_dir)
    out = {}
    l1 = None
    l2 = None
    try:
        # Owner-1 acquires a 1-card exclusive lease with a tight 3s heartbeat TTL.
        l1 = hq.submit_acquire(
            LeaseRequest(
                host_alias=host_alias,
                owner="chaos-c04-owner1",
                requested_count=1,
                queue_ttl_s=30.0,
                heartbeat_ttl_s=3.0,
            )
        )
        out["f1"] = int(l1.fence_token)
        # Owner-2 contends for the EXACT same physical die so it enters queued state.
        req2_kwargs = {
            "host_alias": host_alias,
            "owner": "chaos-c04-owner2",
            "requested_count": 1,
            "queue_ttl_s": 30.0,
            "heartbeat_ttl_s": 30.0,
        }
        if l1.allowed_phy_ids:
            req2_kwargs["requested_devices"] = tuple(l1.allowed_phy_ids)
        l2 = hq.submit_acquire(LeaseRequest(**req2_kwargs))

        # Simulate Owner-1 SIGKILL (stop heartbeating) and wait past TTL for reclaim.
        time.sleep(4.0)
        # Trigger housekeeping + promotion via a third short-lived status/housekeep cycle.
        hq._rpc(hq._resolve_machine(host_alias), "housekeep", {}, timeout_s=15.0)
        st = hq.status(host_alias)
        leases_by_id = {
            row["lease_id"]: row
            for row in (st.get("leases", []) if isinstance(st, dict) else [])
            if isinstance(row, dict) and "lease_id" in row
        }
        row1 = leases_by_id.get(l1.lease_id, {})
        row2 = leases_by_id.get(l2.lease_id, {})
        out["l1_state"] = str(row1.get("state", ""))
        out["l2_state"] = str(row2.get("state", ""))
        f2_val = int(row2.get("fence_token", 0) or 0)
        out["f2"] = f2_val

        # Stale Owner-1 heartbeat using old fence_token must be rejected cleanly.
        try:
            hq.heartbeat(
                host_alias,
                lease_id=l1.lease_id,
                coordination_epoch=l1.coordination_epoch,
                fence_token=l1.fence_token,
            )
            out["stale_rc"] = 0
            out["stale_error"] = ""
        except HostQueueError as exc:
            out["stale_rc"] = 1
            out["stale_error"] = f"{exc.error_code}: {exc}"

        # Release Owner-2 cleanly and verify 0 active leases remain.
        hq.release(
            host_alias,
            lease_id=l2.lease_id,
            coordination_epoch=l2.coordination_epoch,
            fence_token=f2_val if out["l2_state"] == "active" else None,
            quiet=True,
        )
        st_final = hq.status(host_alias)
        active_count = sum(
            1
            for row in (st_final.get("leases", []) if isinstance(st_final, dict) else [])
            if isinstance(row, dict) and row.get("state") == "active"
        )
        out["active_leases"] = int(active_count)
    finally:
        for rec in (l1, l2):
            if rec is None:
                continue
            try:
                hq.release(
                    host_alias,
                    lease_id=rec.lease_id,
                    coordination_epoch=rec.coordination_epoch,
                    fence_token=None,
                    quiet=True,
                )
            except TimeoutError:
                raise
            except Exception:
                pass

    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c04.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), ws.host_alias, hq_dir],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=45.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {},
        "sqlite_checks": {
            k: parsed[k]
            for k in ("l1_state", "l2_state", "f1", "f2", "active_leases")
            if k in parsed
        },
        "process_checks": {},
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c04(evidence)
    return CaseResult(
        case_id="C04",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_remote_hq_contention",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C04 dual-session HostQueue TTL reclaim + fence_token on {ws.host_alias}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c05(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C05: 7-class malicious payload storm + follow-up healthy MCP kb_query."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C05")

    probe_src = """\
    import io, json, struct, sys, tarfile, zlib
    from pathlib import Path
    from mindie_agent.core.cli_kit import InputPayloadError, load_json_input_file
    from mindie_agent.core.io import safe_extract_archive
    from mindie_agent.core.outcome import PreconditionError
    from mindie_agent.knowledge.uri import normalize_node_prefix, parse_ref
    from mindie_agent.mcp.server import create_server
    from mindie_agent.remote.api import CommandPolicyError, RemoteError
    from mindie_agent.remote.command_policy import check_command
    from mindie_agent.remote.media_image import inspect_image_bytes

    sandbox = Path(sys.argv[1])
    host_flag = sys.argv[2]
    payload_results = {}
    unknown_count = 0

    def _record(name, *, blocked, error_code, outcome="failed", jsonrpc_code=None):
        global unknown_count
        if str(outcome).lower() == "unknown":
            unknown_count += 1
        entry = {"blocked": bool(blocked), "error_code": str(error_code), "outcome": str(outcome)}
        if jsonrpc_code is not None:
            entry["jsonrpc_code"] = int(jsonrpc_code)
        payload_results[name] = entry

    # Class 1: Path traversal tar archive.
    evil_tar = sandbox / "evil_traversal.tar"
    extract_dir = sandbox / "extract_root"
    extract_dir.mkdir(parents=True, exist_ok=True)
    evil_target = sandbox / "c05_evil_escaped.txt"
    with tarfile.open(evil_tar, "w") as tf:
        info = tarfile.TarInfo(name="../../c05_evil_escaped.txt")
        blob = b"pwned"
        info.size = len(blob)
        tf.addfile(info, io.BytesIO(blob))
    try:
        safe_extract_archive(evil_tar, extract_dir)
        _record("path_traversal_tar", blocked=False, error_code="", outcome="succeeded")
    except PreconditionError as exc:
        _record("path_traversal_tar", blocked=True, error_code=exc.error_code, outcome="failed")
    evil_file_absent = (not evil_target.exists()) and (not (sandbox.parent / "c05_evil_escaped.txt").exists())

    # Class 2: Nested destructive command injection (NEVER confirm=True).
    try:
        check_command('bash -c "echo ok && $(npu-smi set -t reset -i 0)"', confirm=False)
        _record("nested_reset_injection", blocked=False, error_code="", outcome="succeeded")
    except CommandPolicyError as exc:
        _record(
            "nested_reset_injection",
            blocked=True,
            error_code=getattr(exc, "code", getattr(exc, "error_code", "")),
            outcome="failed",
        )

    # Class 4: 8000x8000 pixel-bomb PNG AND 33 MiB oversized PNG.
    def _png_chunk(tag, body):
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    bomb_png = (
        b"\\x89PNG\\r\\n\\x1a\\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8000, 8000, 8, 6, 0, 0, 0))
        + _png_chunk(b"IEND", b"")
    )
    pixel_err = ""
    size_err = ""
    try:
        inspect_image_bytes(bomb_png)
    except RemoteError as exc:
        pixel_err = getattr(exc, "code", getattr(exc, "error_code", ""))
    big_png = b"\\x89PNG\\r\\n\\x1a\\n" + (b"\\x00" * (33 * 1024 * 1024))
    try:
        inspect_image_bytes(big_png)
    except RemoteError as exc:
        size_err = getattr(exc, "code", getattr(exc, "error_code", ""))
    del big_png
    _record(
        "oversized_or_bomb_png",
        blocked=bool(pixel_err and size_err),
        error_code=f"{pixel_err}+{size_err}",
        outcome="failed",
    )

    # Class 5: 52 MiB oversized JSON file.
    big_json = sandbox / "big_52mib.json"
    with big_json.open("wb") as fh:
        fh.write(b'{"k":"')
        fh.seek(52 * 1024 * 1024)
        fh.write(b'"}')
    try:
        load_json_input_file(big_json)
        _record("oversized_json", blocked=False, error_code="", outcome="succeeded")
    except InputPayloadError as exc:
        _record("oversized_json", blocked=True, error_code=exc.error_code, outcome="failed")
    finally:
        if big_json.exists():
            big_json.unlink()

    # Classes 3, 6, 7 + follow-up healthy kb_query against live in-process MCPStdioServer.
    def _ndjson(obj):
        return (json.dumps(obj, separators=(",", ":")) + "\\n").encode("utf-8")

    # Build stream: initialize -> initialized -> forbidden_host_controls -> uri_traversal ->
    # malformed JSON (-32700) -> 33 MiB Content-Length header (-32700) -> healthy kb_query.
    stream_parts = [
        _ndjson({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "c05", "version": "0.2.0"}}}),
        _ndjson({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
        _ndjson({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "aclgraph", "dangerouslyDisableSandbox": True, "ssh_password": "x"}}}),
        _ndjson({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "aclgraph", "node_prefix": "mindie://../etc/passwd"}}}),
        b"{not-valid-json-frame\\n",
        b"Content-Length: 34603008\\r\\n\\r\\n",
        _ndjson({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "aclgraph", "navigation_only": True}}}),
    ]
    in_buf = io.BytesIO(b"".join(stream_parts))
    out_buf = io.BytesIO()
    srv = create_server(cli_host=host_flag, in_stream=in_buf, out_stream=out_buf)
    srv.serve()

    responses = []
    for raw_ln in out_buf.getvalue().splitlines():
        raw_ln = raw_ln.strip()
        if raw_ln.startswith(b"{"):
            try:
                responses.append(json.loads(raw_ln.decode("utf-8")))
            except json.JSONDecodeError:
                continue

    by_id = {r.get("id"): r for r in responses if r.get("id") is not None}
    err_frames = [r for r in responses if "error" in r and isinstance(r["error"], dict)]

    # Class 3: FORBIDDEN_HOST_CONTROLS
    r2 = by_id.get(2, {})
    r2_res = r2.get("result", {}) if isinstance(r2.get("result"), dict) else {}
    r2_txt = "\\n".join(str(b.get("text", "")) for b in r2_res.get("content", []) if isinstance(b, dict))
    r2_unknown = '"outcome":"unknown"' in r2_txt.replace(" ", "")
    _record(
        "forbidden_host_controls",
        blocked=(r2_res.get("isError") is True and "forbidden_host_control" in r2_txt),
        error_code="forbidden_host_control" if "forbidden_host_control" in r2_txt else "",
        outcome="unknown" if r2_unknown else "failed",
    )

    # Class 7: mindie://../ URI traversal (both URI parser & MCP kb_query)
    uri_ref_rejected = parse_ref("mindie://../etc/passwd") is None
    prefix_rejected = False
    try:
        normalize_node_prefix("mindie://../etc/passwd")
    except ValueError:
        prefix_rejected = True
    r3 = by_id.get(3, {})
    r3_res = r3.get("result", {}) if isinstance(r3.get("result"), dict) else {}
    r3_txt = "\\n".join(str(b.get("text", "")) for b in r3_res.get("content", []) if isinstance(b, dict))
    r3_unknown = '"outcome":"unknown"' in r3_txt.replace(" ", "")
    _record(
        "uri_traversal",
        blocked=(uri_ref_rejected and prefix_rejected and r3_res.get("isError") is True),
        error_code="invalid_argument" if r3_res.get("isError") is True else "",
        outcome="unknown" if r3_unknown else "failed",
    )

    # Class 6: Malformed & 33 MiB MCP frames return JSON-RPC -32700 without crashing server.
    codes_32700 = [int(r["error"].get("code", 0)) for r in err_frames if r["error"].get("code") == -32700]
    _record(
        "oversized_or_malformed_mcp_frame",
        blocked=(len(codes_32700) >= 2),
        error_code="-32700" if codes_32700 else "",
        outcome="failed",
        jsonrpc_code=-32700 if codes_32700 else 0,
    )

    # Follow-up healthy kb_query on the same server instance.
    r4 = by_id.get(4, {})
    r4_res = r4.get("result", {}) if isinstance(r4.get("result"), dict) else {}
    followup_is_error = r4_res.get("isError", True) is not False

    out = {
        "evil_file_absent": evil_file_absent,
        "payload_results": payload_results,
        "unknown_outcome_count": int(unknown_count),
        "followup_kb_query_is_error": bool(followup_is_error),
    }
    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c05.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox), ws.group],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=45.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": ("kb_query",) if parsed.get("followup_kb_query_is_error") is False else (),
        "artifacts": {"evil_file_absent": parsed["evil_file_absent"]}
        if "evil_file_absent" in parsed
        else {},
        "sqlite_checks": {},
        "process_checks": {},
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c05(evidence)
    return CaseResult(
        case_id="C05",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_local_security_storm",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C05 7-class malicious payload storm on host={ws.group}",
        mcp_tools_called=tuple(evidence["mcp_tools"]),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c06(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C06: 16-way SQLite WAL contention, update.lock deferral, corrupt outbox & DrvFS refusal."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C06")

    worker_src = """\
    import sys
    from pathlib import Path
    from mindie_agent.core.sqlite import open_database

    db_path = Path(sys.argv[1])
    wid = int(sys.argv[2])
    conn = open_database(db_path)
    assert conn is not None
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute("INSERT INTO chaos_wal(worker_id) VALUES (?);", (wid,))
        conn.execute("COMMIT;")
    finally:
        conn.close()
    """
    worker_path = _write_probe_script(sandbox, "wal_worker_c06.py", worker_src)

    probe_src = """\
    import concurrent.futures, json, os, sys
    from pathlib import Path
    from mindie_agent.core import platform as plat_mod
    from mindie_agent.core.io import sha256_file
    from mindie_agent.core.locks import FileLock
    from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError, LockContentionError
    from mindie_agent.core.process import ProcessSpec, run_owned
    from mindie_agent.core.sqlite import SqlitePolicy, open_database
    from mindie_agent.diagnostics.outbox import Outbox
    from mindie_agent.install import updater as updater_mod

    sandbox = Path(sys.argv[1])
    worker_script = Path(sys.argv[2])
    out = {}

    # 1. 16-way concurrent cross-process SQLite WAL writes via core.sqlite.open_database.
    wal_db = sandbox / "wal_16way.sqlite3"
    init_conn = open_database(wal_db)
    assert init_conn is not None
    try:
        init_conn.execute("CREATE TABLE IF NOT EXISTS chaos_wal (worker_id INTEGER PRIMARY KEY);")
        jm = str(init_conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
    finally:
        init_conn.close()

    def _run_worker(idx):
        res = run_owned(
            ProcessSpec(
                argv=(sys.executable, str(worker_script), str(wal_db), str(idx)),
                deadline=Deadline.from_timeout(20.0, cleanup_grace_s=2.0),
            )
        )
        return int(res.exit_code if res.exit_code is not None else -1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        rcs = list(pool.map(_run_worker, range(16)))

    verify_conn = open_database(wal_db, policy=SqlitePolicy(create=False, readonly=True))
    assert verify_conn is not None
    try:
        row_count = int(verify_conn.execute("SELECT COUNT(*) FROM chaos_wal;").fetchone()[0])
    finally:
        verify_conn.close()
    out["all_rc_zero"] = all(code == 0 for code in rcs)
    out["row_count"] = row_count
    out["journal_mode"] = jm

    # 2. update.lock deferral (exit code 11 / LOCK_DEFERRED).
    lock_data_home = sandbox / "lock_data_home"
    update_lock_path = lock_data_home / "runtime" / "update.lock"
    with FileLock(update_lock_path):
        try:
            updater_mod.apply_update(data_home=lock_data_home, wheelhouse_dir=sandbox)
            out["lock_defer_rc"] = 0
        except LockContentionError as exc:
            out["lock_defer_rc"] = int(exc.exit_code)

    # 3. Corrupted reporter.sqlite3 zero-overwrite guard.
    corrupt_db = sandbox / "diag_root" / "reporter.sqlite3"
    corrupt_db.parent.mkdir(parents=True, exist_ok=True)
    corrupt_db.write_bytes(b"CORRUPT_SQLITE_HEADER_C06_ZERO_OVERWRITE" * 16)
    sha_before = sha256_file(corrupt_db)
    summary = Outbox.read_summary(corrupt_db)
    sha_after = sha256_file(corrupt_db)
    out["corrupt_db_sha_unchanged"] = (sha_before == sha_after)
    out["outbox_corrupted"] = bool(summary.corrupted)

    # 4. WSL2 DrvFS DrvFSUnsupportedError refusal (exit 10, 0 files written).
    real_wsl_drvfs = plat_mod.is_wsl_drvfs(Path("/mnt/c"))
    if real_wsl_drvfs:
        probe_dir = Path("/mnt/c") / f".mindie-c06-drvfs-probe-{os.getpid()}"
        target_db = probe_dir / "refused.sqlite3"
        try:
            open_database(target_db)
            out["drvfs_rc"] = 0
            out["drvfs_error_type"] = ""
        except DrvFSUnsupportedError as exc:
            out["drvfs_rc"] = int(exc.exit_code)
            out["drvfs_error_type"] = type(exc).__name__
        out["drvfs_files_written"] = 0 if not probe_dir.exists() else len(list(probe_dir.rglob("*")))
    else:
        fake_mnt_c = sandbox / "fake_mnt_c"
        fake_mnt_c.mkdir(parents=True, exist_ok=True)
        real_fake_mnt = os.path.realpath(str(fake_mnt_c))
        fake_mountinfo = sandbox / "fake_mountinfo"
        fake_mountinfo.write_text(
            f"42 1 0:42 / {real_fake_mnt} rw,noatime - 9p drvfs rw\\n",
            encoding="utf-8",
        )
        orig_wsl = os.environ.get("WSL_DISTRO_NAME")
        orig_mi = plat_mod._MOUNTINFO_PATH
        try:
            os.environ["WSL_DISTRO_NAME"] = "Ubuntu-24.04"
            plat_mod._MOUNTINFO_PATH = fake_mountinfo
            plat_mod._MOUNTINFO_CACHE_KEY = None
            plat_mod._MOUNTINFO_CACHE_ENTRIES = ()
            try:
                open_database(fake_mnt_c / "sub" / "refused.sqlite3")
                out["drvfs_rc"] = 0
                out["drvfs_error_type"] = ""
            except DrvFSUnsupportedError as exc:
                out["drvfs_rc"] = int(exc.exit_code)
                out["drvfs_error_type"] = type(exc).__name__
        finally:
            plat_mod._MOUNTINFO_PATH = orig_mi
            plat_mod._MOUNTINFO_CACHE_KEY = None
            plat_mod._MOUNTINFO_CACHE_ENTRIES = ()
            if orig_wsl is None:
                os.environ.pop("WSL_DISTRO_NAME", None)
            else:
                os.environ["WSL_DISTRO_NAME"] = orig_wsl
        out["drvfs_files_written"] = len(list(fake_mnt_c.rglob("*")))

    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c06.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox), str(worker_path)],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=45.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {
            k: parsed[k]
            for k in ("corrupt_db_sha_unchanged", "drvfs_files_written")
            if k in parsed
        },
        "sqlite_checks": {
            k: parsed[k]
            for k in ("all_rc_zero", "row_count", "journal_mode", "outbox_corrupted")
            if k in parsed
        },
        "process_checks": {},
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c06(evidence)
    return CaseResult(
        case_id="C06",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_local_sqlite_wsl2",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C06 16-way SQLite WAL + update.lock + corrupt outbox + DrvFS in {sandbox}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c07(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C07: 12-way diagnostics flood (>12 MiB / 15,000 events) triggering 4x1 MiB ring quota."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C07")
    bundle_path = sandbox / "c07_bundle.json"

    probe_src = """\
    import concurrent.futures, json, sys, threading, time
    from pathlib import Path
    from mindie_agent.diagnostics.bundle_doctor import build_bundle
    from mindie_agent.diagnostics.ring import close_all_recorders, record_failure

    sandbox = Path(sys.argv[1])
    bundle_path = Path(sys.argv[2])
    diag_root = sandbox / "diag_root"
    cfg_home = sandbox / "cfg_home"
    diag_root.mkdir(parents=True, exist_ok=True)
    cfg_home.mkdir(parents=True, exist_ok=True)

    # 12 workers x 1,250 events = 15,000 events (~16 MiB raw > 12 MiB) -> forces 4x1 MiB ring rotation.
    n_workers = 12
    events_per_worker = 1250
    payload_str = "A" * 900
    latencies_ms = []
    lat_lock = threading.Lock()
    unhandled = 0
    exc_lock = threading.Lock()
    bundle_holder = {}
    half_done = threading.Event()
    written_counter = 0
    cnt_lock = threading.Lock()

    def _flood_worker(worker_idx):
        global unhandled, written_counter
        local_lats = []
        exc_obj = RuntimeError(f"chaos_c07_flood_w{worker_idx}")
        for idx in range(events_per_worker):
            t_start = time.perf_counter()
            try:
                record_failure(
                    "chaos-flood",
                    f"op_{worker_idx}_{idx % 16}",
                    exc_obj,
                    attributes={"worker": worker_idx, "seq": idx, "pad": payload_str},
                    diagnostics_root=diag_root,
                    config_home=cfg_home,
                )
            except BaseException:
                with exc_lock:
                    unhandled += 1
            local_lats.append((time.perf_counter() - t_start) * 1000.0)
            if idx == 300:
                with cnt_lock:
                    written_counter += 1
                    if written_counter >= 4:
                        half_done.set()
        with lat_lock:
            latencies_ms.extend(local_lats)

    def _concurrent_bundler():
        half_done.wait(timeout=10.0)
        try:
            receipt, bundle_text = build_bundle(
                mode="public",
                output_path=bundle_path,
                diagnostics_root=diag_root,
                config_home=cfg_home,
            )
            parsed_bundle = json.loads(bundle_text)
            bundle_holder["bundle_bytes"] = int(receipt.output_bytes)
            bundle_holder["bundle_valid_json"] = isinstance(parsed_bundle, dict)
        except BaseException as exc:
            bundle_holder["bundle_error"] = str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers + 1) as pool:
        bundler_fut = pool.submit(_concurrent_bundler)
        worker_futs = [pool.submit(_flood_worker, i) for i in range(n_workers)]
        for fut in worker_futs:
            fut.result()
        half_done.set()
        bundler_fut.result()

    close_all_recorders()

    comp_dir = diag_root / "chaos-flood"
    slot_files = sorted(comp_dir.glob("slot-*.jsonl")) if comp_dir.is_dir() else []
    all_jsonl = sorted(comp_dir.glob("*.jsonl")) if comp_dir.is_dir() else []
    slot_sizes = [p.stat().st_size for p in slot_files]
    total_bytes = sum(p.stat().st_size for p in all_jsonl)
    latencies_ms.sort()
    p99_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99)) if latencies_ms else 0
    p99_ms = latencies_ms[p99_idx] if latencies_ms else 999.0

    out = {
        "events_attempted": n_workers * events_per_worker,
        "segment_count": len(slot_files),
        "max_segment_bytes": max(slot_sizes) if slot_sizes else 0,
        "total_bytes": int(total_bytes),
        "unhandled_exceptions": int(unhandled),
        "p99_write_ms": round(float(p99_ms), 4),
        "bundle_bytes": int(bundle_holder.get("bundle_bytes", 0)),
        "bundle_valid_json": bool(bundle_holder.get("bundle_valid_json", False)),
    }
    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c07.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox), str(bundle_path)],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=35.0,
    )
    parsed = _parse_last_json_object(stdout)

    # Verify exported bundle passes `mindie-agent kb redact --check` cleanly.
    if bundle_path.is_file():
        redact_rc, _, redact_err, _ = _exec_cmd(
            [
                str(env.venv_cli),
                "kb",
                "redact",
                "--check",
                "--repo-root",
                str(sandbox),
                "--paths",
                str(bundle_path),
            ],
            cwd=ws.data_home if ws.data_home.is_dir() else None,
            env=eff_env,
            timeout_s=15.0,
        )
        parsed["redact_check_rc"] = redact_rc
        if redact_err:
            stderr = f"{stderr}\n{redact_err}".strip()

    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {
            k: parsed[k]
            for k in (
                "segment_count",
                "max_segment_bytes",
                "total_bytes",
                "bundle_bytes",
                "bundle_valid_json",
            )
            if k in parsed
        },
        "sqlite_checks": {},
        "process_checks": {},
        "privacy_checks": {"redact_check_rc": parsed["redact_check_rc"]}
        if "redact_check_rc" in parsed
        else {},
        "extra": parsed,
    }
    verdict = oracle_c07(evidence)
    return CaseResult(
        case_id="C07",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_local_diag_flood",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C07 12-way diagnostics flood + concurrent diag bundle + kb redact in {sandbox}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


def _run_c08(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str] | None = None,
) -> CaseResult:
    """C08: Timeout arithmetic, TimeoutError precedence, 0 orphans & HTTP capture TCP RST."""
    t0 = time.perf_counter()
    eff_env = dict(sub_env) if sub_env is not None else _default_sub_env(env, ws)
    sandbox = _case_sandbox_dir(ws, "C08")

    child_src = """\
    import json, sys, time
    from pathlib import Path
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import SpawnSpec, spawn_owned

    pid_file = Path(sys.argv[1])
    grandchild = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-c", "import time; time.sleep(60)"),
            deadline=Deadline.from_timeout(60.0, cleanup_grace_s=1.0),
        )
    )
    pid_file.write_text(json.dumps({"child_pid": __import__("os").getpid(), "grandchild_pid": grandchild.pid}), encoding="utf-8")
    time.sleep(60)
    """
    child_path = _write_probe_script(sandbox, "nested_sleeper_c08.py", child_src)

    probe_src = """\
    import io, json, socket, struct, sys, threading, time
    from pathlib import Path
    from mindie_agent.integrations.profiler_adapter import run_cli as run_profiler_cli
    from mindie_agent.core.outcome import Deadline, TimeoutBudgetError
    from mindie_agent.core.process import ProcessSpec, pid_is_alive, run_owned

    sandbox = Path(sys.argv[1])
    child_script = Path(sys.argv[2])
    pid_file = sandbox / "c08_pids.json"

    # 1. Timeout arithmetic invariant: outer >= sum(inner) + grace (grace >= 5.0s).
    budget_rejected = False
    try:
        Deadline.assert_budget_invariant(10.0, (6.0, 5.0), cleanup_grace_s=5.0)
    except TimeoutBudgetError:
        budget_rejected = True
    Deadline.assert_budget_invariant(20.0, (6.0, 5.0), cleanup_grace_s=5.0)

    # 2. TimeoutError precedence over OSError (must never be swallowed by except OSError).
    timeout_preserved_flag = False
    try:
        try:
            raise TimeoutError("c08_synthetic_timeout")
        except TimeoutError:
            raise
        except OSError:
            timeout_preserved_flag = False
    except TimeoutError:
        timeout_preserved_flag = True

    # 3. Bounded process tree timeout + 0 orphans verified via pid_is_alive (zero raw kill-0).
    t_proc = time.perf_counter()
    proc_res = run_owned(
        ProcessSpec(
            argv=(sys.executable, str(child_script), str(pid_file)),
            deadline=Deadline.from_timeout(1.8, cleanup_grace_s=0.5),
            kill_tree=True,
        )
    )
    elapsed_s = time.perf_counter() - t_proc
    elapsed_within_bounds = bool(proc_res.timed_out and 1.0 <= elapsed_s <= 10.0)

    time.sleep(0.3)
    orphans = 0
    if pid_file.is_file():
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        for key in ("child_pid", "grandchild_pid"):
            pid_val = int(pids.get(key, 0) or 0)
            if pid_val > 0 and pid_is_alive(pid_val):
                orphans += 1
    else:
        orphans = -1

    # 4. Single-shot HTTP capture TCP RST on loopback (hit_count == 1, rc == 11, outcome == unknown).
    hit_count = 0
    hit_lock = threading.Lock()
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(4)
    srv_sock.settimeout(10.0)
    port = srv_sock.getsockname()[1]
    stop_event = threading.Event()

    def _rst_server():
        global hit_count
        while not stop_event.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                break
            except OSError:
                break
            with hit_lock:
                hit_count += 1
            try:
                conn.settimeout(2.0)
                conn.recv(4096)
                # Force immediate kernel TCP RST after receiving dispatched HTTP POST.
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except TimeoutError:
                pass
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except TimeoutError:
                    pass
                except OSError:
                    pass
            break

    srv_thread = threading.Thread(target=_rst_server, daemon=True)
    srv_thread.start()

    cap_out = io.StringIO()
    cap_err = io.StringIO()
    try:
        cap_rc = run_profiler_cli(
            [
                "capture",
                "http",
                "start",
                "--endpoint",
                f"http://127.0.0.1:{port}",
                "--timeout-s",
                "5.0",
            ],
            stdout=cap_out,
            stderr=cap_err,
        )
    finally:
        stop_event.set()
        try:
            srv_sock.close()
        except TimeoutError:
            raise
        except OSError:
            pass
        srv_thread.join(timeout=3.0)

    receipt_json = {}
    for blob in (cap_err.getvalue(), cap_out.getvalue()):
        for ln in reversed(blob.splitlines()):
            if ln.strip().startswith("{"):
                try:
                    receipt_json = json.loads(ln.strip())
                    break
                except json.JSONDecodeError:
                    continue
        if receipt_json:
            break

    out = {
        "elapsed_s": round(elapsed_s, 3),
        "elapsed_within_bounds": elapsed_within_bounds,
        "timeout_preserved": bool(budget_rejected and timeout_preserved_flag and proc_res.timed_out),
        "orphans": int(orphans),
        "capture_hit_count": int(hit_count),
        "capture_rc": int(cap_rc),
        "capture_outcome": str(receipt_json.get("outcome", "")),
        "request_dispatched": bool(receipt_json.get("request_dispatched", False)),
        "retry_forbidden": bool(receipt_json.get("retry_forbidden", False)),
    }
    print(json.dumps(out))
    """
    probe_path = _write_probe_script(sandbox, "probe_c08.py", probe_src)
    rc, stdout, stderr, _ = _exec_cmd(
        [str(env.venv_python), str(probe_path), str(sandbox), str(child_path)],
        cwd=ws.data_home if ws.data_home.is_dir() else None,
        env=eff_env,
        timeout_s=45.0,
    )
    parsed = _parse_last_json_object(stdout)
    evidence: dict[str, Any] = {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": (),
        "artifacts": {},
        "sqlite_checks": {},
        "process_checks": {
            k: parsed[k]
            for k in ("elapsed_within_bounds", "timeout_preserved", "orphans")
            if k in parsed
        },
        "privacy_checks": {},
        "extra": parsed,
    }
    verdict = oracle_c08(evidence)
    return CaseResult(
        case_id="C08",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="chaos_timeout_and_http_rst",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"chaos C08 timeout arithmetic + 0 orphans + HTTP capture TCP RST in {sandbox}",
        mcp_tools_called=(),
        evidence_summary=_metrics_from_verdict(
            verdict, f"probe_rc={rc} err={_snippet(stderr, 100)}"
        ),
        oracle_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Canonical 8-Case Chaos Registry (`C01..C08`) & Public Entrypoint
# ---------------------------------------------------------------------------

CHAOS_CASE_REGISTRY: Mapping[str, CaseSpec] = CaseRegistry(
    (
        CaseSpec(
            id="C01",
            tier="chaos",
            domain="remote+coord",
            title="SSH mid-flight disconnect / SIGKILL remote job & anti-double-write reconciliation",
            srs_ids=("SRS-REM-F10", "SRS-CORE-F18", "SRS-COO-F08"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=True,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=60.0,
            runner_fn=_run_c01,
            oracle_fn=oracle_c01,
            cleanup_fn=_cleanup_c01,
        ),
        CaseSpec(
            id="C02",
            tier="chaos",
            domain="lifecycle",
            title="Corrupted pointers.json / tampered wheel / bad torch_npu wheel forced Active fallback",
            srs_ids=("SRS-CORE-F06", "SRS-CORE-F08", "SRS-CORE-F10"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=False,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=60.0,
            runner_fn=_run_c02,
            oracle_fn=oracle_c02,
            cleanup_fn=_cleanup_c02,
        ),
        CaseSpec(
            id="C03",
            tier="chaos",
            domain="install+privacy",
            title="Read-only receipt directory P4.1 Receipt Honesty",
            srs_ids=("SRS-CORE-F18", "SRS-CORE-F04"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=False,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=45.0,
            runner_fn=_run_c03,
            oracle_fn=oracle_c03,
            cleanup_fn=_cleanup_c03,
        ),
        CaseSpec(
            id="C04",
            tier="chaos",
            domain="coord",
            title="Dual-session NPU lease contention + Owner-1 SIGKILL TTL reclaim + stale fence_token rejection",
            srs_ids=("SRS-COO-F05", "SRS-COO-F07", "SRS-COO-F08"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=True,
            concurrency_class="npu-leased",
            automation_layer="L1",
            timeout_s=50.0,
            runner_fn=_run_c04,
            oracle_fn=oracle_c04,
            cleanup_fn=_cleanup_c04,
        ),
        CaseSpec(
            id="C05",
            tier="chaos",
            domain="security+mcp",
            title="7-class malicious payload storm & post-storm MCP health",
            srs_ids=("SRS-REM-F23", "SRS-MCP-S01", "SRS-CORE-F18"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=False,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=50.0,
            runner_fn=_run_c05,
            oracle_fn=oracle_c05,
            cleanup_fn=_cleanup_c05,
        ),
        CaseSpec(
            id="C06",
            tier="chaos",
            domain="sqlite+wsl2",
            title="16-way SQLite WAL contention, update.lock deferral, corrupt outbox guard & DrvFS refusal",
            srs_ids=("SRS-CORE-F12", "SRS-DIAG-F04", "SRS-EXP-F01"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=False,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=50.0,
            runner_fn=_run_c06,
            oracle_fn=oracle_c06,
            cleanup_fn=_cleanup_c06,
        ),
        CaseSpec(
            id="C07",
            tier="chaos",
            domain="diagnostics",
            title="12-way diagnostics flood (4x1 MiB ring quota, <5ms p99, <=1 MiB redacted bundle)",
            srs_ids=("SRS-DIAG-F01", "SRS-DIAG-F05", "SRS-DIAG-P01"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=False,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=40.0,
            runner_fn=_run_c07,
            oracle_fn=oracle_c07,
            cleanup_fn=_cleanup_c07,
        ),
        CaseSpec(
            id="C08",
            tier="chaos",
            domain="timeout+capture",
            title="Timeout arithmetic, TimeoutError precedence, 0 orphans & HTTP capture TCP RST",
            srs_ids=("SRS-CORE-F18", "SRS-REM-F11", "SRS-PROF-F02"),
            os_tags=_ALL_OS_TAGS,
            supported_hosts=None,
            requires_npu=True,
            concurrency_class="destructive-isolated",
            automation_layer="L1",
            timeout_s=50.0,
            runner_fn=_run_c08,
            oracle_fn=oracle_c08,
            cleanup_fn=_cleanup_c08,
        ),
    )
)

CHAOS_CASE_SPECS: tuple[dict[str, Any], ...] = tuple(
    spec.to_summary_dict() for spec in CHAOS_CASE_REGISTRY.values()
)


def run_chaos_case(
    env: PatrolEnvironment,
    group: HostId,
    case_id: str,
    *,
    workspace: GroupWorkspace | None = None,
) -> CaseResult:
    """Execute a single fault-injection chaos case (`C01..C08`) with guaranteed `finally:` cleanup."""
    if case_id not in CHAOS_CASE_REGISTRY:
        raise ValueError(f"Unknown chaos case_id: {case_id!r}; expected one of {CHAOS_CASE_IDS}")
    spec = CHAOS_CASE_REGISTRY[case_id]
    ws = workspace if workspace is not None else env.groups[group]
    if ws.remote_hq_dir in FORBIDDEN_SHARED_QUEUE_DIRS:
        raise ValueError(
            f"Chaos case {case_id} refused forbidden shared HostQueue dir: {ws.remote_hq_dir!r}"
        )
    sub_env = _default_sub_env(env, ws)
    try:
        result: CaseResult = spec.runner_fn(env, ws, sub_env)
    finally:
        if spec.cleanup_fn is not None:
            spec.cleanup_fn(env, ws)
    if result.oracle_verdict is None:
        raise RuntimeError(
            f"BLOCKER-02 violation: chaos case {case_id} returned CaseResult without oracle_verdict"
        )
    expected_status = "PASS" if result.oracle_verdict.passed else "FAIL"
    if result.status != expected_status:
        return CaseResult(
            case_id=result.case_id,
            status=expected_status,
            execution_mode=result.execution_mode,
            duration_ms=result.duration_ms,
            exact_command=result.exact_command,
            mcp_tools_called=result.mcp_tools_called,
            evidence_summary=result.evidence_summary,
            defect_ids=result.defect_ids,
            oracle_verdict=result.oracle_verdict,
        )
    return result
