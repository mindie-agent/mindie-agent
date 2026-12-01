# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transactional SQLite scientific experiment ledger (`exp-ledger.sqlite3`).

[Role] Authoritative 5-table SQLite repository for `mindie_agent.exp` enforcing:
- `core.sqlite.open_database` WAL + busy_timeout + DrvFS protection
- Linked-worktree-safe source fingerprinting via `core.io.source_fingerprint` + `run_owned`
- Real non-zero `.so` SHA-256 verification and `core.redact.redact_local` env sanitization
- Pre-submission deduplication, `sim-screen-result/1` import (`pending` never falsely rejected),
  and budget enforcement
- Composite anti-speedup-multiplication guard before every commit
- Atomic `PROGRESS.md` rendering (preserving `in_flight_runs` block + Receipt Honesty) & JSONL export
[Invariants]
- Zero direct `sqlite3.connect` or `subprocess.*` calls; all DB/git I/O routes through `core`.
- Every multi-statement write executes inside `BEGIN IMMEDIATE ... COMMIT` with explicit `ROLLBACK`.
- SQLite `CHECK` constraints mirror Python invariants for zero `.so` SHA, `pending` vs `screened_out`,
  non-completed runs, and joint measurement digests.
[Timeouts & Locks] Git steps capped at 15s each (<=60s total) via `Deadline`; SQLite connections
always closed in `finally` blocks.
[Side-Effect Policy] Zero side effects on import; `PROGRESS.md` failure never rolls back DB commit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    ProcessSpec,
    SqlitePolicy,
    atomic_write_text,
    open_database,
    readonly_snapshot_policy,
    resolve_git,
    run_owned,
    source_fingerprint,
)
from mindie_agent.core.artifacts import (
    RunArtifactRef,
    RunManifest,
    read_run_manifest,
    register_run_artifact,
    write_active_campaign,
)
from mindie_agent.core.io import sha256_file
from mindie_agent.core.redact import redact_env_assignment, redact_text_local
from mindie_agent.core.result import unwrap_mindie_result
from mindie_agent.exp.api import (
    DISTILL_CANDIDATE_SCHEMA,
    AbGateVerdict,
    AblationReceipt,
    DistillCandidate,
    ExperimentBudget,
    ExperimentFingerprint,
    ExperimentRecord,
    ExperimentVerdict,
    LoadedNativeLib,
    MetricDirection,
    PreSubmitGateDecision,
    RunStatus,
    ScreenCandidateRecord,
    ScreenImportSummary,
    ScreenLifecycleState,
    ScreenResultLike,
    ScreenResultRecord,
    StagnationVerdict,
    TrialMeasurement,
)
from mindie_agent.exp.evaluator import (
    assess_stagnation,
    evaluate_ab_gate,
    evaluate_budget_gate,
    recommended_gate_from_sim,
)

__all__ = (
    "ALLOWED_ENV_PREFIXES",
    "CampaignConfig",
    "CampaignInitReceipt",
    "CampaignStatus",
    "ExperimentLedger",
    "RecordCommitReceipt",
    "build_distill_candidate",
    "build_experiment_fingerprint",
    "canonical_conditions_json",
    "get_run_manifest",
    "link_run_artifact",
    "parse_loaded_so_spec",
    "recommended_gate_from_sim",
    "sanitize_runtime_env",
    "validate_screen_result_payload",
)

ALLOWED_ENV_PREFIXES: tuple[str, ...] = (
    "ASCEND_",
    "HCCL_",
    "VLLM_",
    "MINDIE_",
    "PYTORCH_",
    "TORCH_",
    "CANN_",
)

_IGNORED_LEDGER_BASENAMES: frozenset[str] = frozenset(
    {
        "exp-ledger.sqlite3",
        "exp-ledger.sqlite3-wal",
        "exp-ledger.sqlite3-shm",
        "exp-ledger.sqlite3-journal",
        "PROGRESS.md",
    }
)
_IN_FLIGHT_START = "<!-- mindie:in_flight_runs:start -->"
_IN_FLIGHT_END = "<!-- mindie:in_flight_runs:end -->"
_IN_FLIGHT_RE = re.compile(
    rf"({re.escape(_IN_FLIGHT_START)}.*?{re.escape(_IN_FLIGHT_END)})",
    re.DOTALL,
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ZERO_SHA256 = "0" * 64
_HASH_CHUNK_BYTES = 1024 * 1024

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        campaign_id        TEXT PRIMARY KEY CHECK (length(trim(campaign_id)) > 0),
        goal               TEXT NOT NULL DEFAULT '',
        metric_name        TEXT NOT NULL DEFAULT 'throughput_tok_s',
        direction          TEXT NOT NULL CHECK (direction IN ('maximize', 'minimize')),
        min_speedup_ratio  REAL NOT NULL DEFAULT 1.05 CHECK (min_speedup_ratio >= 1.0),
        noise_margin       REAL NOT NULL DEFAULT 0.01 CHECK (noise_margin >= 0.0),
        max_runs           INTEGER CHECK (max_runs IS NULL OR max_runs >= 1),
        max_card_seconds   REAL CHECK (max_card_seconds IS NULL OR max_card_seconds >= 0.0),
        created_at_utc     TEXT NOT NULL,
        target_knobs_json  TEXT NOT NULL DEFAULT '{}',
        sim_headroom_ratio REAL CHECK (sim_headroom_ratio IS NULL OR sim_headroom_ratio > 0.0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS experiments (
        campaign_id              TEXT NOT NULL REFERENCES campaigns(campaign_id),
        exp_id                   TEXT NOT NULL CHECK (length(trim(exp_id)) > 0),
        supersedes_exp_id        TEXT,
        hypothesis               TEXT NOT NULL,
        source_digest            TEXT NOT NULL CHECK (
            length(source_digest) = 71 AND source_digest LIKE 'sha256:%'
            AND source_digest != 'sha256:0000000000000000000000000000000000000000000000000000000000000000'
        ),
        git_head                 TEXT NOT NULL CHECK (length(git_head) = 40),
        git_dirty                INTEGER NOT NULL CHECK (git_dirty IN (0, 1)),
        config_key               TEXT NOT NULL,
        conditions_json          TEXT NOT NULL,
        redacted_env_json        TEXT NOT NULL,
        parent_exp_ids_json      TEXT NOT NULL DEFAULT '[]',
        baseline_exp_id          TEXT,
        baseline_source_digest   TEXT,
        joint_measurement_digest TEXT,
        run_status               TEXT NOT NULL CHECK (run_status IN (
            'completed', 'compile_failed', 'infra_failed',
            'measurement_invalid', 'timeout', 'interrupted', 'unknown'
        )),
        run_ids_json             TEXT NOT NULL,
        verdict                  TEXT NOT NULL CHECK (verdict IN (
            'supported', 'subtarget_valid', 'refuted', 'inconclusive'
        )),
        outcome                  TEXT NOT NULL,
        gate_reached             INTEGER NOT NULL CHECK (gate_reached BETWEEN 1 AND 4),
        speedup_ratio            REAL CHECK (speedup_ratio IS NULL OR speedup_ratio > 0.0),
        ci_lower_ratio           REAL CHECK (ci_lower_ratio IS NULL OR ci_lower_ratio > 0.0),
        baseline_median          REAL,
        candidate_median         REAL,
        card_seconds             REAL NOT NULL DEFAULT 0.0 CHECK (card_seconds >= 0.0),
        new_observation          INTEGER NOT NULL DEFAULT 0 CHECK (new_observation IN (0, 1)),
        divergent_layer_found    INTEGER NOT NULL DEFAULT 0 CHECK (divergent_layer_found IN (0, 1)),
        gate_detail_json         TEXT NOT NULL,
        created_at_utc           TEXT NOT NULL,
        target_knobs_json        TEXT NOT NULL DEFAULT '{}',
        sim_headroom_ratio       REAL CHECK (sim_headroom_ratio IS NULL OR sim_headroom_ratio > 0.0),
        PRIMARY KEY (campaign_id, exp_id),
        CHECK (
            run_status = 'completed' OR verdict = 'inconclusive'
        ),
        CHECK (
            verdict NOT IN ('supported', 'subtarget_valid')
            OR (speedup_ratio IS NOT NULL AND joint_measurement_digest IS NOT NULL)
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_exp_dedup
        ON experiments(campaign_id, source_digest, config_key, conditions_json, verdict)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_exp_timeline
        ON experiments(campaign_id, created_at_utc, exp_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS loaded_native_libs (
        campaign_id  TEXT NOT NULL,
        exp_id       TEXT NOT NULL,
        lib_path     TEXT NOT NULL,
        sha256       TEXT NOT NULL CHECK (
            length(sha256) = 64
            AND sha256 != '0000000000000000000000000000000000000000000000000000000000000000'
        ),
        PRIMARY KEY (campaign_id, exp_id, lib_path),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trial_measurements (
        campaign_id       TEXT NOT NULL,
        exp_id            TEXT NOT NULL,
        round_index       INTEGER NOT NULL CHECK (round_index >= 1),
        pair_order        TEXT NOT NULL CHECK (pair_order IN ('AB', 'BA')),
        baseline_metric   REAL NOT NULL CHECK (baseline_metric > 0.0),
        candidate_metric  REAL NOT NULL CHECK (candidate_metric > 0.0),
        baseline_status   TEXT NOT NULL,
        candidate_status  TEXT NOT NULL,
        evidence_sha256   TEXT NOT NULL,
        thermal_throttled INTEGER NOT NULL DEFAULT 0 CHECK (thermal_throttled IN (0, 1)),
        card_seconds      REAL NOT NULL DEFAULT 0.0 CHECK (card_seconds >= 0.0),
        PRIMARY KEY (campaign_id, exp_id, round_index),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS screen_candidates (
        campaign_id        TEXT NOT NULL REFERENCES campaigns(campaign_id),
        candidate_id       TEXT NOT NULL,
        source_digest      TEXT,
        config_key         TEXT NOT NULL,
        screen_state       TEXT NOT NULL CHECK (screen_state IN (
            'queued', 'screened_out', 'pending', 'measured'
        )),
        hbm_feasible       INTEGER CHECK (hbm_feasible IS NULL OR hbm_feasible IN (0, 1)),
        predicted_metric   REAL,
        reject_reason      TEXT,
        infra_error_reason TEXT,
        linked_exp_id      TEXT,
        updated_at_utc     TEXT NOT NULL,
        target_knobs_json  TEXT NOT NULL DEFAULT '{}',
        sim_headroom_ratio REAL CHECK (sim_headroom_ratio IS NULL OR sim_headroom_ratio > 0.0),
        PRIMARY KEY (campaign_id, candidate_id),
        CHECK (NOT (screen_state = 'screened_out' AND infra_error_reason IS NOT NULL)),
        CHECK (screen_state != 'pending' OR infra_error_reason IS NOT NULL)
    )
    """,
)


@dataclass(frozen=True, slots=True)
class CampaignConfig:
    """Immutable campaign row stored in `campaigns`."""

    campaign_id: str
    goal: str
    metric_name: str
    direction: MetricDirection
    min_speedup_ratio: float
    noise_margin: float
    max_runs: int | None
    max_card_seconds: float | None
    created_at_utc: str
    target_knobs: tuple[tuple[str, str], ...] = ()
    sim_headroom_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class CampaignInitReceipt:
    """Receipt returned by `ExperimentLedger.init_campaign` with Receipt Honesty fields."""

    campaign: CampaignConfig
    created: bool
    progress_path: str | None
    progress_unconfirmed: bool = False
    progress_warning: str | None = None


@dataclass(frozen=True, slots=True)
class RecordCommitReceipt:
    """Receipt returned by `ExperimentLedger.record_experiment` with Receipt Honesty fields."""

    record: ExperimentRecord
    progress_path: str | None
    progress_unconfirmed: bool = False
    progress_warning: str | None = None


@dataclass(frozen=True, slots=True)
class CampaignStatus:
    """Live campaign summary combining best candidate, budget, screen queue, and stagnation verdict."""

    campaign: CampaignConfig
    budget: ExperimentBudget
    total_experiments: int
    best_supported: ExperimentRecord | None
    queued_candidates: int
    pending_candidates: int
    screened_out_candidates: int
    measured_candidates: int
    stagnation: StagnationVerdict


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical_conditions_json(
    conditions: Sequence[tuple[str, str]] | Mapping[str, Any] | None,
) -> str:
    """Serialize scope/conditions into a canonical sorted compact JSON object string."""
    if not conditions:
        return "{}"
    if isinstance(conditions, Mapping):
        normalized = {str(k): str(v) for k, v in sorted(conditions.items(), key=lambda kv: str(kv[0]))}
    else:
        normalized = {
            str(k): str(v) for k, v in sorted(conditions, key=lambda kv: (str(kv[0]), str(kv[1])))
        }
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_conditions_tuple(
    conditions: Sequence[tuple[str, str]] | Mapping[str, Any] | None,
) -> tuple[tuple[str, str], ...]:
    """Normalize conditions into a sorted tuple of `(key, value)` string pairs."""
    if not conditions:
        return ()
    if isinstance(conditions, Mapping):
        return tuple(
            (str(k), str(v)) for k, v in sorted(conditions.items(), key=lambda kv: str(kv[0]))
        )
    return tuple(
        (str(k), str(v)) for k, v in sorted(conditions, key=lambda kv: (str(kv[0]), str(kv[1])))
    )


def sanitize_runtime_env(
    env: Mapping[str, str] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Extract whitelisted Ascend/MindIE runtime env vars and redact via `core.redact.redact_local`."""
    source_env = os.environ if env is None else env
    return tuple(
        (key, redact_env_assignment(key, str(source_env[key])))
        for key in sorted(source_env)
        if key.startswith(ALLOWED_ENV_PREFIXES)
    )


def parse_loaded_so_spec(spec: str) -> LoadedNativeLib:
    """Parse `<path>:<sha256>` (or `<path>:sha256:<hex>`) into a validated `LoadedNativeLib`."""
    text = spec.strip()
    if not text:
        raise ValueError("Empty --loaded-so specification; expected '<path>:<64hex>'")
    if ":sha256:" in text:
        lib_path, _, sha_part = text.rpartition(":sha256:")
        sha_val = f"sha256:{sha_part}"
    else:
        lib_path, sep, sha_val = text.rpartition(":")
        if not sep:
            raise ValueError(
                f"Malformed --loaded-so {spec!r}; expected '<path>:<64-hex-sha256>'"
            )
    return LoadedNativeLib(path=lib_path.strip(), sha256=sha_val.strip())


def _is_ignored_ledger_relpath(rel_path: str) -> bool:
    name = Path(rel_path).name
    return name in _IGNORED_LEDGER_BASENAMES


def build_experiment_fingerprint(
    repo_dir: Path | str,
    *,
    config_key: str,
    native_libs: Sequence[Path | str] = (),
    loaded_native_libs: Sequence[LoadedNativeLib] = (),
    env: Mapping[str, str] | None = None,
    target_knobs: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
    deadline: Deadline | None = None,
) -> ExperimentFingerprint:
    """Compute source & native library fingerprint (never fakes zero SHAs)."""
    repo_path = Path(repo_dir)
    total_budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
    step_timeout = min(15.0, max(1.0, total_budget.remaining_s()))
    step_deadline = Deadline.from_timeout(step_timeout, cleanup_grace_s=0.0)

    sf = source_fingerprint(repo_path, native_libs=native_libs, deadline=step_deadline)
    if sf.git_head is None:
        reasons = ", ".join(sf.unavailable_reasons) or "unknown"
        raise PreconditionError(
            "FINGERPRINT_GIT_UNAVAILABLE",
            f"Cannot obtain real git HEAD for {repo_path} ({reasons}); refusing to fake zero SHA.",
            "Run inside a valid Git repository/worktree with git installed and at least one commit.",
        )

    git_head = sf.git_head.lower()
    if not _HEX40_RE.match(git_head):
        raise PreconditionError(
            "FINGERPRINT_GIT_HEAD_INVALID",
            f"Unsupported git HEAD format {git_head!r}; expected 40-char lowercase hex SHA.",
            "Ensure repository uses standard 40-character Git commit SHAs.",
        )

    unreadable = [r for r in sf.unavailable_reasons if r.startswith("native_lib_unreadable:")]
    if unreadable:
        raise ValueError(
            f"Native library hashing failed ({'; '.join(unreadable)}); "
            "refusing to fabricate all-zero SHA-256."
        )

    git_bin = resolve_git()
    if git_bin is None:
        raise PreconditionError(
            "GIT_NOT_FOUND",
            "git executable not found while computing source_digest.",
            "Install git and ensure it is on PATH.",
        )

    hasher = hashlib.sha256()
    hasher.update(b"mindie-exp-source-fp/1\n")
    hasher.update(f"head:{git_head}\n".encode("ascii"))

    # 1. Binary tracked diff excluding ledger / PROGRESS artifacts
    diff_deadline = Deadline.from_timeout(
        min(15.0, max(1.0, total_budget.remaining_s())), cleanup_grace_s=0.0
    )
    diff_out = run_owned(
        ProcessSpec(
            argv=(
                str(git_bin),
                "-C",
                str(repo_path),
                "diff",
                "--binary",
                "HEAD",
                "--",
                ".",
                ":!exp-ledger.sqlite3",
                ":!exp-ledger.sqlite3-wal",
                ":!exp-ledger.sqlite3-shm",
                ":!exp-ledger.sqlite3-journal",
                ":!PROGRESS.md",
            ),
            deadline=diff_deadline,
            max_capture_bytes=32 * 1024 * 1024,
        )
    )
    if diff_out.outcome is not OutcomeState.SUCCEEDED:
        raise PreconditionError(
            "FINGERPRINT_DIFF_FAILED",
            f"git diff HEAD failed in {repo_path} (exit={diff_out.exit_code}).",
            "Verify git repository health and timeout budget.",
        )
    if diff_out.stdout_truncated:
        raise PreconditionError(
            "FINGERPRINT_OUTPUT_TRUNCATED",
            f"git diff HEAD output exceeded capture limit in {repo_path}; refusing ambiguous digest.",
            "Clean large untracked/binary artifacts or commit intermediate changes.",
        )
    diff_bytes = diff_out.stdout
    hasher.update(b"diff:\n")
    hasher.update(diff_bytes)
    has_tracked_diff = bool(diff_bytes)

    # 2. Untracked files (sorted deterministically, excluding ledger artifacts)
    untracked_deadline = Deadline.from_timeout(
        min(15.0, max(1.0, total_budget.remaining_s())), cleanup_grace_s=0.0
    )
    untracked_out = run_owned(
        ProcessSpec(
            argv=(
                str(git_bin),
                "-C",
                str(repo_path),
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
            ),
            deadline=untracked_deadline,
            max_capture_bytes=4 * 1024 * 1024,
        )
    )
    if untracked_out.outcome is not OutcomeState.SUCCEEDED:
        raise PreconditionError(
            "FINGERPRINT_UNTRACKED_FAILED",
            f"git ls-files --others failed in {repo_path} (exit={untracked_out.exit_code}).",
            "Verify git repository permissions.",
        )
    if untracked_out.stdout_truncated:
        raise PreconditionError(
            "FINGERPRINT_OUTPUT_TRUNCATED",
            f"git ls-files --others output exceeded capture limit in {repo_path}; refusing ambiguous digest.",
            "Clean or gitignore excess untracked files before fingerprinting.",
        )
    untracked_paths = sorted(
        entry
        for entry in (
            raw.decode("utf-8", errors="surrogateescape")
            for raw in untracked_out.stdout.split(b"\x00")
            if raw
        )
        if not _is_ignored_ledger_relpath(entry)
    )
    hasher.update(b"\nuntracked:\n")
    untracked_count = 0
    for rel_entry in untracked_paths:
        full_file = repo_path / rel_entry
        if not full_file.is_file():
            continue
        file_sha = sha256_file(full_file)
        hasher.update(f"{rel_entry}\x00{file_sha}\n".encode("utf-8", errors="replace"))
        untracked_count += 1

    # 3. Submodules status
    sub_deadline = Deadline.from_timeout(
        min(15.0, max(1.0, total_budget.remaining_s())), cleanup_grace_s=0.0
    )
    sub_out = run_owned(
        ProcessSpec(
            argv=(str(git_bin), "-C", str(repo_path), "submodule", "status"),
            deadline=sub_deadline,
            max_capture_bytes=1 * 1024 * 1024,
        )
    )
    submodule_lines: list[str] = []
    if sub_out.outcome is OutcomeState.SUCCEEDED:
        if sub_out.stdout_truncated:
            raise PreconditionError(
                "FINGERPRINT_OUTPUT_TRUNCATED",
                f"git submodule status output exceeded capture limit in {repo_path}; refusing ambiguous digest.",
                "Reduce submodule output before fingerprinting.",
            )
        submodule_lines = [
            line.strip()
            for line in sub_out.stdout.decode("utf-8", errors="replace").splitlines()
            if line.strip()
        ]
    hasher.update(b"\nsubmodules:\n")
    for line in sorted(submodule_lines):
        hasher.update((line + "\n").encode("utf-8", errors="replace"))

    merged_libs: dict[str, LoadedNativeLib] = {}
    for lib_path, sha_hex in sf.native_lib_sha256:
        item = LoadedNativeLib(path=lib_path, sha256=sha_hex.lower())
        merged_libs[item.path] = item
    for lib in loaded_native_libs:
        norm = lib.sha256.removeprefix("sha256:").lower()
        merged_libs[lib.path] = LoadedNativeLib(path=lib.path, sha256=norm)

    dirty_flag = bool(has_tracked_diff or untracked_count > 0)
    return ExperimentFingerprint(
        source_digest=f"sha256:{hasher.hexdigest()}",
        git_head=git_head,
        dirty=dirty_flag,
        config_key=config_key,
        loaded_so_sha256=tuple(merged_libs[k] for k in sorted(merged_libs)),
        redacted_env=sanitize_runtime_env(env),
        untracked_files=untracked_count,
        submodules=len(submodule_lines),
        target_knobs=normalize_conditions_tuple(target_knobs),
    )


def _opt_finite_float(val: Any, label: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{label} must be finite")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    return fval


def _field_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_screen_result_object(payload: object) -> bool:
    return (
        not isinstance(payload, Mapping)
        and hasattr(payload, "schema_version")
        and hasattr(payload, "candidates")
    )


def _extract_screen_result(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Auto-unwrap `mindie.result/1` CLI stdout envelopes for direct piping from `sim screen --json`."""
    cur: Mapping[str, Any] = payload
    for _ in range(3):
        inner = unwrap_mindie_result(cur, label="sim screen", max_depth=1, default_error_code="SIM_SCREEN_ERROR")
        if inner is not cur:
            cur = inner
            continue
        if (
            cur.get("schema_version") != "sim-screen-result/1"
            and isinstance(cur.get("screen_result"), Mapping)
        ):
            cur = cur["screen_result"]
            continue
        if (
            cur.get("schema_version") != "sim-screen-result/1"
            and isinstance(cur.get("result"), Mapping)
            and cur["result"].get("schema_version") == "sim-screen-result/1"
        ):
            cur = cur["result"]
            continue
        break
    return cur


def validate_screen_result_payload(
    payload: ScreenResultLike | Mapping[str, Any],
) -> tuple[ScreenResultRecord, dict[str, tuple[str | None, str]]]:
    """Validate `sim-screen-result/1` payload and extract per-candidate `(source_digest, config_key)`.

    Accepts raw `sim-screen-result/1` `Mapping` dicts, direct `mindie.result/1` stdout envelopes
    from `mindie sim screen --json`, and structural `ScreenResultLike` objects.
    Enforces anti-false-rejection: infra errors MUST stay `pending` and NEVER `screened_out`.
    """
    is_mapping = isinstance(payload, Mapping)
    if not is_mapping and not _is_screen_result_object(payload):
        raise ValueError("sim-screen-result/1 payload must be a JSON object")
    if is_mapping:
        payload = _extract_screen_result(payload)

    schema_ver = _field_get(payload, "schema_version")
    if schema_ver != "sim-screen-result/1":
        raise ValueError(
            f"Unsupported sim screen schema_version {schema_ver!r}; expected 'sim-screen-result/1'"
        )
    direction_raw = str(_field_get(payload, "direction", "maximize"))
    if direction_raw not in ("maximize", "minimize"):
        raise ValueError(f"Invalid direction {direction_raw!r}; expected 'maximize' or 'minimize'")
    raw_candidates = _field_get(payload, "candidates")
    if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
        raise ValueError("sim-screen-result/1 payload must contain a 'candidates' list")

    extra_meta: dict[str, tuple[str | None, str]] = {}
    entries: list[ScreenCandidateRecord] = []
    for idx, raw in enumerate(raw_candidates):
        if not isinstance(raw, Mapping) and not (
            hasattr(raw, "candidate_id") and hasattr(raw, "status")
        ):
            raise ValueError(f"candidates[{idx}] must be a JSON object")
        cand_id = str(_field_get(raw, "candidate_id", "")).strip()
        if not cand_id:
            raise ValueError(f"candidates[{idx}].candidate_id must be non-empty")
        status_raw = str(_field_get(raw, "status", "")).strip()
        if status_raw not in ("pass", "screened_out", "pending"):
            raise ValueError(
                f"candidates[{idx}].status must be pass|screened_out|pending, got {status_raw!r}"
            )
        hbm_val = _field_get(raw, "hbm_feasible")
        if hbm_val is not None and not isinstance(hbm_val, bool):
            raise ValueError(f"candidates[{idx}].hbm_feasible must be bool or null")

        reject_reason = _field_get(raw, "reject_reason")
        infra_reason = _field_get(raw, "infra_error_reason")
        raw_knobs = _field_get(raw, "target_knobs")
        sim_headroom = _opt_finite_float(
            _field_get(raw, "sim_headroom_ratio"), f"candidates[{idx}].sim_headroom_ratio"
        )
        entry = ScreenCandidateRecord(
            candidate_id=cand_id,
            status=status_raw,  # type: ignore[arg-type]
            hbm_feasible=hbm_val,
            predicted_metric=_opt_finite_float(
                _field_get(raw, "predicted_metric"), f"candidates[{idx}].predicted_metric"
            ),
            baseline_metric=_opt_finite_float(
                _field_get(raw, "baseline_metric"), f"candidates[{idx}].baseline_metric"
            ),
            predicted_ratio=_opt_finite_float(
                _field_get(raw, "predicted_ratio"), f"candidates[{idx}].predicted_ratio"
            ),
            hbm_used_gib=_opt_finite_float(
                _field_get(raw, "hbm_used_gib"), f"candidates[{idx}].hbm_used_gib"
            ),
            hbm_budget_gib=_opt_finite_float(
                _field_get(raw, "hbm_budget_gib"), f"candidates[{idx}].hbm_budget_gib"
            ),
            reject_reason=str(reject_reason) if reject_reason is not None else None,
            infra_error_reason=str(infra_reason) if infra_reason is not None else None,
            target_knobs=normalize_conditions_tuple(raw_knobs),
            sim_headroom_ratio=sim_headroom,
        )
        entries.append(entry)
        src_digest = _field_get(raw, "source_digest")
        raw_cfg_key = _field_get(raw, "config_key")
        cfg_key = (str(raw_cfg_key).strip() if raw_cfg_key is not None else "") or cand_id
        extra_meta[cand_id] = (str(src_digest) if src_digest is not None else None, cfg_key)

    baseline_m = _opt_finite_float(_field_get(payload, "baseline_metric"), "baseline_metric")
    result = ScreenResultRecord(
        schema_version="sim-screen-result/1",
        metric_name=str(_field_get(payload, "metric_name", "throughput_tok_s")),
        direction="maximize" if direction_raw == "maximize" else "minimize",
        baseline_metric=baseline_m,
        execution_backend=str(_field_get(payload, "execution_backend", "c11")),
        candidates=tuple(entries),
    )
    return result, extra_meta


def _derive_single_measurement_digest(
    source_digest: str,
    trials: Sequence[TrialMeasurement],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"mindie-exp-single-meas/1\n")
    hasher.update(source_digest.encode("ascii"))
    for trial in trials:
        hasher.update(
            (
                f"\n{trial.round_index}:{trial.order}:{trial.baseline_metric:.12g}:"
                f"{trial.candidate_metric:.12g}:{trial.evidence_sha256}"
            ).encode()
        )
    return f"sha256:{hasher.hexdigest()}"


class ExperimentLedger:
    """Transactional SQLite ledger (`exp-ledger.sqlite3`) with atomic `PROGRESS.md` rendering."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        progress_path: Path | str | None = None,
        data_home: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.progress_path: Path | None = (
            Path(progress_path) if progress_path is not None else self.db_path.parent / "PROGRESS.md"
        )
        self.data_home: Path | None = Path(data_home) if data_home is not None else None
        self._progress_lock = threading.Lock()

    @contextmanager
    def _connect(
        self,
        *,
        create: bool = True,
        readonly: bool = False,
        deadline: Deadline | None = None,
    ) -> Iterator[sqlite3.Connection | None]:
        try:
            conn = open_database(
                self.db_path,
                policy=(
                    readonly_snapshot_policy(self.db_path, create=create)
                    if readonly
                    else SqlitePolicy(create=create, readonly=False)
                ),
                deadline=deadline,
            )
            if conn is None:
                yield None
                return
            try:
                if not readonly:
                    journal_mode = conn.execute("PRAGMA journal_mode").fetchone()
                    if journal_mode is None or str(journal_mode[0]).lower() != "wal":
                        raise PreconditionError(
                            "EXP_LEDGER_WAL_REQUIRED", "Experiment ledger requires SQLite WAL journal mode",
                            "Open an existing ledger with SQLite WAL support.",
                        )
                    self._ensure_schema(conn)
                yield conn
            finally:
                conn.close()
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0)
            # Extended SQLite result codes keep their primary code in the low byte.
            if (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise LockContentionError(self.db_path, "Experiment ledger is busy") from exc
            raise

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> frozenset[str]:
        rows = conn.execute(f"PRAGMA table_info({table});").fetchall()
        return frozenset(str(r[1]) for r in rows)

    @classmethod
    def _ensure_schema(cls, conn: sqlite3.Connection) -> None:
        ver_row = conn.execute("PRAGMA user_version;").fetchone()
        ver = int(ver_row[0]) if ver_row is not None else 0
        if ver >= 2:
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            if ver < 1:
                for stmt in _SCHEMA_STATEMENTS:
                    conn.execute(stmt)
            else:
                for table in ("campaigns", "experiments", "screen_candidates"):
                    cols = cls._table_columns(conn, table)
                    if "target_knobs_json" not in cols:
                        conn.execute(
                            f"ALTER TABLE {table} ADD COLUMN target_knobs_json TEXT NOT NULL DEFAULT '{{}}';"
                        )
                    if "sim_headroom_ratio" not in cols:
                        conn.execute(
                            f"ALTER TABLE {table} ADD COLUMN sim_headroom_ratio REAL;"
                        )
            conn.execute("PRAGMA user_version = 2;")
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise

    @staticmethod
    def _row_to_campaign(row: tuple[Any, ...]) -> CampaignConfig:
        raw_knobs = json.loads(row[9]) if len(row) > 9 and row[9] else {}
        sim_headroom = float(row[10]) if len(row) > 10 and row[10] is not None else None
        return CampaignConfig(
            campaign_id=str(row[0]),
            goal=str(row[1]),
            metric_name=str(row[2]),
            direction="maximize" if row[3] == "maximize" else "minimize",
            min_speedup_ratio=float(row[4]),
            noise_margin=float(row[5]),
            max_runs=int(row[6]) if row[6] is not None else None,
            max_card_seconds=float(row[7]) if row[7] is not None else None,
            created_at_utc=str(row[8]),
            target_knobs=normalize_conditions_tuple(raw_knobs),
            sim_headroom_ratio=sim_headroom,
        )

    def _fetch_campaign(self, conn: sqlite3.Connection, campaign_id: str) -> CampaignConfig:
        cols = self._table_columns(conn, "campaigns")
        has_v2 = "target_knobs_json" in cols and "sim_headroom_ratio" in cols
        if has_v2:
            row = conn.execute(
                """
                SELECT campaign_id, goal, metric_name, direction, min_speedup_ratio,
                       noise_margin, max_runs, max_card_seconds, created_at_utc,
                       target_knobs_json, sim_headroom_ratio
                FROM campaigns
                WHERE campaign_id = ?
                """,
                (campaign_id,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT campaign_id, goal, metric_name, direction, min_speedup_ratio,
                       noise_margin, max_runs, max_card_seconds, created_at_utc
                FROM campaigns
                WHERE campaign_id = ?
                """,
                (campaign_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown campaign_id: {campaign_id!r}")
        return self._row_to_campaign(row)

    def _fetch_budget(
        self, conn: sqlite3.Connection, campaign: CampaignConfig
    ) -> ExperimentBudget:
        row = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(card_seconds), 0.0)
            FROM experiments
            WHERE campaign_id = ?
            """,
            (campaign.campaign_id,),
        ).fetchone()
        spent_runs = int(row[0]) if row is not None else 0
        spent_card_s = float(row[1]) if row is not None else 0.0
        return ExperimentBudget(
            max_runs=campaign.max_runs,
            max_card_seconds=campaign.max_card_seconds,
            spent_runs=spent_runs,
            spent_card_seconds=spent_card_s,
        )

    def init_campaign(
        self,
        campaign_id: str,
        *,
        goal: str = "",
        metric_name: str = "throughput_tok_s",
        direction: MetricDirection = "maximize",
        min_speedup_ratio: float = 1.05,
        noise_margin: float = 0.01,
        max_runs: int | None = None,
        max_card_seconds: float | None = None,
        target_knobs: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        sim_headroom_ratio: float | None = None,
        exist_ok: bool = False,
        deadline: Deadline | None = None,
    ) -> CampaignInitReceipt:
        """Create a campaign row and atomically initialize `PROGRESS.md`."""
        cid = campaign_id.strip()
        if not cid:
            raise ValueError("campaign_id must be non-empty")
        if direction not in ("maximize", "minimize"):
            raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
        if min_speedup_ratio < 1.0 or not math.isfinite(min_speedup_ratio):
            raise ValueError("min_speedup_ratio must be finite and >= 1.0")
        if noise_margin < 0.0 or not math.isfinite(noise_margin):
            raise ValueError("noise_margin must be finite and >= 0.0")
        if max_runs is not None and max_runs < 1:
            raise ValueError("max_runs must be >= 1 when specified")
        if max_card_seconds is not None and (
            max_card_seconds < 0.0 or not math.isfinite(max_card_seconds)
        ):
            raise ValueError("max_card_seconds must be finite and >= 0.0")
        if sim_headroom_ratio is not None and (
            isinstance(sim_headroom_ratio, bool)
            or sim_headroom_ratio <= 0.0
            or not math.isfinite(sim_headroom_ratio)
        ):
            raise ValueError("sim_headroom_ratio must be finite and > 0.0 when specified")

        knobs_json = canonical_conditions_json(target_knobs)
        now_utc = _utc_now_iso()
        created = False
        with self._connect(create=True, readonly=False, deadline=deadline) as conn:
            assert conn is not None
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT campaign_id FROM campaigns WHERE campaign_id = ?",
                    (cid,),
                ).fetchone()
                if existing is not None:
                    if not exist_ok:
                        raise ValueError(f"Campaign {cid!r} already exists")
                else:
                    conn.execute(
                        """
                        INSERT INTO campaigns (
                            campaign_id, goal, metric_name, direction, min_speedup_ratio,
                            noise_margin, max_runs, max_card_seconds, created_at_utc,
                            target_knobs_json, sim_headroom_ratio
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cid,
                            goal,
                            metric_name,
                            direction,
                            float(min_speedup_ratio),
                            float(noise_margin),
                            max_runs,
                            float(max_card_seconds) if max_card_seconds is not None else None,
                            now_utc,
                            knobs_json,
                            float(sim_headroom_ratio) if sim_headroom_ratio is not None else None,
                        ),
                    )
                    created = True
                campaign = self._fetch_campaign(conn, cid)
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        prog_path, unconfirmed, warning = self._best_effort_write_progress(cid)
        return CampaignInitReceipt(
            campaign=campaign,
            created=created,
            progress_path=str(prog_path) if prog_path is not None else None,
            progress_unconfirmed=unconfirmed,
            progress_warning=warning,
        )

    def get_campaign(
        self, campaign_id: str, *, deadline: Deadline | None = None
    ) -> CampaignConfig:
        """Read a campaign configuration without creating a missing DB."""
        with self._connect(create=False, readonly=True, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            return self._fetch_campaign(conn, campaign_id)

    def import_screen_result(
        self,
        campaign_id: str,
        screen_result: ScreenResultLike | Mapping[str, Any],
        *,
        deadline: Deadline | None = None,
    ) -> ScreenImportSummary:
        """Transactionally import `sim-screen-result/1` preserving `pending` infra errors."""
        parsed, extra_meta = validate_screen_result_payload(screen_result)
        now_utc = _utc_now_iso()
        queued = 0
        screened_out = 0
        pending_preserved = 0

        with self._connect(create=True, readonly=False, deadline=deadline) as conn:
            assert conn is not None
            conn.execute("BEGIN IMMEDIATE;")
            try:
                self._fetch_campaign(conn, campaign_id)
                for entry in parsed.candidates:
                    src_digest, cfg_key = extra_meta.get(
                        entry.candidate_id, (None, entry.candidate_id)
                    )
                    if entry.status == "pass":
                        state: ScreenLifecycleState = "queued"
                        queued += 1
                    elif entry.status == "screened_out":
                        if entry.infra_error_reason is not None:
                            raise ValueError(
                                f"Candidate {entry.candidate_id!r} cannot be screened_out "
                                "when infra_error_reason is set"
                            )
                        state = "screened_out"
                        screened_out += 1
                    else:
                        if not entry.infra_error_reason:
                            raise ValueError(
                                f"Pending candidate {entry.candidate_id!r} requires infra_error_reason"
                            )
                        state = "pending"
                        pending_preserved += 1

                    hbm_int = (
                        None
                        if entry.hbm_feasible is None
                        else (1 if entry.hbm_feasible else 0)
                    )
                    conn.execute(
                        """
                        INSERT INTO screen_candidates (
                            campaign_id, candidate_id, source_digest, config_key,
                            screen_state, hbm_feasible, predicted_metric,
                            reject_reason, infra_error_reason, linked_exp_id, updated_at_utc,
                            target_knobs_json, sim_headroom_ratio
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                        ON CONFLICT(campaign_id, candidate_id) DO UPDATE SET
                            source_digest = COALESCE(excluded.source_digest, screen_candidates.source_digest),
                            config_key = excluded.config_key,
                            screen_state = CASE
                                WHEN screen_candidates.screen_state = 'measured' THEN 'measured'
                                ELSE excluded.screen_state
                            END,
                            hbm_feasible = excluded.hbm_feasible,
                            predicted_metric = excluded.predicted_metric,
                            reject_reason = excluded.reject_reason,
                            infra_error_reason = excluded.infra_error_reason,
                            updated_at_utc = excluded.updated_at_utc,
                            target_knobs_json = excluded.target_knobs_json,
                            sim_headroom_ratio = excluded.sim_headroom_ratio
                        """,
                        (
                            campaign_id,
                            entry.candidate_id,
                            src_digest,
                            cfg_key,
                            state,
                            hbm_int,
                            entry.predicted_metric,
                            entry.reject_reason,
                            entry.infra_error_reason,
                            now_utc,
                            canonical_conditions_json(entry.target_knobs),
                            entry.sim_headroom_ratio,
                        ),
                    )
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        return ScreenImportSummary(
            campaign_id=campaign_id,
            imported_total=len(parsed.candidates),
            queued_count=queued,
            screened_out_count=screened_out,
            pending_preserved_count=pending_preserved,
        )

    def check_presubmit_gate(
        self,
        campaign_id: str,
        *,
        source_digest: str,
        config_key: str,
        conditions: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        candidate_id: str | None = None,
        force_override_screened_out: bool = False,
        deadline: Deadline | None = None,
    ) -> PreSubmitGateDecision:
        """Run pre-device submission gate: deduplication -> sim screen -> hard budget."""
        cond_json = canonical_conditions_json(conditions)
        norm_digest = source_digest.strip().lower()

        with self._connect(create=False, readonly=True, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            campaign = self._fetch_campaign(conn, campaign_id)
            budget = self._fetch_budget(conn, campaign)

            # 1. Pre-submission deduplication against latest non-superseded matching experiment
            dup_row = conn.execute(
                """
                SELECT exp_id, verdict, outcome, run_status
                FROM experiments
                WHERE campaign_id = ?
                  AND source_digest = ?
                  AND config_key = ?
                  AND conditions_json = ?
                  AND exp_id NOT IN (
                      SELECT supersedes_exp_id
                      FROM experiments
                      WHERE campaign_id = ? AND supersedes_exp_id IS NOT NULL
                  )
                ORDER BY created_at_utc DESC, exp_id DESC
                LIMIT 1
                """,
                (campaign_id, norm_digest, config_key, cond_json, campaign_id),
            ).fetchone()

            if dup_row is not None:
                prior_id = str(dup_row[0])
                prior_verdict: ExperimentVerdict = dup_row[1]
                prior_outcome = str(dup_row[2])
                prior_status = str(dup_row[3])
                is_settled = prior_verdict in (
                    "supported",
                    "subtarget_valid",
                    "refuted",
                ) or (
                    prior_verdict == "inconclusive"
                    and prior_outcome == "speedup_within_noise"
                    and prior_status == "completed"
                )
                if is_settled:
                    return PreSubmitGateDecision(
                        decision="duplicate",
                        reason=(
                            f"Duplicate fingerprint already settled by {prior_id} "
                            f"(verdict={prior_verdict}, outcome={prior_outcome}); "
                            "skipping redundant NPU burn."
                        ),
                        prior_exp_id=prior_id,
                        prior_verdict=prior_verdict,
                        budget=budget,
                    )

            # 2. Sim screen candidate check (pending infra errors NEVER block submission)
            screen_row: tuple[Any, ...] | None = None
            if candidate_id:
                screen_row = conn.execute(
                    """
                    SELECT candidate_id, screen_state, reject_reason, infra_error_reason
                    FROM screen_candidates
                    WHERE campaign_id = ? AND candidate_id = ?
                    """,
                    (campaign_id, candidate_id),
                ).fetchone()
            if screen_row is None:
                screen_row = conn.execute(
                    """
                    SELECT candidate_id, screen_state, reject_reason, infra_error_reason
                    FROM screen_candidates
                    WHERE campaign_id = ?
                      AND config_key = ?
                      AND (source_digest IS NULL OR source_digest = ?)
                    ORDER BY updated_at_utc DESC
                    LIMIT 1
                    """,
                    (campaign_id, config_key, norm_digest),
                ).fetchone()

            pending_note: str | None = None
            if screen_row is not None:
                cand_name = str(screen_row[0])
                screen_state = str(screen_row[1])
                reject_reason = str(screen_row[2] or "screened out by sim screen")
                infra_reason = str(screen_row[3] or "")
                if screen_state == "screened_out" and not force_override_screened_out:
                    return PreSubmitGateDecision(
                        decision="screened_out",
                        reason=f"Candidate {cand_name!r} screened out by sim: {reject_reason}",
                        budget=budget,
                    )
                if screen_state == "pending":
                    pending_note = (
                        f"sim screen candidate {cand_name!r} stayed pending due to infra error "
                        f"({infra_reason}); proceeding without false rejection"
                    )

            # 3. Budget gate
            within_budget, budget_reason = evaluate_budget_gate(budget)
            if not within_budget:
                return PreSubmitGateDecision(
                    decision="budget_exhausted",
                    reason=budget_reason,
                    budget=budget,
                )

            submit_reason = (
                f"Gate passed ({pending_note})."
                if pending_note is not None
                else "Gate passed: unique source/config fingerprint within campaign budget."
            )
            return PreSubmitGateDecision(
                decision="submit",
                reason=submit_reason,
                budget=budget,
            )

    def record_experiment(
        self,
        campaign_id: str,
        *,
        exp_id: str,
        hypothesis: str,
        fingerprint: ExperimentFingerprint,
        trials: Sequence[TrialMeasurement] = (),
        run_status: RunStatus = "completed",
        run_ids: Sequence[str] = (),
        conditions: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        parent_exp_ids: Sequence[str] = (),
        is_stacked_patch: bool = False,
        estimated_by_product: bool = False,
        claimed_speedup_ratio: float | None = None,
        baseline_exp_id: str | None = None,
        baseline_source_digest: str | None = None,
        joint_measurement_digest: str | None = None,
        compile_ok: bool | None = True,
        oracle_passed: bool | None = True,
        generalization_ok: bool | None = True,
        ablation_retained: bool | None = None,
        require_ablation: bool = False,
        guard_workloads: Any = None,
        max_guard_regression_pct: float = 0.0,
        workspace_delta_bytes: int | None = None,
        max_workspace_delta_bytes: int | None = None,
        require_paired_order: bool = True,
        min_paired_rounds: int = 1,
        require_loaded_so: bool = False,
        candidate_id: str | None = None,
        card_seconds: float | None = None,
        supersedes_exp_id: str | None = None,
        new_observation: bool = False,
        divergent_layer_identified: bool = False,
        target_knobs: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        sim_headroom_ratio: float | None = None,
        deadline: Deadline | None = None,
    ) -> RecordCommitReceipt:
        """Validate native library SHA-256 proofs, anti-multiply guard, and 4-stage gate and commit atomically."""
        eid = exp_id.strip()
        if not eid:
            raise ValueError("exp_id must be non-empty")
        if require_loaded_so and not fingerprint.loaded_so_sha256:
            raise ValueError("At least one verified loaded native library SHA-256 is required")
        if sim_headroom_ratio is not None and (
            isinstance(sim_headroom_ratio, bool)
            or sim_headroom_ratio <= 0.0
            or not math.isfinite(sim_headroom_ratio)
        ):
            raise ValueError("sim_headroom_ratio must be finite and > 0.0 when specified")

        # Validate every loaded native lib strictly (non-empty path + non-zero 64-hex SHA)
        validated_libs: list[LoadedNativeLib] = []
        for lib in fingerprint.loaded_so_sha256:
            norm_sha = lib.sha256.removeprefix("sha256:").lower()
            validated_libs.append(LoadedNativeLib(path=lib.path, sha256=norm_sha))

        knobs_tuple = (
            normalize_conditions_tuple(target_knobs)
            if target_knobs is not None
            else normalize_conditions_tuple(fingerprint.target_knobs)
        )
        knobs_json = canonical_conditions_json(knobs_tuple)
        norm_fp = ExperimentFingerprint(
            source_digest=f"sha256:{fingerprint.source_digest.removeprefix('sha256:').lower()}",
            git_head=fingerprint.git_head.lower(),
            dirty=fingerprint.dirty,
            config_key=fingerprint.config_key,
            loaded_so_sha256=tuple(validated_libs),
            redacted_env=fingerprint.redacted_env,
            untracked_files=fingerprint.untracked_files,
            submodules=fingerprint.submodules,
            target_knobs=knobs_tuple,
        )

        parent_tuple = tuple(p.strip() for p in parent_exp_ids if p.strip())
        trials_tuple = tuple(trials)
        cond_tuple = normalize_conditions_tuple(conditions)
        cond_json = canonical_conditions_json(cond_tuple)
        run_ids_tuple = tuple(str(r) for r in run_ids)
        computed_card_s = (
            float(card_seconds)
            if card_seconds is not None
            else float(sum(t.card_seconds for t in trials_tuple))
        )
        if computed_card_s < 0.0 or not math.isfinite(computed_card_s):
            raise ValueError("card_seconds must be finite and >= 0")

        now_utc = _utc_now_iso()

        with self._connect(create=True, readonly=False, deadline=deadline) as conn:
            assert conn is not None
            conn.execute("BEGIN IMMEDIATE;")
            try:
                campaign = self._fetch_campaign(conn, campaign_id)

                # Collect parent measurement digests so composite cannot reuse parent measurements
                parent_digests: set[str] = set()
                if parent_tuple:
                    placeholders = ",".join("?" for _ in parent_tuple)
                    p_rows = conn.execute(
                        f"""
                        SELECT joint_measurement_digest
                        FROM experiments
                        WHERE campaign_id = ? AND exp_id IN ({placeholders})
                          AND joint_measurement_digest IS NOT NULL
                        """,
                        (campaign_id, *parent_tuple),
                    ).fetchall()
                    for (dig,) in p_rows:
                        if dig:
                            parent_digests.add(str(dig))
                    t_rows = conn.execute(
                        f"""
                        SELECT evidence_sha256
                        FROM trial_measurements
                        WHERE campaign_id = ? AND exp_id IN ({placeholders})
                          AND length(trim(evidence_sha256)) > 0
                        """,
                        (campaign_id, *parent_tuple),
                    ).fetchall()
                    for (ev_sha,) in t_rows:
                        if ev_sha:
                            parent_digests.add(str(ev_sha))

                gate = evaluate_ab_gate(
                    trials_tuple,
                    direction=campaign.direction,
                    min_speedup_ratio=campaign.min_speedup_ratio,
                    noise_margin=campaign.noise_margin,
                    run_status=run_status,
                    compile_ok=compile_ok,
                    oracle_passed=oracle_passed,
                    generalization_ok=generalization_ok,
                    source_digest=norm_fp.source_digest,
                    baseline_source_digest=baseline_source_digest,
                    ablation_retained=ablation_retained,
                    require_ablation=require_ablation,
                    guard_workloads=guard_workloads,
                    max_guard_regression_pct=max_guard_regression_pct,
                    workspace_delta_bytes=workspace_delta_bytes,
                    max_workspace_delta_bytes=max_workspace_delta_bytes,
                    parent_exp_ids=parent_tuple,
                    is_stacked_patch=is_stacked_patch,
                    claimed_speedup_ratio=claimed_speedup_ratio,
                    joint_measurement_digest=joint_measurement_digest,
                    parent_measurement_digests=frozenset(parent_digests),
                    estimated_by_product=estimated_by_product,
                    require_paired_order=require_paired_order,
                    min_paired_rounds=min_paired_rounds,
                )

                is_composite = len(parent_tuple) >= 2 or is_stacked_patch
                effective_joint_digest: str | None = (
                    joint_measurement_digest.strip()
                    if joint_measurement_digest and joint_measurement_digest.strip()
                    else None
                )
                if (
                    not is_composite
                    and effective_joint_digest is None
                    and gate.verdict in ("supported", "subtarget_valid")
                    and trials_tuple
                ):
                    effective_joint_digest = _derive_single_measurement_digest(
                        norm_fp.source_digest, trials_tuple
                    )

                gate_detail_json = json.dumps(
                    {
                        "compile_ok": gate.compile_ok,
                        "oracle_passed": gate.oracle_passed,
                        "measurement_passed": gate.measurement_passed,
                        "ablation_retained": gate.ablation_retained,
                        "paired_rounds": gate.paired_rounds,
                        "direction": gate.direction,
                        "min_speedup_ratio": gate.min_speedup_ratio,
                        "noise_margin": gate.noise_margin,
                        "joint_measurement_verified": gate.joint_measurement_verified,
                        "distill_ready": gate.distill_ready,
                        "problems": list(gate.problems),
                        "untracked_files": norm_fp.untracked_files,
                        "submodules": norm_fp.submodules,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )

                conn.execute(
                    """
                    INSERT INTO experiments (
                        campaign_id, exp_id, supersedes_exp_id, hypothesis,
                        source_digest, git_head, git_dirty, config_key,
                        conditions_json, redacted_env_json, parent_exp_ids_json,
                        baseline_exp_id, baseline_source_digest, joint_measurement_digest,
                        run_status, run_ids_json, verdict, outcome, gate_reached,
                        speedup_ratio, ci_lower_ratio, baseline_median, candidate_median,
                        card_seconds, new_observation, divergent_layer_found,
                        gate_detail_json, created_at_utc, target_knobs_json, sim_headroom_ratio
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        campaign_id,
                        eid,
                        supersedes_exp_id,
                        hypothesis,
                        norm_fp.source_digest,
                        norm_fp.git_head,
                        1 if norm_fp.dirty else 0,
                        norm_fp.config_key,
                        cond_json,
                        json.dumps(
                            dict(norm_fp.redacted_env),
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ),
                        json.dumps(list(parent_tuple), separators=(",", ":")),
                        baseline_exp_id,
                        baseline_source_digest,
                        effective_joint_digest,
                        run_status,
                        json.dumps(list(run_ids_tuple), separators=(",", ":")),
                        gate.verdict,
                        gate.outcome,
                        int(gate.gate_reached),
                        gate.speedup_ratio,
                        gate.ci_lower_ratio,
                        gate.baseline_median,
                        gate.candidate_median,
                        computed_card_s,
                        1 if new_observation else 0,
                        1 if divergent_layer_identified else 0,
                        gate_detail_json,
                        now_utc,
                        knobs_json,
                        float(sim_headroom_ratio) if sim_headroom_ratio is not None else None,
                    ),
                )

                for lib in norm_fp.loaded_so_sha256:
                    conn.execute(
                        """
                        INSERT INTO loaded_native_libs (campaign_id, exp_id, lib_path, sha256)
                        VALUES (?, ?, ?, ?)
                        """,
                        (campaign_id, eid, lib.path, lib.sha256),
                    )

                valid_trials_inserted = 0
                for trial in trials_tuple:
                    if (
                        math.isfinite(trial.baseline_metric)
                        and trial.baseline_metric > 0.0
                        and math.isfinite(trial.candidate_metric)
                        and trial.candidate_metric > 0.0
                    ):
                        conn.execute(
                            """
                            INSERT INTO trial_measurements (
                                campaign_id, exp_id, round_index, pair_order,
                                baseline_metric, candidate_metric,
                                baseline_status, candidate_status,
                                evidence_sha256, thermal_throttled, card_seconds
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                campaign_id,
                                eid,
                                trial.round_index,
                                trial.order,
                                trial.baseline_metric,
                                trial.candidate_metric,
                                trial.baseline_status,
                                trial.candidate_status,
                                trial.evidence_sha256,
                                1 if trial.thermal_throttled else 0,
                                trial.card_seconds,
                            ),
                        )
                        valid_trials_inserted += 1

                # Transition matching screen candidate to 'measured' ONLY when a real
                # measurement trial actually completed (`run_status == "completed"` and
                # `valid_trials_inserted > 0`). Non-completed / 0-trial records (e.g.
                # `infra_failed`) MUST preserve existing screen_state (such as `screened_out`).
                measurement_completed = run_status == "completed" and valid_trials_inserted > 0
                record_screen_state: ScreenLifecycleState = "measured"
                if measurement_completed:
                    if candidate_id:
                        conn.execute(
                            """
                            UPDATE screen_candidates
                            SET screen_state = 'measured',
                                linked_exp_id = ?,
                                updated_at_utc = ?
                            WHERE campaign_id = ? AND candidate_id = ?
                            """,
                            (eid, now_utc, campaign_id, candidate_id),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE screen_candidates
                            SET screen_state = 'measured',
                                linked_exp_id = ?,
                                updated_at_utc = ?
                            WHERE campaign_id = ?
                              AND config_key = ?
                              AND (source_digest IS NULL OR source_digest = ?)
                              AND screen_state IN ('queued', 'pending')
                            """,
                            (eid, now_utc, campaign_id, norm_fp.config_key, norm_fp.source_digest),
                        )
                else:
                    existing_screen_row: tuple[Any, ...] | None = None
                    if candidate_id:
                        existing_screen_row = conn.execute(
                            """
                            SELECT screen_state
                            FROM screen_candidates
                            WHERE campaign_id = ? AND candidate_id = ?
                            """,
                            (campaign_id, candidate_id),
                        ).fetchone()
                    if existing_screen_row is None:
                        existing_screen_row = conn.execute(
                            """
                            SELECT screen_state
                            FROM screen_candidates
                            WHERE campaign_id = ?
                              AND config_key = ?
                              AND (source_digest IS NULL OR source_digest = ?)
                            ORDER BY updated_at_utc DESC
                            LIMIT 1
                            """,
                            (campaign_id, norm_fp.config_key, norm_fp.source_digest),
                        ).fetchone()
                    if existing_screen_row is not None:
                        preserved = str(existing_screen_row[0])
                        if preserved in ("queued", "screened_out", "pending", "measured"):
                            record_screen_state = preserved  # type: ignore[assignment]
                    else:
                        record_screen_state = "pending"

                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

        record = ExperimentRecord(
            campaign_id=campaign_id,
            exp_id=eid,
            hypothesis=hypothesis,
            fingerprint=norm_fp,
            direction=campaign.direction,
            run_status=run_status,
            run_ids=run_ids_tuple,
            conditions=cond_tuple,
            trials=trials_tuple,
            gate_verdict=gate,
            parent_exp_ids=parent_tuple,
            baseline_exp_id=baseline_exp_id,
            baseline_source_digest=baseline_source_digest,
            joint_measurement_digest=effective_joint_digest,
            screen_state=record_screen_state,
            card_seconds=computed_card_s,
            supersedes_exp_id=supersedes_exp_id,
            new_observation=new_observation,
            divergent_layer_identified=divergent_layer_identified,
            created_at_utc=now_utc,
            target_knobs=knobs_tuple,
            sim_headroom_ratio=float(sim_headroom_ratio) if sim_headroom_ratio is not None else None,
        )

        prog_path, unconfirmed, warning = self._best_effort_write_progress(campaign_id)
        return RecordCommitReceipt(
            record=record,
            progress_path=str(prog_path) if prog_path is not None else None,
            progress_unconfirmed=unconfirmed,
            progress_warning=warning,
        )

    def list_experiments(
        self,
        campaign_id: str,
        *,
        deadline: Deadline | None = None,
    ) -> tuple[ExperimentRecord, ...]:
        """Load all immutable experiments for a campaign in chronological timeline order."""
        with self._connect(create=False, readonly=True, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            campaign = self._fetch_campaign(conn, campaign_id)
            return self._load_experiments_with_conn(conn, campaign)

    @classmethod
    def _load_experiments_with_conn(
        cls, conn: sqlite3.Connection, campaign: CampaignConfig
    ) -> tuple[ExperimentRecord, ...]:
        exp_cols = cls._table_columns(conn, "experiments")
        has_v2 = "target_knobs_json" in exp_cols and "sim_headroom_ratio" in exp_cols
        v2_select = ", target_knobs_json, sim_headroom_ratio" if has_v2 else ""
        exp_rows = conn.execute(
            f"""
            SELECT exp_id, supersedes_exp_id, hypothesis, source_digest, git_head,
                   git_dirty, config_key, conditions_json, redacted_env_json,
                   parent_exp_ids_json, baseline_exp_id, baseline_source_digest,
                   joint_measurement_digest, run_status, run_ids_json, verdict,
                   outcome, gate_reached, speedup_ratio, ci_lower_ratio,
                   baseline_median, candidate_median, card_seconds,
                   new_observation, divergent_layer_found, gate_detail_json,
                   created_at_utc{v2_select}
            FROM experiments
            WHERE campaign_id = ?
            ORDER BY created_at_utc ASC, exp_id ASC
            """,
            (campaign.campaign_id,),
        ).fetchall()

        libs_by_exp: dict[str, list[LoadedNativeLib]] = {}
        for eid, lib_path, sha_hex in conn.execute(
            """
            SELECT exp_id, lib_path, sha256
            FROM loaded_native_libs
            WHERE campaign_id = ?
            ORDER BY lib_path ASC
            """,
            (campaign.campaign_id,),
        ).fetchall():
            libs_by_exp.setdefault(str(eid), []).append(
                LoadedNativeLib(path=str(lib_path), sha256=str(sha_hex))
            )

        trials_by_exp: dict[str, list[TrialMeasurement]] = {}
        for (
            eid,
            r_idx,
            p_order,
            b_met,
            c_met,
            b_stat,
            c_stat,
            ev_sha,
            throttled,
            c_sec,
        ) in conn.execute(
            """
            SELECT exp_id, round_index, pair_order, baseline_metric, candidate_metric,
                   baseline_status, candidate_status, evidence_sha256,
                   thermal_throttled, card_seconds
            FROM trial_measurements
            WHERE campaign_id = ?
            ORDER BY round_index ASC
            """,
            (campaign.campaign_id,),
        ).fetchall():
            trials_by_exp.setdefault(str(eid), []).append(
                TrialMeasurement(
                    round_index=int(r_idx),
                    order="AB" if p_order == "AB" else "BA",
                    baseline_metric=float(b_met),
                    candidate_metric=float(c_met),
                    baseline_status=b_stat,
                    candidate_status=c_stat,
                    evidence_sha256=str(ev_sha),
                    thermal_throttled=bool(throttled),
                    card_seconds=float(c_sec),
                )
            )

        records: list[ExperimentRecord] = []
        for row in exp_rows:
            eid = str(row[0])
            cond_obj = json.loads(row[7]) if row[7] else {}
            env_obj = json.loads(row[8]) if row[8] else {}
            parents = tuple(str(x) for x in json.loads(row[9] or "[]"))
            run_ids = tuple(str(x) for x in json.loads(row[14] or "[]"))
            detail = json.loads(row[25]) if row[25] else {}
            if not isinstance(detail, dict) or any(
                type(detail.get(key)) is not bool for key in ("compile_ok", "oracle_passed")
            ):
                raise MindieCoreError(
                    f"Experiment {eid!r} has incomplete persisted compile or oracle evidence",
                    error_code="EXP_LEDGER_GATE_EVIDENCE_INCOMPLETE",
                    exit_code=ExitCode.RUNTIME_ERROR,
                    reportable=False,
                )
            raw_knobs = json.loads(row[27]) if len(row) > 27 and row[27] else {}
            knobs_tuple = normalize_conditions_tuple(raw_knobs)
            sim_headroom = float(row[28]) if len(row) > 28 and row[28] is not None else None
            fp = ExperimentFingerprint(
                source_digest=str(row[3]),
                git_head=str(row[4]),
                dirty=bool(row[5]),
                config_key=str(row[6]),
                loaded_so_sha256=tuple(libs_by_exp.get(eid, ())),
                redacted_env=tuple(
                    (str(k), str(v)) for k, v in sorted(env_obj.items(), key=lambda kv: str(kv[0]))
                ),
                untracked_files=int(detail.get("untracked_files", 0)),
                submodules=int(detail.get("submodules", 0)),
                target_knobs=knobs_tuple,
            )
            gate = AbGateVerdict(
                verdict=row[15],
                outcome=str(row[16]),
                gate_reached=int(row[17]),  # type: ignore[arg-type]
                compile_ok=detail["compile_ok"],
                oracle_passed=detail["oracle_passed"],
                measurement_passed=bool(detail.get("measurement_passed", False)),
                ablation_retained=detail.get("ablation_retained"),
                paired_rounds=int(detail.get("paired_rounds", len(trials_by_exp.get(eid, ())))),
                direction=campaign.direction,
                baseline_median=float(row[20]) if row[20] is not None else None,
                candidate_median=float(row[21]) if row[21] is not None else None,
                speedup_ratio=float(row[18]) if row[18] is not None else None,
                min_speedup_ratio=float(detail.get("min_speedup_ratio", campaign.min_speedup_ratio)),
                noise_margin=float(detail.get("noise_margin", campaign.noise_margin)),
                ci_lower_ratio=float(row[19]) if row[19] is not None else None,
                joint_measurement_verified=bool(detail.get("joint_measurement_verified", False)),
                distill_ready=bool(detail.get("distill_ready", False)),
                problems=tuple(str(p) for p in detail.get("problems", ())),
            )
            records.append(
                ExperimentRecord(
                    campaign_id=campaign.campaign_id,
                    exp_id=eid,
                    hypothesis=str(row[2]),
                    fingerprint=fp,
                    direction=campaign.direction,
                    run_status=row[13],
                    run_ids=run_ids,
                    conditions=normalize_conditions_tuple(cond_obj),
                    trials=tuple(trials_by_exp.get(eid, ())),
                    gate_verdict=gate,
                    parent_exp_ids=parents,
                    baseline_exp_id=str(row[10]) if row[10] is not None else None,
                    baseline_source_digest=str(row[11]) if row[11] is not None else None,
                    joint_measurement_digest=str(row[12]) if row[12] is not None else None,
                    screen_state="measured",
                    card_seconds=float(row[22]),
                    supersedes_exp_id=str(row[1]) if row[1] is not None else None,
                    new_observation=bool(row[23]),
                    divergent_layer_identified=bool(row[24]),
                    created_at_utc=str(row[26]),
                    target_knobs=knobs_tuple,
                    sim_headroom_ratio=sim_headroom,
                )
            )
        return tuple(records)

    def _snapshot_campaign_status_and_records(
        self,
        campaign_id: str,
        *,
        consecutive_limit: int = 3,
        deadline: Deadline | None = None,
    ) -> tuple[CampaignStatus, tuple[ExperimentRecord, ...]]:
        """Read campaign status + experiments from one consistent SQLite snapshot."""
        with self._connect(create=False, readonly=True, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            conn.execute("BEGIN DEFERRED;")
            try:
                campaign = self._fetch_campaign(conn, campaign_id)
                budget = self._fetch_budget(conn, campaign)
                records = self._load_experiments_with_conn(conn, campaign)
                counts = {"queued": 0, "pending": 0, "screened_out": 0, "measured": 0}
                for state, cnt in conn.execute(
                    """
                    SELECT screen_state, COUNT(*)
                    FROM screen_candidates
                    WHERE campaign_id = ?
                    GROUP BY screen_state
                    """,
                    (campaign_id,),
                ).fetchall():
                    if str(state) in counts:
                        counts[str(state)] = int(cnt)
            finally:
                if conn.in_transaction:
                    conn.execute("COMMIT;")

        superseded_ids = {rec.supersedes_exp_id for rec in records if rec.supersedes_exp_id}
        active_records = [rec for rec in records if rec.exp_id not in superseded_ids]
        best_supported: ExperimentRecord | None = None
        for rec in active_records:
            if rec.gate_verdict.verdict != "supported" or rec.gate_verdict.speedup_ratio is None:
                continue
            if best_supported is None or (
                best_supported.gate_verdict.speedup_ratio is not None
                and rec.gate_verdict.speedup_ratio > best_supported.gate_verdict.speedup_ratio
            ):
                best_supported = rec

        stagnation = assess_stagnation(
            active_records,
            consecutive_limit=consecutive_limit,
            budget=budget,
        )
        return (
            CampaignStatus(
                campaign=campaign,
                budget=budget,
                total_experiments=len(records),
                best_supported=best_supported,
                queued_candidates=counts["queued"],
                pending_candidates=counts["pending"],
                screened_out_candidates=counts["screened_out"],
                measured_candidates=counts["measured"],
                stagnation=stagnation,
            ),
            records,
        )

    def get_campaign_status(
        self,
        campaign_id: str,
        *,
        consecutive_limit: int = 3,
        deadline: Deadline | None = None,
    ) -> CampaignStatus:
        """Return live campaign status including best supported candidate and stagnation verdict."""
        status, _records = self._snapshot_campaign_status_and_records(
            campaign_id, consecutive_limit=consecutive_limit, deadline=deadline
        )
        return status

    def render_progress_markdown(
        self,
        campaign_id: str,
        *,
        existing_text: str | None = None,
        consecutive_limit: int = 3,
        deadline: Deadline | None = None,
    ) -> str:
        """Render deterministic `PROGRESS.md` preserving any existing `in_flight_runs` block."""
        status, records = self._snapshot_campaign_status_and_records(
            campaign_id, consecutive_limit=consecutive_limit, deadline=deadline
        )
        camp = status.campaign
        budget = status.budget
        stag = status.stagnation

        in_flight_block = (
            f"{_IN_FLIGHT_START}\n"
            "## In-Flight Runs (Recovery)\n\n"
            "_None_\n"
            f"{_IN_FLIGHT_END}"
        )
        if existing_text:
            match = _IN_FLIGHT_RE.search(existing_text)
            if match is not None:
                in_flight_block = match.group(1)

        runs_cap = str(budget.max_runs) if budget.max_runs is not None else "unlimited"
        card_cap = (
            f"{budget.max_card_seconds:.1f}s"
            if budget.max_card_seconds is not None
            else "unlimited"
        )
        best_line = (
            f"`{status.best_supported.exp_id}` "
            f"(speedup={status.best_supported.gate_verdict.speedup_ratio:.4f}x, "
            f"config=`{status.best_supported.fingerprint.config_key}`)"
            if status.best_supported is not None
            and status.best_supported.gate_verdict.speedup_ratio is not None
            else "_None yet_"
        )

        lines: list[str] = [
            f"# Experiment Progress — `{camp.campaign_id}`",
            "",
            f"- **Goal**: {camp.goal or '(unspecified)'}",
            f"- **Metric**: `{camp.metric_name}` (`{camp.direction}`, "
            f"min_speedup={camp.min_speedup_ratio:.3f}x, noise_margin={camp.noise_margin:.3f})",
            f"- **Budget**: runs `{budget.spent_runs}/{runs_cap}`, "
            f"card_seconds `{budget.spent_card_seconds:.1f}s/{card_cap}`",
            f"- **Best Supported**: {best_line}",
            f"- **Screen Queue**: queued={status.queued_candidates}, "
            f"pending={status.pending_candidates}, "
            f"screened_out={status.screened_out_candidates}, "
            f"measured={status.measured_candidates}",
            f"- **Stagnation**: `{stag.status}` "
            f"(stalled={stag.stalled_count}/{stag.consecutive_limit}, "
            f"infra_failures={stag.infra_failure_count}, "
            f"action=`{stag.recommended_action}`)",
            "",
            in_flight_block,
            "",
            "## Experiments",
            "",
            "| exp_id | verdict | outcome | speedup | ci_lower | run_status | config_key | source_digest |",
            "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
        ]

        if not records:
            lines.append("| _none_ | - | - | - | - | - | - | - |")
        else:
            for rec in records:
                gv = rec.gate_verdict
                sp = f"{gv.speedup_ratio:.4f}x" if gv.speedup_ratio is not None else "-"
                ci = f"{gv.ci_lower_ratio:.4f}x" if gv.ci_lower_ratio is not None else "-"
                short_digest = rec.fingerprint.source_digest[:19]
                lines.append(
                    f"| `{rec.exp_id}` | `{gv.verdict}` | `{gv.outcome}` | {sp} | {ci} | "
                    f"`{rec.run_status}` | `{rec.fingerprint.config_key}` | `{short_digest}` |"
                )

        return "\n".join(lines) + "\n"

    def write_progress_markdown(
        self,
        campaign_id: str,
        output_path: Path | str | None = None,
        *,
        consecutive_limit: int = 3,
        deadline: Deadline | None = None,
    ) -> Path:
        """Atomically render and write `PROGRESS.md`, preserving `in_flight_runs` recovery block."""
        target = Path(output_path) if output_path is not None else self.progress_path
        if target is None:
            raise ValueError("No progress_path configured for PROGRESS.md output")
        with self._progress_lock:
            existing: str | None = None
            if target.exists():
                existing = target.read_text(encoding="utf-8")
            rendered = self.render_progress_markdown(
                campaign_id,
                existing_text=existing,
                consecutive_limit=consecutive_limit,
                deadline=deadline,
            )
            atomic_write_text(target, rendered)
        return target

    def _best_effort_write_progress(
        self, campaign_id: str
    ) -> tuple[Path | None, bool, str | None]:
        """Receipt Honesty helper: PROGRESS.md write error never rolls back committed DB state."""
        if self.progress_path is None:
            return None, False, None
        try:
            written = self.write_progress_markdown(campaign_id, self.progress_path)
            return written, False, None
        except TimeoutError:
            raise
        except OSError as exc:
            return self.progress_path, True, f"PROGRESS.md write failed: {exc}"

    def export_jsonl(
        self,
        campaign_id: str,
        output_path: Path | str | None = None,
        *,
        deadline: Deadline | None = None,
    ) -> str:
        """Export all campaign experiments as audit-grade JSONL (and optionally write atomically)."""
        records = self.list_experiments(campaign_id, deadline=deadline)
        lines: list[str] = []
        for rec in records:
            obj = {
                "schema_version": "mindie-exp-record/1",
                "campaign_id": rec.campaign_id,
                "exp_id": rec.exp_id,
                "supersedes_exp_id": rec.supersedes_exp_id,
                "hypothesis": rec.hypothesis,
                "direction": rec.direction,
                "run_status": rec.run_status,
                "run_ids": list(rec.run_ids),
                "conditions": dict(rec.conditions),
                "parent_exp_ids": list(rec.parent_exp_ids),
                "baseline_exp_id": rec.baseline_exp_id,
                "baseline_source_digest": rec.baseline_source_digest,
                "joint_measurement_digest": rec.joint_measurement_digest,
                "card_seconds": rec.card_seconds,
                "new_observation": rec.new_observation,
                "divergent_layer_identified": rec.divergent_layer_identified,
                "created_at_utc": rec.created_at_utc,
                "target_knobs": dict(rec.target_knobs),
                "sim_headroom_ratio": rec.sim_headroom_ratio,
                "fingerprint": {
                    "source_digest": rec.fingerprint.source_digest,
                    "git_head": rec.fingerprint.git_head,
                    "dirty": rec.fingerprint.dirty,
                    "config_key": rec.fingerprint.config_key,
                    "loaded_so_sha256": [
                        {"path": lib.path, "sha256": lib.sha256}
                        for lib in rec.fingerprint.loaded_so_sha256
                    ],
                    "redacted_env": dict(rec.fingerprint.redacted_env),
                    "untracked_files": rec.fingerprint.untracked_files,
                    "submodules": rec.fingerprint.submodules,
                    "target_knobs": dict(rec.fingerprint.target_knobs),
                },
                "trials": [
                    {
                        "round_index": t.round_index,
                        "order": t.order,
                        "baseline_metric": t.baseline_metric,
                        "candidate_metric": t.candidate_metric,
                        "baseline_status": t.baseline_status,
                        "candidate_status": t.candidate_status,
                        "evidence_sha256": t.evidence_sha256,
                        "thermal_throttled": t.thermal_throttled,
                        "card_seconds": t.card_seconds,
                    }
                    for t in rec.trials
                ],
                "gate_verdict": {
                    "verdict": rec.gate_verdict.verdict,
                    "outcome": rec.gate_verdict.outcome,
                    "gate_reached": rec.gate_verdict.gate_reached,
                    "compile_ok": rec.gate_verdict.compile_ok,
                    "oracle_passed": rec.gate_verdict.oracle_passed,
                    "measurement_passed": rec.gate_verdict.measurement_passed,
                    "ablation_retained": rec.gate_verdict.ablation_retained,
                    "paired_rounds": rec.gate_verdict.paired_rounds,
                    "direction": rec.gate_verdict.direction,
                    "baseline_median": rec.gate_verdict.baseline_median,
                    "candidate_median": rec.gate_verdict.candidate_median,
                    "speedup_ratio": rec.gate_verdict.speedup_ratio,
                    "min_speedup_ratio": rec.gate_verdict.min_speedup_ratio,
                    "noise_margin": rec.gate_verdict.noise_margin,
                    "ci_lower_ratio": rec.gate_verdict.ci_lower_ratio,
                    "joint_measurement_verified": rec.gate_verdict.joint_measurement_verified,
                    "distill_ready": rec.gate_verdict.distill_ready,
                    "problems": list(rec.gate_verdict.problems),
                },
            }
            lines.append(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        content = ("\n".join(lines) + "\n") if lines else ""
        if output_path is not None and str(output_path) != "-":
            atomic_write_text(Path(output_path), content)
        return content

    def export_distill_candidate(
        self,
        campaign_id: str,
        exp_id: str,
        *,
        title: str | None = None,
        domain: str = "performance",
        tier: Literal["L1", "L2", "L3", "L4"] = "L2",
        observation: str | None = None,
        root_cause: str | None = None,
        fix: str | None = None,
        output_path: Path | str | None = None,
        data_home: Path | str | None = None,
        require_distill_ready: bool = True,
        deadline: Deadline | None = None,
    ) -> dict[str, Any]:
        """Export a verified experiment as an S8 `mindie-distill-candidate/1` payload."""
        records = self.list_experiments(campaign_id, deadline=deadline)
        match = next((r for r in records if r.exp_id == exp_id), None)
        if match is None:
            raise KeyError(f"Experiment {exp_id!r} not found in campaign {campaign_id!r}")
        effective_home = Path(data_home) if data_home is not None else self.data_home
        manifest = get_run_manifest(exp_id, data_home=effective_home)
        payload = build_distill_candidate(
            match,
            title=title,
            domain=domain,
            tier=tier,
            observation=observation,
            root_cause=root_cause,
            fix=fix,
            manifest=manifest,
            require_distill_ready=require_distill_ready,
        )
        if output_path is not None and str(output_path) != "-":
            atomic_write_text(
                Path(output_path),
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
        return payload


def link_run_artifact(
    exp_id: str,
    *,
    kind: str,
    schema: str,
    path: Path | str,
    campaign_id: str | None = None,
    run_id: str | None = None,
    target_host: str | None = None,
    data_home: Path | str | None = None,
    deadline: Deadline | None = None,
) -> RunManifest:
    """Register an artifact, then publish the active campaign pointer when requested.

    A pointer write error propagates after the manifest entry has been committed.
    """
    artifact_path = Path(path).resolve()
    sha = sha256_file(artifact_path)
    ref = RunArtifactRef(
        kind=kind,
        schema=schema,
        path=str(artifact_path),
        sha256=sha,
        created_at=_utc_now_iso(),
        exp_id=exp_id,
        run_id=run_id,
        target_host=target_host,
    )
    resolved_home = Path(data_home) if data_home is not None else None
    manifest = register_run_artifact(
        exp_id,
        ref,
        campaign_id=campaign_id,
        active_run_id=run_id,
        data_home=resolved_home,
        deadline=deadline,
    )
    if campaign_id is not None and resolved_home is not None:
        write_active_campaign(
            exp_id=exp_id,
            campaign_id=campaign_id,
            active_run_id=run_id,
            data_home=resolved_home,
            deadline=deadline,
        )
    return manifest


def get_run_manifest(
    exp_id: str,
    *,
    data_home: Path | str | None = None,
) -> RunManifest | None:
    """Read L1 `RunManifest` for `exp_id` without side effects."""
    resolved_home = Path(data_home) if data_home is not None else None
    return read_run_manifest(exp_id, data_home=resolved_home)


def build_distill_candidate(
    record: ExperimentRecord,
    *,
    title: str | None = None,
    domain: str = "performance",
    tier: Literal["L1", "L2", "L3", "L4"] = "L2",
    observation: str | None = None,
    root_cause: str | None = None,
    fix: str | None = None,
    manifest: RunManifest | None = None,
    require_distill_ready: bool = True,
) -> dict[str, Any]:
    """Build a redacted S8 `mindie-distill-candidate/1` dict from a verified `ExperimentRecord`."""
    gv = record.gate_verdict
    if require_distill_ready and not gv.distill_ready:
        raise MindieCoreError(
            f"Experiment {record.exp_id!r} (verdict={gv.verdict!r}) is not distill_ready; "
            "only supported/subtarget_valid experiments passing all gates can be exported.",
            error_code="EXP_NOT_DISTILL_READY",
            remediation="Verify all 4 AB/BA scientific gates pass before promoting to KB.",
            reportable=False,
            exit_code=ExitCode.DOMAIN_GATE_3,
        )

    ablation = AblationReceipt(
        retained=gv.ablation_retained,
        speedup_ratio=gv.speedup_ratio,
        ci_lower_ratio=gv.ci_lower_ratio,
        paired_rounds=gv.paired_rounds,
        joint_measurement_verified=gv.joint_measurement_verified,
        distill_ready=gv.distill_ready,
    )

    refs: list[str] = []
    for rid in record.run_ids:
        refs.append(f"run:{rid}")
    if manifest is not None:
        for art in manifest.refs:
            refs.append(f"{art.kind}:{art.schema}:{art.path}#sha256:{art.sha256[:16]}")

    resolved_title = redact_text_local((title or record.hypothesis or f"Experiment {record.exp_id}").strip())
    default_obs = (
        f"verdict={gv.verdict}, speedup={gv.speedup_ratio}, ci_lower={gv.ci_lower_ratio}, "
        f"paired_rounds={gv.paired_rounds}"
    )
    resolved_obs = redact_text_local((observation or default_obs).strip())
    resolved_root = redact_text_local((root_cause or record.hypothesis or "Verified optimization").strip())
    resolved_fix = redact_text_local((fix or f"config_key={record.fingerprint.config_key}").strip())

    candidate = DistillCandidate(
        exp_id=record.exp_id,
        campaign_id=record.campaign_id,
        title=resolved_title,
        domain=domain.strip() or "performance",
        tier=tier,
        verdict=record.gate_verdict.verdict,
        conditions=record.conditions,
        fingerprint=record.fingerprint,
        ablation_receipt=ablation,
        observation=resolved_obs,
        root_cause=resolved_root,
        fix=resolved_fix,
        evidence_refs=tuple(dict.fromkeys(refs)),
        schema=DISTILL_CANDIDATE_SCHEMA,
    )

    return {
        "schema": candidate.schema,
        "exp_id": candidate.exp_id,
        "campaign_id": candidate.campaign_id,
        "title": candidate.title,
        "domain": candidate.domain,
        "tier": candidate.tier,
        "verdict": candidate.verdict,
        "conditions": dict(candidate.conditions),
        "fingerprint": {
            "source_digest": candidate.fingerprint.source_digest,
            "git_head": candidate.fingerprint.git_head,
            "dirty": candidate.fingerprint.dirty,
            "config_key": candidate.fingerprint.config_key,
            "loaded_so_sha256": [
                {"path": lib.path, "sha256": lib.sha256}
                for lib in candidate.fingerprint.loaded_so_sha256
            ],
            "redacted_env": dict(candidate.fingerprint.redacted_env),
            "untracked_files": candidate.fingerprint.untracked_files,
            "submodules": candidate.fingerprint.submodules,
        },
        "ablation_receipt": {
            "retained": candidate.ablation_receipt.retained,
            "speedup_ratio": candidate.ablation_receipt.speedup_ratio,
            "ci_lower_ratio": candidate.ablation_receipt.ci_lower_ratio,
            "paired_rounds": candidate.ablation_receipt.paired_rounds,
            "joint_measurement_verified": candidate.ablation_receipt.joint_measurement_verified,
            "distill_ready": candidate.ablation_receipt.distill_ready,
        },
        "observation": candidate.observation,
        "root_cause": candidate.root_cause,
        "fix": candidate.fix,
        "evidence_refs": list(candidate.evidence_refs),
    }
