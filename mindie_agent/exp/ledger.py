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
- Admission reserves a run and its maximum occupancy under an immediate transaction.
- Records commit evidence projection intent along with the observation.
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
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.contracts.sim_screen import SimScreenResult, decode_sim_screen, metric_unit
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
    VerifiedRunArtifact,
    read_run_manifest,
    read_verified_run_artifact,
    register_run_artifact,
    resolve_run_manifest_path,
    validate_artifact_id,
    write_active_campaign,
)
from mindie_agent.core.io import atomic_write_bytes, read_text_utf8, sha256_file
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import StateCorruptError
from mindie_agent.core.platform import resolve_data_home
from mindie_agent.core.redact import redact_env_assignment, redact_text_local
from mindie_agent.core.result import unwrap_mindie_result
from mindie_agent.core.sqlite import transaction
from mindie_agent.exp.api import (
    DISTILL_CANDIDATE_SCHEMA,
    EXP_RECORD_SCHEMA,
    EXPERIMENT_CLASSES,
    NON_PROMOTABLE_PURPOSES,
    VALID_PERSISTED_BUILD_PURPOSE_TAGS,
    AbGateVerdict,
    AblationReceipt,
    CompileInputsSpec,
    DistillCandidate,
    ExperimentBudget,
    ExperimentClass,
    ExperimentFingerprint,
    ExperimentRecord,
    LoadedNativeLib,
    MetricDirection,
    PersistedBuildPurposeTag,
    PreSubmitGateDecision,
    RunStatus,
    ScreenImportSummary,
    SpecializedSourceEntry,
    SpecializedSourceRole,
    SpecializedSourceSet,
    StagnationVerdict,
    TrialMeasurement,
    compute_serving_comparison_digest,
)
from mindie_agent.exp.evaluator import (
    CI_LOWER_NOT_ABOVE_UNITY,
    assess_stagnation,
    canonical_trials,
    classify_record_run_status,
    evaluate_ab_gate,
    guard_regression,
    parse_compare_trials,
    parse_pr_ab_trials,
    recommended_gate_from_sim,
    required_pair_count,
    validate_record_evidence_schema,
)

if TYPE_CHECKING:
    from mindie_agent.contracts.kernel import DeviceVerification

__all__ = (
    "ALLOWED_ENV_PREFIXES",
    "CampaignConfig",
    "CampaignInitReceipt",
    "CampaignStatus",
    "ExperimentLedger",
    "ExperimentNotFoundError",
    "RecordCommitReceipt",
    "build_distill_candidate",
    "build_experiment_fingerprint",
    "build_specialized_source_set_from_files",
    "bind_device_verifier",
    "canonical_conditions_json",
    "get_run_manifest",
    "link_run_artifact",
    "parse_loaded_so_spec",
    "recommended_gate_from_sim",
    "sanitize_runtime_env",
    "validate_screen_result_payload",
)

class ExperimentNotFoundError(KeyError):
    """Raised when a requested experiment ID does not exist in an existing campaign."""

    def __init__(self, exp_id: str, campaign_id: str) -> None:
        self.exp_id = exp_id
        self.campaign_id = campaign_id
        self.message = f"Experiment {exp_id!r} not found in campaign {campaign_id!r}."
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message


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

_SCREEN_CANDIDATES_SQL = """
    CREATE TABLE screen_candidates (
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
        screen_json        TEXT NOT NULL,
        updated_at_utc     TEXT NOT NULL,
        target_knobs_json  TEXT NOT NULL DEFAULT '{}',
        sim_headroom_ratio REAL CHECK (sim_headroom_ratio IS NULL OR sim_headroom_ratio > 0.0),
        PRIMARY KEY (campaign_id, candidate_id),
        FOREIGN KEY (campaign_id, linked_exp_id) REFERENCES experiments(campaign_id, exp_id),
        CHECK (screen_state != 'screened_out' OR (
            infra_error_reason IS NULL
            AND (hbm_feasible IS 0 OR (hbm_feasible IS 1 AND reject_reason IS 'below_baseline'))
        )),
        CHECK (screen_state != 'pending' OR infra_error_reason IS NOT NULL)
    )
    """

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE ledger_settings (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), evidence_home TEXT NOT NULL)",
    """
    CREATE TABLE campaigns (
        campaign_id        TEXT PRIMARY KEY CHECK (length(trim(campaign_id)) > 0),
        goal               TEXT NOT NULL DEFAULT '',
        metric_name        TEXT NOT NULL DEFAULT 'throughput_tok_s',
        unit               TEXT NOT NULL,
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
    CREATE TABLE experiments (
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
        card_seconds             REAL CHECK (card_seconds >= 0.0),
        new_observation          INTEGER NOT NULL DEFAULT 0 CHECK (new_observation IN (0, 1)),
        divergent_layer_found    INTEGER NOT NULL DEFAULT 0 CHECK (divergent_layer_found IN (0, 1)),
        gate_detail_json         TEXT NOT NULL,
        created_at_utc           TEXT NOT NULL,
        target_knobs_json        TEXT NOT NULL DEFAULT '{}',
        sim_headroom_ratio       REAL CHECK (sim_headroom_ratio IS NULL OR sim_headroom_ratio > 0.0),
        request_digest           TEXT NOT NULL,
        screen_state             TEXT NOT NULL,
        admission                TEXT NOT NULL,
        require_loaded_so        INTEGER NOT NULL CHECK (require_loaded_so IN (0, 1)),
        candidate_id             TEXT,
        PRIMARY KEY (campaign_id, exp_id),
        UNIQUE (campaign_id, supersedes_exp_id),
        FOREIGN KEY (campaign_id, supersedes_exp_id) REFERENCES experiments(campaign_id, exp_id),
        FOREIGN KEY (campaign_id, baseline_exp_id) REFERENCES experiments(campaign_id, exp_id),
        FOREIGN KEY (campaign_id, candidate_id) REFERENCES screen_candidates(campaign_id, candidate_id),
        CHECK (exp_id IS NOT supersedes_exp_id AND exp_id IS NOT baseline_exp_id),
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
    CREATE TABLE loaded_native_libs (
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
    CREATE TABLE trial_measurements (
        campaign_id       TEXT NOT NULL,
        exp_id            TEXT NOT NULL,
        round_index       INTEGER NOT NULL CHECK (round_index >= 1),
        pair_order        TEXT NOT NULL CHECK (pair_order IN ('AB', 'BA')),
        baseline_metric   REAL,
        candidate_metric  REAL,
        baseline_status   TEXT NOT NULL,
        candidate_status  TEXT NOT NULL,
        evidence_sha256   TEXT NOT NULL,
        thermal_throttled INTEGER NOT NULL DEFAULT 0 CHECK (thermal_throttled IN (0, 1)),
        card_seconds      REAL CHECK (card_seconds >= 0.0),
        identity_json     TEXT NOT NULL,
        PRIMARY KEY (campaign_id, exp_id, round_index),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id) ON DELETE CASCADE
    )
    """,
    _SCREEN_CANDIDATES_SQL,
    """
    CREATE TABLE experiment_parents (
        campaign_id TEXT NOT NULL,
        exp_id TEXT NOT NULL,
        parent_exp_id TEXT NOT NULL CHECK (parent_exp_id != exp_id),
        PRIMARY KEY (campaign_id, exp_id, parent_exp_id),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id),
        FOREIGN KEY (campaign_id, parent_exp_id) REFERENCES experiments(campaign_id, exp_id)
    )
    """,
    """
    CREATE TABLE proposals (
        campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
        exp_id TEXT NOT NULL,
        source_digest TEXT NOT NULL,
        config_key TEXT NOT NULL,
        conditions_json TEXT NOT NULL,
        candidate_id TEXT,
        proposal_json TEXT NOT NULL,
        retry_of TEXT,
        PRIMARY KEY (campaign_id, exp_id),
        FOREIGN KEY (campaign_id, candidate_id) REFERENCES screen_candidates(campaign_id, candidate_id),
        FOREIGN KEY (campaign_id, retry_of) REFERENCES experiments(campaign_id, exp_id)
    )
    """,
    """
    CREATE TABLE reservations (
        campaign_id TEXT NOT NULL,
        exp_id TEXT NOT NULL,
        slots INTEGER NOT NULL CHECK (slots > 0),
        duration_seconds REAL CHECK (duration_seconds > 0),
        card_seconds REAL CHECK (card_seconds > 0),
        reconciled INTEGER NOT NULL DEFAULT 0 CHECK (reconciled IN (0, 1)),
        screen_override INTEGER NOT NULL CHECK (screen_override IN (0, 1)),
        PRIMARY KEY (campaign_id, exp_id),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES proposals(campaign_id, exp_id)
    )
    """,
    """
    CREATE TABLE evidence_intents (
        campaign_id TEXT NOT NULL,
        exp_id TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        ref_json TEXT NOT NULL,
        content BLOB,
        PRIMARY KEY (campaign_id, exp_id, ordinal),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id)
    )
    """,
    """
    CREATE TABLE selections (
        campaign_id TEXT PRIMARY KEY REFERENCES campaigns(campaign_id),
        exp_id TEXT,
        revision INTEGER NOT NULL,
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id)
    )
    """,
    """
    CREATE TABLE selection_history (
        campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
        revision INTEGER NOT NULL,
        exp_id TEXT,
        previous_revision INTEGER,
        PRIMARY KEY (campaign_id, revision),
        FOREIGN KEY (campaign_id, previous_revision) REFERENCES selection_history(campaign_id, revision),
        FOREIGN KEY (campaign_id, exp_id) REFERENCES experiments(campaign_id, exp_id)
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
    unit: str = "tok/s"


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
class ExperimentProposal:
    campaign_id: str
    exp_id: str
    hypothesis: str
    fingerprint: ExperimentFingerprint
    conditions: tuple[tuple[str, str], ...]
    candidate_id: str | None
    target_knobs: tuple[tuple[str, str], ...]
    sim_headroom_ratio: float | None
    retry_of: str | None = None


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
    selected_exp_id: str | None = None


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


def build_specialized_source_set_from_files(
    base_repo_source_digest: str,
    files: Sequence[tuple[str, SpecializedSourceRole, Path | str]],
    *,
    generator_id: str,
    template_version: str,
    compile_inputs: CompileInputsSpec | None = None,
    compile_inputs_sha256: str | None = None,
) -> SpecializedSourceSet:
    """Hash actual compiled sources & generated headers on disk into a recomputable `SpecializedSourceSet`."""
    if (
        compile_inputs is not None
        and compile_inputs_sha256 is not None
        and compile_inputs.digest() != compile_inputs_sha256.removeprefix("sha256:").lower()
    ):
        raise ValueError("compile_inputs and compile_inputs_sha256 disagree")
    resolved_inputs_sha = (
        compile_inputs.digest()
        if compile_inputs is not None
        else (compile_inputs_sha256 or "")
    )
    if not resolved_inputs_sha:
        raise ValueError("supply compile_inputs or compile_inputs_sha256")
    if not files:
        raise ValueError("build_specialized_source_set_from_files requires at least one file")
    entries: list[SpecializedSourceEntry] = []
    for logical_path, role, file_path in files:
        path_obj = Path(file_path).resolve()
        if not path_obj.is_file():
            raise FileNotFoundError(f"Specialized source file not found: {path_obj}")
        size_bytes = path_obj.stat().st_size
        digest = sha256_file(path_obj)
        entries.append(
            SpecializedSourceEntry(
                logical_path=logical_path,
                role=role,
                content_sha256=digest,
                size_bytes=size_bytes,
            )
        )
    return SpecializedSourceSet.from_entries(
        base_repo_source_sha256=base_repo_source_digest,
        generator_id=generator_id,
        template_version=template_version,
        compile_inputs_sha256=resolved_inputs_sha,
        entries=tuple(entries),
    )


def build_experiment_fingerprint(
    repo_dir: Path | str,
    *,
    config_key: str,
    native_libs: Sequence[Path | str] = (),
    loaded_native_libs: Sequence[LoadedNativeLib] = (),
    env: Mapping[str, str] | None = None,
    target_knobs: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
    specialized_source_set: SpecializedSourceSet | None = None,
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
    repo_digest_hex = hasher.hexdigest()
    if specialized_source_set is not None:
        if not isinstance(specialized_source_set, SpecializedSourceSet):
            raise ValueError("specialized_source_set must be a SpecializedSourceSet")
        if specialized_source_set.base_repo_source_sha256 != repo_digest_hex:
            raise ValueError(
                "specialized_source_set.base_repo_source_sha256 does not match repository source digest "
                f"({specialized_source_set.base_repo_source_sha256} != {repo_digest_hex})"
            )
        effective_source_digest = specialized_source_set.prefixed_effective_digest
    else:
        effective_source_digest = f"sha256:{repo_digest_hex}"
    return ExperimentFingerprint(
        source_digest=effective_source_digest,
        git_head=git_head,
        dirty=dirty_flag,
        config_key=config_key,
        loaded_so_sha256=tuple(merged_libs[k] for k in sorted(merged_libs)),
        redacted_env=sanitize_runtime_env(env),
        untracked_files=untracked_count,
        submodules=len(submodule_lines),
        target_knobs=normalize_conditions_tuple(target_knobs),
        specialized_source_set=specialized_source_set,
    )


def validate_screen_result_payload(
    payload: SimScreenResult | Mapping[str, Any],
) -> tuple[SimScreenResult, dict[str, tuple[str | None, str]]]:
    """Read the simulator's observations from a screening handoff."""
    batch, _ = _decode_screen_import(payload)
    return batch, {row.candidate_id: (row.source_digest, row.config_key or row.candidate_id)
                   for row in batch.candidates}


def _decode_screen_import(
    payload: SimScreenResult | Mapping[str, Any],
) -> tuple[SimScreenResult, frozenset[str]]:
    if isinstance(payload, SimScreenResult):
        return payload, frozenset()
    if not isinstance(payload, Mapping):
        raise ValueError("sim screen result must be an object")
    source = unwrap_mindie_result(payload, label="sim screen")
    raw_candidates = source.get("candidates")
    if not isinstance(raw_candidates, (list, tuple)):
        raise ValueError("screen result requires a candidates list")

    # A feasible simulation observation can still be rejected by the campaign's performance screen.
    observations = []
    below_baseline = []
    for index, row in enumerate(raw_candidates):
        if isinstance(row, Mapping) and (
            row.get("status") == "screened_out" and row.get("hbm_feasible") is True
            and row.get("reject_reason") == "below_baseline"
        ):
            below_baseline.append(index)
            row = dict(row, status="pass")
        observations.append(row)
    batch = decode_sim_screen(dict(source, candidates=observations))
    return batch, frozenset(batch.candidates[index].candidate_id for index in below_baseline)


def _record_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _derive_single_measurement_digest(source_digest: str, trials: Sequence[TrialMeasurement]) -> str:
    return "sha256:" + _record_digest((source_digest, [asdict(trial) for trial in trials]))


@dataclass(frozen=True, slots=True)
class EvidenceIntent:
    ref: RunArtifactRef
    content: bytes | None = None


def _device_ref_key(ref: RunArtifactRef) -> tuple[str, str, str, str, str | None]:
    """Same immutable file identity as register_run_artifact, independent of intake time."""
    return ref.kind, ref.schema, ref.path, ref.sha256, ref.run_id


def _device_evidence_digest(refs: Sequence[RunArtifactRef]) -> str:
    """Bind the ordered inventory to the experiment, independently of the external manifest."""
    from mindie_agent.contracts.kernel import DEVICE_EVIDENCE_KINDS

    return _record_digest([_device_ref_key(r) for r in refs if r.kind in DEVICE_EVIDENCE_KINDS])


DeviceVerifier = Callable[[Sequence[VerifiedRunArtifact], frozenset[str], str], "DeviceVerification"]
_DEVICE_VERIFIER: ContextVar[DeviceVerifier] = ContextVar("device_verifier")


@contextmanager
def bind_device_verifier(verify: DeviceVerifier) -> Iterator[None]:
    """Bind the engine at the application boundary, including ledgers reopened for promotion.

    Python clients use `with bind_device_verifier(verify_device_runs):` around
    record/verify/select. Missing composition must never relax a sealed requirement.
    """
    token = _DEVICE_VERIFIER.set(verify)
    try:
        yield
    finally:
        _DEVICE_VERIFIER.reset(token)


@dataclass(frozen=True, slots=True)
class ExperimentVerification:
    record: ExperimentRecord
    artifacts: tuple[VerifiedRunArtifact, ...]
    problems: tuple[str, ...]
    loaded_so_verified: bool
    device: DeviceVerification | None = None

    @property
    def device_elf_verified(self) -> bool:
        return self.device is not None and self.device.verified

    @property
    def verified(self) -> bool:
        return (not self.problems and self.record.gate_verdict.verdict == "supported"
                and (self.device is None or self.device.verified))


@dataclass(frozen=True, slots=True)
class ExperimentComparison:
    campaign_id: str
    metric_name: str
    direction: MetricDirection
    unit: str
    baseline: ExperimentRecord
    candidate: ExperimentRecord
    relative_speedup_ratio: float | None


@dataclass(frozen=True, slots=True)
class CampaignSelection:
    campaign_id: str
    exp_id: str | None
    previous_exp_id: str | None
    revision: int
    promotion_scope: Literal["unit_op", "serving"] = "unit_op"
    serving_acceptance_id: str | None = None
    serving_comparison_digest: str | None = None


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
        self.progress_path = Path(progress_path) if progress_path is not None else None
        self.data_home = Path(data_home).expanduser().resolve() if data_home is not None else self.db_path.resolve().parent

    def resolve_evidence_home(self) -> Path:
        with self._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
        return self.data_home

    def evidence_path(self, sha256: str) -> Path:
        if not _HEX64_RE.fullmatch(sha256):
            raise ValueError("Evidence locator requires a SHA-256 digest")
        return self.data_home / "runs" / "evidence" / sha256

    def campaign_progress_path(self, campaign_id: str) -> Path:
        if self.progress_path is not None:
            return self.progress_path
        return self.db_path.parent / "campaigns" / validate_artifact_id(campaign_id) / "PROGRESS.md"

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
                conn.execute("PRAGMA foreign_keys = ON;")
                if conn.execute("PRAGMA foreign_keys;").fetchone() != (1,):
                    raise ValueError("Experiment ledger requires SQLite foreign keys")
                if not readonly:
                    journal_mode = conn.execute("PRAGMA journal_mode").fetchone()
                    if journal_mode is None or str(journal_mode[0]).lower() != "wal":
                        raise PreconditionError(
                            "EXP_LEDGER_WAL_REQUIRED", "Experiment ledger requires SQLite WAL journal mode",
                            "Open an existing ledger with SQLite WAL support.",
                        )
                self._ensure_schema(conn, readonly=readonly)
                home, = conn.execute("SELECT evidence_home FROM ledger_settings WHERE singleton = 1").fetchone()
                self.data_home = Path(home)
                yield conn
            finally:
                conn.close()
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0)
            # Extended SQLite result codes keep their primary code in the low byte.
            if (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise LockContentionError(self.db_path, "Experiment ledger is busy") from exc
            raise

    def _ensure_schema(self, conn: sqlite3.Connection, *, readonly: bool) -> None:
        version, = conn.execute("PRAGMA user_version;").fetchone()
        if version == 4 or (version == 3 and readonly):
            return
        if version == 3:
            self._migrate_screen_candidates(conn)
            return
        if version != 0 or readonly:
            raise ValueError(f"Unsupported experiment ledger schema version {version}")
        with transaction(conn):
            version, = conn.execute("PRAGMA user_version;").fetchone()
            if version == 4:
                return
            if version != 0 or conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table'").fetchone():
                raise ValueError("Unsupported nonempty experiment ledger")
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            conn.execute("INSERT INTO ledger_settings VALUES (1, ?)", (str(self.data_home),))
            conn.execute("PRAGMA user_version = 4;")

    @staticmethod
    def _migrate_screen_candidates(conn: sqlite3.Connection) -> None:
        # SQLite requires rebuilding a table to change a CHECK constraint.
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with transaction(conn):
                if conn.execute("PRAGMA user_version").fetchone() == (4,):
                    return
                conn.execute(_SCREEN_CANDIDATES_SQL.replace("screen_candidates", "new_screen_candidates", 1))
                conn.execute("INSERT INTO new_screen_candidates SELECT * FROM screen_candidates")
                conn.execute("DROP TABLE screen_candidates")
                conn.execute("ALTER TABLE new_screen_candidates RENAME TO screen_candidates")
                if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ValueError("Experiment ledger migration found broken foreign keys")
                conn.execute("PRAGMA user_version = 4")
        finally:
            conn.execute("PRAGMA foreign_keys = ON")

    def _fetch_campaign(self, conn: sqlite3.Connection, campaign_id: str) -> CampaignConfig:
        row = conn.execute(
            """
            SELECT campaign_id, goal, metric_name, direction, min_speedup_ratio, noise_margin,
                   max_runs, max_card_seconds, created_at_utc, target_knobs_json, sim_headroom_ratio, unit
            FROM campaigns WHERE campaign_id = ?
            """,
            (campaign_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown campaign_id: {campaign_id!r}")
        cid, goal, metric, direction, ratio, noise, runs, seconds, created, knobs, headroom, unit = row
        return CampaignConfig(
            cid, goal, metric, direction, ratio, noise, runs, seconds, created,
            normalize_conditions_tuple(json.loads(knobs)), headroom, unit,
        )

    def _fetch_budget(
        self, conn: sqlite3.Connection, campaign: CampaignConfig
    ) -> ExperimentBudget:
        spent_runs, spent_card_s, unknown_runs = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(card_seconds), 0.0), COUNT(*) - COUNT(card_seconds)
            FROM experiments WHERE campaign_id = ?
            """,
            (campaign.campaign_id,),
        ).fetchone()
        reserved_runs, reserved_card_s, unknown_reserved = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(card_seconds), 0.0), COUNT(*) - COUNT(card_seconds)
            FROM reservations WHERE campaign_id = ? AND reconciled = 0
            """,
            (campaign.campaign_id,),
        ).fetchone()
        return ExperimentBudget(
            max_runs=campaign.max_runs,
            max_card_seconds=campaign.max_card_seconds,
            spent_runs=spent_runs,
            spent_card_seconds=spent_card_s,
            outstanding_runs=reserved_runs,
            outstanding_card_seconds=reserved_card_s,
            unknown_cost_runs=unknown_runs,
            unknown_reserved_runs=unknown_reserved,
        )

    def init_campaign(
        self,
        campaign_id: str,
        *,
        goal: str = "",
        metric_name: str = "throughput_tok_s",
        unit: str | None = None,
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
        cid = validate_artifact_id(campaign_id)
        expected_unit = metric_unit(metric_name)
        unit = expected_unit if unit is None else unit
        if not metric_name.strip() or not unit.strip() or (expected_unit != "unspecified" and unit != expected_unit):
            raise ValueError("invalid campaign metric or unit")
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
            with transaction(conn):
                values = (
                    cid, goal, metric_name, direction, min_speedup_ratio, noise_margin, max_runs,
                    max_card_seconds, now_utc, knobs_json, sim_headroom_ratio, unit,
                )
                cursor = conn.execute(
                    """
                    INSERT INTO campaigns (
                        campaign_id, goal, metric_name, direction, min_speedup_ratio, noise_margin,
                        max_runs, max_card_seconds, created_at_utc, target_knobs_json, sim_headroom_ratio, unit
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(campaign_id) DO NOTHING
                    """,
                    values,
                )
                created = cursor.rowcount == 1
                campaign = self._fetch_campaign(conn, cid)
                if not created:
                    if not exist_ok:
                        raise ValueError(f"Campaign {cid!r} already exists")
                    requested = CampaignConfig(
                        *values[:8], campaign.created_at_utc, normalize_conditions_tuple(target_knobs),
                        sim_headroom_ratio, unit,
                    )
                    if campaign != requested:
                        raise ValueError(f"Campaign {cid!r} initialization conflicts with stored settings")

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
        self, campaign_id: str, screen_result: SimScreenResult | Mapping[str, Any],
        *, deadline: Deadline | None = None,
    ) -> ScreenImportSummary:
        """Import screening observations and report the rows that actually changed."""
        batch, below_baseline = _decode_screen_import(screen_result)
        counts = {"queued": 0, "screened_out": 0, "pending": 0}
        with self._connect(create=False, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn):
                campaign = self._fetch_campaign(conn, campaign_id)
                if (batch.metric_name, batch.direction, batch.metric_unit) != (
                    campaign.metric_name, campaign.direction, campaign.unit,
                ):
                    raise ValueError("Screen metric, direction, or unit does not match campaign")
                for row in batch.candidates:
                    source, config = row.source_digest, row.config_key or row.candidate_id
                    state = "screened_out" if row.candidate_id in below_baseline else (
                        "queued" if row.status in ("pass", "queued") else row.status
                    )
                    screen_json = json.dumps(asdict(row) | {
                        "status": state, "metric_name": batch.metric_name, "direction": batch.direction,
                        "unit": batch.metric_unit, "baseline_metric": (
                            row.baseline_metric if row.baseline_metric is not None else batch.baseline_metric
                        ),
                        "execution_backend": batch.execution_backend,
                    }, sort_keys=True)
                    prior = conn.execute(
                        """
                        SELECT source_digest, config_key, screen_state, screen_json
                        FROM screen_candidates WHERE campaign_id = ? AND candidate_id = ?
                        """,
                        (campaign_id, row.candidate_id),
                    ).fetchone()
                    if prior is not None:
                        if (source, config) != prior[:2]:
                            raise ValueError(f"Screen candidate {row.candidate_id!r} fingerprint conflicts")
                        if prior[2] == "measured" or prior[3] == screen_json:
                            continue
                        if prior[2] == "screened_out" and state == "pending":
                            continue
                        if prior[2] == "screened_out" and state == "queued":
                            raise ValueError(f"Cannot reopen screened-out candidate {row.candidate_id!r}")
                    conn.execute(
                        """
                        INSERT INTO screen_candidates (
                            campaign_id, candidate_id, source_digest, config_key, screen_state,
                            hbm_feasible, predicted_metric, reject_reason, infra_error_reason,
                            updated_at_utc, target_knobs_json, sim_headroom_ratio, screen_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(campaign_id, candidate_id) DO UPDATE SET
                            screen_state = excluded.screen_state, hbm_feasible = excluded.hbm_feasible,
                            predicted_metric = excluded.predicted_metric, reject_reason = excluded.reject_reason,
                            infra_error_reason = excluded.infra_error_reason, updated_at_utc = excluded.updated_at_utc,
                            target_knobs_json = excluded.target_knobs_json,
                            sim_headroom_ratio = excluded.sim_headroom_ratio, screen_json = excluded.screen_json
                        """,
                        (
                            campaign_id, row.candidate_id, source, config, state, row.hbm_feasible,
                            row.predicted_metric, row.reject_reason, row.infra_error_reason, _utc_now_iso(),
                            canonical_conditions_json(row.target_knobs), row.sim_headroom_ratio, screen_json,
                        ),
                    )
                    counts[state] += 1
        return ScreenImportSummary(
            campaign_id, sum(counts.values()), counts["queued"], counts["screened_out"], counts["pending"]
        )

    @staticmethod
    def _candidate(conn, campaign_id, candidate_id, source_digest, config_key):
        if candidate_id is None:
            return None
        row = conn.execute(
            """
            SELECT source_digest, config_key, screen_state, reject_reason, infra_error_reason,
                   target_knobs_json, sim_headroom_ratio
            FROM screen_candidates WHERE campaign_id = ? AND candidate_id = ?
            """,
            (campaign_id, candidate_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown screening candidate {candidate_id!r} in campaign {campaign_id!r}")
        if row[1] != config_key or (row[0] is not None and row[0] != source_digest):
            raise ValueError(f"Screening candidate {candidate_id!r} fingerprint does not match")
        return row

    @staticmethod
    def _proposal_id(campaign_id, source_digest, config_key, conditions_json, candidate_id, retry_of=None) -> str:
        return "exp-" + _record_digest((
            campaign_id, source_digest, config_key, conditions_json, candidate_id, retry_of,
        ))[:32]

    def propose_experiment(
        self, campaign_id: str, *, fingerprint: ExperimentFingerprint, hypothesis: str,
        conditions: Mapping[str, Any] | None = None, candidate_id: str | None = None,
        preview: bool = False, retry_of: str | None = None,
    ) -> ExperimentProposal:
        cond_json = canonical_conditions_json(conditions)
        source = "sha256:" + fingerprint.source_digest.removeprefix("sha256:").lower()
        fingerprint = replace(fingerprint, source_digest=source)
        exp_id = self._proposal_id(campaign_id, source, fingerprint.config_key, cond_json, candidate_id, retry_of)
        with self._connect(create=False, readonly=preview) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn, mode="DEFERRED" if preview else "IMMEDIATE"):
                campaign = self._fetch_campaign(conn, campaign_id)
                if retry_of is not None:
                    prior = self._get_record(conn, campaign, validate_artifact_id(retry_of))
                    if prior.gate_verdict.verdict != "inconclusive" or prior.gate_verdict.outcome == "speedup_within_noise":
                        raise ValueError("Only an unsettled experiment can be retried")
                    if (prior.fingerprint.source_digest, prior.fingerprint.config_key, prior.conditions) != (
                        source, fingerprint.config_key, normalize_conditions_tuple(conditions),
                    ):
                        raise ValueError("Retry must match the prior experiment fingerprint and conditions")
                screen = self._candidate(conn, campaign_id, candidate_id, source, fingerprint.config_key)
                knobs = dict(campaign.target_knobs)
                if screen is not None:
                    knobs.update(json.loads(screen[5]))
                knobs.update(fingerprint.target_knobs)
                headroom = screen[6] if screen is not None and screen[6] is not None else campaign.sim_headroom_ratio
                proposal = ExperimentProposal(
                    campaign_id, exp_id, hypothesis, fingerprint, normalize_conditions_tuple(conditions),
                    candidate_id, normalize_conditions_tuple(knobs), headroom, retry_of,
                )
                if not preview:
                    content = json.dumps(asdict(proposal), sort_keys=True)
                    conn.execute(
                        """
                        INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(campaign_id, exp_id) DO NOTHING
                        """,
                        (campaign_id, exp_id, source, fingerprint.config_key, cond_json, candidate_id, content, retry_of),
                    )
                    saved, = conn.execute(
                        "SELECT proposal_json FROM proposals WHERE campaign_id = ? AND exp_id = ?",
                        (campaign_id, exp_id),
                    ).fetchone()
                    if json.loads(saved) != json.loads(content):
                        raise ValueError(f"Experiment proposal {exp_id!r} conflicts with stored settings")
        return proposal

    def check_presubmit_gate(
        self, campaign_id: str, *, source_digest: str | None = None, config_key: str | None = None,
        conditions: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        candidate_id: str | None = None, force_override_screened_out: bool = False,
        exp_id: str | None = None, slots: int = 1, duration_seconds: float | None = None,
        deadline: Deadline | None = None,
    ) -> PreSubmitGateDecision:
        """Admit one run and reserve its device occupancy in the same write transaction."""
        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive integer")
        if duration_seconds is not None and (
            type(duration_seconds) not in (int, float) or not math.isfinite(duration_seconds) or duration_seconds <= 0
        ):
            raise ValueError("duration_seconds must be finite and positive")
        requested = None if duration_seconds is None else slots * duration_seconds
        if requested is not None and not math.isfinite(requested):
            raise ValueError("requested card-seconds must be finite")
        with self._connect(create=False, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn):
                campaign = self._fetch_campaign(conn, campaign_id)
                if exp_id is not None:
                    exp_id = validate_artifact_id(exp_id)
                    proposal = conn.execute(
                        """
                        SELECT source_digest, config_key, conditions_json, candidate_id
                        FROM proposals WHERE campaign_id = ? AND exp_id = ?
                        """,
                        (campaign_id, exp_id),
                    ).fetchone()
                    if proposal is None:
                        raise ExperimentNotFoundError(exp_id, campaign_id)
                    for value, stored in zip(
                        (source_digest, config_key, canonical_conditions_json(conditions) if conditions is not None
                         else None, candidate_id), proposal, strict=True,
                    ):
                        if value is not None and value != stored:
                            raise ValueError("Gate arguments conflict with the experiment proposal")
                    source_digest, config_key, cond_json, candidate_id = proposal
                else:
                    if not source_digest or not config_key:
                        raise ValueError("Gate requires an experiment ID or a source digest and config key")
                    digest = source_digest.removeprefix("sha256:").lower()
                    if not _HEX64_RE.fullmatch(digest) or digest == _ZERO_SHA256:
                        raise ValueError("invalid source_digest")
                    source_digest = "sha256:" + digest
                    cond_json = canonical_conditions_json(conditions)
                    exp_id = self._proposal_id(campaign_id, source_digest, config_key, cond_json, candidate_id)

                budget = self._fetch_budget(conn, campaign)
                prior = conn.execute(
                    """
                    SELECT exp_id, verdict FROM experiments
                    WHERE campaign_id = ? AND (
                        exp_id = ? OR (source_digest = ? AND config_key = ? AND conditions_json = ?
                        AND (verdict != 'inconclusive' OR outcome = 'speedup_within_noise'))
                    )
                    ORDER BY created_at_utc DESC, exp_id DESC LIMIT 1
                    """,
                    (campaign_id, exp_id, source_digest, config_key, cond_json),
                ).fetchone()
                if prior is not None:
                    return PreSubmitGateDecision(
                        "duplicate", f"Experiment fingerprint already recorded by {prior[0]}",
                        prior[0], prior[1], budget, exp_id,
                    )
                open_reservation = conn.execute(
                    """
                    SELECT r.exp_id, r.slots, r.duration_seconds, r.card_seconds
                    FROM reservations r JOIN proposals p USING (campaign_id, exp_id)
                    WHERE r.campaign_id = ? AND r.reconciled = 0
                      AND p.source_digest = ? AND p.config_key = ? AND p.conditions_json = ?
                    ORDER BY r.exp_id LIMIT 1
                    """,
                    (campaign_id, source_digest, config_key, cond_json),
                ).fetchone()
                if open_reservation is not None:
                    reserved_exp, reserved_slots, reserved_duration, reserved_cost = open_reservation
                    return PreSubmitGateDecision(
                        "duplicate", f"Run already reserved by {reserved_exp}", prior_exp_id=reserved_exp,
                        budget=budget, exp_id=exp_id, slots=reserved_slots, duration_seconds=reserved_duration,
                        reserved_card_seconds=reserved_cost,
                    )

                screen = self._candidate(conn, campaign_id, candidate_id, source_digest, config_key)
                if screen is None and candidate_id is None:
                    screen = conn.execute(
                        """
                        SELECT source_digest, config_key, screen_state, reject_reason, infra_error_reason
                        FROM screen_candidates
                        WHERE campaign_id = ? AND config_key = ? AND source_digest = ? AND screen_state = 'screened_out'
                        ORDER BY candidate_id LIMIT 1
                        """,
                        (campaign_id, config_key, source_digest),
                    ).fetchone()
                if screen is not None and screen[2] == "screened_out" and not force_override_screened_out:
                    return PreSubmitGateDecision("screened_out", screen[3] or "hbm_oom", budget=budget, exp_id=exp_id)

                denial = None
                if budget.max_runs is not None and budget.spent_runs + budget.outstanding_runs + 1 > budget.max_runs:
                    denial = "Campaign run budget exhausted"
                elif budget.max_card_seconds is not None:
                    if requested is None:
                        denial = "Capped campaign requires known card-seconds"
                    elif budget.unknown_cost_runs or budget.unknown_reserved_runs:
                        denial = "Capped campaign has unresolved card-seconds"
                    elif budget.spent_card_seconds + budget.outstanding_card_seconds + requested > budget.max_card_seconds:
                        denial = "Campaign card-seconds budget exhausted"
                if denial:
                    return PreSubmitGateDecision("budget_exhausted", denial, budget=budget, exp_id=exp_id)

                conn.execute(
                    "INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?, '{}', NULL) ON CONFLICT DO NOTHING",
                    (campaign_id, exp_id, source_digest, config_key, cond_json, candidate_id),
                )
                conn.execute(
                    "INSERT INTO reservations (campaign_id, exp_id, slots, duration_seconds, card_seconds, screen_override) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (campaign_id, exp_id, slots, duration_seconds, requested, force_override_screened_out),
                )
                reason = "Run reserved"
                if screen is not None and screen[2] == "pending":
                    reason += f" with screening pending ({screen[4]})"
                return PreSubmitGateDecision(
                    "submit", reason, budget=self._fetch_budget(conn, campaign), exp_id=exp_id,
                    slots=slots, duration_seconds=duration_seconds, reserved_card_seconds=requested,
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
        compile_ok: bool | None = None,
        oracle_passed: bool | None = None,
        generalization_ok: bool | None = None,
        ablation_retained: bool | None = None,
        require_ablation: bool = False,
        guard_workloads: Any = None,
        max_guard_regression_pct: float = 0.0,
        workspace_delta_bytes: int | None = None,
        max_workspace_delta_bytes: int | None = None,
        require_paired_order: bool = True,
        min_paired_rounds: int = 1,
        require_loaded_so: bool = False,
        require_device_elf: bool = False,
        candidate_id: str | None = None,
        card_seconds: float | None = None,
        supersedes_exp_id: str | None = None,
        new_observation: bool = False,
        divergent_layer_identified: bool = False,
        target_knobs: Sequence[tuple[str, str]] | Mapping[str, Any] | None = None,
        sim_headroom_ratio: float | None = None,
        workload_id: str | None = None,
        build_purpose: PersistedBuildPurposeTag | None = None,
        experiment_class: ExperimentClass = "standard",
        evidence: Sequence[EvidenceIntent] = (),
        deadline: Deadline | None = None,
    ) -> RecordCommitReceipt:
        """Validate native and device evidence and the A/B gates before committing atomically."""
        from mindie_agent.contracts.kernel import DEVICE_EVIDENCE_KINDS

        resolved_purpose: PersistedBuildPurposeTag = "unknown" if build_purpose is None else build_purpose
        if resolved_purpose not in VALID_PERSISTED_BUILD_PURPOSE_TAGS:
            raise ValueError(f"Unknown build_purpose: {build_purpose!r}")
        if experiment_class not in EXPERIMENT_CLASSES:
            raise ValueError(f"Unknown experiment_class: {experiment_class!r}")

        eid = validate_artifact_id(exp_id)
        campaign_id = validate_artifact_id(campaign_id)
        for ref_id in (*parent_exp_ids, baseline_exp_id, supersedes_exp_id):
            if ref_id is not None and validate_artifact_id(ref_id) == eid:
                raise ValueError("Experiment cannot refer to itself")
        parent_tuple = tuple(sorted(set(parent_exp_ids)))
        trials_tuple = canonical_trials(trials)
        cond_json = canonical_conditions_json(conditions)
        norm_fp = replace(
            fingerprint, source_digest="sha256:" + fingerprint.source_digest.removeprefix("sha256:").lower(),
            git_head=fingerprint.git_head.lower(),
            loaded_so_sha256=tuple(sorted(
                (LoadedNativeLib(lib.path, lib.sha256.removeprefix("sha256:").lower())
                 for lib in fingerprint.loaded_so_sha256), key=lambda lib: lib.path,
            )),
            target_knobs=normalize_conditions_tuple(target_knobs if target_knobs is not None else fingerprint.target_knobs),
        )
        computed_card_s = card_seconds
        if computed_card_s is None and trials_tuple:
            costs = [t.card_seconds for t in trials_tuple if t.card_seconds is not None]
            if len(costs) == len(trials_tuple):
                computed_card_s = sum(costs)
        if computed_card_s is not None and (
            type(computed_card_s) not in (int, float) or computed_card_s < 0 or not math.isfinite(computed_card_s)
        ):
            raise ValueError("card_seconds must be finite and nonnegative")
        with self._connect(create=False, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            # The CLI can arrive through a run manifest and the Python API can
            # supply byte snapshots. Freeze either route as experiment evidence.
            manifest_path = resolve_run_manifest_path(eid, campaign_id=campaign_id, data_home=self.data_home)
            # An obstructing directory cannot contain a prior manifest. The existing
            # post-commit materializer reports the obstruction and supports repair.
            manifest = None if manifest_path.is_dir() else get_run_manifest(
                eid, campaign_id=campaign_id, data_home=self.data_home,
            )
            if manifest is not None:
                supplied = {_device_ref_key(item.ref) for item in evidence if item.ref.kind in DEVICE_EVIDENCE_KINDS}
                evidence = (*evidence, *(EvidenceIntent(ref) for ref in manifest.refs
                                         if ref.kind in DEVICE_EVIDENCE_KINDS and _device_ref_key(ref) not in supplied))
            devices = tuple(item.ref for item in evidence if item.ref.kind in DEVICE_EVIDENCE_KINDS)
            device_required = require_device_elf or bool(devices)
            has_executable_artifacts = bool(
                norm_fp.loaded_so_sha256
                or norm_fp.specialized_source_set is not None
                or require_loaded_so
                or device_required
                or any(item.ref.kind in {"loaded_so", "worker_load_receipt"} for item in evidence)
            )
            if experiment_class == "config_only" and has_executable_artifacts:
                raise ValueError(
                    "config_only experiment_class forbids executable artifacts "
                    "(loaded_so, device_elf, worker_load_receipt, specialized_source_set); "
                    "record executable artifacts with explicit build_purpose='release'"
                )
            digest_payload: tuple[object, ...] = (
                hypothesis, asdict(norm_fp), [asdict(t) for t in trials_tuple], run_status, tuple(run_ids),
                cond_json, parent_tuple, is_stacked_patch, estimated_by_product, claimed_speedup_ratio,
                baseline_exp_id, baseline_source_digest, joint_measurement_digest, compile_ok, oracle_passed,
                generalization_ok, ablation_retained, require_ablation, guard_workloads, max_guard_regression_pct,
                workspace_delta_bytes, max_workspace_delta_bytes, require_paired_order, min_paired_rounds,
                require_loaded_so, candidate_id, computed_card_s, supersedes_exp_id, new_observation,
                divergent_layer_identified, sim_headroom_ratio, workload_id,
                [(item.ref.kind, item.ref.schema, item.ref.path, item.ref.sha256, item.ref.run_id) for item in evidence],
                resolved_purpose,
                experiment_class,
            )
            request_digest = _record_digest(digest_payload)
            with transaction(conn):
                campaign = self._fetch_campaign(conn, campaign_id)
                for item in evidence:
                    if item.ref.exp_id is not None and item.ref.exp_id != eid:
                        raise ValueError("Evidence refers to a different experiment")
                    if item.content is not None and (
                        Path(item.ref.path) != self.evidence_path(item.ref.sha256)
                        or hashlib.sha256(item.content).hexdigest() != item.ref.sha256
                    ):
                        raise ValueError("Retained evidence does not match its content address")
                existing = conn.execute(
                    "SELECT request_digest FROM experiments WHERE campaign_id = ? AND exp_id = ?",
                    (campaign_id, eid),
                ).fetchone()
                if device_required:
                    checked_device = self._check_evidence(devices, evidence)
                    device = self._verify_device(checked_device, norm_fp, tuple(run_ids), trials_tuple)
                    if not device.verified:
                        raise ValueError("Direct-ELF attribution failed: " + ", ".join(device.problems[:5]))
                if existing is not None:
                    if existing[0] != request_digest:
                        raise ValueError(f"Experiment {eid!r} already exists with different content")
                else:
                    proposal = conn.execute(
                        """
                        SELECT source_digest, config_key, conditions_json, candidate_id, proposal_json
                        FROM proposals WHERE campaign_id = ? AND exp_id = ?
                        """,
                        (campaign_id, eid),
                    ).fetchone()
                    if proposal is not None:
                        if candidate_id is None:
                            candidate_id = proposal[3]
                        if (norm_fp.source_digest, norm_fp.config_key, cond_json, candidate_id) != proposal[:4]:
                            raise ValueError("Record does not match the experiment proposal")
                        saved = json.loads(proposal[4])
                        if saved:
                            norm_fp = replace(norm_fp, target_knobs=normalize_conditions_tuple(saved["target_knobs"]))
                            sim_headroom_ratio = saved["sim_headroom_ratio"]
                    screen = self._candidate(conn, campaign_id, candidate_id, norm_fp.source_digest, norm_fp.config_key)
                    if sim_headroom_ratio is not None and (
                        type(sim_headroom_ratio) not in (int, float)
                        or not math.isfinite(sim_headroom_ratio) or sim_headroom_ratio <= 0
                    ):
                        raise ValueError("sim_headroom_ratio must be finite and positive")

                    related = {}
                    for related_id in sorted(set(parent_tuple) | {x for x in (baseline_exp_id, supersedes_exp_id) if x}):
                        related[related_id] = self._related_experiment(conn, campaign_id, related_id)
                    baseline_specialized_source_set: SpecializedSourceSet | None = None
                    if baseline_exp_id is not None:
                        baseline = related[baseline_exp_id][0]
                        if baseline_source_digest is not None and baseline != baseline_source_digest:
                            raise ValueError("Baseline source digest conflicts with campaign baseline experiment")
                        baseline_source_digest = baseline
                        base_detail_row = conn.execute(
                            "SELECT gate_detail_json FROM experiments WHERE campaign_id = ? AND exp_id = ?",
                            (campaign_id, baseline_exp_id),
                        ).fetchone()
                        if base_detail_row is not None and base_detail_row[0]:
                            base_detail = json.loads(base_detail_row[0])
                            if isinstance(base_detail, Mapping) and base_detail.get("specialized_source_set") is not None:
                                baseline_specialized_source_set = SpecializedSourceSet.from_mapping(
                                    base_detail["specialized_source_set"]
                                )
                    parent_digests = {related[parent][2] for parent in parent_tuple if related[parent][2]}
                    parent_arm_hashes = set()
                    parent_run_ids = set()
                    for parent in parent_tuple:
                        for digest, identity in conn.execute(
                            "SELECT evidence_sha256, identity_json FROM trial_measurements "
                            "WHERE campaign_id = ? AND exp_id = ?",
                            (campaign_id, parent),
                        ):
                            if digest:
                                parent_digests.add(digest)
                            fields = json.loads(identity)
                            for arm in ("baseline", "candidate"):
                                if source := fields[f"{arm}_evidence_sha256"]:
                                    parent_arm_hashes.add(source.removeprefix("sha256:").lower())
                                if run_id := fields[f"{arm}_run_id"]:
                                    parent_run_ids.add(run_id)

                    if require_loaded_so:
                        checked = self._check_evidence(tuple(item.ref for item in evidence), evidence)
                        if not self._has_worker_load(checked, norm_fp, tuple(run_ids), trials_tuple):
                            raise ValueError("A verified worker load receipt with matching ELF bytes is required")

                    gate = evaluate_ab_gate(
                        trials_tuple, direction=campaign.direction, min_speedup_ratio=campaign.min_speedup_ratio,
                        noise_margin=campaign.noise_margin, run_status=run_status, compile_ok=compile_ok,
                        oracle_passed=oracle_passed, generalization_ok=generalization_ok,
                        source_digest=norm_fp.source_digest, baseline_source_digest=baseline_source_digest,
                        candidate_id=candidate_id or eid, config_key=norm_fp.config_key,
                        workload_id=workload_id, metric_name=campaign.metric_name, unit=campaign.unit,
                        ablation_retained=ablation_retained, require_ablation=require_ablation,
                        guard_workloads=guard_workloads, max_guard_regression_pct=max_guard_regression_pct,
                        workspace_delta_bytes=workspace_delta_bytes, max_workspace_delta_bytes=max_workspace_delta_bytes,
                        parent_exp_ids=parent_tuple, is_stacked_patch=is_stacked_patch,
                        claimed_speedup_ratio=claimed_speedup_ratio, joint_measurement_digest=joint_measurement_digest,
                        parent_measurement_digests=frozenset(parent_digests), estimated_by_product=estimated_by_product,
                        parent_arm_hashes=frozenset(parent_arm_hashes), parent_run_ids=frozenset(parent_run_ids),
                        require_paired_order=require_paired_order, min_paired_rounds=min_paired_rounds,
                        build_purpose=resolved_purpose, experiment_class=experiment_class,
                        specialized_source_set=norm_fp.specialized_source_set,
                        baseline_specialized_source_set=baseline_specialized_source_set,
                    )
                    if supersedes_exp_id is not None:
                        prior_verdict = related[supersedes_exp_id][1]
                        if prior_verdict != "inconclusive" and gate.verdict == "inconclusive":
                            raise ValueError("An inconclusive observation cannot supersede a settled experiment")
                        if conn.execute(
                            "SELECT 1 FROM experiments WHERE campaign_id = ? AND supersedes_exp_id = ?",
                            (campaign_id, supersedes_exp_id),
                        ).fetchone():
                            raise ValueError(f"Experiment {supersedes_exp_id!r} already has a successor")
                        if conn.execute(
                            "SELECT 1 FROM selections WHERE campaign_id = ? AND exp_id = ?",
                            (campaign_id, supersedes_exp_id),
                        ).fetchone():
                            raise ValueError("Cannot supersede the current campaign selection")
                    joint_digest = joint_measurement_digest
                    if joint_digest is None and gate.verdict in ("supported", "subtarget_valid"):
                        joint_digest = _derive_single_measurement_digest(norm_fp.source_digest, trials_tuple)

                    reservation = conn.execute(
                        "SELECT card_seconds, screen_override FROM reservations "
                        "WHERE campaign_id = ? AND exp_id = ? AND reconciled = 0",
                        (campaign_id, eid),
                    ).fetchone()
                    admission = "out_of_band"
                    if reservation is not None:
                        admission = "reserved"
                        if computed_card_s is None:
                            admission = "unknown_cost"
                        elif reservation[0] is not None and computed_card_s > reservation[0]:
                            admission = "overrun"
                    measured = run_status == "completed" and gate.paired_rounds > 0
                    state = screen[2] if screen is not None else "pending"
                    # A proved OOM requires explicit admission before a matching run can replace it.
                    advanced = measured and (state in ("pending", "queued") or (
                        state == "screened_out" and reservation is not None and reservation[1]
                    ))
                    if advanced:
                        state = "measured"
                    now = _utc_now_iso()
                    detail = asdict(gate)
                    for column in (
                        "verdict", "outcome", "gate_reached", "speedup_ratio", "ci_lower_ratio",
                        "baseline_median", "candidate_median",
                    ):
                        detail.pop(column)
                    detail.update(untracked_files=norm_fp.untracked_files, submodules=norm_fp.submodules)
                    if norm_fp.specialized_source_set is not None:
                        detail["specialized_source_set"] = norm_fp.specialized_source_set.to_dict()
                    detail["build_purpose"] = resolved_purpose
                    if experiment_class != "standard":
                        detail["experiment_class"] = experiment_class
                    detail["original_gate_inputs"] = {
                        "compile_ok": compile_ok,
                        "oracle_passed": oracle_passed,
                        "generalization_ok": generalization_ok,
                        "ablation_retained": ablation_retained,
                        "require_ablation": require_ablation,
                        "guard_workloads": guard_workloads,
                        "max_guard_regression_pct": max_guard_regression_pct,
                        "workspace_delta_bytes": workspace_delta_bytes,
                        "max_workspace_delta_bytes": max_workspace_delta_bytes,
                        "parent_exp_ids": list(parent_tuple),
                        "is_stacked_patch": is_stacked_patch,
                        "claimed_speedup_ratio": claimed_speedup_ratio,
                        "joint_measurement_digest": joint_measurement_digest,
                        "parent_measurement_digests": sorted(parent_digests),
                        "estimated_by_product": estimated_by_product,
                        "parent_arm_hashes": sorted(parent_arm_hashes),
                        "parent_run_ids": sorted(parent_run_ids),
                        "require_paired_order": require_paired_order,
                        "min_paired_rounds": min_paired_rounds,
                        "workload_id": workload_id,
                        "build_purpose": resolved_purpose,
                        "experiment_class": experiment_class,
                    }
                    if device_required:
                        detail["device_evidence_sha256"] = _device_evidence_digest(devices)
                    conn.execute(
                        """
                        INSERT INTO experiments (
                            campaign_id, exp_id, supersedes_exp_id, hypothesis, source_digest,
                            git_head, git_dirty, config_key, conditions_json, redacted_env_json,
                            baseline_exp_id, baseline_source_digest, joint_measurement_digest, run_status,
                            run_ids_json, verdict, outcome, gate_reached, speedup_ratio, ci_lower_ratio,
                            baseline_median, candidate_median, card_seconds, new_observation,
                            divergent_layer_found, gate_detail_json, created_at_utc, target_knobs_json,
                            sim_headroom_ratio, request_digest, screen_state, admission, require_loaded_so, candidate_id
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            campaign_id, eid, supersedes_exp_id, hypothesis, norm_fp.source_digest,
                            norm_fp.git_head, norm_fp.dirty, norm_fp.config_key, cond_json,
                            json.dumps(dict(norm_fp.redacted_env)), baseline_exp_id, baseline_source_digest,
                            joint_digest, run_status, json.dumps(tuple(run_ids)), gate.verdict, gate.outcome,
                            gate.gate_reached, gate.speedup_ratio, gate.ci_lower_ratio, gate.baseline_median,
                            gate.candidate_median, computed_card_s, new_observation, divergent_layer_identified,
                            json.dumps(detail), now, canonical_conditions_json(norm_fp.target_knobs),
                            sim_headroom_ratio, request_digest, state, admission, require_loaded_so, candidate_id,
                        ),
                    )
                    conn.executemany("INSERT INTO experiment_parents VALUES (?, ?, ?)", (
                        (campaign_id, eid, parent) for parent in parent_tuple
                    ))
                    conn.executemany("INSERT INTO loaded_native_libs VALUES (?, ?, ?, ?)", (
                        (campaign_id, eid, lib.path, lib.sha256) for lib in norm_fp.loaded_so_sha256
                    ))
                    for trial in trials_tuple:
                        fields = asdict(trial)
                        conn.execute(
                            "INSERT INTO trial_measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                campaign_id, eid, *(fields.pop(key) for key in (
                                    "round_index", "order", "baseline_metric", "candidate_metric", "baseline_status",
                                    "candidate_status", "evidence_sha256", "thermal_throttled", "card_seconds",
                                )), json.dumps(fields),
                            ),
                        )
                    if candidate_id is not None and advanced:
                        conn.execute(
                            "UPDATE screen_candidates SET screen_state = 'measured', linked_exp_id = ?, updated_at_utc = ? "
                            "WHERE campaign_id = ? AND candidate_id = ?",
                            (eid, now, campaign_id, candidate_id),
                        )
                    if reservation is not None:
                        conn.execute(
                            "UPDATE reservations SET reconciled = 1 WHERE campaign_id = ? AND exp_id = ?",
                            (campaign_id, eid),
                        )
                    conn.executemany("INSERT INTO evidence_intents VALUES (?, ?, ?, ?, ?)", (
                        (
                            campaign_id, eid, index,
                            json.dumps(asdict(replace(item.ref, created_at=item.ref.created_at or now))), item.content,
                        )
                        for index, item in enumerate(evidence)
                    ))
                record = self._get_record(conn, campaign, eid)
                intents = self._evidence_intents(conn, campaign_id, eid)

        warnings = []
        try:
            self._materialize_evidence(record, intents)
        except TimeoutError:
            raise
        except (OSError, LockContentionError, StateCorruptError) as exc:
            warnings.append(f"Run manifest write failed: {exc}")
        prog_path, _, warning = self._best_effort_write_progress(campaign_id)
        if warning:
            warnings.append(warning)
        return RecordCommitReceipt(record, str(prog_path), bool(warnings), "\n".join(warnings) or None)

    @staticmethod
    def _related_experiment(conn, campaign_id, exp_id):
        row = conn.execute(
            "SELECT source_digest, verdict, joint_measurement_digest FROM experiments WHERE campaign_id = ? AND exp_id = ?",
            (campaign_id, exp_id),
        ).fetchone()
        if row is None:
            raise ExperimentNotFoundError(exp_id, campaign_id)
        return row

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
            with transaction(conn, mode="DEFERRED"):
                campaign = self._fetch_campaign(conn, campaign_id)
                return self._load_experiments_with_conn(conn, campaign)

    @staticmethod
    def _load_experiments_with_conn(
        conn: sqlite3.Connection, campaign: CampaignConfig, exp_id: str | None = None,
    ) -> tuple[ExperimentRecord, ...]:
        params = (campaign.campaign_id, exp_id, exp_id)
        experiment_filter = "campaign_id = ? AND (? IS NULL OR exp_id = ?)"
        parents: dict[str, list[str]] = {}
        for eid, parent in conn.execute(
            f"SELECT exp_id, parent_exp_id FROM experiment_parents WHERE {experiment_filter} ORDER BY parent_exp_id",
            params,
        ):
            parents.setdefault(eid, []).append(parent)
        libs: dict[str, list[LoadedNativeLib]] = {}
        for eid, path, digest in conn.execute(
            f"SELECT exp_id, lib_path, sha256 FROM loaded_native_libs WHERE {experiment_filter} ORDER BY lib_path",
            params,
        ):
            libs.setdefault(eid, []).append(LoadedNativeLib(path, digest))
        trials: dict[str, list[TrialMeasurement]] = {}
        for eid, rnd, order, base, cand, bs, cs, digest, throttled, cost, identity in conn.execute(
            f"""
            SELECT exp_id, round_index, pair_order, baseline_metric, candidate_metric, baseline_status,
                   candidate_status, evidence_sha256, thermal_throttled, card_seconds, identity_json
            FROM trial_measurements WHERE {experiment_filter} ORDER BY round_index
            """,
            params,
        ):
            trials.setdefault(eid, []).append(TrialMeasurement(
                rnd, order, base, cand, bs, cs, digest, bool(throttled), cost, **json.loads(identity),
            ))
        records = []
        for (
            eid, hypothesis, source, head, dirty, config, conditions, env, baseline_id, baseline_digest,
            joint, status, run_ids, cost, supersedes, new_observation, divergent, detail_json, created,
            target_knobs, headroom, screen_state, admission, verdict, outcome, gate_reached,
            speedup, ci_lower, baseline_median, candidate_median,
        ) in conn.execute(
            f"""
            SELECT exp_id, hypothesis, source_digest, git_head, git_dirty, config_key, conditions_json,
                   redacted_env_json, baseline_exp_id, baseline_source_digest, joint_measurement_digest,
                   run_status, run_ids_json, card_seconds, supersedes_exp_id, new_observation,
                   divergent_layer_found, gate_detail_json, created_at_utc, target_knobs_json,
                   sim_headroom_ratio, screen_state, admission, verdict, outcome, gate_reached,
                   speedup_ratio, ci_lower_ratio, baseline_median, candidate_median
            FROM experiments WHERE {experiment_filter} ORDER BY created_at_utc, exp_id
            """,
            params,
        ):
            detail = json.loads(detail_json)
            if not isinstance(detail, dict) or any(
                type(detail.get(key)) is not bool for key in ("compile_ok", "oracle_passed")
            ):
                raise MindieCoreError(
                    f"Experiment {eid!r} has incomplete persisted compile or oracle evidence",
                    error_code="EXP_LEDGER_GATE_EVIDENCE_INCOMPLETE",
                    exit_code=ExitCode.RUNTIME_ERROR, reportable=False,
                )
            knobs = normalize_conditions_tuple(json.loads(target_knobs))
            raw_sss = detail.pop("specialized_source_set", None)
            loaded_sss = SpecializedSourceSet.from_mapping(raw_sss) if raw_sss is not None else None
            detail.pop("original_gate_inputs", None)
            has_purpose_key = "build_purpose" in detail
            raw_purpose_val = detail.pop("build_purpose", None)
            resolved_purpose: PersistedBuildPurposeTag
            if (
                not has_purpose_key
                or raw_purpose_val is None
                or (isinstance(raw_purpose_val, str) and not raw_purpose_val.strip())
                or raw_purpose_val == "unknown"
            ):
                resolved_purpose = "unknown"
            elif raw_purpose_val == "release":
                resolved_purpose = "release"
            elif raw_purpose_val == "debug_trace":
                resolved_purpose = "debug_trace"
            elif raw_purpose_val == "pipe_drop":
                resolved_purpose = "pipe_drop"
            elif raw_purpose_val == "sanitizer":
                resolved_purpose = "sanitizer"
            elif raw_purpose_val == "cycle_trace":
                resolved_purpose = "cycle_trace"
            else:
                raise ValueError(f"Unsupported persisted build_purpose: {raw_purpose_val!r}")
            raw_class = detail.pop("experiment_class", "standard")
            if raw_class not in EXPERIMENT_CLASSES:
                raise ValueError(f"Unsupported persisted experiment_class: {raw_class!r}")
            fp = ExperimentFingerprint(
                source, head, bool(dirty), config, tuple(libs.get(eid, ())),
                tuple(sorted(json.loads(env).items())), detail.pop("untracked_files"), detail.pop("submodules"), knobs,
                specialized_source_set=loaded_sss,
            )
            # Custody is rechecked by _verify_record and is not an A/B metric.
            detail.pop("device_evidence_sha256", None)
            detail["problems"] = tuple(detail["problems"])
            rows = canonical_trials(trials.get(eid, ()))
            if (resolved_purpose in NON_PROMOTABLE_PURPOSES or raw_class == "pipe_drop_diagnostic") and verdict in (
                "supported",
                "subtarget_valid",
            ):
                verdict, outcome, gate_reached = "inconclusive", "diagnostic_only_not_promotable", 2
                detail.update(measurement_passed=False, joint_measurement_verified=False, distill_ready=False)
                detail["problems"] += (f"diagnostic_purpose_not_promotable:{resolved_purpose}",)
            elif resolved_purpose == "unknown" and raw_class != "config_only" and verdict in (
                "supported",
                "subtarget_valid",
            ):
                verdict, outcome, gate_reached = "inconclusive", "missing_build_purpose_not_promotable", 2
                detail.update(measurement_passed=False, joint_measurement_verified=False, distill_ready=False)
                detail["problems"] += ("missing_build_purpose_not_promotable",)
            elif (
                raw_class == "config_only"
                and (bool(libs.get(eid)) or loaded_sss is not None)
                and verdict in ("supported", "subtarget_valid")
            ):
                verdict, outcome, gate_reached = "inconclusive", "config_only_with_executable_artifacts_rejected", 2
                detail.update(measurement_passed=False, joint_measurement_verified=False, distill_ready=False)
                detail["problems"] += ("config_only_with_executable_artifacts_rejected",)
            # Reapply the same coverage rule as the live gate to stored winners.
            if verdict in ("supported", "subtarget_valid") and detail["paired_rounds"] != required_pair_count(rows):
                verdict, outcome, gate_reached = "inconclusive", "measurement_invalid", 2
                detail.update(measurement_passed=False, joint_measurement_verified=False, distill_ready=False)
                detail["problems"] += ("invalid_paired_measurements_excluded",)
            # Apply the current Gate 4 rule to verdicts recorded before the strict bound.
            if verdict in ("supported", "subtarget_valid") and ci_lower is not None and ci_lower <= 1.0:
                verdict, outcome = "inconclusive", "speedup_within_noise"
                detail["distill_ready"] = False
                detail["problems"] += (CI_LOWER_NOT_ABOVE_UNITY,)
            for key in ("pair_ratios", "block_ratios", "order_effects"):
                detail[key] = tuple(tuple(value) for value in detail[key])
            records.append(ExperimentRecord(
                campaign_id=campaign.campaign_id, exp_id=eid, hypothesis=hypothesis, fingerprint=fp,
                direction=campaign.direction, run_status=status, run_ids=tuple(json.loads(run_ids)),
                conditions=normalize_conditions_tuple(json.loads(conditions)),
                trials=rows,
                gate_verdict=AbGateVerdict(
                    verdict=verdict, outcome=outcome, gate_reached=gate_reached,
                    speedup_ratio=speedup, ci_lower_ratio=ci_lower,
                    baseline_median=baseline_median, candidate_median=candidate_median, **detail,
                ),
                parent_exp_ids=tuple(parents.get(eid, ())), baseline_exp_id=baseline_id,
                baseline_source_digest=baseline_digest, joint_measurement_digest=joint, screen_state=screen_state,
                card_seconds=cost, supersedes_exp_id=supersedes, new_observation=bool(new_observation),
                divergent_layer_identified=bool(divergent), created_at_utc=created, target_knobs=knobs,
                sim_headroom_ratio=headroom, admission=admission,
                experiment_class=raw_class, build_purpose=resolved_purpose,
            ))
        return tuple(records)

    def _get_original_gate_inputs(
        self, conn: sqlite3.Connection, campaign_id: str, exp_id: str
    ) -> dict[str, Any]:
        row = conn.execute(
            "SELECT gate_detail_json FROM experiments WHERE campaign_id = ? AND exp_id = ?",
            (campaign_id, exp_id),
        ).fetchone()
        if row is None:
            raise ExperimentNotFoundError(exp_id, campaign_id)
        detail = json.loads(str(row[0]))
        if isinstance(detail, Mapping) and isinstance(detail.get("original_gate_inputs"), Mapping):
            return dict(detail["original_gate_inputs"])
        return {}

    def _get_record(self, conn: sqlite3.Connection, campaign: CampaignConfig, exp_id: str) -> ExperimentRecord:
        records = self._load_experiments_with_conn(conn, campaign, exp_id)
        if not records:
            raise ExperimentNotFoundError(exp_id, campaign.campaign_id)
        return records[0]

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
                infra_refutations = {
                    exp_id for exp_id, content in conn.execute(
                        """
                        SELECT intents.exp_id, intents.content
                        FROM evidence_intents AS intents JOIN experiments USING (campaign_id, exp_id)
                        WHERE intents.campaign_id = ? AND experiments.verdict = 'refuted'
                          AND json_extract(intents.ref_json, '$.kind') = 'exp_evidence'
                          AND intents.content IS NOT NULL
                        """, (campaign_id,),
                    )
                    if classify_record_run_status(json.loads(content), "completed") == "infra_failed"
                }
                selected = conn.execute(
                    "SELECT exp_id FROM selections WHERE campaign_id = ?", (campaign_id,),
                ).fetchone()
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
        selected_exp_id = None
        best_supported: ExperimentRecord | None = None
        for rec in active_records:
            if rec.gate_verdict.verdict != "supported" or rec.gate_verdict.speedup_ratio is None:
                continue
            if selected is not None and rec.exp_id == selected[0]:
                selected_exp_id = rec.exp_id
            if best_supported is None or (
                best_supported.gate_verdict.speedup_ratio is not None
                and rec.gate_verdict.speedup_ratio > best_supported.gate_verdict.speedup_ratio
            ):
                best_supported = rec

        stagnation = assess_stagnation(
            [replace(record, run_status="infra_failed") if record.exp_id in infra_refutations else record
             for record in active_records],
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
                selected_exp_id=selected_exp_id,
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

        if existing_text is None:
            try:
                existing_text = read_text_utf8(self.campaign_progress_path(campaign_id))
            except FileNotFoundError:
                existing_text = ""
        if existing_text.startswith("# Experiment Progress — ") and (
            existing_text.splitlines()[0] != f"# Experiment Progress — `{campaign_id}`"
        ):
            raise ValueError("Progress projection belongs to a different campaign")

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
            f"card_seconds `{budget.spent_card_seconds:.1f}s/{card_cap}`, "
            f"outstanding runs={budget.outstanding_runs}, unknown recorded costs={budget.unknown_cost_runs}",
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
        source = self.campaign_progress_path(campaign_id)
        target = Path(output_path) if output_path is not None else source
        with FileLock(target.with_suffix(target.suffix + ".lock"), deadline=deadline):
            try:
                existing = read_text_utf8(source)
            except FileNotFoundError:
                existing = ""
            if not existing and target != source:
                try:
                    existing = read_text_utf8(target)
                except FileNotFoundError:
                    existing = ""
            rendered = self.render_progress_markdown(
                campaign_id, existing_text=existing, consecutive_limit=consecutive_limit, deadline=deadline,
            )
            atomic_write_text(target, rendered)
        return target

    def _best_effort_write_progress(self, campaign_id: str) -> tuple[Path, bool, str | None]:
        """Return a receipt warning if a committed record could not be projected."""
        try:
            return self.write_progress_markdown(campaign_id), False, None
        except TimeoutError:
            raise
        except (OSError, LockContentionError, ValueError) as exc:
            return self.campaign_progress_path(campaign_id), True, f"PROGRESS.md write failed: {exc}"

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
            obj = asdict(rec)
            obj["schema_version"] = EXP_RECORD_SCHEMA
            for key in ("conditions", "target_knobs"):
                obj[key] = dict(obj[key])
            for key in ("redacted_env", "target_knobs"):
                obj["fingerprint"][key] = dict(obj["fingerprint"][key])
            lines.append(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        content = ("\n".join(lines) + "\n") if lines else ""
        if output_path is not None and str(output_path) != "-":
            atomic_write_text(Path(output_path), content)
        return content

    @staticmethod
    def _evidence_intents(conn: sqlite3.Connection, campaign_id: str, exp_id: str) -> tuple[EvidenceIntent, ...]:
        return tuple(EvidenceIntent(RunArtifactRef(**json.loads(ref)), content) for ref, content in conn.execute(
            "SELECT ref_json, content FROM evidence_intents WHERE campaign_id = ? AND exp_id = ? ORDER BY ordinal",
            (campaign_id, exp_id),
        ))

    def _materialize_evidence(self, record: ExperimentRecord, intents: tuple[EvidenceIntent, ...]) -> None:
        for item in intents:
            if item.content is not None:
                atomic_write_bytes(Path(item.ref.path), item.content, mode=0o600)
            register_run_artifact(
                record.exp_id, item.ref, campaign_id=record.campaign_id,
                active_run_id=item.ref.run_id, data_home=self.data_home,
            )
        write_active_campaign(
            exp_id=record.exp_id, campaign_id=record.campaign_id,
            active_run_id=record.run_ids[-1] if record.run_ids else None, data_home=self.data_home,
        )

    @staticmethod
    def _check_evidence(
        refs: Sequence[RunArtifactRef], intents: Sequence[EvidenceIntent] = (),
    ) -> tuple[VerifiedRunArtifact, ...]:
        snapshots = {item.ref: item.content for item in intents if item.content is not None}
        artifacts = []
        for ref in refs:
            if ref in snapshots:
                content = snapshots[ref]
                if hashlib.sha256(content).hexdigest() != ref.sha256:
                    raise ValueError(f"sha256_mismatch:{ref.kind}")
                artifacts.append(VerifiedRunArtifact(ref, content))
            else:
                limit = 256 * 1024 * 1024 if ref.kind in {"loaded_so", "device_elf", "device_trace"} else 16 * 1024 * 1024
                artifacts.append(read_verified_run_artifact(ref, max_bytes=limit))
        return tuple(artifacts)

    @staticmethod
    def _verify_device(
        artifacts: Sequence[VerifiedRunArtifact], fingerprint: ExperimentFingerprint,
        run_ids: tuple[str, ...], trials: tuple[TrialMeasurement, ...],
    ) -> DeviceVerification:
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("duplicate device run identity")
        candidate_runs = frozenset(t.candidate_run_id for t in trials if t.candidate_run_id)
        baseline_runs = frozenset(t.baseline_run_id for t in trials if t.baseline_run_id)
        if trials and (len(candidate_runs) != len(trials) or candidate_runs & baseline_runs
                       or not candidate_runs.issubset(run_ids)
                       or set(run_ids) - candidate_runs - baseline_runs):
            raise ValueError("incomplete candidate run identities for device verification")
        expected = candidate_runs if candidate_runs else frozenset(run_ids)
        try:
            verify = _DEVICE_VERIFIER.get()
        except LookupError as exc:
            raise ValueError("bind_device_verifier(verify_device_runs) required for Direct-ELF evidence") from exc
        device = verify(artifacts, expected, fingerprint.source_digest.removeprefix("sha256:"))
        if trials and device.verified and device.physics_failures:
            raise ValueError("Direct-ELF physics gates failed: " + ", ".join(device.physics_failures))
        return device

    @staticmethod
    def _has_worker_load(
        artifacts: Sequence[VerifiedRunArtifact], fingerprint: ExperimentFingerprint,
        run_ids: tuple[str, ...], trials: tuple[TrialMeasurement, ...],
    ) -> bool:
        candidate_runs = {trial.candidate_run_id for trial in trials if trial.candidate_run_id}
        worker_runs = candidate_runs.intersection(run_ids) if candidate_runs else set(run_ids)
        elf_digests = {item.ref.sha256 for item in artifacts if item.ref.kind == "loaded_so" and _shared_elf(item.content)}
        declared = {(lib.path, lib.sha256) for lib in fingerprint.loaded_so_sha256}
        for item in artifacts:
            if item.ref.kind != "worker_load_receipt" or item.ref.schema != "mindie-worker-load-receipt/1":
                continue
            raw = json.loads(item.content)
            if not isinstance(raw, Mapping):
                raise ValueError("Worker load receipt must be a JSON object")
            pid = raw.get("worker_pid")
            digest = raw.get("elf_sha256")
            path = raw.get("loaded_path")
            if (
                raw.get("schema") == item.ref.schema and raw.get("run_id") == item.ref.run_id
                and item.ref.run_id in worker_runs and type(pid) is int and pid > 0
                and raw.get("loaded") is True and type(digest) is str and type(path) is str
                and (path, digest) in declared and digest in elf_digests
            ):
                return True
        return False

    @staticmethod
    def _measurement_matches(
        item: VerifiedRunArtifact, record: ExperimentRecord,
    ) -> bool:
        if item.ref.kind not in {"exp_evidence", "profiler_pr_ab", "pr_ab", "profiler_compare", "profiler_diff"}:
            return False
        raw = json.loads(item.content)
        if not isinstance(raw, Mapping):
            raise ValueError("Experiment evidence must be a JSON object")
        if item.ref.kind == "exp_evidence":
            if item.ref.schema != EXP_RECORD_SCHEMA:
                raise ValueError(f"Unsupported record evidence reference schema {item.ref.schema!r}.")
            validate_record_evidence_schema(raw)
            if "guard_workloads" in raw:
                regressed, _ = guard_regression(
                    raw["guard_workloads"], max_regression_pct=raw.get("max_guard_regression_pct", 0.0)
                )
                if regressed and record.gate_verdict.verdict in ("supported", "subtarget_valid"):
                    raise ValueError("Qualified experiment has a regressed guard workload")
            if raw.keys() & {"trials", "rounds", "pairs", "differences"}:
                return parse_pr_ab_trials(raw, schema=EXP_RECORD_SCHEMA) == record.trials
            if not (raw.keys() & {"baseline_metric", "candidate_metric"}):
                return False
        if item.ref.kind in {"profiler_pr_ab", "pr_ab"}:
            return parse_pr_ab_trials(raw) == record.trials
        return parse_compare_trials(raw) == record.trials

    def _verify_record(
        self, conn: sqlite3.Connection, record: ExperimentRecord, *,
        require_loaded_so: bool = False, require_device_elf: bool = False, data_home: Path | None = None,
    ) -> ExperimentVerification:
        from mindie_agent.contracts.kernel import DEVICE_EVIDENCE_KINDS

        cid, eid = record.campaign_id, record.exp_id
        required, device_digest = conn.execute(
            "SELECT require_loaded_so, json_extract(gate_detail_json, '$.device_evidence_sha256') "
            "FROM experiments WHERE campaign_id = ? AND exp_id = ?", (cid, eid),
        ).fetchone()
        intents = self._evidence_intents(conn, cid, eid)
        try:
            manifest = get_run_manifest(eid, campaign_id=cid, data_home=self.data_home)
            if data_home is not None and data_home.resolve() != self.data_home:
                raise ValueError("Verification data home conflicts with the ledger evidence namespace")
            refs = tuple(item.ref for item in intents)
            sealed = {_device_ref_key(ref) for ref in refs if ref.kind in DEVICE_EVIDENCE_KINDS}
            if device_digest is not None and _device_evidence_digest(refs) != device_digest:
                raise ValueError("device_elf_unverified:changed device evidence inventory")
            if manifest is not None:
                refs += tuple(ref for ref in manifest.refs
                              if ref.kind not in DEVICE_EVIDENCE_KINDS or _device_ref_key(ref) not in sealed)
            if any(ref.kind in DEVICE_EVIDENCE_KINDS and _device_ref_key(ref) not in sealed for ref in refs):
                raise ValueError("device_elf_unverified:unsealed device evidence")
            refs = tuple(dict.fromkeys(refs))
            artifacts = self._check_evidence(refs)
            # Validate every record evidence declaration, even with separate trial evidence.
            eligible = False
            for item in artifacts:
                if not eligible or item.ref.kind == "exp_evidence":
                    eligible |= self._measurement_matches(item, record)
            loaded = self._has_worker_load(artifacts, record.fingerprint, record.run_ids, record.trials)
        except TimeoutError:
            raise
        except (OSError, MindieCoreError, ValueError) as exc:
            return ExperimentVerification(record, (), (f"artifact_invalid:{exc}",), False)
        problems = []
        if not eligible:
            problems.append("no_verified_measurement_artifact")
        if (require_loaded_so or required) and not loaded:
            problems.append("worker_load_receipt_or_elf_unverified")
        device = None
        if require_device_elf or device_digest is not None or sealed:
            try:
                device = self._verify_device(artifacts, record.fingerprint, record.run_ids, record.trials)
            except ValueError as exc:
                problems.append(f"device_elf_unverified:{exc}")
            else:
                problems.extend(device.problems)
        return ExperimentVerification(record, artifacts, tuple(problems), loaded, device)

    def verify_experiment(
        self, campaign_id: str, exp_id: str, *, require_loaded_so: bool = False,
        require_device_elf: bool = False, data_home: Path | None = None, deadline: Deadline | None = None,
    ) -> ExperimentVerification:
        with self._connect(create=False, readonly=True, deadline=deadline) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn, mode="DEFERRED"):
                record = self._get_record(conn, self._fetch_campaign(conn, campaign_id), exp_id)
                return self._verify_record(conn, record, require_loaded_so=require_loaded_so,
                                           require_device_elf=require_device_elf, data_home=data_home)

    def compare_experiments(
        self, campaign_id: str, baseline_exp_id: str, candidate_exp_id: str,
    ) -> ExperimentComparison:
        with self._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn, mode="DEFERRED"):
                campaign = self._fetch_campaign(conn, campaign_id)
                baseline = self._get_record(conn, campaign, baseline_exp_id)
                candidate = self._get_record(conn, campaign, candidate_exp_id)
        if baseline.conditions != candidate.conditions:
            raise ValueError("Comparison requires matching experiment conditions")
        a, b = baseline.gate_verdict.speedup_ratio, candidate.gate_verdict.speedup_ratio
        delta = b / a if a is not None and b is not None and (
            baseline.baseline_source_digest == candidate.baseline_source_digest
            and {t.workload_id for t in baseline.trials} == {t.workload_id for t in candidate.trials}
        ) else None
        return ExperimentComparison(campaign_id, campaign.metric_name, campaign.direction, campaign.unit,
                                    baseline, candidate, delta)

    def select_experiment(
        self,
        campaign_id: str,
        exp_id: str | None = None,
        *,
        require_device_elf: bool = False,
        require_serving_acceptance: bool = False,
        promotion_scope: Literal["unit_op", "serving"] | None = None,
        expected_baseline_exp_id: str | None = None,
        expected_launch_command_sha256: str | None = None,
        expected_workload_digest: str | None = None,
        expected_overlay_sha256: str | None = None,
        expected_evidence_rev: int | None = None,
    ) -> CampaignSelection:
        """Promote a verified experiment (unit_op selection vs serving promotion), or roll back."""
        if promotion_scope not in (None, "unit_op", "serving"):
            raise ValueError(f"Unsupported promotion_scope: {promotion_scope!r}; expected 'unit_op' or 'serving'")
        if promotion_scope == "unit_op" and require_serving_acceptance:
            raise ValueError("promotion_scope='unit_op' conflicts with require_serving_acceptance=True")
        if expected_evidence_rev is not None and (
            type(expected_evidence_rev) is not int or expected_evidence_rev < 0
        ):
            raise ValueError("expected_evidence_rev must be a non-negative integer")

        def _norm_opt_sha(val: str | None, label: str) -> str | None:
            if val is None:
                return None
            if type(val) is not str:
                raise ValueError(f"{label} must be a 64-char hex SHA-256 string")
            cleaned = val.removeprefix("sha256:").lower()
            if not _HEX64_RE.fullmatch(cleaned) or cleaned == _ZERO_SHA256:
                raise ValueError(f"invalid or all-zero {label}: {val!r}")
            return cleaned

        norm_launch = _norm_opt_sha(expected_launch_command_sha256, "expected_launch_command_sha256")
        norm_workload = _norm_opt_sha(expected_workload_digest, "expected_workload_digest")
        norm_overlay = _norm_opt_sha(expected_overlay_sha256, "expected_overlay_sha256")
        clean_expected_base = (
            validate_artifact_id(expected_baseline_exp_id)
            if expected_baseline_exp_id is not None
            else None
        )
        has_explicit_serving_binding = any(
            x is not None
            for x in (norm_launch, norm_workload, norm_overlay, expected_evidence_rev)
        )
        if promotion_scope == "unit_op" and has_explicit_serving_binding:
            raise ValueError(
                "serving comparison identity constraints require promotion_scope='serving' or require_serving_acceptance=True"
            )

        is_rollback = exp_id is None
        with self._connect(create=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.db_path}")
            with transaction(conn):
                campaign = self._fetch_campaign(conn, campaign_id)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS serving_selections (
                        campaign_id           TEXT PRIMARY KEY REFERENCES campaigns(campaign_id),
                        exp_id                TEXT NOT NULL,
                        baseline_exp_id       TEXT NOT NULL,
                        acceptance_id         TEXT NOT NULL,
                        launch_command_sha256 TEXT NOT NULL,
                        workload_digest       TEXT NOT NULL,
                        overlay_sha256        TEXT NOT NULL,
                        evidence_rev          INTEGER NOT NULL,
                        comparison_digest     TEXT NOT NULL,
                        updated_at_utc        TEXT NOT NULL
                    )
                    """
                )
                current = conn.execute(
                    "SELECT exp_id, revision FROM selections WHERE campaign_id = ?", (campaign_id,),
                ).fetchone()
                previous_id, current_revision = current if current is not None else (None, None)
                if exp_id is None:
                    if current_revision is None:
                        raise ValueError("Campaign has no selection to roll back")
                    parent, = conn.execute(
                        "SELECT previous_revision FROM selection_history WHERE campaign_id = ? AND revision = ?",
                        (campaign_id, current_revision),
                    ).fetchone()
                    if parent is None:
                        conn.execute("DELETE FROM selections WHERE campaign_id = ?", (campaign_id,))
                        conn.execute("DELETE FROM serving_selections WHERE campaign_id = ?", (campaign_id,))
                        return CampaignSelection(campaign_id, None, previous_id, 0)
                    exp_id, = conn.execute(
                        "SELECT exp_id FROM selection_history WHERE campaign_id = ? AND revision = ?",
                        (campaign_id, parent),
                    ).fetchone()
                    revision = parent
                else:
                    revision, = conn.execute(
                        "SELECT COALESCE(MAX(revision), 0) + 1 FROM selection_history WHERE campaign_id = ?",
                        (campaign_id,),
                    ).fetchone()
                if conn.execute(
                    "SELECT 1 FROM experiments WHERE campaign_id = ? AND supersedes_exp_id = ?",
                    (campaign_id, exp_id),
                ).fetchone():
                    raise ValueError("Cannot select a superseded experiment")
                record = self._get_record(conn, campaign, exp_id)
                if (
                    record.build_purpose in NON_PROMOTABLE_PURPOSES
                    or record.experiment_class == "pipe_drop_diagnostic"
                ):
                    raise ValueError(
                        f"Cannot promote diagnostic experiment {exp_id!r} "
                        f"(build_purpose={record.build_purpose!r}, experiment_class={record.experiment_class!r})"
                    )
                strict_serving = (
                    not is_rollback
                    and (
                        promotion_scope == "serving"
                        or require_serving_acceptance
                        or has_explicit_serving_binding
                        or record.experiment_class == "serving_ab_rollback"
                    )
                )
                is_valid_config_only = (
                    record.experiment_class == "config_only"
                    and record.build_purpose == "unknown"
                    and not strict_serving
                    and not record.fingerprint.loaded_so_sha256
                    and record.fingerprint.specialized_source_set is None
                )
                if record.build_purpose != "release" and not is_valid_config_only:
                    raise ValueError(
                        f"Cannot promote experiment {exp_id!r} with missing or unknown build_purpose "
                        f"({record.build_purpose!r}); record with explicit build_purpose='release' "
                        "(or experiment_class='config_only' for non-artifact configs)"
                    )
                effective_scope: Literal["unit_op", "serving"] = "serving" if strict_serving else "unit_op"
                matched_acceptance_id: str | None = None
                matched_comparison_digest: str | None = None
                matched_serving_meta: tuple[str, str, str, str, str, int, str] | None = None

                has_serving_table = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'serving_ab_rollbacks'"
                ).fetchone() is not None
                active_srv = conn.execute(
                    """
                    SELECT exp_id, baseline_exp_id, acceptance_id, launch_command_sha256,
                           workload_digest, overlay_sha256, evidence_rev
                    FROM serving_selections
                    WHERE campaign_id = ?
                    """,
                    (campaign_id,),
                ).fetchone()

                if not is_rollback:
                    # Resolve authoritative current baseline for comparison binding.
                    # For serving promotions, anchor strictly on active serving_selections (never
                    # allow a prior unit_op selection of exp_id to bypass an active serving baseline!).
                    if strict_serving and active_srv is not None:
                        active_srv_exp = str(active_srv[0])
                        active_srv_base = str(active_srv[1])
                        if active_srv_exp != exp_id:
                            if clean_expected_base is not None and clean_expected_base != active_srv_exp:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: "
                                    f"expected_baseline_exp_id={clean_expected_base!r} "
                                    f"conflicts with active serving selection {active_srv_exp!r}"
                                )
                            required_baseline: str | None = active_srv_exp
                        else:
                            if clean_expected_base is not None and clean_expected_base != active_srv_base:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: "
                                    f"expected_baseline_exp_id={clean_expected_base!r} "
                                    f"conflicts with active serving baseline {active_srv_base!r}"
                                )
                            required_baseline = active_srv_base
                    elif previous_id is not None and previous_id != exp_id:
                        if clean_expected_base is not None and clean_expected_base != previous_id:
                            raise ValueError(
                                f"Cannot promote {exp_id!r}: expected_baseline_exp_id={clean_expected_base!r} "
                                f"conflicts with current campaign baseline selection {previous_id!r}"
                            )
                        required_baseline = previous_id
                    else:
                        required_baseline = clean_expected_base or record.baseline_exp_id

                    if has_serving_table:
                        srv_cols = {
                            str(col[1])
                            for col in conn.execute("PRAGMA table_info(serving_ab_rollbacks)").fetchall()
                        }
                        has_identity_cols = {
                            "launch_command_sha256",
                            "workload_digest",
                            "overlay_sha256",
                            "evidence_rev",
                            "comparison_digest",
                        }.issubset(srv_cols)

                        if strict_serving:
                            if required_baseline is None:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: no current campaign baseline or "
                                    "baseline_exp_id is bound to anchor comparison identity"
                                )
                            if not has_identity_cols:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: serving_ab_rollbacks table "
                                    "lacks comparison identity columns; re-record serving acceptance"
                                )
                            matching_rows = conn.execute(
                                """
                                SELECT acceptance_id, baseline_exp_id, launch_command_sha256,
                                       workload_digest, overlay_sha256, evidence_rev, comparison_digest,
                                       verdict, promotion_allowed, payload_json
                                FROM serving_ab_rollbacks
                                WHERE campaign_id = ? AND candidate_exp_id = ? AND baseline_exp_id = ?
                                ORDER BY evidence_rev DESC, bound_journal_rev DESC, rowid DESC
                                """,
                                (campaign_id, exp_id, required_baseline),
                            ).fetchall()
                            if not matching_rows:
                                stale_bases = [
                                    str(r[0])
                                    for r in conn.execute(
                                        """
                                        SELECT DISTINCT baseline_exp_id
                                        FROM serving_ab_rollbacks
                                        WHERE campaign_id = ? AND candidate_exp_id = ?
                                        """,
                                        (campaign_id, exp_id),
                                    ).fetchall()
                                ]
                                if stale_bases:
                                    raise ValueError(
                                        f"Cannot promote {exp_id!r} for serving: stale serving acceptance only "
                                        f"covers baseline(s) {stale_bases}, not current baseline {required_baseline!r}"
                                    )
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: verified serving AB/BA + rollback "
                                    f"acceptance against baseline {required_baseline!r} is required"
                                )
                            # R2-12: Determine the authoritative LATEST applicable comparison FIRST
                            # (filtering strictly by deployment identity, NEVER skipping newer rows
                            # because of expected_evidence_rev or verdict!), then validate revision,
                            # active-serving freshness (even when active_exp == exp_id), and verdict!
                            authoritative_row = None
                            mismatch_details: list[str] = []
                            for row in matching_rows:
                                (
                                    r_acc_id, _r_base, r_launch, r_workload, r_overlay,
                                    _r_ev_rev, _r_comp_digest, _r_verdict, _r_promo, _r_payload,
                                ) = row
                                row_mismatches: list[str] = []
                                if norm_launch is not None and str(r_launch) != norm_launch:
                                    row_mismatches.append(f"launch_command_sha256({str(r_launch)[:12]}!={norm_launch[:12]})")
                                if norm_workload is not None and str(r_workload) != norm_workload:
                                    row_mismatches.append(f"workload_digest({str(r_workload)[:12]}!={norm_workload[:12]})")
                                if norm_overlay is not None and str(r_overlay) != norm_overlay:
                                    row_mismatches.append(f"overlay_sha256({str(r_overlay)[:12]}!={norm_overlay[:12]})")
                                if active_srv is not None:
                                    _active_exp, _, _, active_launch, active_wl, _active_ov, _active_ev_rev = active_srv
                                    if norm_launch is None and str(r_launch) != str(active_launch):
                                        row_mismatches.append(
                                            f"launch_command_sha256_drifted_from_active_serving({str(r_launch)[:12]}!={str(active_launch)[:12]})"
                                        )
                                    if norm_workload is None and str(r_workload) != str(active_wl):
                                        row_mismatches.append(
                                            f"workload_digest_drifted_from_active_serving({str(r_workload)[:12]}!={str(active_wl)[:12]})"
                                        )
                                if not row_mismatches:
                                    authoritative_row = row
                                    break
                                mismatch_details.append(f"{r_acc_id}: " + ", ".join(row_mismatches))

                            if authoritative_row is None:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: no verified serving acceptance "
                                    f"matches full comparison identity (baseline={required_baseline!r}); "
                                    f"stale/mismatched records: {'; '.join(mismatch_details[:3])}"
                                )
                            (
                                s_acc_id, s_base, s_launch, s_workload, s_overlay,
                                s_ev_rev, s_comp_digest, s_verdict, s_promo, _s_payload,
                            ) = authoritative_row
                            if expected_evidence_rev is not None and int(s_ev_rev) != expected_evidence_rev:
                                if expected_evidence_rev < int(s_ev_rev):
                                    raise ValueError(
                                        f"Cannot promote {exp_id!r} for serving: requested "
                                        f"expected_evidence_rev={expected_evidence_rev} is superseded by newer "
                                        f"authoritative serving acceptance evidence_rev={int(s_ev_rev)} "
                                        f"(acceptance_id={s_acc_id!r}, verdict={s_verdict!r}); "
                                        "use explicit rollback semantics for historical decisions"
                                    )
                                raise ValueError(
                                    f"Cannot promote {exp_id!r} for serving: expected_evidence_rev="
                                    f"{expected_evidence_rev} does not match authoritative latest "
                                    f"evidence_rev={int(s_ev_rev)}"
                                )
                            if active_srv is not None:
                                active_ev_rev = int(active_srv[6])
                                if int(s_ev_rev) < active_ev_rev:
                                    raise ValueError(
                                        f"Cannot promote {exp_id!r} for serving: stale_evidence_rev"
                                        f"({int(s_ev_rev)}<{active_ev_rev}) precedes active serving selection"
                                    )
                            if not bool(s_promo):
                                raise ValueError(
                                    f"Cannot promote {exp_id!r}: latest serving AB/BA acceptance verdict "
                                    f"is {s_verdict!r} (promotion_allowed=False)"
                                )
                            expected_comp = compute_serving_comparison_digest(
                                campaign_id=campaign_id,
                                candidate_exp_id=exp_id,
                                baseline_exp_id=str(s_base),
                                launch_command_sha256=str(s_launch),
                                workload_digest=str(s_workload),
                                overlay_sha256=str(s_overlay),
                                evidence_rev=int(s_ev_rev),
                            )
                            if str(s_comp_digest) != expected_comp:
                                raise ValueError(
                                    f"Cannot promote {exp_id!r}: serving acceptance comparison_digest integrity mismatch"
                                )
                            matched_acceptance_id = str(s_acc_id)
                            matched_comparison_digest = str(s_comp_digest)
                            matched_serving_meta = (
                                str(s_base),
                                str(s_acc_id),
                                str(s_launch),
                                str(s_workload),
                                str(s_overlay),
                                int(s_ev_rev),
                                str(s_comp_digest),
                            )
                        else:
                            # Unit-op selection: still block if latest serving acceptance for this
                            # candidate+baseline explicitly rejected it (promotion_allowed=False).
                            order_clause = (
                                "evidence_rev DESC, bound_journal_rev DESC, rowid DESC"
                                if has_identity_cols
                                else "bound_journal_rev DESC, rowid DESC"
                            )
                            if required_baseline is not None:
                                serving_row = conn.execute(
                                    f"""
                                    SELECT verdict, promotion_allowed
                                    FROM serving_ab_rollbacks
                                    WHERE campaign_id = ? AND candidate_exp_id = ? AND baseline_exp_id = ?
                                    ORDER BY {order_clause}
                                    LIMIT 1
                                    """,
                                    (campaign_id, exp_id, required_baseline),
                                ).fetchone()
                            else:
                                serving_row = conn.execute(
                                    f"""
                                    SELECT verdict, promotion_allowed
                                    FROM serving_ab_rollbacks
                                    WHERE campaign_id = ? AND candidate_exp_id = ?
                                    ORDER BY {order_clause}
                                    LIMIT 1
                                    """,
                                    (campaign_id, exp_id),
                                ).fetchone()
                            if serving_row is not None and not bool(serving_row[1]):
                                raise ValueError(
                                    f"Cannot promote {exp_id!r}: latest serving AB/BA acceptance verdict "
                                    f"is {serving_row[0]!r} (promotion_allowed=False)"
                                )
                    elif strict_serving:
                        raise ValueError(
                            f"Cannot promote {exp_id!r}: verified serving AB/BA + rollback acceptance is required"
                        )

                def _upsert_serving_selection(meta: tuple[str, str, str, str, str, int, str]) -> None:
                    s_base, s_acc_id, s_launch, s_workload, s_overlay, s_ev_rev, s_comp = meta
                    conn.execute(
                        """
                        INSERT INTO serving_selections (
                            campaign_id, exp_id, baseline_exp_id, acceptance_id,
                            launch_command_sha256, workload_digest, overlay_sha256,
                            evidence_rev, comparison_digest, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(campaign_id) DO UPDATE SET
                            exp_id = excluded.exp_id,
                            baseline_exp_id = excluded.baseline_exp_id,
                            acceptance_id = excluded.acceptance_id,
                            launch_command_sha256 = excluded.launch_command_sha256,
                            workload_digest = excluded.workload_digest,
                            overlay_sha256 = excluded.overlay_sha256,
                            evidence_rev = excluded.evidence_rev,
                            comparison_digest = excluded.comparison_digest,
                            updated_at_utc = excluded.updated_at_utc
                        """,
                        (
                            campaign_id, exp_id, s_base, s_acc_id,
                            s_launch, s_workload, s_overlay, s_ev_rev, s_comp, _utc_now_iso(),
                        ),
                    )

                _require_verified(self._verify_record(conn, record, require_device_elf=require_device_elf))
                if exp_id == previous_id:
                    if current_revision is None:
                        raise ValueError("Current selection has no revision")
                    if matched_serving_meta is not None:
                        _upsert_serving_selection(matched_serving_meta)
                    return CampaignSelection(
                        campaign_id,
                        exp_id,
                        previous_id,
                        current_revision,
                        promotion_scope=effective_scope,
                        serving_acceptance_id=matched_acceptance_id,
                        serving_comparison_digest=matched_comparison_digest,
                    )
                if exp_id is not None and revision != current_revision and (
                    current is None or revision > current_revision
                ):
                    conn.execute(
                        "INSERT INTO selection_history VALUES (?, ?, ?, ?)",
                        (campaign_id, revision, exp_id, current_revision),
                    )
                conn.execute(
                    """
                    INSERT INTO selections (campaign_id, exp_id, revision) VALUES (?, ?, ?)
                    ON CONFLICT(campaign_id) DO UPDATE SET exp_id = excluded.exp_id, revision = excluded.revision
                    """,
                    (campaign_id, exp_id, revision),
                )
                if matched_serving_meta is not None:
                    _upsert_serving_selection(matched_serving_meta)
                elif is_rollback:
                    conn.execute("DELETE FROM serving_selections WHERE campaign_id = ?", (campaign_id,))
                return CampaignSelection(
                    campaign_id,
                    exp_id,
                    previous_id,
                    revision,
                    promotion_scope=effective_scope,
                    serving_acceptance_id=matched_acceptance_id,
                    serving_comparison_digest=matched_comparison_digest,
                )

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
        verification = self.verify_experiment(
            campaign_id, exp_id, data_home=Path(data_home) if data_home is not None else None,
            deadline=deadline,
        )
        payload = build_distill_candidate(
            verification, title=title, domain=domain, tier=tier, observation=observation,
            root_cause=root_cause, fix=fix, require_distill_ready=require_distill_ready,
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
    if campaign_id is not None:
        write_active_campaign(
            exp_id=exp_id,
            campaign_id=campaign_id,
            active_run_id=run_id,
            data_home=resolved_home,
            deadline=deadline,
        )
    return manifest


def get_run_manifest(
    exp_id: str, *, campaign_id: str | None = None, data_home: Path | str | None = None,
) -> RunManifest | None:
    """Read a manifest from the selected campaign namespace."""
    resolved_home = Path(data_home) if data_home is not None else resolve_data_home()
    return read_run_manifest(exp_id, campaign_id=campaign_id, data_home=resolved_home)


def _shared_elf(content: bytes) -> bool:
    if len(content) < 64 or content[:4] != b"\x7fELF" or content[6] != 1:
        return False
    endian = {1: "<", 2: ">"}.get(content[5])
    layout = {1: ("I", 28, 42, 32), 2: ("Q", 32, 54, 56)}.get(content[4])
    if endian is None or layout is None:
        return False
    fmt, offset, count_offset, expected_size = layout
    elf_type, machine, version = struct.unpack_from(endian + "HHI", content, 16)
    program_offset, = struct.unpack_from(endian + fmt, content, offset)
    size, count = struct.unpack_from(endian + "HH", content, count_offset)
    if (
        elf_type != 3 or machine == 0 or version != 1 or size != expected_size
        or not count or program_offset < (52 if content[4] == 1 else 64)
        or program_offset + size * count > len(content)
    ):
        return False
    segment_layout = "IIIIIIII" if content[4] == 1 else "IIQQQQQQ"
    load_types = set()
    for i in range(count):
        segment = struct.unpack_from(endian + segment_layout, content, program_offset + size * i)
        segment_type = segment[0]
        file_offset, file_size = (segment[1], segment[4]) if content[4] == 1 else (segment[2], segment[5])
        if segment_type in (1, 2) and file_size and file_offset + file_size <= len(content):
            load_types.add(segment_type)
    return {1, 2}.issubset(load_types)


def _require_verified(verification: ExperimentVerification) -> None:
    if verification.verified:
        return
    gate = verification.record.gate_verdict
    detail = ", ".join(verification.problems or gate.problems) or gate.verdict
    raise MindieCoreError(
        f"Experiment {verification.record.exp_id!r} failed verification: {detail}",
        error_code="EXP_EVIDENCE_UNVERIFIED", exit_code=ExitCode.DOMAIN_GATE_3, reportable=False,
    )


def build_distill_candidate(
    verification: ExperimentVerification,
    *,
    title: str | None = None,
    domain: str = "performance",
    tier: Literal["L1", "L2", "L3", "L4"] = "L2",
    observation: str | None = None,
    root_cause: str | None = None,
    fix: str | None = None,
    require_distill_ready: bool = True,
) -> dict[str, Any]:
    """Build a redacted S8 `mindie-distill-candidate/1` dict from a verified `ExperimentRecord`."""
    _require_verified(verification)
    record = verification.record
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
        confidence_level=gv.confidence_level,
        independent_block_count=gv.independent_block_count,
    )

    refs = [f"{item.ref.kind}:sha256:{item.ref.sha256}" for item in verification.artifacts]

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
        "ablation_receipt": asdict(candidate.ablation_receipt),
        "observation": candidate.observation,
        "root_cause": candidate.root_cause,
        "fix": candidate.fix,
        "evidence_refs": list(candidate.evidence_refs),
    }
