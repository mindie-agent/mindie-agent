# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-factor `FactorContrast`, evidence-derived serving AB/BA + rollback acceptance, and atomic `SearchJournal` binding.

[Role]
  Extend the EXISTING `exp-ledger.sqlite3` database (NO second SQLite ledger) with:
  1. Strict 3-category experiment separation:
     - `pipe_drop_diagnostic` (`purpose != 'release'`): blocked from `FactorContrast` and promotion.
     - `single_factor_contrast` (`F` vs `F-i`): canonical corpus factor registry, single-factor
       isolation, immutable ledger gate reuse (non-upgrading monotonicity), op-pipe counter
       mechanism check, and optional 2x2 factorial interaction.
     - `serving_ab_rollback`: evidence-derived serving acceptance & rollback computed strictly
       from raw client trial files, raw per-rank device trace CSV timestamps, per-rank hit
       receipts (with zero cross-kernel SHA borrowing), and existing rollback receipts + post-
       rollback hit/trial evidence.
  2. Atomic `FactorContrast` / `ServingAbRollbackRecord` + `SearchJournal` binding inside ONE
     SQLite `BEGIN IMMEDIATE` transaction with REQUIRED `expected_journal_rev`, DB-level logical
     uniqueness constraints, and complete canonical request-digest idempotency.

[Invariants]
  * All SQLite access routes through `ExperimentLedger._connect` + `core.sqlite.transaction`.
  * Zero imports from `mindie_agent.kernel`, `mindie_agent.profiler`, `mindie_agent.sim`, or `cli`.
  * Never trusts bare caller-supplied aggregate metrics, `ablation_retained`, or `rollback_verified` booleans.
  * Never upgrades a previously refuted/failed ledger experiment record via weaker reevaluation.
  * Never fabricates zero counter readings when op-pipe counters are unobserved.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, cast

from mindie_agent.contracts.factor_contrast import (
    CANONICAL_ABLATION_CORPUS_RELPATH,
    CANONICAL_FACTOR_IDS,
    CANONICAL_SINGLE_FACTORS,
    FACTOR_ALIASES,
    NON_PROMOTABLE_PURPOSES,
    SERVING_CLIENT_TRIALS_SCHEMA,
    SERVING_ROLLBACK_RECEIPT_SCHEMA,
    VALID_PERSISTED_BUILD_PURPOSE_TAGS,
    CanonicalFactorId,
    CanonicalFactorSpec,
    CounterDelta,
    CounterDirection,
    FactorContrast,
    FactorialInteraction2x2,
    FactorMechanismVerdict,
    HostGapProvenance,
    OpPipeCounterSnapshot,
    OpPipeEvidenceRef,
    OpPipeMetricState,
    PersistedBuildPurposeTag,
    RollbackVerification,
    ServingAbRollbackRecord,
    ServingAcceptanceVerdict,
    ServingComparisonManifest,
    ServingMetricsSnapshot,
    StepWorkloadAlignmentResult,
    StepWorkloadSignature,
    WorkloadRole,
    compute_serving_comparison_digest,
    resolve_canonical_factor,
    validate_single_factor_isolation,
    verify_specialized_source_distinctness,
    verify_step_workload_alignment,
)
from mindie_agent.core.artifacts import read_verified_run_artifact, validate_artifact_id
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.core.sqlite import transaction
from mindie_agent.exp.api import (
    AbGateVerdict,
    ExperimentRecord,
    FactorContrastBindingReceipt,
    JournalNodeStatus,
    ServingAcceptanceBindingReceipt,
    TrialMeasurement,
)
from mindie_agent.exp.evaluator import evaluate_ab_gate, parse_pr_ab_trials
from mindie_agent.exp.journal import SearchJournal
from mindie_agent.exp.ledger import ExperimentLedger, canonical_conditions_json

__all__ = (
    "FactorContrastStore",
    "ParsedServingClientTrials",
    "compute_factorial_interaction_2x2",
    "evaluate_op_pipe_mechanism",
    "evaluate_rollback_verification",
    "evaluate_serving_ab_rollback",
    "load_canonical_factor_corpus",
    "parse_op_pipe_evidence_ref",
    "parse_serving_client_trials_evidence",
    "parse_serving_client_trials_file",
    "parse_serving_metrics_snapshot",
)

_HEX64_ZERO = "0" * 64
_HIT_RECEIPT_SCHEMA = "mindie.kernel-hit-receipt/1"
_MAX_JSON_EVIDENCE_BYTES = 16 << 20
_MAX_TRACE_EVIDENCE_BYTES = 64 << 20

_TRACE_STEP_COLS = ("Step ID", "Iteration ID", "Step", "step_id")
_TRACE_RANK_COLS = ("Rank ID", "Rank", "rank_id", "Worker Rank")
_TRACE_RUN_ID_COLS = ("Run ID", "run_id")
_TRACE_COMP_ID_COLS = ("Comparison ID", "comparison_id")
_TRACE_START_COLS = ("Start Time(us)", "Start Time (us)", "Task Start Time(us)", "start_time_us")
_TRACE_DUR_COLS = ("Duration(us)", "Duration (us)", "Task Duration(us)", "duration_us")
_TRACE_ROLE_COLS = ("Step Role", "Workload Role", "Role", "Step Phase", "Phase", "step_role", "step_phase")
_TRACE_CTX_COLS = ("Ctx Lengths", "Context Lengths", "Context Length", "Ctx Length", "ctx_lengths", "ctx_len")
_TRACE_ROWS_COLS = ("Effective Rows", "Active Rows", "Query Tokens", "Tokens", "effective_rows", "query_tokens")
_TRACE_CONC_COLS = ("Concurrency", "Active Requests", "Batch Size", "Num Sequences", "concurrency")
_TRACE_BUCKET_COLS = ("Graph Bucket", "ACLGraph Bucket", "Bucket", "graph_bucket")
_TRACE_QUANT_COLS = ("Quant Recipe", "Quantization", "Quant", "quant_recipe")
_TRACE_KV_LAYOUT_COLS = ("KV Layout", "KV Cache Layout", "KV Format", "kv_layout")
_TRACE_KV_USAGE_COLS = ("KV Usage Blocks", "KV Usage", "KV Blocks", "KV Cache Usage", "kv_usage_blocks")
_TRACE_MTP_COLS = ("MTP Accepted Tokens", "MTP Accepted", "Spec Accepted Tokens", "mtp_accepted_tokens")
_TRACE_PADDED_COLS = ("Padded Rows", "padded_rows")
_TRACE_ROUTING_COLS = ("Routing Digest", "routing_digest")
_INVALID_TRACE_META = frozenset({"", "N/A", "NULL", "-1"})

_CREATE_FACTOR_CONTRASTS = """
    CREATE TABLE IF NOT EXISTS factor_contrasts (
        campaign_id          TEXT NOT NULL REFERENCES campaigns(campaign_id),
        contrast_id          TEXT NOT NULL CHECK (length(trim(contrast_id)) > 0),
        node_id              TEXT,
        factor_id            TEXT NOT NULL CHECK (factor_id IN (
            'resident_panel', 'epilogue_materialization',
            'sparse_snapshot_reuse', 'megamoe_peer_overlap'
        )),
        requested_factor_id  TEXT NOT NULL,
        polarity_inverted    INTEGER NOT NULL CHECK (polarity_inverted IN (0, 1)),
        experiment_class     TEXT NOT NULL CHECK (experiment_class = 'single_factor_contrast'),
        build_purpose        TEXT NOT NULL CHECK (build_purpose = 'release'),
        baseline_exp_id      TEXT NOT NULL,
        candidate_exp_id     TEXT NOT NULL,
        idempotency_key      TEXT NOT NULL CHECK (length(trim(idempotency_key)) > 0),
        request_digest       TEXT NOT NULL,
        bound_journal_rev    INTEGER NOT NULL CHECK (bound_journal_rev >= 1),
        ablation_retained    INTEGER NOT NULL CHECK (ablation_retained IN (0, 1)),
        mechanism_status     TEXT NOT NULL CHECK (mechanism_status IN (
            'confirmed', 'falsified', 'unverified_missing_counters', 'incomparable_counters'
        )),
        payload_json         TEXT NOT NULL,
        created_at_utc       TEXT NOT NULL,
        PRIMARY KEY (campaign_id, contrast_id),
        UNIQUE (campaign_id, idempotency_key),
        FOREIGN KEY (campaign_id, baseline_exp_id) REFERENCES experiments(campaign_id, exp_id),
        FOREIGN KEY (campaign_id, candidate_exp_id) REFERENCES experiments(campaign_id, exp_id),
        CHECK (baseline_exp_id != candidate_exp_id)
    )
"""

_CREATE_FACTOR_CONTRASTS_LOGICAL_UQ = """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_factor_contrasts_logical
    ON factor_contrasts (
        campaign_id,
        COALESCE(node_id, ''),
        candidate_exp_id,
        factor_id
    )
"""

_CREATE_SERVING_AB_ROLLBACKS = """
    CREATE TABLE IF NOT EXISTS serving_ab_rollbacks (
        campaign_id           TEXT NOT NULL REFERENCES campaigns(campaign_id),
        acceptance_id         TEXT NOT NULL CHECK (length(trim(acceptance_id)) > 0),
        node_id               TEXT,
        baseline_exp_id       TEXT NOT NULL,
        candidate_exp_id      TEXT NOT NULL,
        experiment_class      TEXT NOT NULL CHECK (experiment_class = 'serving_ab_rollback'),
        build_purpose         TEXT NOT NULL CHECK (build_purpose = 'release'),
        launch_command_sha256 TEXT NOT NULL DEFAULT '',
        workload_digest       TEXT NOT NULL DEFAULT '',
        overlay_sha256        TEXT NOT NULL DEFAULT '',
        evidence_rev          INTEGER NOT NULL DEFAULT 0 CHECK (evidence_rev >= 0),
        comparison_digest     TEXT NOT NULL DEFAULT '',
        idempotency_key       TEXT NOT NULL CHECK (length(trim(idempotency_key)) > 0),
        request_digest        TEXT NOT NULL,
        bound_journal_rev     INTEGER NOT NULL CHECK (bound_journal_rev >= 1),
        verdict               TEXT NOT NULL CHECK (verdict IN (
            'accepted_for_serving',
            'rejected_regressed_rollback_verified',
            'rejected_regressed_rollback_failed',
            'rejected_evidence_invalid'
        )),
        promotion_allowed     INTEGER NOT NULL CHECK (promotion_allowed IN (0, 1)),
        serving_regressed     INTEGER NOT NULL CHECK (serving_regressed IN (0, 1)),
        rollback_verified     INTEGER NOT NULL CHECK (rollback_verified IN (0, 1)),
        payload_json          TEXT NOT NULL,
        created_at_utc        TEXT NOT NULL,
        PRIMARY KEY (campaign_id, acceptance_id),
        UNIQUE (campaign_id, idempotency_key),
        FOREIGN KEY (campaign_id, baseline_exp_id) REFERENCES experiments(campaign_id, exp_id),
        FOREIGN KEY (campaign_id, candidate_exp_id) REFERENCES experiments(campaign_id, exp_id),
        CHECK (baseline_exp_id != candidate_exp_id),
        CHECK (promotion_allowed = 0 OR (
            verdict = 'accepted_for_serving' AND serving_regressed = 0 AND rollback_verified = 1
        ))
    )
"""

_CREATE_SERVING_AB_LOGICAL_UQ = """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_serving_ab_logical
    ON serving_ab_rollbacks (
        campaign_id,
        COALESCE(node_id, ''),
        baseline_exp_id,
        candidate_exp_id,
        request_digest
    )
"""

_CREATE_SERVING_AB_COMPARISON_IDX = """
    CREATE INDEX IF NOT EXISTS idx_serving_ab_comparison
    ON serving_ab_rollbacks (
        campaign_id,
        candidate_exp_id,
        baseline_exp_id,
        bound_journal_rev DESC
    )
"""

_SERVING_OPTIONAL_COLS: tuple[tuple[str, str], ...] = (
    ("launch_command_sha256", "launch_command_sha256 TEXT NOT NULL DEFAULT ''"),
    ("workload_digest", "workload_digest TEXT NOT NULL DEFAULT ''"),
    ("overlay_sha256", "overlay_sha256 TEXT NOT NULL DEFAULT ''"),
    ("evidence_rev", "evidence_rev INTEGER NOT NULL DEFAULT 0"),
    ("comparison_digest", "comparison_digest TEXT NOT NULL DEFAULT ''"),
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _canonical_sha256(obj: object) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_sha64(value: str, label: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{label} must be a 64-char hex SHA-256 string")
    norm = value.removeprefix("sha256:").lower()
    if len(norm) != 64 or any(ch not in "0123456789abcdef" for ch in norm) or norm == _HEX64_ZERO:
        raise ValueError(f"invalid or all-zero {label}: {value!r}")
    return norm


def _require_finite_num(
    value: object, label: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    fval = float(value)
    if positive and fval <= 0.0:
        raise ValueError(f"{label} must be > 0, got {fval!r}")
    if nonnegative and fval < 0.0:
        raise ValueError(f"{label} must be >= 0, got {fval!r}")
    return fval


def _clean_idempotency_key(value: str) -> str:
    if type(value) is not str or not value.strip() or len(value.strip()) > 128 or not value.isprintable():
        raise ValueError("idempotency_key must be 1..128 printable characters")
    return value.strip()


def _read_bounded_bytes(
    path: Path | str,
    *,
    label: str,
    max_bytes: int = _MAX_JSON_EVIDENCE_BYTES,
) -> tuple[Path, bytes, str]:
    if not isinstance(path, (Path, str)) or not str(path).strip():
        raise ValueError(f"{label} path must be a non-empty file path")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file not found: {resolved}")
    read = safe_read_bounded(resolved, root=resolved.parent, max_bytes=max_bytes)
    if read.truncated:
        raise ValueError(f"{label} exceeds bounded read limit ({max_bytes} bytes): {resolved}")
    digest = hashlib.sha256(read.data).hexdigest()
    return resolved, read.data, digest


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _parse_rank_key(raw_key: object, label: str) -> int:
    match raw_key:
        case bool():
            raise ValueError(f"{label} rank key must be non-negative integer, got {raw_key!r}")
        case int() if raw_key >= 0:
            return raw_key
        case str() if raw_key.strip().isdecimal():
            return int(raw_key.strip())
        case _:
            raise ValueError(f"{label} rank key must be non-negative integer, got {raw_key!r}")


def _normalize_rank_path_map(
    raw_paths: Mapping[int, Path | str] | Path | str,
    label: str,
) -> dict[int, Path]:
    if isinstance(raw_paths, (Path, str)):
        p = Path(raw_paths)
        if not str(p).strip():
            raise ValueError(f"{label} path must be non-empty")
        return {0: p}
    if not isinstance(raw_paths, Mapping) or not raw_paths:
        raise ValueError(f"{label} must be a non-empty path or mapping of rank -> path")
    out: dict[int, Path] = {}
    for rank_key, val in raw_paths.items():
        rk = _parse_rank_key(rank_key, label)
        if not isinstance(val, (Path, str)) or not str(val).strip():
            raise ValueError(f"{label}[rank={rk}] must be a non-empty file path")
        if rk in out:
            raise ValueError(f"duplicate rank {rk} in {label}")
        out[rk] = Path(val)
    return dict(sorted(out.items()))


def _resolve_relative_path(raw_path: str | Path, base_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute() or base_dir is None:
        return p
    return base_dir / p


def load_canonical_factor_corpus(repo_root: Path | None = None) -> tuple[CanonicalFactorSpec, ...]:
    """Load `l4-deepgemm-ascend` ablation corpus JSON and verify 1:1 factor ID parity with registry."""
    root = repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    corpus_path = root / CANONICAL_ABLATION_CORPUS_RELPATH
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Canonical ablation corpus not found: {corpus_path}")
    read = safe_read_bounded(corpus_path, root=corpus_path.parent, max_bytes=4 << 20)
    if read.truncated:
        raise ValueError(f"Canonical ablation corpus exceeds size limit: {corpus_path}")
    doc = json.loads(read.data.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError("Canonical ablation corpus must be a JSON object")
    factors = doc.get("factors")
    if not isinstance(factors, Sequence) or isinstance(factors, (str, bytes)) or not factors:
        raise ValueError("Canonical ablation corpus missing nonempty 'factors' list")
    corpus_ids: list[str] = []
    for entry in factors:
        if not isinstance(entry, Mapping) or type(entry.get("id")) is not str:
            raise ValueError("Each corpus factor entry must be an object with string 'id'")
        corpus_ids.append(entry["id"])
    if set(corpus_ids) != set(CANONICAL_FACTOR_IDS):
        raise ValueError(
            f"Canonical factor registry drift: corpus IDs {sorted(corpus_ids)} != "
            f"registry IDs {sorted(CANONICAL_FACTOR_IDS)}"
        )
    return tuple(CANONICAL_SINGLE_FACTORS[fid] for fid in corpus_ids)


def parse_op_pipe_evidence_ref(raw: Mapping[str, object]) -> OpPipeEvidenceRef:
    """Decode a typed `OpPipeEvidenceRef` from JSON."""
    if not isinstance(raw, Mapping):
        raise ValueError("op_pipe evidence reference must be a JSON object")
    sha = raw.get("report_sha256")
    path = raw.get("report_path")
    tool_ver = raw.get("tool_version")
    scope = raw.get("sampling_scope")
    start_ns = raw.get("window_start_ns")
    end_ns = raw.get("window_end_ns")
    if (
        type(sha) is not str
        or type(path) is not str
        or type(tool_ver) is not str
        or type(scope) is not str
        or type(start_ns) is not int
        or type(end_ns) is not int
    ):
        raise ValueError("op_pipe evidence reference missing required typed fields")
    raw_counters = raw.get("counters", ())
    if not isinstance(raw_counters, Sequence) or isinstance(raw_counters, (str, bytes)):
        raise ValueError("op_pipe evidence counters must be a list")
    parsed_counters: list[OpPipeCounterSnapshot] = []
    for item in raw_counters:
        if not isinstance(item, Mapping):
            raise ValueError("each op_pipe counter entry must be a JSON object")
        m_name = item.get("metric_name")
        m_state = item.get("state")
        m_unit = item.get("normalized_unit")
        m_ver = item.get("tool_version", tool_ver)
        m_scope = item.get("sampling_scope", scope)
        m_start = item.get("window_start_ns", start_ns)
        m_end = item.get("window_end_ns", end_ns)
        m_val = item.get("value")
        m_reason = item.get("missing_reason")
        if (
            type(m_name) is not str
            or type(m_state) is not str
            or type(m_unit) is not str
            or type(m_ver) is not str
            or type(m_scope) is not str
            or type(m_start) is not int
            or type(m_end) is not int
        ):
            raise ValueError("op_pipe counter entry missing required typed fields")
        if m_val is not None and (isinstance(m_val, bool) or not isinstance(m_val, (int, float))):
            raise ValueError(f"op_pipe counter {m_name!r} value must be numeric or null")
        if m_reason is not None and type(m_reason) is not str:
            raise ValueError(f"op_pipe counter {m_name!r} missing_reason must be string or null")
        parsed_counters.append(
            OpPipeCounterSnapshot(
                metric_name=m_name,
                state=cast(OpPipeMetricState, m_state),
                value=None if m_val is None else float(m_val),
                tool_version=m_ver,
                normalized_unit=m_unit,
                sampling_scope=m_scope,
                window_start_ns=m_start,
                window_end_ns=m_end,
                missing_reason=m_reason,
            )
        )
    return OpPipeEvidenceRef(
        report_sha256=_normalize_sha64(sha, "op_pipe.report_sha256"),
        report_path=path,
        tool_version=tool_ver,
        sampling_scope=scope,
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        counters=tuple(parsed_counters),
    )


def evaluate_op_pipe_mechanism(
    spec: CanonicalFactorSpec,
    baseline_ref: OpPipeEvidenceRef | None,
    candidate_ref: OpPipeEvidenceRef | None,
    *,
    max_window_ratio_drift: float = 0.25,
) -> tuple[FactorMechanismVerdict, tuple[CounterDelta, ...], tuple[str, ...]]:
    """Compare versioned, unit-qualified op-pipe counters between F-i and F.

    Missing or unobserved counters NEVER fabricate zeros and NEVER erase the paired timing fact;
    they yield `unverified_missing_counters`.
    """
    if baseline_ref is None or candidate_ref is None:
        deltas = tuple(
            CounterDelta(
                metric_name=metric_name,
                expected_direction=direction,
                baseline_value=None,
                candidate_value=None,
                delta=None,
                normalized_unit="unobserved",
                direction_matched=None,
                note="op_pipe_evidence_not_provided",
            )
            for metric_name, direction in spec.expected_counter_directions
        )
        return "unverified_missing_counters", deltas, ("op_pipe_counters_missing",)

    problems: list[str] = []
    if baseline_ref.report_sha256 == candidate_ref.report_sha256:
        problems.append("op_pipe_baseline_and_candidate_report_sha_identical")
    if baseline_ref.tool_version != candidate_ref.tool_version:
        problems.append(
            f"op_pipe_tool_version_mismatch:{baseline_ref.tool_version}!={candidate_ref.tool_version}"
        )
    if baseline_ref.sampling_scope != candidate_ref.sampling_scope:
        problems.append(
            f"op_pipe_sampling_scope_mismatch:{baseline_ref.sampling_scope}!={candidate_ref.sampling_scope}"
        )
    b_win = baseline_ref.window_end_ns - baseline_ref.window_start_ns
    c_win = candidate_ref.window_end_ns - candidate_ref.window_start_ns
    if max(b_win, c_win) > 0 and abs(b_win - c_win) / max(b_win, c_win) > max_window_ratio_drift:
        problems.append(f"op_pipe_window_duration_incomparable:{b_win}ns_vs_{c_win}ns")
    if problems:
        return "incomparable_counters", (), tuple(problems)

    base_map = {c.metric_name: c for c in baseline_ref.counters}
    cand_map = {c.metric_name: c for c in candidate_ref.counters}
    deltas_out: list[CounterDelta] = []
    incomparable = False
    falsified = False
    missing_any = False

    for metric_name, direction in spec.expected_counter_directions:
        b_c = base_map.get(metric_name)
        c_c = cand_map.get(metric_name)
        if b_c is None or c_c is None:
            missing_any = True
            problems.append(f"op_pipe_counter_missing:{metric_name}")
            deltas_out.append(
                CounterDelta(
                    metric_name=metric_name,
                    expected_direction=direction,
                    baseline_value=None,
                    candidate_value=None,
                    delta=None,
                    normalized_unit=(
                        b_c.normalized_unit
                        if b_c is not None
                        else (c_c.normalized_unit if c_c is not None else "unobserved")
                    ),
                    direction_matched=None,
                    note="counter_absent_from_report",
                )
            )
            continue
        if b_c.state in ("unobserved", "not_applicable") or c_c.state in ("unobserved", "not_applicable"):
            missing_any = True
            reason = b_c.missing_reason or c_c.missing_reason or "unobserved"
            problems.append(f"op_pipe_counter_unobserved:{metric_name}:{reason}")
            deltas_out.append(
                CounterDelta(
                    metric_name=metric_name,
                    expected_direction=direction,
                    baseline_value=None,
                    candidate_value=None,
                    delta=None,
                    normalized_unit=b_c.normalized_unit,
                    direction_matched=None,
                    note=f"unobserved:{reason}",
                )
            )
            continue
        if (
            b_c.normalized_unit != c_c.normalized_unit
            or b_c.tool_version != c_c.tool_version
            or b_c.sampling_scope != c_c.sampling_scope
        ):
            incomparable = True
            problems.append(f"op_pipe_counter_metadata_mismatch:{metric_name}")
            deltas_out.append(
                CounterDelta(
                    metric_name=metric_name,
                    expected_direction=direction,
                    baseline_value=b_c.value,
                    candidate_value=c_c.value,
                    delta=None,
                    normalized_unit=f"{b_c.normalized_unit}!={c_c.normalized_unit}",
                    direction_matched=None,
                    note="metadata_incomparable",
                )
            )
            continue
        assert b_c.value is not None and c_c.value is not None
        delta_val = c_c.value - b_c.value
        matched = (delta_val < 0.0) if direction == "decrease" else (delta_val > 0.0)
        if not matched:
            falsified = True
            problems.append(
                f"op_pipe_mechanism_falsified:{metric_name}:expected_{direction}:delta={delta_val:.4f}"
            )
        deltas_out.append(
            CounterDelta(
                metric_name=metric_name,
                expected_direction=direction,
                baseline_value=b_c.value,
                candidate_value=c_c.value,
                delta=delta_val,
                normalized_unit=b_c.normalized_unit,
                direction_matched=matched,
                note="matched" if matched else f"expected_{direction}",
            )
        )

    if incomparable:
        verdict: FactorMechanismVerdict = "incomparable_counters"
    elif falsified:
        verdict = "falsified"
    elif missing_any:
        verdict = "unverified_missing_counters"
    else:
        verdict = "confirmed"
    return verdict, tuple(deltas_out), tuple(problems)


def compute_factorial_interaction_2x2(
    factor_a: str,
    factor_b: str,
    *,
    t00_us: float,
    t01_us: float,
    t10_us: float,
    t11_us: float,
    u00_us: float = 0.0,
    u01_us: float = 0.0,
    u10_us: float = 0.0,
    u11_us: float = 0.0,
) -> FactorialInteraction2x2:
    """Compute 2x2 factorial interaction T11 - T10 - T01 + T00 with combined uncertainty."""
    spec_a, _ = resolve_canonical_factor(factor_a)
    spec_b, _ = resolve_canonical_factor(factor_b)
    v00 = _require_finite_num(t00_us, "t00_us", positive=True)
    v01 = _require_finite_num(t01_us, "t01_us", positive=True)
    v10 = _require_finite_num(t10_us, "t10_us", positive=True)
    v11 = _require_finite_num(t11_us, "t11_us", positive=True)
    s00 = _require_finite_num(u00_us, "u00_us", nonnegative=True)
    s01 = _require_finite_num(u01_us, "u01_us", nonnegative=True)
    s10 = _require_finite_num(u10_us, "u10_us", nonnegative=True)
    s11 = _require_finite_num(u11_us, "u11_us", nonnegative=True)
    interaction = v11 - v10 - v01 + v00
    uncertainty = math.sqrt(s00 * s00 + s01 * s01 + s10 * s10 + s11 * s11)
    return FactorialInteraction2x2(
        factor_a=spec_a.factor_id,
        factor_b=spec_b.factor_id,
        t00_us=v00,
        t01_us=v01,
        t10_us=v10,
        t11_us=v11,
        interaction_us=interaction,
        uncertainty_us=uncertainty,
        synergistic=interaction < -uncertainty,
    )


def parse_serving_metrics_snapshot(raw: Mapping[str, object]) -> ServingMetricsSnapshot:
    if not isinstance(raw, Mapping):
        raise ValueError("serving metrics snapshot must be a JSON object")
    raw_hbm = raw.get("peak_hbm_bytes")
    if type(raw_hbm) is not int or raw_hbm <= 0:
        raise ValueError(f"peak_hbm_bytes must be a positive integer, got {raw_hbm!r}")
    return ServingMetricsSnapshot(
        ttft_p50_ms=_require_finite_num(raw.get("ttft_p50_ms"), "ttft_p50_ms", positive=True),
        ttft_p95_ms=_require_finite_num(raw.get("ttft_p95_ms"), "ttft_p95_ms", positive=True),
        tpot_p50_ms=_require_finite_num(raw.get("tpot_p50_ms"), "tpot_p50_ms", positive=True),
        tpot_p95_ms=_require_finite_num(raw.get("tpot_p95_ms"), "tpot_p95_ms", positive=True),
        throughput_tok_s=_require_finite_num(raw.get("throughput_tok_s"), "throughput_tok_s", positive=True),
        error_rate=_require_finite_num(raw.get("error_rate"), "error_rate", nonnegative=True),
        peak_hbm_bytes=raw_hbm,
        task_quality_score=_require_finite_num(raw.get("task_quality_score"), "task_quality_score", nonnegative=True),
    )


@dataclass(frozen=True, slots=True)
class ParsedServingClientTrials:
    """Immutable client trial evidence preserving run binding, request IDs, AB/BA order, and timestamp window."""

    metrics: ServingMetricsSnapshot
    sha256: str
    trial_count: int
    run_id: str
    comparison_id: str | None
    request_stream_sha256: str | None
    arm: str | None
    request_ids: tuple[str, ...]
    trial_records: tuple[tuple[str, str | None, float, float, str], ...]
    derived_window_duration_s: float
    min_start_ts_s: float
    max_end_ts_s: float


def parse_serving_client_trials_evidence(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected_run_id: str | None = None,
    expected_comparison_id: str | None = None,
    expected_request_stream_sha256: str | None = None,
    require_pair_order: bool = False,
) -> ParsedServingClientTrials:
    """Read raw client trial records from disk, reject caller window overrides, and derive metrics & order."""
    try:
        resolved, data, digest = _read_bounded_bytes(path, label="serving_client_trials")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"missing_or_unreadable_raw_client_trials:{exc}") from exc
    if expected_sha256 is not None:
        exp_sha = _normalize_sha64(expected_sha256, "expected_trials_sha256")
        if digest != exp_sha:
            raise ValueError(
                f"tampered_raw_client_trials:file={resolved.name}:measured={digest[:12]}!=expected={exp_sha[:12]}"
            )
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid_raw_client_trials_json:{resolved.name}:{exc}") from exc
    if not isinstance(doc, Mapping):
        raise ValueError(f"raw client trials file {resolved.name} must be a JSON object")
    if doc.get("schema") != SERVING_CLIENT_TRIALS_SCHEMA:
        raise ValueError(
            f"unsupported client trials schema {doc.get('schema')!r}; expected {SERVING_CLIENT_TRIALS_SCHEMA!r}"
        )
    if "window_duration_s" in doc and doc["window_duration_s"] is not None:
        raise ValueError(
            f"caller_window_duration_s_override_rejected:{resolved.name}: "
            "window_duration_s cannot be caller-supplied; observation window is derived strictly "
            "from immutable per-trial start_ts_s/end_ts_s timestamps"
        )
    raw_run_id = doc.get("run_id")
    if type(raw_run_id) is not str or not raw_run_id.strip():
        raise ValueError(f"client_trials_missing_run_id:{resolved.name}")
    doc_run_id = raw_run_id.strip()
    if expected_run_id is not None and doc_run_id != expected_run_id:
        raise ValueError(
            f"client_trials_run_id_mismatch:{resolved.name}:expected={expected_run_id!r},got={doc_run_id!r}"
        )
    raw_comp_id = doc.get("comparison_id")
    doc_comp_id: str | None = None
    if raw_comp_id is not None:
        if type(raw_comp_id) is not str or not raw_comp_id.strip():
            raise ValueError(f"client_trials_invalid_comparison_id:{resolved.name}")
        doc_comp_id = raw_comp_id.strip()
    if expected_comparison_id is not None and doc_comp_id != expected_comparison_id:
        raise ValueError(
            f"client_trials_comparison_id_mismatch:{resolved.name}:"
            f"expected={expected_comparison_id!r},got={doc_comp_id!r}"
        )
    raw_stream_sha = doc.get("request_stream_sha256")
    doc_stream_sha: str | None = None
    if raw_stream_sha is not None:
        doc_stream_sha = _normalize_sha64(str(raw_stream_sha), f"{resolved.name}.request_stream_sha256")
    if expected_request_stream_sha256 is not None:
        exp_stream = _normalize_sha64(expected_request_stream_sha256, "expected_request_stream_sha256")
        if doc_stream_sha is None:
            raise ValueError(
                f"client_trials_missing_request_stream_sha256:{resolved.name}:"
                f"expected={exp_stream[:12]}"
            )
        if doc_stream_sha != exp_stream:
            raise ValueError(
                f"client_trials_request_stream_mismatch:{resolved.name}:"
                f"measured={doc_stream_sha[:12]}!=expected={exp_stream[:12]}"
            )
    raw_arm = doc.get("arm")
    doc_arm = raw_arm.strip() if isinstance(raw_arm, str) and raw_arm.strip() else None

    raw_trials = doc.get("trials")
    if not isinstance(raw_trials, Sequence) or isinstance(raw_trials, (str, bytes)) or not raw_trials:
        raise ValueError(f"raw client trials file {resolved.name} requires a nonempty 'trials' array")

    ttft_vals: list[float] = []
    tpot_vals: list[float] = []
    qual_vals: list[float] = []
    total_output_tokens = 0
    peak_hbm = 0
    error_count = 0
    seen_req_ids: set[str] = set()
    req_ids_ordered: list[str] = []
    trial_records: list[tuple[str, str | None, float, float, str]] = []
    start_timestamps: list[float] = []
    end_timestamps: list[float] = []

    for idx, item in enumerate(raw_trials):
        if not isinstance(item, Mapping):
            raise ValueError(f"raw client trial[{idx}] in {resolved.name} must be a JSON object")
        req_id = item.get("request_id")
        if type(req_id) is not str or not req_id.strip():
            raise ValueError(f"raw client trial[{idx}] missing nonempty string request_id")
        clean_req_id = req_id.strip()
        if clean_req_id in seen_req_ids:
            raise ValueError(f"duplicate request_id {clean_req_id!r} in {resolved.name}")
        seen_req_ids.add(clean_req_id)
        req_ids_ordered.append(clean_req_id)

        raw_order = item.get("pair_order") if "pair_order" in item else item.get("order")
        pair_order: str | None = None
        if raw_order is not None:
            if raw_order not in ("AB", "BA"):
                raise ValueError(f"raw client trial[{idx}] pair_order must be 'AB' or 'BA', got {raw_order!r}")
            pair_order = str(raw_order)
        elif require_pair_order:
            raise ValueError(f"raw client trial[{idx}] in {resolved.name} missing required AB/BA pair_order")

        start_ts = _require_finite_num(item.get("start_ts_s"), f"trial[{idx}].start_ts_s", nonnegative=True)
        end_ts = _require_finite_num(item.get("end_ts_s"), f"trial[{idx}].end_ts_s", positive=True)
        if end_ts <= start_ts:
            raise ValueError(
                f"raw client trial[{idx}] in {resolved.name} requires end_ts_s ({end_ts}) > start_ts_s ({start_ts})"
            )
        span_s = end_ts - start_ts
        start_timestamps.append(start_ts)
        end_timestamps.append(end_ts)

        status = item.get("status")
        if status not in ("ok", "error"):
            raise ValueError(f"raw client trial[{idx}] status must be 'ok' or 'error', got {status!r}")
        hbm = item.get("peak_hbm_bytes")
        if type(hbm) is not int or hbm <= 0:
            raise ValueError(f"raw client trial[{idx}] peak_hbm_bytes must be positive int")
        peak_hbm = max(peak_hbm, hbm)
        trial_records.append((clean_req_id, pair_order, start_ts, end_ts, str(status)))
        if status == "error":
            error_count += 1
            continue
        ttft = _require_finite_num(item.get("ttft_ms"), f"trial[{idx}].ttft_ms", positive=True)
        tpot = _require_finite_num(item.get("tpot_ms"), f"trial[{idx}].tpot_ms", positive=True)
        out_toks = item.get("output_tokens")
        if type(out_toks) is not int or out_toks <= 0:
            raise ValueError(f"raw client trial[{idx}] output_tokens must be positive int")
        raw_dur = item.get("duration_s")
        if raw_dur is not None:
            dur_s = _require_finite_num(raw_dur, f"trial[{idx}].duration_s", positive=True)
            if abs(dur_s - span_s) > max(1e-3, 1e-3 * span_s):
                raise ValueError(
                    f"raw client trial[{idx}] duration_s ({dur_s}) contradicts immutable timestamps "
                    f"end_ts_s - start_ts_s ({span_s})"
                )
        qual = _require_finite_num(item.get("task_quality_score"), f"trial[{idx}].task_quality_score", nonnegative=True)
        ttft_vals.append(ttft)
        tpot_vals.append(tpot)
        qual_vals.append(qual)
        total_output_tokens += out_toks

    if not ttft_vals:
        raise ValueError(f"raw client trials file {resolved.name} contains zero successful ('ok') trials")

    min_start = min(start_timestamps)
    max_end = max(end_timestamps)
    # Compute active arm observation window strictly as the union of immutable per-trial
    # [start_ts_s, end_ts_s] intervals (accurately handles both in-window concurrency and
    # interleaved AB/BA rounds without cross-arm bracketing bias or caller override).
    trial_intervals = [
        (Decimal(str(s)), Decimal(str(e)))
        for s, e in zip(start_timestamps, end_timestamps, strict=True)
    ]
    derived_window_s = float(_union_decimal_intervals(trial_intervals))
    if not math.isfinite(derived_window_s) or derived_window_s <= 0.0:
        raise ValueError(f"derived observation window must be positive in {resolved.name}")

    snapshot = ServingMetricsSnapshot(
        ttft_p50_ms=_percentile(ttft_vals, 50.0),
        ttft_p95_ms=_percentile(ttft_vals, 95.0),
        tpot_p50_ms=_percentile(tpot_vals, 50.0),
        tpot_p95_ms=_percentile(tpot_vals, 95.0),
        throughput_tok_s=float(total_output_tokens) / derived_window_s,
        error_rate=float(error_count) / float(len(raw_trials)),
        peak_hbm_bytes=peak_hbm,
        task_quality_score=sum(qual_vals) / float(len(qual_vals)),
    )
    return ParsedServingClientTrials(
        metrics=snapshot,
        sha256=digest,
        trial_count=len(raw_trials),
        run_id=doc_run_id,
        comparison_id=doc_comp_id,
        request_stream_sha256=doc_stream_sha,
        arm=doc_arm,
        request_ids=tuple(req_ids_ordered),
        trial_records=tuple(trial_records),
        derived_window_duration_s=derived_window_s,
        min_start_ts_s=min_start,
        max_end_ts_s=max_end,
    )


def parse_serving_client_trials_file(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> tuple[ServingMetricsSnapshot, str, int]:
    """Read raw client trial records from disk and recompute `ServingMetricsSnapshot` deterministically."""
    parsed = parse_serving_client_trials_evidence(path, expected_sha256=expected_sha256)
    return parsed.metrics, parsed.sha256, parsed.trial_count


def _find_csv_col(headers: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers if isinstance(h, str)}
    for cand in candidates:
        found = lower_map.get(cand.lower())
        if found is not None:
            return found
    return None


def _parse_dec(raw: str | None, label: str) -> Decimal:
    if raw is None or not raw.strip():
        raise ValueError(f"missing numeric CSV cell for {label}")
    try:
        val = Decimal(raw.strip())
    except InvalidOperation as exc:
        raise ValueError(f"invalid numeric CSV cell for {label}: {raw!r}") from exc
    if not val.is_finite():
        raise ValueError(f"non-finite numeric CSV cell for {label}: {raw!r}")
    return val


def _union_decimal_intervals(intervals: Sequence[tuple[Decimal, Decimal]]) -> Decimal:
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = Decimal(0)
    for lo, hi in ordered[1:]:
        if lo > end:
            total += end - start
            start = lo
        if hi > end:
            end = hi
    return total + (end - start)


@dataclass(frozen=True, slots=True)
class _ParsedServingTrace:
    path: str
    sha256: str
    rank: int
    span_us: float
    kernel_union_us: float
    host_gap_us: float
    first_start_us: float
    last_end_us: float
    step_signatures: tuple[StepWorkloadSignature, ...]
    run_id: str | None = None
    comparison_id: str | None = None


def _parse_serving_trace_csv_file(
    path: Path | str,
    *,
    rank_hint: int,
    expected_sha256: str | None = None,
    expected_run_id: str | None = None,
    expected_comparison_id: str | None = None,
) -> _ParsedServingTrace:
    """Parse an actual Ascend trace CSV file to measure real timestamps, spans, unions, host gaps & steps."""
    try:
        resolved, data, digest = _read_bounded_bytes(
            path, label=f"serving_trace_rank{rank_hint}", max_bytes=_MAX_TRACE_EVIDENCE_BYTES
        )
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"missing_or_unreadable_trace_file:rank{rank_hint}:{exc}") from exc
    if expected_sha256 is not None:
        exp_sha = _normalize_sha64(expected_sha256, f"expected_trace_sha256[rank={rank_hint}]")
        if digest != exp_sha:
            raise ValueError(
                f"tampered_trace_file:rank{rank_hint}:{resolved.name}:measured={digest[:12]}!=expected={exp_sha[:12]}"
            )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid_trace_utf8:{resolved.name}:{exc}") from exc

    reader = csv.DictReader(io.StringIO(text))
    headers = reader.fieldnames or []
    start_col = _find_csv_col(headers, _TRACE_START_COLS)
    dur_col = _find_csv_col(headers, _TRACE_DUR_COLS)
    if start_col is None or dur_col is None:
        raise ValueError(
            f"trace CSV {resolved.name} missing required Start Time(us) / Duration(us) columns"
        )
    step_col = _find_csv_col(headers, _TRACE_STEP_COLS)
    rank_col = _find_csv_col(headers, _TRACE_RANK_COLS)
    run_id_col = _find_csv_col(headers, _TRACE_RUN_ID_COLS)
    comp_id_col = _find_csv_col(headers, _TRACE_COMP_ID_COLS)
    role_col = _find_csv_col(headers, _TRACE_ROLE_COLS)
    ctx_col = _find_csv_col(headers, _TRACE_CTX_COLS)
    rows_col = _find_csv_col(headers, _TRACE_ROWS_COLS)
    conc_col = _find_csv_col(headers, _TRACE_CONC_COLS)
    bucket_col = _find_csv_col(headers, _TRACE_BUCKET_COLS)
    quant_col = _find_csv_col(headers, _TRACE_QUANT_COLS)
    kv_layout_col = _find_csv_col(headers, _TRACE_KV_LAYOUT_COLS)
    kv_usage_col = _find_csv_col(headers, _TRACE_KV_USAGE_COLS)
    mtp_col = _find_csv_col(headers, _TRACE_MTP_COLS)
    padded_col = _find_csv_col(headers, _TRACE_PADDED_COLS)
    routing_col = _find_csv_col(headers, _TRACE_ROUTING_COLS)

    step_intervals: dict[str, list[tuple[Decimal, Decimal]]] = {}
    step_meta: dict[str, dict[str, str]] = {}
    all_intervals: list[tuple[Decimal, Decimal]] = []
    seen_ranks: set[int] = set()
    seen_run_ids: set[str] = set()
    seen_comp_ids: set[str] = set()

    for row_idx, row in enumerate(reader, start=2):
        start_val = _parse_dec(row.get(start_col), f"{resolved.name}:L{row_idx}:{start_col}")
        dur_val = _parse_dec(row.get(dur_col), f"{resolved.name}:L{row_idx}:{dur_col}")
        if start_val < 0 or dur_val <= 0:
            raise ValueError(f"invalid trace timestamp/duration at {resolved.name}:L{row_idx}")
        interval = (start_val, start_val + dur_val)
        all_intervals.append(interval)

        if rank_col is not None:
            raw_r = (row.get(rank_col) or "").strip()
            if raw_r and raw_r.upper() not in _INVALID_TRACE_META:
                if not raw_r.isdecimal():
                    raise ValueError(f"invalid rank cell {raw_r!r} at {resolved.name}:L{row_idx}")
                seen_ranks.add(int(raw_r))

        if run_id_col is not None:
            raw_rid = (row.get(run_id_col) or "").strip()
            if raw_rid and raw_rid.upper() not in _INVALID_TRACE_META:
                seen_run_ids.add(raw_rid)
        if comp_id_col is not None:
            raw_cid = (row.get(comp_id_col) or "").strip()
            if raw_cid and raw_cid.upper() not in _INVALID_TRACE_META:
                seen_comp_ids.add(raw_cid)

        step_key = (row.get(step_col) or "").strip() if step_col is not None else "__all__"
        if not step_key or step_key.upper() in _INVALID_TRACE_META:
            step_key = "__all__"
        step_intervals.setdefault(step_key, []).append(interval)
        if step_key != "__all__":
            meta: dict[str, str] = {}
            for name, col in (
                ("role", role_col),
                ("ctx_lengths", ctx_col),
                ("effective_rows", rows_col),
                ("concurrency", conc_col),
                ("graph_bucket", bucket_col),
                ("quant_recipe", quant_col),
                ("kv_layout", kv_layout_col),
                ("kv_usage_blocks", kv_usage_col),
                ("mtp_accepted_tokens", mtp_col),
                ("padded_rows", padded_col),
                ("routing_digest", routing_col),
            ):
                if col is not None:
                    meta[name] = (row.get(col) or "").strip()
            existing_meta = step_meta.get(step_key)
            if existing_meta is None:
                step_meta[step_key] = meta
            elif existing_meta != meta:
                raise ValueError(
                    f"contradicting_step_metadata:{resolved.name}:step={step_key}:L{row_idx}"
                )

    if not all_intervals:
        raise ValueError(f"trace CSV {resolved.name} contains zero kernel rows")
    if seen_ranks and seen_ranks != {rank_hint}:
        raise ValueError(
            f"trace CSV {resolved.name} rank column {sorted(seen_ranks)} mismatches expected rank {rank_hint}"
        )
    if len(seen_run_ids) > 1:
        raise ValueError(f"trace CSV {resolved.name} mixes multiple run_ids: {sorted(seen_run_ids)}")
    observed_run_id = next(iter(seen_run_ids)) if len(seen_run_ids) == 1 else None
    if expected_run_id is not None and observed_run_id != expected_run_id:
        raise ValueError(
            f"trace_run_id_mismatch:rank{rank_hint}:{resolved.name}:"
            f"expected={expected_run_id!r},got={observed_run_id!r}"
        )
    if len(seen_comp_ids) > 1:
        raise ValueError(f"trace CSV {resolved.name} mixes multiple comparison_ids: {sorted(seen_comp_ids)}")
    observed_comp_id = next(iter(seen_comp_ids)) if len(seen_comp_ids) == 1 else None
    if expected_comparison_id is not None and observed_comp_id is not None and observed_comp_id != expected_comparison_id:
        raise ValueError(
            f"trace_comparison_id_mismatch:rank{rank_hint}:{resolved.name}:"
            f"expected={expected_comparison_id!r},got={observed_comp_id!r}"
        )

    step_spans: list[Decimal] = []
    step_unions: list[Decimal] = []
    for ivs in step_intervals.values():
        lo = min(a for a, _ in ivs)
        hi = max(b for _, b in ivs)
        span = hi - lo
        union = _union_decimal_intervals(ivs)
        step_spans.append(span)
        step_unions.append(union)

    total_span = sum(step_spans, Decimal(0)) / Decimal(len(step_spans))
    total_union = sum(step_unions, Decimal(0)) / Decimal(len(step_unions))
    total_gap = max(Decimal(0), total_span - total_union)
    first_start = float(min(a for a, _ in all_intervals))
    last_end = float(max(b for _, b in all_intervals))

    parsed_steps: list[StepWorkloadSignature] = []
    required_step_cols = (
        role_col, ctx_col, rows_col, conc_col, quant_col, kv_layout_col, kv_usage_col
    )
    if step_col is not None and all(c is not None for c in required_step_cols):
        for s_id, meta in sorted(step_meta.items()):
            raw_ctx_tokens = [tok.strip() for tok in re.split(r"[;,|\s]+", meta["ctx_lengths"]) if tok.strip()]
            if not raw_ctx_tokens or not all(t.isdecimal() for t in raw_ctx_tokens):
                raise ValueError(f"invalid ctx_lengths {meta['ctx_lengths']!r} in trace {resolved.name} step {s_id}")
            raw_role = meta["role"].lower()
            if raw_role not in ("prefill", "decode", "mixed"):
                raise ValueError(f"invalid role {meta['role']!r} in trace {resolved.name} step {s_id}")
            raw_bucket = meta.get("graph_bucket", "")
            bucket_val = (
                int(raw_bucket)
                if raw_bucket and raw_bucket.upper() not in _INVALID_TRACE_META
                else None
            )
            raw_mtp = meta.get("mtp_accepted_tokens", "0")
            mtp_val = int(raw_mtp) if raw_mtp and raw_mtp.upper() not in _INVALID_TRACE_META else 0
            raw_pad = meta.get("padded_rows", "")
            pad_val = int(raw_pad) if raw_pad and raw_pad.upper() not in _INVALID_TRACE_META else None
            raw_route = meta.get("routing_digest", "")
            route_val = raw_route if raw_route and raw_route.upper() not in _INVALID_TRACE_META else None
            parsed_steps.append(
                StepWorkloadSignature(
                    step_id=s_id,
                    rank=rank_hint,
                    role=cast(WorkloadRole, raw_role),
                    ctx_lengths=tuple(sorted(int(t) for t in raw_ctx_tokens)),
                    effective_rows=int(meta["effective_rows"]),
                    concurrency=int(meta["concurrency"]),
                    graph_bucket=bucket_val,
                    quant_recipe=meta["quant_recipe"],
                    kv_layout=meta["kv_layout"],
                    kv_usage_blocks=int(meta["kv_usage_blocks"]),
                    mtp_accepted_tokens=mtp_val,
                    padded_rows=pad_val,
                    routing_digest=route_val,
                )
            )

    return _ParsedServingTrace(
        path=str(resolved),
        sha256=digest,
        rank=rank_hint,
        span_us=float(total_span),
        kernel_union_us=float(total_union),
        host_gap_us=float(total_gap),
        first_start_us=first_start,
        last_end_us=last_end,
        step_signatures=tuple(parsed_steps),
        run_id=observed_run_id,
        comparison_id=observed_comp_id,
    )


@dataclass(frozen=True, slots=True)
class _ParsedHitReceipts:
    observed_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    per_rank_hits: tuple[tuple[int, int], ...]
    total_hits: int
    per_rank_shas: tuple[tuple[int, tuple[str, ...]], ...]
    measured_sha: str | None
    receipt_file_digests: tuple[tuple[int, str], ...]
    per_rank_overlay_shas: tuple[tuple[int, str | None], ...]
    candidate_dispatches_after_rollback: int
    problems: tuple[str, ...]


def _reconcile_kernel_hit_entry(
    entry_obj: Mapping[str, Any],
    *,
    label: str,
    rank: int,
    worker_incarnation: str,
    kernel_id: str,
    runtime_hits: int,
    cap_hits: int,
    total_hits: int,
    require_exact_reconciliation: bool = True,
    expected_entry: str | None = None,
) -> tuple[set[str], int, int, set[str], list[str]]:
    """Extract and exactly reconcile runtime_exec_hits == attributed + unattributed per slice (R2-08)."""
    shas: set[str] = set()
    errs: list[str] = []
    entries_seen: set[str] = set()

    raw_total = entry_obj.get("hits")
    raw_rt_decl = entry_obj.get("runtime_exec_hits")
    raw_cap_decl = entry_obj.get("graph_capture_hits")
    if (
        type(raw_total) is int
        and (type(raw_rt_decl) is int or type(raw_cap_decl) is int)
        and raw_total != runtime_hits + cap_hits
    ):
        errs.append(
            f"rank{rank}:hit_reconciliation_failed:{kernel_id}:hits={raw_total}!="
            f"runtime_exec_hits({runtime_hits})+graph_capture_hits({cap_hits})"
        )

    raw_single = entry_obj.get("loaded_artifact_sha256")
    if raw_single is not None:
        try:
            shas.add(_normalize_sha64(str(raw_single), f"{label}.loaded_artifact_sha256"))
        except ValueError as exc:
            errs.append(str(exc))
    raw_list = entry_obj.get("loaded_artifact_sha256s")
    if isinstance(raw_list, list):
        for item in raw_list:
            try:
                shas.add(_normalize_sha64(str(item), f"{label}.loaded_artifact_sha256s"))
            except ValueError as exc:
                errs.append(str(exc))

    raw_attr = entry_obj.get("attributed_runtime_exec_hits")
    raw_unattr = entry_obj.get("unattributed_runtime_exec_hits")
    decl_attr: int | None = None
    decl_unattr: int | None = None
    if raw_attr is not None:
        if type(raw_attr) is not int or raw_attr < 0:
            errs.append(f"rank{rank}:invalid_attributed_runtime_exec_hits:{kernel_id}:{raw_attr!r}")
        else:
            decl_attr = raw_attr
    if raw_unattr is not None:
        if type(raw_unattr) is not int or raw_unattr < 0:
            errs.append(f"rank{rank}:invalid_unattributed_runtime_exec_hits:{kernel_id}:{raw_unattr!r}")
        else:
            decl_unattr = raw_unattr
    if decl_attr is not None and decl_unattr is not None and decl_attr + decl_unattr != runtime_hits:
        errs.append(
            f"rank{rank}:hit_reconciliation_failed:{kernel_id}:runtime_exec_hits={runtime_hits}!="
            f"attributed({decl_attr})+unattributed({decl_unattr})"
        )

    has_slices = "dispatch_slices" in entry_obj and entry_obj["dispatch_slices"] is not None
    raw_slices = entry_obj.get("dispatch_slices")
    attr_hits = 0
    unattr_hits = decl_unattr or 0

    if has_slices:
        if not isinstance(raw_slices, list):
            errs.append(f"rank{rank}:invalid_dispatch_slices:{kernel_id}")
            unattr_hits = max(unattr_hits, runtime_hits)
        else:
            sum_slice_rt = 0
            sum_slice_cap = 0
            sum_slice_attr = 0
            sum_slice_unattr = 0
            slice_entry_hits: dict[str, int] = {}
            for sl_idx, sl in enumerate(raw_slices):
                if not isinstance(sl, Mapping):
                    errs.append(f"rank{rank}:invalid_dispatch_slice[{sl_idx}]:{kernel_id}")
                    continue
                raw_sl_rt = sl.get("runtime_exec_hits", 0)
                raw_sl_cap = sl.get("graph_capture_hits", 0)
                raw_sl_hits = sl.get("hits")
                if type(raw_sl_rt) is not int or raw_sl_rt < 0:
                    errs.append(f"rank{rank}:invalid_slice_runtime_hits[{sl_idx}]:{kernel_id}")
                    continue
                if type(raw_sl_cap) is not int or raw_sl_cap < 0:
                    errs.append(f"rank{rank}:invalid_slice_capture_hits[{sl_idx}]:{kernel_id}")
                    continue
                sl_rt = int(raw_sl_rt)
                sl_cap = int(raw_sl_cap)
                if raw_sl_hits is not None and (type(raw_sl_hits) is not int or raw_sl_hits != sl_rt + sl_cap):
                    errs.append(
                        f"rank{rank}:slice_hit_reconciliation_failed[{sl_idx}]:{kernel_id}:"
                        f"hits={raw_sl_hits!r}!=rt({sl_rt})+cap({sl_cap})"
                    )
                sl_sha_raw = sl.get("loaded_artifact_sha256")
                sl_sha: str | None = None
                if sl_sha_raw is not None:
                    try:
                        sl_sha = _normalize_sha64(
                            str(sl_sha_raw), f"{label}.dispatch_slices[{sl_idx}].loaded_artifact_sha256"
                        )
                        shas.add(sl_sha)
                    except ValueError as exc:
                        errs.append(str(exc))
                sl_attr = sl_rt if sl_sha is not None else 0
                sl_unattr = 0 if sl_sha is not None else sl_rt
                raw_sl_attr = sl.get("attributed_runtime_exec_hits")
                raw_sl_unattr = sl.get("unattributed_runtime_exec_hits")
                if raw_sl_attr is not None and (type(raw_sl_attr) is not int or raw_sl_attr != sl_attr):
                    errs.append(
                        f"rank{rank}:slice_attributed_hits_mismatch[{sl_idx}]:{kernel_id}:"
                        f"declared={raw_sl_attr!r}!=reconciled={sl_attr}"
                    )
                if raw_sl_unattr is not None and (type(raw_sl_unattr) is not int or raw_sl_unattr != sl_unattr):
                    errs.append(
                        f"rank{rank}:slice_unattributed_hits_mismatch[{sl_idx}]:{kernel_id}:"
                        f"declared={raw_sl_unattr!r}!=reconciled={sl_unattr}"
                    )
                sl_entry_raw = sl.get("entry")
                if isinstance(sl_entry_raw, str) and sl_entry_raw.strip() and sl_rt > 0:
                    clean_sl_e = sl_entry_raw.strip()
                    entries_seen.add(clean_sl_e)
                    slice_entry_hits[clean_sl_e] = slice_entry_hits.get(clean_sl_e, 0) + sl_rt
                sum_slice_rt += sl_rt
                sum_slice_cap += sl_cap
                sum_slice_attr += sl_attr
                sum_slice_unattr += sl_unattr

            if sum_slice_rt != runtime_hits:
                errs.append(
                    f"rank{rank}:incomplete_dispatch_slices_reconciliation:{kernel_id}:"
                    f"worker={worker_incarnation}:runtime_exec_hits={runtime_hits}!=slice_total={sum_slice_rt}"
                    f"(attributed={sum_slice_attr},unattributed={sum_slice_unattr})"
                )
            if sum_slice_cap != cap_hits:
                errs.append(
                    f"rank{rank}:dispatch_slices_capture_mismatch:{kernel_id}:"
                    f"graph_capture_hits={cap_hits}!=slice_total={sum_slice_cap}"
                )
            if decl_attr is not None and decl_attr != sum_slice_attr:
                errs.append(
                    f"rank{rank}:attributed_runtime_exec_hits_mismatch:{kernel_id}:"
                    f"declared={decl_attr}!=slices={sum_slice_attr}"
                )
            if decl_unattr is not None and decl_unattr != sum_slice_unattr:
                errs.append(
                    f"rank{rank}:unattributed_runtime_exec_hits_mismatch:{kernel_id}:"
                    f"declared={decl_unattr}!=slices={sum_slice_unattr}"
                )
            attr_hits = sum_slice_attr
            unattr_hits = sum_slice_unattr + max(0, runtime_hits - sum_slice_rt)
            if expected_entry is not None:
                exp_e = expected_entry.strip()
                if exp_e not in entries_seen or slice_entry_hits.get(exp_e, 0) < 1:
                    errs.append(
                        f"rank{rank}:expected_entry_missing_in_slices:{kernel_id}:"
                        f"expected={exp_e!r},observed={sorted(entries_seen)}"
                    )
    elif require_exact_reconciliation and runtime_hits > 0:
        attr_hits = 0
        unattr_hits = max(unattr_hits, runtime_hits)
        if shas:
            errs.append(
                f"rank{rank}:missing_dispatch_slices_reconciliation:{kernel_id}:"
                f"worker={worker_incarnation}:runtime_exec_hits={runtime_hits}"
            )
    else:
        raw_entries = entry_obj.get("entries")
        if isinstance(raw_entries, list):
            for e_name in raw_entries:
                if isinstance(e_name, str) and e_name.strip():
                    entries_seen.add(e_name.strip())

    raw_sub = entry_obj.get("submission_events")
    if isinstance(raw_sub, list) and raw_sub:
        sub_rt_attr = 0
        sub_rt_unattr = 0
        for ev in raw_sub:
            if not isinstance(ev, Mapping):
                continue
            ev_in_cap = bool(ev.get("in_graph_capture", False))
            ev_sha = ev.get("loaded_artifact_sha256")
            if ev_sha is None:
                ev_sha = ev.get("loaded_elf_sha256")
            if ev_sha is not None:
                try:
                    shas.add(_normalize_sha64(str(ev_sha), f"{label}.submission_events.loaded_artifact_sha256"))
                    if not ev_in_cap:
                        sub_rt_attr += 1
                except ValueError as exc:
                    errs.append(str(exc))
            elif not ev_in_cap:
                sub_rt_unattr += 1
        if sub_rt_unattr > 0:
            unattr_hits = max(unattr_hits, sub_rt_unattr)
        if sub_rt_attr + sub_rt_unattr > runtime_hits:
            errs.append(
                f"rank{rank}:submission_events_exceed_runtime_hits:{kernel_id}:"
                f"{sub_rt_attr + sub_rt_unattr}>{runtime_hits}"
            )

    return shas, attr_hits, unattr_hits, entries_seen, errs


def _verify_per_rank_hit_receipts(
    receipt_paths: Mapping[int, Path],
    *,
    kernel_id: str,
    expected_sha256: str,
    expected_ranks: tuple[int, ...],
    expected_overlay_sha256: str | None = None,
    expected_run_id: str | None = None,
    expected_entry: str | None = None,
    allow_fallback: bool = False,
    forbidden_kernel_ids: Sequence[str] = (),
    forbidden_sha256: str | None = None,
) -> _ParsedHitReceipts:
    """Read actual per-rank `mindie.kernel-hit-receipt/1` files and verify target kernel attribution strictly."""
    exp_sha = _normalize_sha64(expected_sha256, "expected_sha256")
    forb_id_set = {k.strip() for k in forbidden_kernel_ids if isinstance(k, str) and k.strip()}
    norm_forb_sha = (
        _normalize_sha64(forbidden_sha256, "forbidden_sha256")
        if forbidden_sha256 is not None
        else None
    )
    problems: list[str] = []
    per_rank_hits: dict[int, int] = {}
    per_rank_shas: dict[int, tuple[str, ...]] = {}
    file_digests: dict[int, str] = {}
    overlay_shas: dict[int, str | None] = {}
    observed: set[int] = set()
    forbidden_dispatches = 0

    for rank, path in sorted(receipt_paths.items()):
        try:
            resolved, data, digest = _read_bounded_bytes(path, label=f"hit_receipt_rank{rank}")
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            problems.append(f"rank{rank}:hit_receipt_unreadable:{exc}")
            continue
        file_digests[rank] = digest
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            problems.append(f"rank{rank}:hit_receipt_invalid_json:{resolved.name}:{exc}")
            continue
        if not isinstance(doc, Mapping) or doc.get("schema") != _HIT_RECEIPT_SCHEMA:
            problems.append(f"rank{rank}:hit_receipt_unexpected_schema:{resolved.name}")
            continue
        doc_rank = doc.get("worker_rank", 0)
        if type(doc_rank) is not int or doc_rank != rank:
            problems.append(f"rank{rank}:hit_receipt_worker_rank_mismatch:got={doc_rank!r}")
            continue
        observed.add(rank)
        raw_inc = doc.get("worker_incarnation")
        worker_inc = (
            raw_inc.strip()
            if isinstance(raw_inc, str) and raw_inc.strip()
            else f"pid:{doc.get('pid', rank)}"
        )
        doc_run_id = doc.get("run_id")
        if expected_run_id is not None and doc_run_id != expected_run_id:
            problems.append(f"rank{rank}:hit_receipt_run_id_mismatch:expected={expected_run_id!r},got={doc_run_id!r}")
        raw_ov = doc.get("overlay_sha256")
        ov_str = str(raw_ov).strip() if isinstance(raw_ov, str) and raw_ov.strip() else None
        overlay_shas[rank] = ov_str
        if expected_overlay_sha256 is not None and ov_str != expected_overlay_sha256:
            problems.append(
                f"rank{rank}:hit_receipt_overlay_sha_mismatch:expected={expected_overlay_sha256[:12]},got={ov_str!r}"
            )
        kernels_blob = doc.get("kernels")
        if not isinstance(kernels_blob, Mapping):
            problems.append(f"rank{rank}:hit_receipt_missing_kernels_mapping")
            continue

        counted_forb_keys: set[str] = set()
        for forb_kid in sorted(forb_id_set):
            forb_entry = kernels_blob.get(forb_kid)
            if isinstance(forb_entry, Mapping):
                forb_rt = int(forb_entry["runtime_exec_hits"]) if type(forb_entry.get("runtime_exec_hits")) is int else 0
                forb_hits = int(forb_entry["hits"]) if type(forb_entry.get("hits")) is int else 0
                forb_cap = int(forb_entry["graph_capture_hits"]) if type(forb_entry.get("graph_capture_hits")) is int else 0
                forb_cnt = max(forb_hits, forb_rt + forb_cap)
                if forb_cnt > 0:
                    forbidden_dispatches += forb_cnt
                    counted_forb_keys.add(forb_kid)
        if norm_forb_sha is not None and norm_forb_sha != exp_sha:
            for k_name, k_entry in sorted(kernels_blob.items(), key=lambda kv: str(kv[0])):
                if not isinstance(k_entry, Mapping):
                    continue
                k_rt = int(k_entry["runtime_exec_hits"]) if type(k_entry.get("runtime_exec_hits")) is int else 0
                k_hits = int(k_entry["hits"]) if type(k_entry.get("hits")) is int else 0
                k_cap = int(k_entry["graph_capture_hits"]) if type(k_entry.get("graph_capture_hits")) is int else 0
                k_own_shas, _, _, _, _ = _reconcile_kernel_hit_entry(
                    k_entry,
                    label=f"{resolved.name}.kernels[{k_name}]",
                    rank=rank,
                    worker_incarnation=worker_inc,
                    kernel_id=str(k_name),
                    runtime_hits=k_rt,
                    cap_hits=k_cap,
                    total_hits=k_hits,
                    require_exact_reconciliation=False,
                )
                if norm_forb_sha in k_own_shas:
                    k_cnt = max(k_hits, k_rt + k_cap)
                    if k_cnt > 0:
                        if str(k_name) not in counted_forb_keys:
                            forbidden_dispatches += k_cnt
                        problems.append(
                            f"rank{rank}:candidate_sha_still_dispatched_after_rollback:{k_name}:{norm_forb_sha[:12]}"
                        )

        entry_obj = kernels_blob.get(kernel_id)
        if not isinstance(entry_obj, Mapping):
            per_rank_hits[rank] = 0
            per_rank_shas[rank] = ()
            problems.append(f"rank{rank}:target_kernel_missing:{kernel_id}")
            continue
        raw_rt = entry_obj.get("runtime_exec_hits")
        raw_eager = entry_obj.get("eager_hits")
        raw_cap = entry_obj.get("graph_capture_hits")
        raw_tot = entry_obj.get("hits")
        rt_hits = (
            int(raw_rt)
            if type(raw_rt) is int and raw_rt >= 0
            else (int(raw_eager) if type(raw_eager) is int and raw_eager >= 0 else 0)
        )
        cap_hits = int(raw_cap) if type(raw_cap) is int and raw_cap >= 0 else 0
        tot_hits = int(raw_tot) if type(raw_tot) is int and raw_tot >= 0 else (rt_hits + cap_hits)
        fb_hits = int(entry_obj["fallback_hits"]) if type(entry_obj.get("fallback_hits")) is int else 0
        per_rank_hits[rank] = rt_hits
        if rt_hits < 1:
            problems.append(f"rank{rank}:target_kernel_zero_runtime_hits:{kernel_id}")
        if not allow_fallback and fb_hits > 0:
            problems.append(f"rank{rank}:fallback_hits_detected:{kernel_id}:{fb_hits}")

        k_shas, attr_hits, unattr_hits, _k_entries, sha_errs = _reconcile_kernel_hit_entry(
            entry_obj,
            label=f"{resolved.name}.kernels[{kernel_id}]",
            rank=rank,
            worker_incarnation=worker_inc,
            kernel_id=kernel_id,
            runtime_hits=rt_hits,
            cap_hits=cap_hits,
            total_hits=tot_hits,
            require_exact_reconciliation=True,
            expected_entry=expected_entry,
        )
        problems.extend(sha_errs)
        per_rank_shas[rank] = tuple(sorted(k_shas))
        if not k_shas:
            problems.append(f"rank{rank}:missing_measured_loaded_sha256_for_kernel:{kernel_id}")
        elif unattr_hits > 0:
            problems.append(f"rank{rank}:unattributed_runtime_dispatches:{kernel_id}:{unattr_hits}")
        elif rt_hits != attr_hits + unattr_hits or attr_hits != rt_hits:
            problems.append(
                f"rank{rank}:hit_reconciliation_failed:{kernel_id}:"
                f"runtime_exec_hits={rt_hits}!=attributed({attr_hits})+unattributed({unattr_hits})"
            )
        elif k_shas != {exp_sha}:
            problems.append(
                f"rank{rank}:measured_loaded_sha_mismatch:{kernel_id}:observed={sorted(k_shas)}!=expected={exp_sha[:12]}"
            )

    missing_ranks = tuple(sorted(r for r in expected_ranks if r not in observed))
    if missing_ranks:
        problems.append(f"missing_hit_receipt_ranks:{list(missing_ranks)}")
    unexpected_ranks = tuple(sorted(r for r in observed if r not in expected_ranks))
    if unexpected_ranks:
        problems.append(f"unexpected_hit_receipt_ranks:{list(unexpected_ranks)}")
    all_target_shas = sorted({s for shas in per_rank_shas.values() for s in shas})
    measured_sha = all_target_shas[0] if len(all_target_shas) == 1 else None
    if len(all_target_shas) > 1:
        problems.append(f"conflicting_measured_loaded_shas_across_ranks:{all_target_shas}")

    return _ParsedHitReceipts(
        observed_ranks=tuple(sorted(observed)),
        missing_ranks=missing_ranks,
        per_rank_hits=tuple(sorted(per_rank_hits.items())),
        total_hits=sum(per_rank_hits.values()),
        per_rank_shas=tuple(sorted(per_rank_shas.items())),
        measured_sha=measured_sha,
        receipt_file_digests=tuple(sorted(file_digests.items())),
        per_rank_overlay_shas=tuple(sorted(overlay_shas.items())),
        candidate_dispatches_after_rollback=forbidden_dispatches,
        problems=tuple(dict.fromkeys(problems)),
    )


def evaluate_rollback_verification(
    *,
    rollback_receipt_path: Path | str,
    baseline_expected_sha256: str,
    baseline_metrics: ServingMetricsSnapshot,
    baseline_overlay_sha256: str,
    expected_ranks: Sequence[int],
    candidate_overlay_sha256: str | None = None,
    expected_candidate_kernel_id: str | None = None,
    candidate_expected_sha256: str | None = None,
    expected_comparison_id: str | None = None,
    expected_rollback_run_id: str | None = None,
    expected_request_stream_sha256: str | None = None,
    forbidden_run_ids: Sequence[str] = (),
    baseline_request_ids: Sequence[str] | frozenset[str] | None = None,
    expected_rollback_receipt_sha256: str | None = None,
    rollback_tolerance_pct: float = 0.03,
    max_error_rate_increase: float = 0.0,
    max_quality_drop: float = 0.0,
) -> RollbackVerification:
    """Independently verify rollback against frozen baseline overlay, ranks, comparison ID, and raw files.

    Fails closed when the rollback receipt or any referenced hit receipt / trial / overlay proof is
    missing, unreadable, tampered, or contradicts runtime baseline restoration.
    """
    base_sha = _normalize_sha64(baseline_expected_sha256, "baseline_expected_sha256")
    frozen_base_ov_sha = _normalize_sha64(baseline_overlay_sha256, "baseline_overlay_sha256")
    cand_ov_sha = (
        _normalize_sha64(candidate_overlay_sha256, "candidate_overlay_sha256")
        if candidate_overlay_sha256 is not None
        else None
    )
    if cand_ov_sha is not None and cand_ov_sha == frozen_base_ov_sha:
        raise ValueError("baseline_overlay_sha256 and candidate_overlay_sha256 must differ")
    cand_exp_sha = (
        _normalize_sha64(candidate_expected_sha256, "candidate_expected_sha256")
        if candidate_expected_sha256 is not None
        else None
    )
    exp_cand_kern: str | None = None
    if expected_candidate_kernel_id is not None:
        if type(expected_candidate_kernel_id) is not str or not expected_candidate_kernel_id.strip():
            raise ValueError("expected_candidate_kernel_id must be a nonempty string or None")
        exp_cand_kern = expected_candidate_kernel_id.strip()
    if not expected_ranks or any(type(r) is not int or r < 0 for r in expected_ranks):
        raise ValueError(
            "explicit_expected_ranks_required: expected_ranks must be a nonempty sequence of non-negative integers"
        )
    req_ranks: tuple[int, ...] = tuple(sorted(set(expected_ranks)))
    forb_runs = {r.strip() for r in forbidden_run_ids if isinstance(r, str) and r.strip()}
    base_req_id_set: frozenset[str] | None = (
        frozenset(r.strip() for r in baseline_request_ids if isinstance(r, str) and r.strip())
        if baseline_request_ids is not None
        else None
    )
    tol = _require_finite_num(rollback_tolerance_pct, "rollback_tolerance_pct", nonnegative=True)
    max_err_inc = _require_finite_num(max_error_rate_increase, "max_error_rate_increase", nonnegative=True)
    max_q_drop = _require_finite_num(max_quality_drop, "max_quality_drop", nonnegative=True)
    raw_path_str = str(rollback_receipt_path).strip() or "<empty>"

    def _fail_rollback(
        problems: Sequence[str],
        *,
        run_id: str = "unreadable",
        receipt_sha: str = "",
        measured_sha: str | None = None,
        rehits: int = 0,
        cand_dispatches: int = 0,
        overlay_restored: bool = False,
        quality_restored: bool = False,
        rb_metric: float | None = None,
        rb_trials_sha: str = "",
        manifest_file_sha: str = "",
        hit_digests: tuple[tuple[int, str], ...] = (),
        rb_metrics: ServingMetricsSnapshot | None = None,
        comp_id: str = "",
    ) -> RollbackVerification:
        return RollbackVerification(
            rollback_run_id=run_id,
            rollback_receipt_path=raw_path_str,
            baseline_expected_sha256=base_sha,
            rollback_measured_loaded_sha256=measured_sha,
            baseline_rehit_count=rehits,
            candidate_dispatches_after_rollback=cand_dispatches,
            overlay_files_restored=overlay_restored,
            state_and_quality_restored=quality_restored,
            baseline_metric=baseline_metrics.tpot_p50_ms,
            rollback_metric=rb_metric,
            rollback_tolerance_pct=tol,
            rollback_verified=False,
            problems=tuple(dict.fromkeys(problems)),
            rollback_receipt_sha256=receipt_sha,
            baseline_overlay_sha256=frozen_base_ov_sha,
            rollback_trials_sha256=rb_trials_sha,
            restored_overlay_manifest_sha256=manifest_file_sha,
            rollback_hit_receipt_digests=hit_digests,
            rollback_metrics=rb_metrics,
            comparison_id=comp_id,
        )

    try:
        resolved, data, receipt_sha = _read_bounded_bytes(rollback_receipt_path, label="rollback_receipt")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        return _fail_rollback((f"rollback_receipt_missing_or_unreadable:{exc}",))

    if expected_rollback_receipt_sha256 is not None:
        exp_rb_sha = _normalize_sha64(expected_rollback_receipt_sha256, "expected_rollback_receipt_sha256")
        if receipt_sha != exp_rb_sha:
            return _fail_rollback(
                (f"rollback_receipt_sha256_mismatch:measured={receipt_sha[:12]}!=expected={exp_rb_sha[:12]}",),
                receipt_sha=receipt_sha,
            )

    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _fail_rollback((f"rollback_receipt_invalid_json:{exc}",), receipt_sha=receipt_sha)
    if not isinstance(doc, Mapping):
        return _fail_rollback(("rollback_receipt_not_json_object",), receipt_sha=receipt_sha)
    if doc.get("schema") != SERVING_ROLLBACK_RECEIPT_SCHEMA:
        return _fail_rollback(
            (f"rollback_receipt_unexpected_schema:{doc.get('schema')!r}",),
            receipt_sha=receipt_sha,
        )

    run_id = doc.get("rollback_run_id")
    base_kernel = doc.get("baseline_kernel_id")
    cand_kernel = doc.get("candidate_kernel_id")
    if (
        type(run_id) is not str
        or not run_id.strip()
        or type(base_kernel) is not str
        or not base_kernel.strip()
        or type(cand_kernel) is not str
        or not cand_kernel.strip()
    ):
        return _fail_rollback(
            ("rollback_receipt_missing_required_identifiers",),
            run_id=str(run_id).strip() if isinstance(run_id, str) and run_id.strip() else "invalid",
            receipt_sha=receipt_sha,
        )
    clean_run_id = run_id.strip()
    if base_kernel.strip() == cand_kernel.strip():
        return _fail_rollback(
            ("rollback_receipt_baseline_and_candidate_kernel_identical",),
            run_id=clean_run_id,
            receipt_sha=receipt_sha,
        )

    problems: list[str] = []
    raw_doc_comp = doc.get("comparison_id")
    doc_comp_id = raw_doc_comp.strip() if isinstance(raw_doc_comp, str) and raw_doc_comp.strip() else ""
    if expected_comparison_id is not None and doc_comp_id != expected_comparison_id:
        problems.append(
            f"rollback_receipt_comparison_id_mismatch:expected={expected_comparison_id!r},got={doc_comp_id!r}"
        )
    if expected_rollback_run_id is not None and clean_run_id != expected_rollback_run_id:
        problems.append(
            f"rollback_receipt_run_id_mismatch:expected={expected_rollback_run_id!r},got={clean_run_id!r}"
        )
    if clean_run_id in forb_runs:
        problems.append(f"rollback_run_id_reuses_comparison_arm_run:{clean_run_id!r}")
    if exp_cand_kern is not None and cand_kernel.strip() != exp_cand_kern:
        problems.append(
            f"rollback_receipt_candidate_kernel_mismatch:got={cand_kernel.strip()}!=expected={exp_cand_kern}"
        )
    raw_doc_base_sha = doc.get("baseline_expected_sha256")
    if raw_doc_base_sha is not None:
        try:
            doc_base_sha = _normalize_sha64(str(raw_doc_base_sha), "rollback_receipt.baseline_expected_sha256")
            if doc_base_sha != base_sha:
                problems.append(f"rollback_receipt_baseline_sha_conflict:{doc_base_sha[:12]}!={base_sha[:12]}")
        except ValueError as exc:
            problems.append(f"rollback_receipt_invalid_baseline_sha:{exc}")

    # 1. Verify actual post-rollback per-rank hit receipts on disk.
    forbidden_kernels = [cand_kernel.strip()]
    if exp_cand_kern is not None and exp_cand_kern not in forbidden_kernels:
        forbidden_kernels.append(exp_cand_kern)
    raw_hit_paths = doc.get("hit_receipt_paths")
    hit_res: _ParsedHitReceipts | None = None
    if raw_hit_paths is None:
        problems.append("rollback_receipt_missing_hit_receipt_paths")
    else:
        try:
            raw_map = _normalize_rank_path_map(raw_hit_paths, "rollback.hit_receipt_paths")
            resolved_hit_map = {
                r: _resolve_relative_path(p, resolved.parent) for r, p in raw_map.items()
            }
            hit_res = _verify_per_rank_hit_receipts(
                resolved_hit_map,
                kernel_id=base_kernel.strip(),
                expected_sha256=base_sha,
                expected_ranks=req_ranks,
                expected_run_id=clean_run_id,
                allow_fallback=False,
                forbidden_kernel_ids=tuple(forbidden_kernels),
                forbidden_sha256=cand_exp_sha,
            )
            problems.extend(hit_res.problems)
        except ValueError as exc:
            problems.append(f"rollback_hit_receipt_paths_invalid:{exc}")

    measured_sha = hit_res.measured_sha if hit_res is not None else None
    rehit_count = hit_res.total_hits if hit_res is not None else 0
    cand_dispatches = hit_res.candidate_dispatches_after_rollback if hit_res is not None else 0
    hit_digests = hit_res.receipt_file_digests if hit_res is not None else ()
    if rehit_count < 1:
        problems.append("overlay_restore_only_without_runtime_baseline_rehit")
    if measured_sha is None:
        problems.append("rollback_missing_measured_loaded_sha256")
    elif measured_sha != base_sha:
        problems.append(f"rollback_loaded_sha_mismatch:measured={measured_sha[:12]}!=expected={base_sha[:12]}")
    if cand_dispatches > 0:
        problems.append(f"candidate_still_dispatched_after_rollback:{cand_dispatches}")

    # 2. Verify POSITIVE overlay restoration strictly against FROZEN baseline_overlay_sha256!
    overlay_restored = False
    raw_restored_manifest = doc.get("restored_overlay_manifest_path")
    expected_restored_ov = doc.get("expected_restored_overlay_sha256")
    if expected_restored_ov is not None:
        try:
            doc_exp_ov = _normalize_sha64(
                str(expected_restored_ov), "expected_restored_overlay_sha256"
            )
            if doc_exp_ov != frozen_base_ov_sha:
                problems.append(
                    f"rollback_receipt_expected_overlay_conflicts_with_frozen_baseline:"
                    f"{doc_exp_ov[:12]}!={frozen_base_ov_sha[:12]}"
                )
        except ValueError as exc:
            problems.append(f"invalid_expected_restored_overlay_sha256:{exc}")

    manifest_ok = True
    manifest_ov_sha: str | None = None
    manifest_file_sha = ""
    if raw_restored_manifest is not None:
        if type(raw_restored_manifest) is not str or not raw_restored_manifest.strip():
            manifest_ok = False
            problems.append("invalid_restored_overlay_manifest_path")
        else:
            m_path = _resolve_relative_path(raw_restored_manifest, resolved.parent)
            try:
                _, m_data, manifest_file_sha = _read_bounded_bytes(m_path, label="restored_overlay_manifest")
                m_doc = json.loads(m_data.decode("utf-8"))
                if not isinstance(m_doc, Mapping):
                    manifest_ok = False
                    problems.append("restored_overlay_manifest_not_json_object")
                else:
                    m_ov_sha = m_doc.get("overlay_sha256")
                    if type(m_ov_sha) is not str or not m_ov_sha.strip():
                        manifest_ok = False
                        problems.append("restored_overlay_manifest_missing_overlay_sha256")
                    else:
                        manifest_ov_sha = _normalize_sha64(m_ov_sha, "restored_overlay_manifest.overlay_sha256")
                        if cand_ov_sha is not None and manifest_ov_sha == cand_ov_sha:
                            manifest_ok = False
                            problems.append("restored_overlay_manifest_still_points_to_candidate_overlay")
                        if manifest_ov_sha != frozen_base_ov_sha:
                            manifest_ok = False
                            problems.append(
                                f"restored_overlay_manifest_sha_mismatch_with_frozen_baseline:"
                                f"observed={manifest_ov_sha[:12]}!=frozen_baseline={frozen_base_ov_sha[:12]}"
                            )
            except TimeoutError:
                raise
            except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                manifest_ok = False
                problems.append(f"restored_overlay_manifest_unreadable:{exc}")

    if hit_res is not None and hit_res.observed_ranks and not hit_res.missing_ranks and manifest_ok:
        receipt_ov_ok = True
        observed_restored_ovs: set[str] = set()
        for r, r_ov in hit_res.per_rank_overlay_shas:
            if r_ov is None:
                receipt_ov_ok = False
                problems.append(f"rank{r}:missing_restored_overlay_sha256_in_hit_receipt")
                continue
            try:
                norm_r_ov = _normalize_sha64(r_ov, f"rank{r}.overlay_sha256")
            except ValueError as exc:
                receipt_ov_ok = False
                problems.append(f"rank{r}:invalid_restored_overlay_sha256:{exc}")
                continue
            observed_restored_ovs.add(norm_r_ov)
            if cand_ov_sha is not None and norm_r_ov == cand_ov_sha:
                receipt_ov_ok = False
                problems.append(f"rank{r}:candidate_overlay_still_active_after_rollback")
            if norm_r_ov != frozen_base_ov_sha:
                receipt_ov_ok = False
                problems.append(
                    f"rank{r}:restored_overlay_sha_mismatch_with_frozen_baseline:"
                    f"observed={norm_r_ov[:12]}!=frozen_baseline={frozen_base_ov_sha[:12]}"
                )
            if manifest_ov_sha is not None and norm_r_ov != manifest_ov_sha:
                receipt_ov_ok = False
                problems.append(f"rank{r}:restored_overlay_sha_mismatch_with_manifest")
        if len(observed_restored_ovs) > 1:
            receipt_ov_ok = False
            problems.append(f"inconsistent_restored_overlay_sha256_across_ranks:{sorted(observed_restored_ovs)}")
        elif not observed_restored_ovs:
            receipt_ov_ok = False
            problems.append("missing_observed_restored_overlay_sha256")
        overlay_restored = receipt_ov_ok and observed_restored_ovs == {frozen_base_ov_sha}
    if not overlay_restored:
        problems.append("overlay_files_not_restored")

    # 3. Verify post-rollback client trials file on disk (capture measured SHA & full metrics for R2-15!).
    raw_rb_trials = doc.get("rollback_trials_path")
    rb_metric: float | None = None
    rb_trials_sha = ""
    rb_metrics: ServingMetricsSnapshot | None = None
    quality_restored = False
    if type(raw_rb_trials) is not str or not raw_rb_trials.strip():
        problems.append("rollback_receipt_missing_rollback_trials_path")
    else:
        rb_trials_path = _resolve_relative_path(raw_rb_trials, resolved.parent)
        raw_exp_trials_sha = doc.get("rollback_trials_sha256")
        try:
            rb_parsed = parse_serving_client_trials_evidence(
                rb_trials_path,
                expected_sha256=str(raw_exp_trials_sha) if isinstance(raw_exp_trials_sha, str) else None,
                expected_run_id=clean_run_id,
                expected_comparison_id=expected_comparison_id,
                expected_request_stream_sha256=expected_request_stream_sha256,
                require_pair_order=False,
            )
            rb_metrics = rb_parsed.metrics
            rb_trials_sha = rb_parsed.sha256
            if base_req_id_set is not None and not set(rb_parsed.request_ids).issubset(base_req_id_set):
                problems.append("rollback_trials_request_ids_outside_baseline_stream")
            rb_metric = rb_metrics.tpot_p50_ms
            rel_drift = abs(rb_metric - baseline_metrics.tpot_p50_ms) / baseline_metrics.tpot_p50_ms
            if rel_drift > tol + 1e-12:
                problems.append(
                    f"rollback_metric_outside_tolerance:drift={rel_drift:.4f}>tol={tol:.4f}"
                )
            err_ok = rb_metrics.error_rate <= baseline_metrics.error_rate + max_err_inc + 1e-12
            qual_ok = rb_metrics.task_quality_score >= baseline_metrics.task_quality_score - max_q_drop - 1e-12
            quality_restored = err_ok and qual_ok
            if not quality_restored:
                problems.append("rollback_state_or_quality_not_restored")
        except ValueError as exc:
            problems.append(f"rollback_client_trials_invalid:{exc}")

    return RollbackVerification(
        rollback_run_id=clean_run_id,
        rollback_receipt_path=str(resolved),
        baseline_expected_sha256=base_sha,
        rollback_measured_loaded_sha256=measured_sha,
        baseline_rehit_count=rehit_count,
        candidate_dispatches_after_rollback=cand_dispatches,
        overlay_files_restored=overlay_restored,
        state_and_quality_restored=quality_restored,
        baseline_metric=baseline_metrics.tpot_p50_ms,
        rollback_metric=rb_metric,
        rollback_tolerance_pct=tol,
        rollback_verified=not problems,
        problems=tuple(dict.fromkeys(problems)),
        rollback_receipt_sha256=receipt_sha,
        baseline_overlay_sha256=frozen_base_ov_sha,
        rollback_trials_sha256=rb_trials_sha,
        restored_overlay_manifest_sha256=manifest_file_sha,
        rollback_hit_receipt_digests=hit_digests,
        rollback_metrics=rb_metrics,
        comparison_id=doc_comp_id,
    )


@dataclass(frozen=True, slots=True)
class _NormalizedServingRequest:
    comparison_manifest: ServingComparisonManifest
    comparison_manifest_digest: str
    campaign_id: str
    node_id: str | None
    acceptance_id: str | None
    baseline_exp_id: str
    candidate_exp_id: str
    build_purpose: Literal["release"]
    launch_command_sha256: str
    baseline_overlay_sha256: str
    overlay_sha256: str
    weights_sha256: str
    state_format: str
    request_stream_sha256: str
    candidate_kernel_id: str
    candidate_expected_sha256: str
    baseline_expected_sha256: str
    baseline_metrics: ServingMetricsSnapshot
    candidate_metrics: ServingMetricsSnapshot
    baseline_trials_sha256: str
    candidate_trials_sha256: str
    baseline_traces: tuple[tuple[int, _ParsedServingTrace], ...]
    candidate_traces: tuple[tuple[int, _ParsedServingTrace], ...]
    provenance: HostGapProvenance
    baseline_steps: tuple[StepWorkloadSignature, ...]
    candidate_steps: tuple[StepWorkloadSignature, ...]
    workload_digest: str
    expected_ranks: tuple[int, ...]
    hit_result: _ParsedHitReceipts
    rollback: RollbackVerification | None
    local_speedup_x: float | None
    evidence_digests: tuple[tuple[str, str], ...]
    canonical_request_digest: str
    thresholds: tuple[tuple[str, object], ...]
    pre_problems: tuple[str, ...]


def _verify_cross_arm_client_trials(
    baseline_trials: ParsedServingClientTrials,
    candidate_trials: ParsedServingClientTrials,
) -> list[str]:
    """Verify matched client request_id sets and balanced temporal AB/BA ordering across arms (R2-11)."""
    errs: list[str] = []
    b_map = {req_id: (order, start_ts, end_ts) for req_id, order, start_ts, end_ts, _ in baseline_trials.trial_records}
    c_map = {req_id: (order, start_ts, end_ts) for req_id, order, start_ts, end_ts, _ in candidate_trials.trial_records}
    b_keys = set(b_map)
    c_keys = set(c_map)
    if b_keys != c_keys:
        missing_in_cand = sorted(b_keys - c_keys)[:5]
        extra_in_cand = sorted(c_keys - b_keys)[:5]
        errs.append(
            f"client_trial_request_id_set_mismatch:missing_in_cand={missing_in_cand}:extra_in_cand={extra_in_cand}"
        )
        return errs

    ab_count = 0
    ba_count = 0
    for req_id in sorted(b_keys):
        b_order, b_start, b_end = b_map[req_id]
        c_order, c_start, c_end = c_map[req_id]
        if b_order not in ("AB", "BA") or c_order not in ("AB", "BA"):
            errs.append(f"client_trial_missing_pair_order:{req_id}")
            continue
        if b_order != c_order:
            errs.append(f"client_trial_pair_order_mismatch:{req_id}:baseline={b_order}!=candidate={c_order}")
            continue
        if b_order == "AB":
            ab_count += 1
            if b_end > c_start + 1e-6:
                errs.append(
                    f"client_trial_ab_temporal_order_violated:{req_id}:baseline_end={b_end:.6f}>candidate_start={c_start:.6f}"
                )
        else:
            ba_count += 1
            if c_end > b_start + 1e-6:
                errs.append(
                    f"client_trial_ba_temporal_order_violated:{req_id}:candidate_end={c_end:.6f}>baseline_start={b_start:.6f}"
                )
    if ab_count < 1 or ba_count < 1 or abs(ab_count - ba_count) > 1:
        errs.append(f"client_trial_unbalanced_ab_ba_arms:AB={ab_count}:BA={ba_count}")
    return errs


def _resolve_frozen_comparison_manifest(
    *,
    comparison_manifest: ServingComparisonManifest | None,
    comparison_id: str | None,
    campaign_id: str,
    baseline_exp_id: str,
    candidate_exp_id: str,
    baseline_run_id: str | None,
    candidate_run_id: str | None,
    rollback_run_id: str | None,
    launch_command_sha256: str,
    baseline_overlay_sha256: str | None,
    overlay_sha256: str,
    weights_sha256: str,
    state_format: str,
    request_stream_sha256: str,
    expected_ranks: Sequence[int] | None,
    candidate_kernel_id: str,
    baseline_expected_sha256: str,
    candidate_expected_sha256: str,
) -> ServingComparisonManifest:
    """Freeze and validate the ServingComparisonManifest BEFORE evaluating any evidence (R2-11)."""
    clean_camp = validate_artifact_id(campaign_id)
    clean_base = validate_artifact_id(baseline_exp_id)
    clean_cand = validate_artifact_id(candidate_exp_id)
    if clean_base == clean_cand:
        raise ValueError("baseline_exp_id and candidate_exp_id must be distinct")
    norm_launch = _normalize_sha64(launch_command_sha256, "launch_command_sha256")
    norm_cand_ov = _normalize_sha64(overlay_sha256, "overlay_sha256")
    norm_weights = _normalize_sha64(weights_sha256, "weights_sha256")
    norm_stream = _normalize_sha64(request_stream_sha256, "request_stream_sha256")
    norm_base_sha = _normalize_sha64(baseline_expected_sha256, "baseline_expected_sha256")
    norm_cand_sha = _normalize_sha64(candidate_expected_sha256, "candidate_expected_sha256")
    if type(candidate_kernel_id) is not str or not candidate_kernel_id.strip():
        raise ValueError("candidate_kernel_id must be a nonempty string")
    if type(state_format) is not str or not state_format.strip():
        raise ValueError("state_format must be a nonempty string")
    clean_kern = candidate_kernel_id.strip()
    clean_state = state_format.strip()

    if comparison_manifest is not None:
        if not isinstance(comparison_manifest, ServingComparisonManifest):
            raise ValueError("comparison_manifest must be a ServingComparisonManifest")
        m = comparison_manifest
        checks: tuple[tuple[str, object, object], ...] = (
            ("campaign_id", m.campaign_id, clean_camp),
            ("baseline_exp_id", m.baseline_exp_id, clean_base),
            ("candidate_exp_id", m.candidate_exp_id, clean_cand),
            ("launch_command_sha256", m.launch_command_sha256, norm_launch),
            ("candidate_overlay_sha256", m.candidate_overlay_sha256, norm_cand_ov),
            ("weights_sha256", m.weights_sha256, norm_weights),
            ("state_format", m.state_format, clean_state),
            ("request_stream_sha256", m.request_stream_sha256, norm_stream),
            ("candidate_kernel_id", m.candidate_kernel_id, clean_kern),
            ("baseline_expected_sha256", m.baseline_expected_sha256, norm_base_sha),
            ("candidate_expected_sha256", m.candidate_expected_sha256, norm_cand_sha),
        )
        for field_name, m_val, arg_val in checks:
            if m_val != arg_val:
                raise ValueError(
                    f"comparison_manifest_conflict:{field_name}:manifest={m_val!r}!=arg={arg_val!r}"
                )
        if comparison_id is not None and comparison_id.strip() != m.comparison_id:
            raise ValueError("comparison_manifest_conflict:comparison_id")
        if baseline_run_id is not None and baseline_run_id.strip() != m.baseline_run_id:
            raise ValueError("comparison_manifest_conflict:baseline_run_id")
        if candidate_run_id is not None and candidate_run_id.strip() != m.candidate_run_id:
            raise ValueError("comparison_manifest_conflict:candidate_run_id")
        if rollback_run_id is not None and m.rollback_run_id is not None and rollback_run_id.strip() != m.rollback_run_id:
            raise ValueError("comparison_manifest_conflict:rollback_run_id")
        if baseline_overlay_sha256 is not None:
            norm_base_ov = _normalize_sha64(baseline_overlay_sha256, "baseline_overlay_sha256")
            if norm_base_ov != m.baseline_overlay_sha256:
                raise ValueError("comparison_manifest_conflict:baseline_overlay_sha256")
        if expected_ranks is not None:
            if not expected_ranks or any(type(r) is not int or r < 0 for r in expected_ranks):
                raise ValueError("expected_ranks must be a nonempty sequence of non-negative integers")
            if tuple(sorted(set(expected_ranks))) != m.expected_ranks:
                raise ValueError("comparison_manifest_conflict:expected_ranks")
        return m

    if expected_ranks is None or not expected_ranks or any(type(r) is not int or r < 0 for r in expected_ranks):
        raise ValueError(
            "explicit_expected_ranks_required: expected_ranks must be frozen before evaluation "
            "and cannot be inferred from evaluated evidence"
        )
    if type(baseline_run_id) is not str or not baseline_run_id.strip():
        raise ValueError("explicit_baseline_run_id_required: baseline_run_id must be frozen before verification")
    if type(candidate_run_id) is not str or not candidate_run_id.strip():
        raise ValueError("explicit_candidate_run_id_required: candidate_run_id must be frozen before verification")
    if baseline_overlay_sha256 is None or type(baseline_overlay_sha256) is not str or not baseline_overlay_sha256.strip():
        raise ValueError(
            "explicit_baseline_overlay_sha256_required: baseline_overlay_sha256 must be frozen before rollback verification"
        )
    if type(comparison_id) is not str or not comparison_id.strip():
        raise ValueError("explicit_comparison_id_required: comparison_id must be frozen before verification")
    norm_base_ov = _normalize_sha64(baseline_overlay_sha256, "baseline_overlay_sha256")
    req_ranks = tuple(sorted(set(int(r) for r in expected_ranks)))
    return ServingComparisonManifest(
        comparison_id=comparison_id.strip(),
        campaign_id=clean_camp,
        baseline_exp_id=clean_base,
        candidate_exp_id=clean_cand,
        baseline_run_id=baseline_run_id.strip(),
        candidate_run_id=candidate_run_id.strip(),
        rollback_run_id=rollback_run_id.strip() if isinstance(rollback_run_id, str) and rollback_run_id.strip() else None,
        launch_command_sha256=norm_launch,
        baseline_overlay_sha256=norm_base_ov,
        candidate_overlay_sha256=norm_cand_ov,
        weights_sha256=norm_weights,
        state_format=clean_state,
        request_stream_sha256=norm_stream,
        expected_ranks=req_ranks,
        candidate_kernel_id=clean_kern,
        baseline_expected_sha256=norm_base_sha,
        candidate_expected_sha256=norm_cand_sha,
    )


def _normalize_serving_acceptance_inputs(
    *,
    campaign_id: str,
    baseline_exp_id: str,
    candidate_exp_id: str,
    launch_command_sha256: str,
    overlay_sha256: str,
    weights_sha256: str,
    state_format: str,
    request_stream_sha256: str,
    baseline_trials_path: Path | str,
    candidate_trials_path: Path | str,
    baseline_trace_paths: Mapping[int, Path | str] | Path | str,
    candidate_trace_paths: Mapping[int, Path | str] | Path | str,
    candidate_hit_receipt_paths: Mapping[int, Path | str] | Path | str,
    candidate_kernel_id: str,
    candidate_expected_sha256: str,
    baseline_expected_sha256: str,
    comparison_manifest: ServingComparisonManifest | None = None,
    comparison_id: str | None = None,
    baseline_run_id: str | None = None,
    candidate_run_id: str | None = None,
    rollback_run_id: str | None = None,
    baseline_overlay_sha256: str | None = None,
    rollback_receipt_path: Path | str | None = None,
    expected_baseline_trials_sha256: str | None = None,
    expected_candidate_trials_sha256: str | None = None,
    expected_baseline_trace_sha256s: Mapping[int, str] | None = None,
    expected_candidate_trace_sha256s: Mapping[int, str] | None = None,
    expected_rollback_receipt_sha256: str | None = None,
    baseline_steps: Sequence[StepWorkloadSignature] | None = None,
    candidate_steps: Sequence[StepWorkloadSignature] | None = None,
    expected_ranks: Sequence[int] | None = None,
    local_speedup_x: float | None = None,
    build_purpose: PersistedBuildPurposeTag | None = None,
    node_id: str | None = None,
    acceptance_id: str | None = None,
    max_latency_regression_pct: float = 0.0,
    max_tail_regression_pct: float = 0.02,
    max_throughput_regression_pct: float = 0.0,
    max_error_rate_increase: float = 0.0,
    max_hbm_increase_bytes: int | None = None,
    max_quality_drop: float = 0.0,
    rollback_tolerance_pct: float = 0.03,
) -> _NormalizedServingRequest:
    """Freeze ServingComparisonManifest, read/validate/hash ALL raw serving evidence BEFORE verdict."""
    resolved_purpose: PersistedBuildPurposeTag = "unknown" if build_purpose is None else build_purpose
    if resolved_purpose not in VALID_PERSISTED_BUILD_PURPOSE_TAGS:
        raise ValueError(f"unknown build_purpose: {build_purpose!r}")
    if resolved_purpose in NON_PROMOTABLE_PURPOSES:
        raise ValueError(
            f"diagnostic build_purpose {resolved_purpose!r} is strictly blocked from serving AB/BA promotion"
        )
    if resolved_purpose != "release":
        raise ValueError(
            f"missing_or_unknown_build_purpose: serving AB/BA evaluation requires explicit "
            f"build_purpose='release' (got {resolved_purpose!r})"
        )
    if local_speedup_x is not None:
        _require_finite_num(local_speedup_x, "local_speedup_x", positive=True)
    max_lat = _require_finite_num(max_latency_regression_pct, "max_latency_regression_pct", nonnegative=True)
    max_tail = _require_finite_num(max_tail_regression_pct, "max_tail_regression_pct", nonnegative=True)
    max_tp = _require_finite_num(max_throughput_regression_pct, "max_throughput_regression_pct", nonnegative=True)
    max_err = _require_finite_num(max_error_rate_increase, "max_error_rate_increase", nonnegative=True)
    max_qual = _require_finite_num(max_quality_drop, "max_quality_drop", nonnegative=True)
    rb_tol = _require_finite_num(rollback_tolerance_pct, "rollback_tolerance_pct", nonnegative=True)
    if max_hbm_increase_bytes is not None and (type(max_hbm_increase_bytes) is not int or max_hbm_increase_bytes < 0):
        raise ValueError("max_hbm_increase_bytes must be a non-negative integer or None")

    # 0. Freeze ServingComparisonManifest BEFORE parsing or verifying any evidence file (R2-11)!
    manifest = _resolve_frozen_comparison_manifest(
        comparison_manifest=comparison_manifest,
        comparison_id=comparison_id,
        campaign_id=campaign_id,
        baseline_exp_id=baseline_exp_id,
        candidate_exp_id=candidate_exp_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        rollback_run_id=rollback_run_id,
        launch_command_sha256=launch_command_sha256,
        baseline_overlay_sha256=baseline_overlay_sha256,
        overlay_sha256=overlay_sha256,
        weights_sha256=weights_sha256,
        state_format=state_format,
        request_stream_sha256=request_stream_sha256,
        expected_ranks=expected_ranks,
        candidate_kernel_id=candidate_kernel_id,
        baseline_expected_sha256=baseline_expected_sha256,
        candidate_expected_sha256=candidate_expected_sha256,
    )
    manifest_digest = manifest.manifest_digest()
    clean_camp = manifest.campaign_id
    clean_base = manifest.baseline_exp_id
    clean_cand = manifest.candidate_exp_id
    clean_node = validate_artifact_id(node_id) if node_id is not None else None
    clean_aid = validate_artifact_id(acceptance_id) if acceptance_id is not None else None
    norm_launch = manifest.launch_command_sha256
    norm_base_ov = manifest.baseline_overlay_sha256
    norm_overlay = manifest.candidate_overlay_sha256
    norm_weights = manifest.weights_sha256
    norm_stream = manifest.request_stream_sha256
    cand_exp_sha = manifest.candidate_expected_sha256
    base_exp_sha = manifest.baseline_expected_sha256
    clean_kern = manifest.candidate_kernel_id
    clean_state_fmt = manifest.state_format
    req_ranks = manifest.expected_ranks

    pre_problems: list[str] = []

    # 1. Recompute baseline & candidate serving metrics strictly from raw client trial files,
    #    bound to frozen run IDs, comparison ID, request_id sets, immutable timestamps, and AB/BA order!
    b_parsed_trials = parse_serving_client_trials_evidence(
        baseline_trials_path,
        expected_sha256=expected_baseline_trials_sha256,
        expected_run_id=manifest.baseline_run_id,
        expected_comparison_id=manifest.comparison_id,
        expected_request_stream_sha256=norm_stream,
        require_pair_order=True,
    )
    c_parsed_trials = parse_serving_client_trials_evidence(
        candidate_trials_path,
        expected_sha256=expected_candidate_trials_sha256,
        expected_run_id=manifest.candidate_run_id,
        expected_comparison_id=manifest.comparison_id,
        expected_request_stream_sha256=norm_stream,
        require_pair_order=True,
    )
    b_metrics, b_trials_sha, b_trial_count = (
        b_parsed_trials.metrics,
        b_parsed_trials.sha256,
        b_parsed_trials.trial_count,
    )
    c_metrics, c_trials_sha, c_trial_count = (
        c_parsed_trials.metrics,
        c_parsed_trials.sha256,
        c_parsed_trials.trial_count,
    )
    if b_trials_sha == c_trials_sha:
        raise ValueError("baseline and candidate raw client trials files have identical SHA-256")
    pre_problems.extend(_verify_cross_arm_client_trials(b_parsed_trials, c_parsed_trials))

    # 2. Parse actual per-rank device trace CSVs bound strictly to frozen baseline_run_id / candidate_run_id!
    b_trace_map = _normalize_rank_path_map(baseline_trace_paths, "baseline_trace_paths")
    c_trace_map = _normalize_rank_path_map(candidate_trace_paths, "candidate_trace_paths")
    hit_map = _normalize_rank_path_map(candidate_hit_receipt_paths, "candidate_hit_receipt_paths")

    exp_b_trace_shas = dict(expected_baseline_trace_sha256s or {})
    exp_c_trace_shas = dict(expected_candidate_trace_sha256s or {})

    parsed_b_traces: dict[int, _ParsedServingTrace] = {}
    parsed_c_traces: dict[int, _ParsedServingTrace] = {}

    for r in sorted(set(b_trace_map) & set(c_trace_map)):
        if exp_b_trace_shas.get(r) is None and exp_c_trace_shas.get(r) is None:
            bp = b_trace_map[r]
            cp = c_trace_map[r]
            if (
                bp.is_file()
                and cp.is_file()
                and hashlib.sha256(bp.read_bytes()).hexdigest() == hashlib.sha256(cp.read_bytes()).hexdigest()
            ):
                raise ValueError(
                    f"hand_filled_host_gap_rejected: rank {r} baseline and candidate trace files are identical"
                )

    for r, p in b_trace_map.items():
        parsed_b_traces[r] = _parse_serving_trace_csv_file(
            p,
            rank_hint=r,
            expected_sha256=exp_b_trace_shas.get(r),
            expected_run_id=manifest.baseline_run_id,
            expected_comparison_id=manifest.comparison_id,
        )
    for r, p in c_trace_map.items():
        parsed_c_traces[r] = _parse_serving_trace_csv_file(
            p,
            rank_hint=r,
            expected_sha256=exp_c_trace_shas.get(r),
            expected_run_id=manifest.candidate_run_id,
            expected_comparison_id=manifest.comparison_id,
        )

    missing_b_trace_ranks = [r for r in req_ranks if r not in parsed_b_traces]
    missing_c_trace_ranks = [r for r in req_ranks if r not in parsed_c_traces]
    extra_b_trace_ranks = [r for r in parsed_b_traces if r not in req_ranks]
    extra_c_trace_ranks = [r for r in parsed_c_traces if r not in req_ranks]
    if missing_b_trace_ranks:
        pre_problems.append(f"missing_baseline_trace_ranks:{missing_b_trace_ranks}")
    if missing_c_trace_ranks:
        pre_problems.append(f"missing_candidate_trace_ranks:{missing_c_trace_ranks}")
    if extra_b_trace_ranks:
        pre_problems.append(f"unexpected_baseline_trace_ranks:{extra_b_trace_ranks}")
    if extra_c_trace_ranks:
        pre_problems.append(f"unexpected_candidate_trace_ranks:{extra_c_trace_ranks}")

    common_trace_ranks = sorted(set(parsed_b_traces) & set(parsed_c_traces))
    if not common_trace_ranks:
        raise ValueError("serving acceptance requires at least one matched rank with readable baseline & candidate traces")

    for r in common_trace_ranks:
        if parsed_b_traces[r].sha256 == parsed_c_traces[r].sha256:
            raise ValueError(f"hand_filled_host_gap_rejected: rank {r} baseline and candidate trace files are identical")

    # Select worst-case rank span delta (or rank 0 when single rank) for net wall & host-gap provenance.
    worst_rank = max(
        common_trace_ranks,
        key=lambda r: (
            parsed_c_traces[r].span_us - parsed_b_traces[r].span_us,
            parsed_c_traces[r].host_gap_us - parsed_b_traces[r].host_gap_us,
            -r,
        ),
    )
    b_worst = parsed_b_traces[worst_rank]
    c_worst = parsed_c_traces[worst_rank]
    combined_b_trace_sha = (
        b_worst.sha256
        if len(parsed_b_traces) == 1
        else _canonical_sha256([(r, t.sha256) for r, t in sorted(parsed_b_traces.items())])
    )
    combined_c_trace_sha = (
        c_worst.sha256
        if len(parsed_c_traces) == 1
        else _canonical_sha256([(r, t.sha256) for r, t in sorted(parsed_c_traces.items())])
    )
    provenance = HostGapProvenance(
        source="measured_trace_timestamps",
        baseline_trace_sha256=combined_b_trace_sha,
        candidate_trace_sha256=combined_c_trace_sha,
        baseline_span_us=b_worst.span_us,
        baseline_kernel_union_us=b_worst.kernel_union_us,
        candidate_span_us=c_worst.span_us,
        candidate_kernel_union_us=c_worst.kernel_union_us,
        baseline_first_start_us=b_worst.first_start_us,
        baseline_last_end_us=b_worst.last_end_us,
        candidate_first_start_us=c_worst.first_start_us,
        candidate_last_end_us=c_worst.last_end_us,
        baseline_trace_path=b_worst.path,
        candidate_trace_path=c_worst.path,
    )

    # 3. Extract step workload signatures STRICTLY from raw trace CSVs (never trust unverified caller steps).
    for r, tr in sorted(parsed_b_traces.items()):
        if not tr.step_signatures:
            pre_problems.append(f"missing_trace_step_workload_metadata:baseline:rank{r}")
    for r, tr in sorted(parsed_c_traces.items()):
        if not tr.step_signatures:
            pre_problems.append(f"missing_trace_step_workload_metadata:candidate:rank{r}")

    trace_b_steps = tuple(
        sig for r in sorted(parsed_b_traces) for sig in parsed_b_traces[r].step_signatures
    )
    trace_c_steps = tuple(
        sig for r in sorted(parsed_c_traces) for sig in parsed_c_traces[r].step_signatures
    )
    if baseline_steps is not None:
        if not trace_b_steps:
            pre_problems.append("caller_baseline_steps_unverified_missing_trace_step_metadata")
        elif tuple(baseline_steps) != trace_b_steps:
            pre_problems.append("baseline_steps_contradict_raw_trace_csv")
    eff_b_steps = trace_b_steps

    if candidate_steps is not None:
        if not trace_c_steps:
            pre_problems.append("caller_candidate_steps_unverified_missing_trace_step_metadata")
        elif tuple(candidate_steps) != trace_c_steps:
            pre_problems.append("candidate_steps_contradict_raw_trace_csv")
    eff_c_steps = trace_c_steps

    workload_digest = _canonical_sha256(
        {
            "schema": "mindie-serving-workload-digest/1",
            "request_stream_sha256": norm_stream,
            "state_format": clean_state_fmt,
            "weights_sha256": norm_weights,
            "expected_ranks": list(req_ranks),
            "baseline_steps": [asdict(s) for s in sorted(eff_b_steps, key=lambda x: (x.rank, x.step_id))],
            "candidate_steps": [asdict(s) for s in sorted(eff_c_steps, key=lambda x: (x.rank, x.step_id))],
        }
    )

    # 4. Verify actual per-rank candidate hit receipts on disk bound to frozen candidate_run_id & overlay!
    hit_res = _verify_per_rank_hit_receipts(
        hit_map,
        kernel_id=clean_kern,
        expected_sha256=cand_exp_sha,
        expected_ranks=req_ranks,
        expected_overlay_sha256=norm_overlay,
        expected_run_id=manifest.candidate_run_id,
        allow_fallback=False,
    )

    # 5. Verify actual rollback receipt & ALL transitive post-rollback evidence bound to frozen baseline overlay!
    rollback_obj: RollbackVerification | None = None
    if rollback_receipt_path is not None:
        rollback_obj = evaluate_rollback_verification(
            rollback_receipt_path=rollback_receipt_path,
            baseline_expected_sha256=base_exp_sha,
            baseline_metrics=b_metrics,
            baseline_overlay_sha256=norm_base_ov,
            expected_ranks=req_ranks,
            candidate_overlay_sha256=norm_overlay,
            expected_candidate_kernel_id=clean_kern,
            candidate_expected_sha256=cand_exp_sha,
            expected_comparison_id=manifest.comparison_id,
            expected_rollback_run_id=manifest.rollback_run_id,
            expected_request_stream_sha256=norm_stream,
            forbidden_run_ids=(manifest.baseline_run_id, manifest.candidate_run_id),
            baseline_request_ids=b_parsed_trials.request_ids,
            expected_rollback_receipt_sha256=expected_rollback_receipt_sha256,
            rollback_tolerance_pct=rb_tol,
            max_error_rate_increase=max_err,
            max_quality_drop=max_qual,
        )

    evidence_digests: list[tuple[str, str]] = [
        ("comparison_manifest_sha256", manifest_digest),
        ("baseline_trials_sha256", b_trials_sha),
        ("candidate_trials_sha256", c_trials_sha),
    ]
    for r, tr in sorted(parsed_b_traces.items()):
        evidence_digests.append((f"baseline_trace_rank{r}_sha256", tr.sha256))
    for r, tr in sorted(parsed_c_traces.items()):
        evidence_digests.append((f"candidate_trace_rank{r}_sha256", tr.sha256))
    for r, h_sha in hit_res.receipt_file_digests:
        evidence_digests.append((f"candidate_hit_receipt_rank{r}_sha256", h_sha))
    if rollback_obj is not None:
        if rollback_obj.rollback_receipt_sha256:
            evidence_digests.append(("rollback_receipt_sha256", rollback_obj.rollback_receipt_sha256))
        if rollback_obj.rollback_trials_sha256:
            evidence_digests.append(("rollback_trials_sha256", rollback_obj.rollback_trials_sha256))
        if rollback_obj.restored_overlay_manifest_sha256:
            evidence_digests.append(
                ("rollback_restored_overlay_manifest_sha256", rollback_obj.restored_overlay_manifest_sha256)
            )
        for r, rb_h_sha in rollback_obj.rollback_hit_receipt_digests:
            evidence_digests.append((f"rollback_hit_receipt_rank{r}_sha256", rb_h_sha))

    thresholds: tuple[tuple[str, object], ...] = (
        ("max_latency_regression_pct", max_lat),
        ("max_tail_regression_pct", max_tail),
        ("max_throughput_regression_pct", max_tp),
        ("max_error_rate_increase", max_err),
        ("max_hbm_increase_bytes", max_hbm_increase_bytes),
        ("max_quality_drop", max_qual),
        ("rollback_tolerance_pct", rb_tol),
    )

    # R2-15: Compute COMPLETE canonical transitive request idempotency digest BEFORE deriving verdict!
    canonical_request_digest = _canonical_sha256(
        {
            "schema": "mindie-serving-ab-req/3",
            "comparison_manifest": manifest.to_dict(),
            "comparison_manifest_digest": manifest_digest,
            "campaign_id": clean_camp,
            "node_id": clean_node,
            "baseline_exp_id": clean_base,
            "candidate_exp_id": clean_cand,
            "build_purpose": "release",
            "launch_command_sha256": norm_launch,
            "baseline_overlay_sha256": norm_base_ov,
            "overlay_sha256": norm_overlay,
            "weights_sha256": norm_weights,
            "state_format": clean_state_fmt,
            "request_stream_sha256": norm_stream,
            "candidate_kernel_id": clean_kern,
            "candidate_expected_sha256": cand_exp_sha,
            "candidate_measured_loaded_sha256": hit_res.measured_sha,
            "candidate_hit_count": hit_res.total_hits,
            "per_rank_candidate_hits": [list(pair) for pair in hit_res.per_rank_hits],
            "per_rank_candidate_shas": [[r, list(shas)] for r, shas in hit_res.per_rank_shas],
            "baseline_expected_sha256": base_exp_sha,
            "expected_ranks": list(req_ranks),
            "observed_ranks": list(hit_res.observed_ranks),
            "local_speedup_x": local_speedup_x,
            "baseline_trial_count": b_trial_count,
            "candidate_trial_count": c_trial_count,
            "baseline_trials_sha256": b_trials_sha,
            "candidate_trials_sha256": c_trials_sha,
            "baseline_metrics": asdict(b_metrics),
            "candidate_metrics": asdict(c_metrics),
            "baseline_trace_sha256s": [[r, tr.sha256] for r, tr in sorted(parsed_b_traces.items())],
            "candidate_trace_sha256s": [[r, tr.sha256] for r, tr in sorted(parsed_c_traces.items())],
            "candidate_hit_receipt_sha256s": [[r, h_sha] for r, h_sha in hit_res.receipt_file_digests],
            "baseline_steps": [asdict(s) for s in sorted(eff_b_steps, key=lambda x: (x.rank, x.step_id))],
            "candidate_steps": [asdict(s) for s in sorted(eff_c_steps, key=lambda x: (x.rank, x.step_id))],
            "workload_digest": workload_digest,
            "evidence_digests": [list(pair) for pair in evidence_digests],
            "rollback_input": (
                {
                    "rollback_receipt_path": str(rollback_receipt_path),
                    "rollback_receipt_sha256": rollback_obj.rollback_receipt_sha256,
                    "rollback_trials_sha256": rollback_obj.rollback_trials_sha256,
                    "restored_overlay_manifest_sha256": rollback_obj.restored_overlay_manifest_sha256,
                    "rollback_hit_receipt_digests": [
                        [r, h_sha] for r, h_sha in rollback_obj.rollback_hit_receipt_digests
                    ],
                    "rollback_run_id": rollback_obj.rollback_run_id,
                    "comparison_id": rollback_obj.comparison_id,
                    "baseline_overlay_sha256": rollback_obj.baseline_overlay_sha256,
                    "baseline_expected_sha256": rollback_obj.baseline_expected_sha256,
                    "rollback_measured_loaded_sha256": rollback_obj.rollback_measured_loaded_sha256,
                    "baseline_rehit_count": rollback_obj.baseline_rehit_count,
                    "candidate_dispatches_after_rollback": rollback_obj.candidate_dispatches_after_rollback,
                    "overlay_files_restored": rollback_obj.overlay_files_restored,
                    "state_and_quality_restored": rollback_obj.state_and_quality_restored,
                    "rollback_metric": rollback_obj.rollback_metric,
                    "rollback_metrics": (
                        asdict(rollback_obj.rollback_metrics)
                        if rollback_obj.rollback_metrics is not None
                        else None
                    ),
                    "rollback_verified": rollback_obj.rollback_verified,
                    "problems": list(rollback_obj.problems),
                }
                if rollback_obj is not None
                else None
            ),
            "thresholds": dict(thresholds),
        }
    )

    return _NormalizedServingRequest(
        comparison_manifest=manifest,
        comparison_manifest_digest=manifest_digest,
        campaign_id=clean_camp,
        node_id=clean_node,
        acceptance_id=clean_aid,
        baseline_exp_id=clean_base,
        candidate_exp_id=clean_cand,
        build_purpose="release",
        launch_command_sha256=norm_launch,
        baseline_overlay_sha256=norm_base_ov,
        overlay_sha256=norm_overlay,
        weights_sha256=norm_weights,
        state_format=clean_state_fmt,
        request_stream_sha256=norm_stream,
        candidate_kernel_id=clean_kern,
        candidate_expected_sha256=cand_exp_sha,
        baseline_expected_sha256=base_exp_sha,
        baseline_metrics=b_metrics,
        candidate_metrics=c_metrics,
        baseline_trials_sha256=b_trials_sha,
        candidate_trials_sha256=c_trials_sha,
        baseline_traces=tuple(sorted(parsed_b_traces.items())),
        candidate_traces=tuple(sorted(parsed_c_traces.items())),
        provenance=provenance,
        baseline_steps=eff_b_steps,
        candidate_steps=eff_c_steps,
        workload_digest=workload_digest,
        expected_ranks=req_ranks,
        hit_result=hit_res,
        rollback=rollback_obj,
        local_speedup_x=local_speedup_x,
        evidence_digests=tuple(evidence_digests),
        canonical_request_digest=canonical_request_digest,
        thresholds=thresholds,
        pre_problems=tuple(pre_problems),
    )


def _derive_serving_record_from_normalized(
    norm: _NormalizedServingRequest,
    *,
    idempotency_key: str,
    bound_journal_rev: int,
    created_at_utc: str,
) -> ServingAbRollbackRecord:
    """Derive serving acceptance verdict strictly from already-normalized raw evidence."""
    problems: list[str] = list(norm.pre_problems)
    alignment: StepWorkloadAlignmentResult = verify_step_workload_alignment(
        norm.baseline_steps, norm.candidate_steps, expected_ranks=norm.expected_ranks
    )
    if not alignment.aligned:
        problems.extend(alignment.mismatches)

    b_trace_ranks = {r for r, _ in norm.baseline_traces}
    c_trace_ranks = {r for r, _ in norm.candidate_traces}
    hit_ranks = set(norm.hit_result.observed_ranks)
    step_ranks = set(alignment.baseline_ranks) & set(alignment.candidate_ranks)
    obs_ranks_set = b_trace_ranks & c_trace_ranks & hit_ranks & step_ranks
    missing_ranks = tuple(
        sorted(
            set(alignment.missing_ranks)
            | set(norm.hit_result.missing_ranks)
            | {r for r in norm.expected_ranks if r not in obs_ranks_set}
        )
    )
    obs_ranks = tuple(sorted(obs_ranks_set))
    if missing_ranks:
        problems.append(f"missing_rank_evidence:{list(missing_ranks)}")

    if norm.hit_result.problems:
        problems.extend(norm.hit_result.problems)
    loaded_sha_attributed = (
        not norm.hit_result.problems
        and norm.hit_result.total_hits >= 1
        and norm.hit_result.measured_sha == norm.candidate_expected_sha256
        and not missing_ranks
    )

    prov = norm.provenance
    device_savings_us = prov.baseline_kernel_union_us - prov.candidate_kernel_union_us
    host_gap_delta_us = prov.candidate_host_gap_us - prov.baseline_host_gap_us
    net_wall_delta_us = prov.candidate_span_us - prov.baseline_span_us

    thresh = dict(norm.thresholds)
    max_lat = float(cast(float, thresh["max_latency_regression_pct"]))
    max_tail = float(cast(float, thresh["max_tail_regression_pct"]))
    max_tp = float(cast(float, thresh["max_throughput_regression_pct"]))
    max_err = float(cast(float, thresh["max_error_rate_increase"]))
    max_hbm = cast(int | None, thresh["max_hbm_increase_bytes"])
    max_qual = float(cast(float, thresh["max_quality_drop"]))

    reg_reasons: list[str] = []
    if net_wall_delta_us > 1e-9:
        reg_reasons.append(
            f"net_wall_time_regressed:+{net_wall_delta_us:.3f}us"
            f"(device_savings={device_savings_us:.3f}us,host_gap_delta={host_gap_delta_us:+.3f}us)"
        )
    if device_savings_us > 0.0 and host_gap_delta_us > device_savings_us + 1e-9:
        reg_reasons.append(
            f"host_gap_exceeded_device_savings:host_gap_delta={host_gap_delta_us:+.3f}us"
            f">device_savings={device_savings_us:.3f}us"
        )
    b_m = norm.baseline_metrics
    c_m = norm.candidate_metrics
    if c_m.tpot_p50_ms > b_m.tpot_p50_ms * (1.0 + max_lat) + 1e-12:
        reg_reasons.append(f"tpot_p50_regressed:{b_m.tpot_p50_ms:.3f}->{c_m.tpot_p50_ms:.3f}ms")
    if c_m.tpot_p95_ms > b_m.tpot_p95_ms * (1.0 + max_tail) + 1e-12:
        reg_reasons.append(f"tpot_p95_regressed:{b_m.tpot_p95_ms:.3f}->{c_m.tpot_p95_ms:.3f}ms")
    if c_m.ttft_p50_ms > b_m.ttft_p50_ms * (1.0 + max_lat) + 1e-12:
        reg_reasons.append(f"ttft_p50_regressed:{b_m.ttft_p50_ms:.3f}->{c_m.ttft_p50_ms:.3f}ms")
    if c_m.ttft_p95_ms > b_m.ttft_p95_ms * (1.0 + max_tail) + 1e-12:
        reg_reasons.append(f"ttft_p95_regressed:{b_m.ttft_p95_ms:.3f}->{c_m.ttft_p95_ms:.3f}ms")
    if c_m.throughput_tok_s < b_m.throughput_tok_s * (1.0 - max_tp) - 1e-12:
        reg_reasons.append(f"throughput_regressed:{b_m.throughput_tok_s:.3f}->{c_m.throughput_tok_s:.3f}")
    if c_m.error_rate > b_m.error_rate + max_err + 1e-12:
        reg_reasons.append(f"error_rate_regressed:{b_m.error_rate:.4f}->{c_m.error_rate:.4f}")
    if max_hbm is not None and c_m.peak_hbm_bytes > b_m.peak_hbm_bytes + max_hbm:
        reg_reasons.append(f"peak_hbm_regressed:{b_m.peak_hbm_bytes}->{c_m.peak_hbm_bytes}")
    if c_m.task_quality_score < b_m.task_quality_score - max_qual - 1e-12:
        reg_reasons.append(f"task_quality_regressed:{b_m.task_quality_score:.4f}->{c_m.task_quality_score:.4f}")

    serving_regressed = bool(reg_reasons)
    problems.extend(reg_reasons)

    evidence_valid = (
        not norm.pre_problems
        and alignment.aligned
        and loaded_sha_attributed
        and not missing_ranks
    )
    rollback = norm.rollback
    if not evidence_valid:
        verdict: ServingAcceptanceVerdict = "rejected_evidence_invalid"
        promotion_allowed = False
    elif serving_regressed:
        promotion_allowed = False
        if rollback is not None and rollback.rollback_verified:
            verdict = "rejected_regressed_rollback_verified"
        else:
            verdict = "rejected_regressed_rollback_failed"
            if rollback is None:
                problems.append("serving_regression_missing_verified_rollback")
            else:
                problems.extend(rollback.problems)
    else:
        if rollback is not None and rollback.rollback_verified:
            verdict = "accepted_for_serving"
            promotion_allowed = True
        else:
            verdict = "rejected_evidence_invalid"
            promotion_allowed = False
            if rollback is None:
                problems.append("rollback_verification_required_before_promotion")
            else:
                problems.extend(rollback.problems)

    comp_digest = compute_serving_comparison_digest(
        campaign_id=norm.campaign_id,
        candidate_exp_id=norm.candidate_exp_id,
        baseline_exp_id=norm.baseline_exp_id,
        launch_command_sha256=norm.launch_command_sha256,
        workload_digest=norm.workload_digest,
        overlay_sha256=norm.overlay_sha256,
        evidence_rev=bound_journal_rev,
    )

    return ServingAbRollbackRecord(
        acceptance_id=norm.acceptance_id or f"srv-{uuid.uuid4().hex[:12]}",
        campaign_id=norm.campaign_id,
        node_id=norm.node_id,
        baseline_exp_id=norm.baseline_exp_id,
        candidate_exp_id=norm.candidate_exp_id,
        experiment_class="serving_ab_rollback",
        build_purpose="release",
        launch_command_sha256=norm.launch_command_sha256,
        overlay_sha256=norm.overlay_sha256,
        weights_sha256=norm.weights_sha256,
        state_format=norm.state_format,
        request_stream_sha256=norm.request_stream_sha256,
        local_speedup_x=norm.local_speedup_x,
        baseline_metrics=b_m,
        candidate_metrics=c_m,
        net_wall_delta_us=net_wall_delta_us,
        device_savings_us=device_savings_us,
        host_gap_delta_us=host_gap_delta_us,
        host_gap_provenance_verified=True,
        workload_aligned=alignment.aligned,
        loaded_sha_attributed=loaded_sha_attributed,
        expected_ranks=norm.expected_ranks,
        observed_ranks=obs_ranks,
        missing_ranks=missing_ranks,
        serving_regressed=serving_regressed,
        rollback=rollback,
        verdict=verdict,
        promotion_allowed=promotion_allowed,
        problems=tuple(dict.fromkeys(problems)),
        idempotency_key=idempotency_key,
        bound_journal_rev=bound_journal_rev,
        created_at_utc=created_at_utc,
        workload_digest=norm.workload_digest,
        evidence_rev=bound_journal_rev,
        comparison_digest=comp_digest,
        evidence_digests=norm.evidence_digests,
        comparison_id=norm.comparison_manifest.comparison_id,
        comparison_manifest_digest=norm.comparison_manifest_digest,
        baseline_run_id=norm.comparison_manifest.baseline_run_id,
        candidate_run_id=norm.comparison_manifest.candidate_run_id,
        baseline_overlay_sha256=norm.baseline_overlay_sha256,
    )


def evaluate_serving_ab_rollback(
    *,
    campaign_id: str,
    baseline_exp_id: str,
    candidate_exp_id: str,
    launch_command_sha256: str,
    overlay_sha256: str,
    weights_sha256: str,
    state_format: str,
    request_stream_sha256: str,
    baseline_trials_path: Path | str,
    candidate_trials_path: Path | str,
    baseline_trace_paths: Mapping[int, Path | str] | Path | str,
    candidate_trace_paths: Mapping[int, Path | str] | Path | str,
    candidate_hit_receipt_paths: Mapping[int, Path | str] | Path | str,
    candidate_kernel_id: str,
    candidate_expected_sha256: str,
    baseline_expected_sha256: str,
    comparison_manifest: ServingComparisonManifest | None = None,
    comparison_id: str | None = None,
    baseline_run_id: str | None = None,
    candidate_run_id: str | None = None,
    rollback_run_id: str | None = None,
    baseline_overlay_sha256: str | None = None,
    rollback_receipt_path: Path | str | None = None,
    expected_baseline_trials_sha256: str | None = None,
    expected_candidate_trials_sha256: str | None = None,
    expected_baseline_trace_sha256s: Mapping[int, str] | None = None,
    expected_candidate_trace_sha256s: Mapping[int, str] | None = None,
    expected_rollback_receipt_sha256: str | None = None,
    baseline_steps: Sequence[StepWorkloadSignature] | None = None,
    candidate_steps: Sequence[StepWorkloadSignature] | None = None,
    expected_ranks: Sequence[int] | None = None,
    local_speedup_x: float | None = None,
    build_purpose: PersistedBuildPurposeTag | None = None,
    node_id: str | None = None,
    acceptance_id: str | None = None,
    idempotency_key: str = "",
    bound_journal_rev: int = 0,
    max_latency_regression_pct: float = 0.0,
    max_tail_regression_pct: float = 0.02,
    max_throughput_regression_pct: float = 0.0,
    max_error_rate_increase: float = 0.0,
    max_hbm_increase_bytes: int | None = None,
    max_quality_drop: float = 0.0,
    rollback_tolerance_pct: float = 0.03,
) -> ServingAbRollbackRecord:
    """Evaluate mandatory serving AB/BA + rollback acceptance strictly from raw evidence files on disk."""
    norm = _normalize_serving_acceptance_inputs(
        campaign_id=campaign_id,
        baseline_exp_id=baseline_exp_id,
        candidate_exp_id=candidate_exp_id,
        launch_command_sha256=launch_command_sha256,
        overlay_sha256=overlay_sha256,
        weights_sha256=weights_sha256,
        state_format=state_format,
        request_stream_sha256=request_stream_sha256,
        baseline_trials_path=baseline_trials_path,
        candidate_trials_path=candidate_trials_path,
        baseline_trace_paths=baseline_trace_paths,
        candidate_trace_paths=candidate_trace_paths,
        candidate_hit_receipt_paths=candidate_hit_receipt_paths,
        candidate_kernel_id=candidate_kernel_id,
        candidate_expected_sha256=candidate_expected_sha256,
        baseline_expected_sha256=baseline_expected_sha256,
        comparison_manifest=comparison_manifest,
        comparison_id=comparison_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        rollback_run_id=rollback_run_id,
        baseline_overlay_sha256=baseline_overlay_sha256,
        rollback_receipt_path=rollback_receipt_path,
        expected_baseline_trials_sha256=expected_baseline_trials_sha256,
        expected_candidate_trials_sha256=expected_candidate_trials_sha256,
        expected_baseline_trace_sha256s=expected_baseline_trace_sha256s,
        expected_candidate_trace_sha256s=expected_candidate_trace_sha256s,
        expected_rollback_receipt_sha256=expected_rollback_receipt_sha256,
        baseline_steps=baseline_steps,
        candidate_steps=candidate_steps,
        expected_ranks=expected_ranks,
        local_speedup_x=local_speedup_x,
        build_purpose=build_purpose,
        node_id=node_id,
        acceptance_id=acceptance_id,
        max_latency_regression_pct=max_latency_regression_pct,
        max_tail_regression_pct=max_tail_regression_pct,
        max_throughput_regression_pct=max_throughput_regression_pct,
        max_error_rate_increase=max_error_rate_increase,
        max_hbm_increase_bytes=max_hbm_increase_bytes,
        max_quality_drop=max_quality_drop,
        rollback_tolerance_pct=rollback_tolerance_pct,
    )
    return _derive_serving_record_from_normalized(
        norm,
        idempotency_key=idempotency_key,
        bound_journal_rev=bound_journal_rev,
        created_at_utc=_utc_now(),
    )


def _decode_factor_contrast(payload_json: str) -> FactorContrast:
    raw = json.loads(payload_json)
    deltas = tuple(
        CounterDelta(
            metric_name=d["metric_name"],
            expected_direction=cast(CounterDirection, d["expected_direction"]),
            baseline_value=d["baseline_value"],
            candidate_value=d["candidate_value"],
            delta=d["delta"],
            normalized_unit=d["normalized_unit"],
            direction_matched=d["direction_matched"],
            note=d.get("note", ""),
        )
        for d in raw.get("counter_deltas", ())
    )
    b_ref = parse_op_pipe_evidence_ref(raw["baseline_op_pipe_ref"]) if raw.get("baseline_op_pipe_ref") else None
    c_ref = parse_op_pipe_evidence_ref(raw["candidate_op_pipe_ref"]) if raw.get("candidate_op_pipe_ref") else None
    return FactorContrast(
        contrast_id=raw["contrast_id"],
        campaign_id=raw["campaign_id"],
        node_id=raw.get("node_id"),
        factor_id=cast(CanonicalFactorId, raw["factor_id"]),
        requested_factor_id=raw["requested_factor_id"],
        polarity_inverted=bool(raw["polarity_inverted"]),
        experiment_class="single_factor_contrast",
        build_purpose="release",
        baseline_exp_id=raw["baseline_exp_id"],
        candidate_exp_id=raw["candidate_exp_id"],
        changed_parameters=tuple(tuple(row) for row in raw["changed_parameters"]),
        fixed_conditions_digest=raw["fixed_conditions_digest"],
        baseline_median_us=raw["baseline_median_us"],
        candidate_median_us=raw["candidate_median_us"],
        timing_delta_us=raw["timing_delta_us"],
        speedup_ratio=raw["speedup_ratio"],
        ci_lower_ratio=raw["ci_lower_ratio"],
        paired_rounds=int(raw["paired_rounds"]),
        independent_block_count=int(raw["independent_block_count"]),
        ablation_retained=bool(raw["ablation_retained"]),
        mechanism_status=cast(FactorMechanismVerdict, raw["mechanism_status"]),
        counter_deltas=deltas,
        baseline_op_pipe_ref=b_ref,
        candidate_op_pipe_ref=c_ref,
        problems=tuple(raw.get("problems", ())),
        idempotency_key=raw.get("idempotency_key", ""),
        bound_journal_rev=int(raw.get("bound_journal_rev", 0)),
        created_at_utc=raw.get("created_at_utc", ""),
    )


def _decode_serving_acceptance(payload_json: str) -> ServingAbRollbackRecord:
    raw = json.loads(payload_json)
    rb_raw = raw.get("rollback")
    rollback = (
        RollbackVerification(
            rollback_run_id=rb_raw["rollback_run_id"],
            rollback_receipt_path=rb_raw["rollback_receipt_path"],
            baseline_expected_sha256=rb_raw["baseline_expected_sha256"],
            rollback_measured_loaded_sha256=rb_raw["rollback_measured_loaded_sha256"],
            baseline_rehit_count=int(rb_raw["baseline_rehit_count"]),
            candidate_dispatches_after_rollback=int(rb_raw["candidate_dispatches_after_rollback"]),
            overlay_files_restored=bool(rb_raw["overlay_files_restored"]),
            state_and_quality_restored=bool(rb_raw["state_and_quality_restored"]),
            baseline_metric=float(rb_raw["baseline_metric"]),
            rollback_metric=(
                None if rb_raw.get("rollback_metric") is None else float(rb_raw["rollback_metric"])
            ),
            rollback_tolerance_pct=float(rb_raw["rollback_tolerance_pct"]),
            rollback_verified=bool(rb_raw["rollback_verified"]),
            problems=tuple(rb_raw.get("problems", ())),
            rollback_receipt_sha256=str(rb_raw.get("rollback_receipt_sha256", "")),
            baseline_overlay_sha256=str(rb_raw.get("baseline_overlay_sha256", "")),
            rollback_trials_sha256=str(rb_raw.get("rollback_trials_sha256", "")),
            restored_overlay_manifest_sha256=str(rb_raw.get("restored_overlay_manifest_sha256", "")),
            rollback_hit_receipt_digests=tuple(
                (int(r), str(h)) for r, h in rb_raw.get("rollback_hit_receipt_digests", ())
            ),
            rollback_metrics=(
                parse_serving_metrics_snapshot(rb_raw["rollback_metrics"])
                if rb_raw.get("rollback_metrics") is not None
                else None
            ),
            comparison_id=str(rb_raw.get("comparison_id", "")),
        )
        if rb_raw is not None
        else None
    )
    return ServingAbRollbackRecord(
        acceptance_id=raw["acceptance_id"],
        campaign_id=raw["campaign_id"],
        node_id=raw.get("node_id"),
        baseline_exp_id=raw["baseline_exp_id"],
        candidate_exp_id=raw["candidate_exp_id"],
        experiment_class="serving_ab_rollback",
        build_purpose="release",
        launch_command_sha256=raw["launch_command_sha256"],
        overlay_sha256=raw["overlay_sha256"],
        weights_sha256=raw["weights_sha256"],
        state_format=raw["state_format"],
        request_stream_sha256=raw["request_stream_sha256"],
        local_speedup_x=raw.get("local_speedup_x"),
        baseline_metrics=parse_serving_metrics_snapshot(raw["baseline_metrics"]),
        candidate_metrics=parse_serving_metrics_snapshot(raw["candidate_metrics"]),
        net_wall_delta_us=float(raw["net_wall_delta_us"]),
        device_savings_us=float(raw["device_savings_us"]),
        host_gap_delta_us=float(raw["host_gap_delta_us"]),
        host_gap_provenance_verified=bool(raw["host_gap_provenance_verified"]),
        workload_aligned=bool(raw["workload_aligned"]),
        loaded_sha_attributed=bool(raw["loaded_sha_attributed"]),
        expected_ranks=tuple(int(r) for r in raw.get("expected_ranks", ())),
        observed_ranks=tuple(int(r) for r in raw.get("observed_ranks", ())),
        missing_ranks=tuple(int(r) for r in raw.get("missing_ranks", ())),
        serving_regressed=bool(raw["serving_regressed"]),
        rollback=rollback,
        verdict=cast(ServingAcceptanceVerdict, raw["verdict"]),
        promotion_allowed=bool(raw["promotion_allowed"]),
        problems=tuple(raw.get("problems", ())),
        idempotency_key=raw.get("idempotency_key", ""),
        bound_journal_rev=int(raw.get("bound_journal_rev", 0)),
        created_at_utc=raw.get("created_at_utc", ""),
        workload_digest=str(raw.get("workload_digest", "")),
        evidence_rev=int(raw.get("evidence_rev", raw.get("bound_journal_rev", 0))),
        comparison_digest=str(raw.get("comparison_digest", "")),
        evidence_digests=tuple((str(k), str(v)) for k, v in raw.get("evidence_digests", ())),
        comparison_id=str(raw.get("comparison_id", "")),
        comparison_manifest_digest=str(raw.get("comparison_manifest_digest", "")),
        baseline_run_id=str(raw.get("baseline_run_id", "")),
        candidate_run_id=str(raw.get("candidate_run_id", "")),
        baseline_overlay_sha256=str(raw.get("baseline_overlay_sha256", "")),
    )


class FactorContrastStore:
    """Atomic `FactorContrast` + `ServingAbRollbackRecord` store inside existing `exp-ledger.sqlite3`."""

    def __init__(self, ledger: ExperimentLedger, campaign_id: str) -> None:
        self.ledger = ledger
        self.campaign_id = validate_artifact_id(campaign_id)
        self.journal = SearchJournal(ledger, self.campaign_id)

    def _ensure_tables(self, conn: sqlite3.Connection) -> None:
        self.journal._ensure_tables(conn)
        conn.execute(_CREATE_FACTOR_CONTRASTS)
        existing_fc_idx_cols = [
            str(col[2]) for col in conn.execute("PRAGMA index_info(uq_factor_contrasts_logical)").fetchall()
        ]
        if "baseline_exp_id" in existing_fc_idx_cols:
            conn.execute("DROP INDEX IF EXISTS uq_factor_contrasts_logical")
        conn.execute(_CREATE_FACTOR_CONTRASTS_LOGICAL_UQ)
        conn.execute(_CREATE_SERVING_AB_ROLLBACKS)
        existing_srv_cols = {
            str(col[1]) for col in conn.execute("PRAGMA table_info(serving_ab_rollbacks)").fetchall()
        }
        for col_name, col_def in _SERVING_OPTIONAL_COLS:
            if col_name not in existing_srv_cols:
                conn.execute(f"ALTER TABLE serving_ab_rollbacks ADD COLUMN {col_def}")
        conn.execute(_CREATE_SERVING_AB_LOGICAL_UQ)
        conn.execute(_CREATE_SERVING_AB_COMPARISON_IDX)

    def current_journal_rev(self) -> int:
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            return self.journal._current_journal_rev(conn)

    def _update_bound_node(
        self,
        conn: sqlite3.Connection,
        *,
        node_id: str,
        new_rev: int,
        now: str,
        note_append: str,
        next_status: JournalNodeStatus | None = None,
    ) -> None:
        row = conn.execute(
            "SELECT status, note FROM search_journal_nodes WHERE campaign_id = ? AND node_id = ?",
            (self.campaign_id, node_id),
        ).fetchone()
        if row is None:
            raise PreconditionError(
                "JOURNAL_NODE_NOT_FOUND",
                f"Journal node {node_id!r} not found in campaign {self.campaign_id!r}.",
                "Add the journal node first with `mindie exp journal add`.",
            )
        prev_status, prev_note = str(row[0]), str(row[1] or "")
        updated_note = f"{prev_note} | {note_append}".strip(" |")
        updated_status = next_status if next_status is not None else prev_status
        conn.execute(
            """
            UPDATE search_journal_nodes
            SET status = ?, note = ?, updated_at_utc = ?, updated_rev = ?
            WHERE campaign_id = ? AND node_id = ?
            """,
            (updated_status, updated_note, now, new_rev, self.campaign_id, node_id),
        )

    def record_and_bind_contrast(
        self,
        *,
        factor_id: str,
        baseline_exp_id: str,
        candidate_exp_id: str,
        changed_parameters: Mapping[str, tuple[str, str]] | Sequence[tuple[str, str, str]],
        idempotency_key: str,
        expected_journal_rev: int | None = None,
        node_id: str | None = None,
        contrast_id: str | None = None,
        build_purpose: PersistedBuildPurposeTag | None = None,
        trials: Sequence[TrialMeasurement] | None = None,
        trials_evidence_path: Path | str | None = None,
        baseline_op_pipe_ref: OpPipeEvidenceRef | None = None,
        candidate_op_pipe_ref: OpPipeEvidenceRef | None = None,
        workload_id: str | None = None,
        update_node_status: bool = False,
    ) -> FactorContrastBindingReceipt:
        """Validate single-factor isolation, enforce immutable ledger gate monotonicity, and bind atomically."""
        if build_purpose is not None:
            if build_purpose not in VALID_PERSISTED_BUILD_PURPOSE_TAGS:
                raise ValueError(f"Unknown build_purpose: {build_purpose!r}")
            if build_purpose in NON_PROMOTABLE_PURPOSES:
                raise ValueError(
                    f"Diagnostic build purpose {build_purpose!r} is strictly blocked from FactorContrast and promotion"
                )
            if build_purpose != "release":
                raise ValueError(
                    f"missing_or_unknown_build_purpose: FactorContrast requires build_purpose='release' "
                    f"(got {build_purpose!r})"
                )
        spec, polarity_inverted, normalized_params = validate_single_factor_isolation(
            factor_id, changed_parameters
        )
        clean_base_id = validate_artifact_id(baseline_exp_id)
        clean_cand_id = validate_artifact_id(candidate_exp_id)
        if clean_base_id == clean_cand_id:
            raise ValueError("baseline_exp_id and candidate_exp_id must be distinct")
        clean_idem = _clean_idempotency_key(idempotency_key)
        clean_node = validate_artifact_id(node_id) if node_id is not None else None
        clean_cid = validate_artifact_id(contrast_id) if contrast_id is not None else None

        if expected_journal_rev is None:
            raise PreconditionError(
                "MISSING_EXPECTED_JOURNAL_REV",
                "expected_journal_rev is required for journal-mutating FactorContrast writes (fail closed).",
                "Read current journal_rev via `store.current_journal_rev()` or `mindie exp journal frontier` "
                "and pass --expected-journal-rev <rev>.",
            )
        if type(expected_journal_rev) is not int or expected_journal_rev < 0:
            raise ValueError("expected_journal_rev must be a non-negative integer")

        trials_ev_sha: str | None = None
        if trials is not None:
            if trials_evidence_path is None:
                raise ValueError(
                    "supplying replacement/additional contrast trials requires independently bound "
                    "trials_evidence_path on disk"
                )
            _, ev_bytes, trials_ev_sha = _read_bounded_bytes(
                trials_evidence_path, label="contrast_trials_evidence"
            )
            ev_doc = json.loads(ev_bytes.decode("utf-8"))
            if not isinstance(ev_doc, Mapping):
                raise ValueError("contrast_trials_evidence must be a JSON object")
            parsed_ev_trials = parse_pr_ab_trials(ev_doc, schema=str(ev_doc.get("schema", "mindie-factor-contrast/1")))
            if tuple(trials) != parsed_ev_trials:
                raise ValueError("supplied contrast trials do not match bound trials_evidence_path contents")
        elif trials_evidence_path is not None:
            _, ev_bytes, trials_ev_sha = _read_bounded_bytes(
                trials_evidence_path, label="contrast_trials_evidence"
            )
            ev_doc = json.loads(ev_bytes.decode("utf-8"))
            if not isinstance(ev_doc, Mapping):
                raise ValueError("contrast_trials_evidence must be a JSON object")
            trials = parse_pr_ab_trials(ev_doc, schema=str(ev_doc.get("schema", "mindie-factor-contrast/1")))

        req_digest = _canonical_sha256(
            {
                "schema": "mindie-factor-contrast-req/2",
                "campaign_id": self.campaign_id,
                "node_id": clean_node,
                "factor_id": spec.factor_id,
                "requested_factor_id": factor_id.strip(),
                "baseline_exp_id": clean_base_id,
                "candidate_exp_id": clean_cand_id,
                "changed_parameters": [list(row) for row in normalized_params],
                "trials": [asdict(t) for t in trials] if trials is not None else None,
                "trials_evidence_sha256": trials_ev_sha,
                "baseline_op_pipe_ref": asdict(baseline_op_pipe_ref) if baseline_op_pipe_ref else None,
                "candidate_op_pipe_ref": asdict(candidate_op_pipe_ref) if candidate_op_pipe_ref else None,
                "workload_id": workload_id,
                "update_node_status": update_node_status,
            }
        )

        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                campaign = self.ledger._fetch_campaign(conn, self.campaign_id)

                existing_idem = conn.execute(
                    """
                    SELECT request_digest, bound_journal_rev, node_id, payload_json
                    FROM factor_contrasts
                    WHERE campaign_id = ? AND idempotency_key = ?
                    """,
                    (self.campaign_id, clean_idem),
                ).fetchone()
                if existing_idem is not None:
                    stored_digest, stored_rev, stored_node, stored_payload = existing_idem
                    if str(stored_digest) != req_digest:
                        raise PreconditionError(
                            "IDEMPOTENCY_KEY_CONFLICT",
                            f"idempotency_key {clean_idem!r} was already committed with a different payload.",
                            "Use a fresh idempotency_key for distinct contrast inputs.",
                        )
                    return FactorContrastBindingReceipt(
                        contrast=_decode_factor_contrast(str(stored_payload)),
                        journal_rev=int(stored_rev),
                        idempotent_replay=True,
                        bound_node_id=None if stored_node is None else str(stored_node),
                    )

                current_rev = self.journal._current_journal_rev(conn)
                if current_rev != expected_journal_rev:
                    raise PreconditionError(
                        "STALE_JOURNAL_REVISION",
                        f"stale_journal_rev: expected {expected_journal_rev}, current {current_rev}",
                        "Refresh journal_rev from frontier/store and retry with the same idempotency_key.",
                    )

                existing_logical = conn.execute(
                    """
                    SELECT contrast_id, idempotency_key, baseline_exp_id
                    FROM factor_contrasts
                    WHERE campaign_id = ?
                      AND COALESCE(node_id, '') = COALESCE(?, '')
                      AND candidate_exp_id = ?
                      AND factor_id = ?
                    """,
                    (self.campaign_id, clean_node, clean_cand_id, spec.factor_id),
                ).fetchone()
                if existing_logical is not None:
                    raise PreconditionError(
                        "LOGICAL_ASSOCIATION_ALREADY_EXISTS",
                        f"FactorContrast association (campaign={self.campaign_id!r}, node={clean_node!r}, "
                        f"candidate={clean_cand_id!r}, factor={spec.factor_id!r}) "
                        f"already exists as {existing_logical[0]!r} (baseline={existing_logical[2]!r}, "
                        f"idempotency_key={existing_logical[1]!r}).",
                        "Replay with the original idempotency_key or bind a distinct node/experiment/factor.",
                    )

                base_rec = self.ledger._get_record(conn, campaign, clean_base_id)
                cand_rec = self.ledger._get_record(conn, campaign, clean_cand_id)
                for label, rec in (("baseline", base_rec), ("candidate", cand_rec)):
                    if (
                        rec.build_purpose in NON_PROMOTABLE_PURPOSES
                        or rec.experiment_class == "pipe_drop_diagnostic"
                    ):
                        raise ValueError(
                            f"Diagnostic {label} experiment {rec.exp_id!r} "
                            f"(build_purpose={rec.build_purpose!r}, class={rec.experiment_class!r}) "
                            "is strictly blocked from FactorContrast"
                        )
                    if rec.build_purpose != "release":
                        raise ValueError(
                            f"{label} experiment {rec.exp_id!r} has missing or unknown build_purpose "
                            f"({rec.build_purpose!r}) and is strictly blocked from FactorContrast"
                        )

                if base_rec.conditions != cand_rec.conditions:
                    raise ValueError(
                        "Single-factor contrast requires identical fixed conditions between "
                        f"baseline {clean_base_id!r} and candidate {clean_cand_id!r}"
                    )
                if base_rec.fingerprint.source_digest == cand_rec.fingerprint.source_digest:
                    raise ValueError(
                        "Single-factor contrast requires distinct effective source digests "
                        f"between baseline {clean_base_id!r} and candidate {clean_cand_id!r}"
                    )
                distinct_ok, distinct_reason = verify_specialized_source_distinctness(
                    base_rec.fingerprint.specialized_source_set,
                    cand_rec.fingerprint.specialized_source_set,
                    baseline_source_digest=base_rec.fingerprint.source_digest,
                    candidate_source_digest=cand_rec.fingerprint.source_digest,
                )
                if not distinct_ok:
                    raise ValueError(
                        f"Single-factor contrast specialized source check failed: {distinct_reason}"
                    )

                # R2-16: Verify the candidate's original measured baseline_exp_id AND baseline_source_digest
                # match the requested FactorContrast baseline BEFORE reusing its immutable ledger gate!
                base_src_norm = _normalize_sha64(
                    base_rec.fingerprint.source_digest, "baseline.fingerprint.source_digest"
                )
                cand_orig_base_src = (
                    _normalize_sha64(cand_rec.baseline_source_digest, "candidate.baseline_source_digest")
                    if cand_rec.baseline_source_digest
                    else None
                )
                if trials is None:
                    if cand_rec.baseline_exp_id is None:
                        raise ValueError(
                            f"candidate_baseline_unbound: candidate {clean_cand_id!r} has no bound "
                            f"baseline_exp_id in the ledger; cannot reuse its immutable gate against "
                            f"{clean_base_id!r} without fresh measured trials_evidence_path"
                        )
                    if cand_rec.baseline_exp_id != clean_base_id:
                        raise ValueError(
                            f"candidate_baseline_mismatch: candidate {clean_cand_id!r} was measured "
                            f"against baseline_exp_id={cand_rec.baseline_exp_id!r}, not requested "
                            f"baseline {clean_base_id!r}; supply fresh measured trials_evidence_path "
                            f"for an alternate baseline"
                        )
                    if cand_orig_base_src is None or cand_orig_base_src != base_src_norm:
                        raise ValueError(
                            f"candidate_baseline_source_digest_mismatch: candidate {clean_cand_id!r} "
                            f"baseline_source_digest ({cand_orig_base_src!r}) does not match "
                            f"{clean_base_id!r} ({base_src_norm!r})"
                        )
                    for orig_trial in cand_rec.trials:
                        if orig_trial.baseline_source_digest:
                            t_base_sha = _normalize_sha64(
                                orig_trial.baseline_source_digest, "trial.baseline_source_digest"
                            )
                            if t_base_sha != base_src_norm:
                                raise ValueError(
                                    f"candidate_trial_baseline_source_digest_mismatch: trial round "
                                    f"{orig_trial.round_index} baseline digest {t_base_sha[:12]} != "
                                    f"{clean_base_id!r} ({base_src_norm[:12]})"
                                )

                # Reuse immutable verified ledger gate directly when no replacement trials are supplied,
                # or reconstruct EVERY original gate constraint + enforce non-upgrading monotonicity!
                orig_inputs = self.ledger._get_original_gate_inputs(conn, self.campaign_id, clean_cand_id)
                prior_gate = cand_rec.gate_verdict
                if trials is None and (
                    workload_id is None
                    or all(t.workload_id in (None, workload_id) for t in cand_rec.trials)
                ):
                    gate: AbGateVerdict = prior_gate
                else:
                    effective_trials = tuple(trials) if trials is not None else cand_rec.trials
                    resolved_workload = workload_id
                    if resolved_workload is None:
                        orig_wl = orig_inputs.get("workload_id")
                        resolved_workload = str(orig_wl) if isinstance(orig_wl, str) and orig_wl else (
                            effective_trials[0].workload_id if effective_trials else None
                        )
                    gate = evaluate_ab_gate(
                        effective_trials,
                        direction=campaign.direction,
                        min_speedup_ratio=campaign.min_speedup_ratio,
                        noise_margin=campaign.noise_margin,
                        run_status=cand_rec.run_status,
                        compile_ok=cast(bool | None, orig_inputs.get("compile_ok", prior_gate.compile_ok)),
                        oracle_passed=cast(bool | None, orig_inputs.get("oracle_passed", prior_gate.oracle_passed)),
                        generalization_ok=cast(
                            bool | None, orig_inputs.get("generalization_ok", prior_gate.oracle_passed)
                        ),
                        source_digest=cand_rec.fingerprint.source_digest,
                        baseline_source_digest=base_rec.fingerprint.source_digest,
                        candidate_id=cand_rec.exp_id,
                        config_key=cand_rec.fingerprint.config_key,
                        workload_id=resolved_workload,
                        metric_name=campaign.metric_name,
                        unit=campaign.unit,
                        ablation_retained=cast(bool | None, orig_inputs.get("ablation_retained")),
                        require_ablation=bool(orig_inputs.get("require_ablation", False)),
                        guard_workloads=orig_inputs.get("guard_workloads"),
                        max_guard_regression_pct=float(orig_inputs.get("max_guard_regression_pct", 0.0)),
                        workspace_delta_bytes=cast(int | None, orig_inputs.get("workspace_delta_bytes")),
                        max_workspace_delta_bytes=cast(int | None, orig_inputs.get("max_workspace_delta_bytes")),
                        parent_exp_ids=tuple(orig_inputs.get("parent_exp_ids", cand_rec.parent_exp_ids)),
                        is_stacked_patch=bool(orig_inputs.get("is_stacked_patch", False)),
                        claimed_speedup_ratio=cast(float | None, orig_inputs.get("claimed_speedup_ratio")),
                        joint_measurement_digest=cast(
                            str | None,
                            orig_inputs.get("joint_measurement_digest", cand_rec.joint_measurement_digest),
                        ),
                        parent_measurement_digests=frozenset(orig_inputs.get("parent_measurement_digests", ())),
                        estimated_by_product=bool(orig_inputs.get("estimated_by_product", False)),
                        parent_arm_hashes=frozenset(orig_inputs.get("parent_arm_hashes", ())),
                        parent_run_ids=frozenset(orig_inputs.get("parent_run_ids", ())),
                        require_paired_order=bool(orig_inputs.get("require_paired_order", True)),
                        min_paired_rounds=int(orig_inputs.get("min_paired_rounds", 1)),
                        build_purpose="release",
                        experiment_class="single_factor_contrast",
                        specialized_source_set=cand_rec.fingerprint.specialized_source_set,
                        baseline_specialized_source_set=base_rec.fingerprint.specialized_source_set,
                        prior_gate_verdict=prior_gate,
                    )

                # Immutable ledger non-upgrade guard: a candidate that failed in the ledger can NEVER
                # obtain ablation_retained=True or mark a journal node supported.
                ledger_gate_passed = (
                    prior_gate.verdict in ("supported", "subtarget_valid")
                    and prior_gate.compile_ok
                    and prior_gate.oracle_passed
                    and prior_gate.measurement_passed
                    and prior_gate.ci_lower_ratio is not None
                    and prior_gate.ci_lower_ratio > 1.0
                )
                extra_gate_problems: list[str] = []
                if not ledger_gate_passed:
                    extra_gate_problems.append(
                        f"candidate_ledger_gate_not_passed:{prior_gate.verdict}:{prior_gate.outcome}"
                    )
                ablation_retained = bool(
                    ledger_gate_passed
                    and gate.verdict in ("supported", "subtarget_valid")
                    and gate.ci_lower_ratio is not None
                    and gate.ci_lower_ratio > 1.0
                )

                mech_status, counter_deltas, mech_problems = evaluate_op_pipe_mechanism(
                    spec, baseline_op_pipe_ref, candidate_op_pipe_ref
                )
                all_problems = tuple(
                    dict.fromkeys((*prior_gate.problems, *gate.problems, *extra_gate_problems, *mech_problems))
                )
                fixed_digest = hashlib.sha256(
                    canonical_conditions_json(base_rec.conditions).encode("utf-8")
                ).hexdigest()

                if clean_node is not None:
                    node_exists = conn.execute(
                        "SELECT 1 FROM search_journal_nodes WHERE campaign_id = ? AND node_id = ?",
                        (self.campaign_id, clean_node),
                    ).fetchone()
                    if node_exists is None:
                        raise PreconditionError(
                            "JOURNAL_NODE_NOT_FOUND",
                            f"Journal node {clean_node!r} not found in campaign {self.campaign_id!r}.",
                            "Add the journal node first with `mindie exp journal add`.",
                        )

                new_rev = self.journal._next_journal_rev(conn)
                now = _utc_now()
                timing_delta = (
                    (gate.candidate_median - gate.baseline_median)
                    if gate.baseline_median is not None and gate.candidate_median is not None
                    else None
                )
                contrast = FactorContrast(
                    contrast_id=clean_cid or f"fc-{uuid.uuid4().hex[:12]}",
                    campaign_id=self.campaign_id,
                    node_id=clean_node,
                    factor_id=spec.factor_id,
                    requested_factor_id=factor_id.strip(),
                    polarity_inverted=polarity_inverted,
                    experiment_class="single_factor_contrast",
                    build_purpose="release",
                    baseline_exp_id=clean_base_id,
                    candidate_exp_id=clean_cand_id,
                    changed_parameters=normalized_params,
                    fixed_conditions_digest=fixed_digest,
                    baseline_median_us=gate.baseline_median,
                    candidate_median_us=gate.candidate_median,
                    timing_delta_us=timing_delta,
                    speedup_ratio=gate.speedup_ratio,
                    ci_lower_ratio=gate.ci_lower_ratio,
                    paired_rounds=gate.paired_rounds,
                    independent_block_count=gate.independent_block_count,
                    ablation_retained=ablation_retained,
                    mechanism_status=mech_status,
                    counter_deltas=counter_deltas,
                    baseline_op_pipe_ref=baseline_op_pipe_ref,
                    candidate_op_pipe_ref=candidate_op_pipe_ref,
                    problems=all_problems,
                    idempotency_key=clean_idem,
                    bound_journal_rev=new_rev,
                    created_at_utc=now,
                )
                payload_json = json.dumps(asdict(contrast), sort_keys=True, ensure_ascii=False)
                try:
                    conn.execute(
                        """
                        INSERT INTO factor_contrasts (
                            campaign_id, contrast_id, node_id, factor_id, requested_factor_id,
                            polarity_inverted, experiment_class, build_purpose,
                            baseline_exp_id, candidate_exp_id, idempotency_key, request_digest,
                            bound_journal_rev, ablation_retained, mechanism_status,
                            payload_json, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            contrast.campaign_id,
                            contrast.contrast_id,
                            contrast.node_id,
                            contrast.factor_id,
                            contrast.requested_factor_id,
                            int(contrast.polarity_inverted),
                            contrast.experiment_class,
                            contrast.build_purpose,
                            contrast.baseline_exp_id,
                            contrast.candidate_exp_id,
                            contrast.idempotency_key,
                            req_digest,
                            contrast.bound_journal_rev,
                            int(contrast.ablation_retained),
                            contrast.mechanism_status,
                            payload_json,
                            contrast.created_at_utc,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise PreconditionError(
                        "LOGICAL_ASSOCIATION_ALREADY_EXISTS",
                        f"DB uniqueness constraint rejected duplicate FactorContrast association: {exc}",
                        "Replay with the original idempotency_key or bind a distinct association.",
                    ) from exc
                if clean_node is not None:
                    next_status: JournalNodeStatus | None = None
                    if update_node_status:
                        if contrast.ablation_retained and contrast.mechanism_status in (
                            "confirmed",
                            "unverified_missing_counters",
                        ):
                            next_status = "supported"
                        elif not contrast.ablation_retained or contrast.mechanism_status == "falsified":
                            next_status = "pruned"
                    self._update_bound_node(
                        conn,
                        node_id=clean_node,
                        new_rev=new_rev,
                        now=now,
                        note_append=(
                            f"FactorContrast({contrast.contrast_id}, factor={contrast.factor_id}, "
                            f"retained={contrast.ablation_retained}, mechanism={contrast.mechanism_status})"
                        ),
                        next_status=next_status,
                    )
                return FactorContrastBindingReceipt(
                    contrast=contrast,
                    journal_rev=new_rev,
                    idempotent_replay=False,
                    bound_node_id=clean_node,
                )

    def _resolve_persisted_experiment_artifact_shas(
        self,
        conn: sqlite3.Connection,
        record: ExperimentRecord,
    ) -> frozenset[str]:
        """Extract release artifact SHA-256s bound to an experiment's persisted ledger build record (R2-11)."""
        bound: set[str] = set()
        for lib in record.fingerprint.loaded_so_sha256:
            bound.add(_normalize_sha64(lib.sha256, f"{record.exp_id}.loaded_so_sha256"))
        intents = self.ledger._evidence_intents(conn, self.campaign_id, record.exp_id)
        for item in intents:
            kind = item.ref.kind
            if kind in ("device_elf", "loaded_so"):
                bound.add(_normalize_sha64(item.ref.sha256, f"{record.exp_id}.{kind}.sha256"))
            elif kind == "device_build_manifest":
                raw_bytes: bytes | None = item.content
                if raw_bytes is None:
                    try:
                        verified = read_verified_run_artifact(item.ref, max_bytes=_MAX_JSON_EVIDENCE_BYTES)
                        raw_bytes = verified.content
                    except TimeoutError:
                        raise
                    except (OSError, ValueError) as exc:
                        raise ValueError(
                            f"unreadable_device_build_manifest:{record.exp_id}:{exc}"
                        ) from exc
                try:
                    doc = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"corrupt_device_build_manifest_json:{record.exp_id}:{exc}"
                    ) from exc
                if isinstance(doc, Mapping) and isinstance(doc.get("artifacts"), list):
                    for art in doc["artifacts"]:
                        if (
                            isinstance(art, Mapping)
                            and art.get("mode") == "release"
                            and art.get("purpose") == "release"
                            and isinstance(art.get("artifact_sha256"), str)
                        ):
                            bound.add(
                                _normalize_sha64(
                                    art["artifact_sha256"],
                                    f"{record.exp_id}.device_build_manifest.artifact_sha256",
                                )
                            )
        return frozenset(bound)

    def record_and_bind_serving_acceptance(
        self,
        *,
        baseline_exp_id: str,
        candidate_exp_id: str,
        launch_command_sha256: str,
        overlay_sha256: str,
        weights_sha256: str,
        state_format: str,
        request_stream_sha256: str,
        baseline_trials_path: Path | str,
        candidate_trials_path: Path | str,
        baseline_trace_paths: Mapping[int, Path | str] | Path | str,
        candidate_trace_paths: Mapping[int, Path | str] | Path | str,
        candidate_hit_receipt_paths: Mapping[int, Path | str] | Path | str,
        candidate_kernel_id: str,
        candidate_expected_sha256: str,
        baseline_expected_sha256: str,
        idempotency_key: str,
        expected_journal_rev: int | None = None,
        comparison_manifest: ServingComparisonManifest | None = None,
        comparison_id: str | None = None,
        baseline_run_id: str | None = None,
        candidate_run_id: str | None = None,
        rollback_run_id: str | None = None,
        baseline_overlay_sha256: str | None = None,
        rollback_receipt_path: Path | str | None = None,
        expected_baseline_trials_sha256: str | None = None,
        expected_candidate_trials_sha256: str | None = None,
        expected_baseline_trace_sha256s: Mapping[int, str] | None = None,
        expected_candidate_trace_sha256s: Mapping[int, str] | None = None,
        expected_rollback_receipt_sha256: str | None = None,
        baseline_steps: Sequence[StepWorkloadSignature] | None = None,
        candidate_steps: Sequence[StepWorkloadSignature] | None = None,
        expected_ranks: Sequence[int] | None = None,
        local_speedup_x: float | None = None,
        build_purpose: PersistedBuildPurposeTag | None = None,
        node_id: str | None = None,
        acceptance_id: str | None = None,
        max_latency_regression_pct: float = 0.0,
        max_tail_regression_pct: float = 0.02,
        max_throughput_regression_pct: float = 0.0,
        max_error_rate_increase: float = 0.0,
        max_hbm_increase_bytes: int | None = None,
        max_quality_drop: float = 0.0,
        rollback_tolerance_pct: float = 0.03,
    ) -> ServingAcceptanceBindingReceipt:
        """Freeze manifest, normalize raw evidence, compute complete transitive digest BEFORE verdict, and bind."""
        clean_idem = _clean_idempotency_key(idempotency_key)
        if expected_journal_rev is None:
            raise PreconditionError(
                "MISSING_EXPECTED_JOURNAL_REV",
                "expected_journal_rev is required for journal-mutating serving acceptance writes (fail closed).",
                "Read current journal_rev via `store.current_journal_rev()` or `mindie exp journal frontier` "
                "and pass --expected-journal-rev <rev>.",
            )
        if type(expected_journal_rev) is not int or expected_journal_rev < 0:
            raise ValueError("expected_journal_rev must be a non-negative integer")

        norm = _normalize_serving_acceptance_inputs(
            campaign_id=self.campaign_id,
            baseline_exp_id=baseline_exp_id,
            candidate_exp_id=candidate_exp_id,
            launch_command_sha256=launch_command_sha256,
            overlay_sha256=overlay_sha256,
            weights_sha256=weights_sha256,
            state_format=state_format,
            request_stream_sha256=request_stream_sha256,
            baseline_trials_path=baseline_trials_path,
            candidate_trials_path=candidate_trials_path,
            baseline_trace_paths=baseline_trace_paths,
            candidate_trace_paths=candidate_trace_paths,
            candidate_hit_receipt_paths=candidate_hit_receipt_paths,
            candidate_kernel_id=candidate_kernel_id,
            candidate_expected_sha256=candidate_expected_sha256,
            baseline_expected_sha256=baseline_expected_sha256,
            comparison_manifest=comparison_manifest,
            comparison_id=comparison_id,
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            rollback_run_id=rollback_run_id,
            baseline_overlay_sha256=baseline_overlay_sha256,
            rollback_receipt_path=rollback_receipt_path,
            expected_baseline_trials_sha256=expected_baseline_trials_sha256,
            expected_candidate_trials_sha256=expected_candidate_trials_sha256,
            expected_baseline_trace_sha256s=expected_baseline_trace_sha256s,
            expected_candidate_trace_sha256s=expected_candidate_trace_sha256s,
            expected_rollback_receipt_sha256=expected_rollback_receipt_sha256,
            baseline_steps=baseline_steps,
            candidate_steps=candidate_steps,
            expected_ranks=expected_ranks,
            local_speedup_x=local_speedup_x,
            build_purpose=build_purpose,
            node_id=node_id,
            acceptance_id=acceptance_id,
            max_latency_regression_pct=max_latency_regression_pct,
            max_tail_regression_pct=max_tail_regression_pct,
            max_throughput_regression_pct=max_throughput_regression_pct,
            max_error_rate_increase=max_error_rate_increase,
            max_hbm_increase_bytes=max_hbm_increase_bytes,
            max_quality_drop=max_quality_drop,
            rollback_tolerance_pct=rollback_tolerance_pct,
        )
        req_digest = norm.canonical_request_digest
        clean_node = norm.node_id

        with self.ledger._connect(create=False, readonly=False) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="IMMEDIATE"):
                self._ensure_tables(conn)
                campaign = self.ledger._fetch_campaign(conn, self.campaign_id)

                existing_idem = conn.execute(
                    """
                    SELECT request_digest, bound_journal_rev, node_id, payload_json
                    FROM serving_ab_rollbacks
                    WHERE campaign_id = ? AND idempotency_key = ?
                    """,
                    (self.campaign_id, clean_idem),
                ).fetchone()
                if existing_idem is not None:
                    stored_digest, stored_rev, stored_node, stored_payload = existing_idem
                    if str(stored_digest) != req_digest:
                        raise PreconditionError(
                            "IDEMPOTENCY_KEY_CONFLICT",
                            f"idempotency_key {clean_idem!r} was already committed with a different payload.",
                            "Use a fresh idempotency_key for distinct serving acceptance inputs.",
                        )
                    return ServingAcceptanceBindingReceipt(
                        acceptance=_decode_serving_acceptance(str(stored_payload)),
                        journal_rev=int(stored_rev),
                        idempotent_replay=True,
                        bound_node_id=None if stored_node is None else str(stored_node),
                    )

                current_rev = self.journal._current_journal_rev(conn)
                if current_rev != expected_journal_rev:
                    raise PreconditionError(
                        "STALE_JOURNAL_REVISION",
                        f"stale_journal_rev: expected {expected_journal_rev}, current {current_rev}",
                        "Refresh journal_rev from frontier/store and retry with the same idempotency_key.",
                    )

                existing_logical = conn.execute(
                    """
                    SELECT acceptance_id, idempotency_key
                    FROM serving_ab_rollbacks
                    WHERE campaign_id = ?
                      AND COALESCE(node_id, '') = COALESCE(?, '')
                      AND baseline_exp_id = ?
                      AND candidate_exp_id = ?
                      AND request_digest = ?
                    """,
                    (
                        self.campaign_id,
                        clean_node,
                        norm.baseline_exp_id,
                        norm.candidate_exp_id,
                        req_digest,
                    ),
                ).fetchone()
                if existing_logical is not None:
                    raise PreconditionError(
                        "LOGICAL_ASSOCIATION_ALREADY_EXISTS",
                        f"Serving acceptance evidence already committed as {existing_logical[0]!r} "
                        f"under idempotency_key={existing_logical[1]!r}.",
                        "Replay with the original idempotency_key or submit new measured serving evidence.",
                    )

                base_rec = self.ledger._get_record(conn, campaign, norm.baseline_exp_id)
                cand_rec = self.ledger._get_record(conn, campaign, norm.candidate_exp_id)
                for label, rec in (("baseline", base_rec), ("candidate", cand_rec)):
                    if (
                        rec.build_purpose in NON_PROMOTABLE_PURPOSES
                        or rec.experiment_class == "pipe_drop_diagnostic"
                    ):
                        raise ValueError(
                            f"Diagnostic {label} experiment {rec.exp_id!r} "
                            "is strictly blocked from serving AB/BA acceptance"
                        )
                    if rec.build_purpose != "release":
                        raise ValueError(
                            f"{label} experiment {rec.exp_id!r} has missing or unknown build_purpose "
                            f"({rec.build_purpose!r}) and is strictly blocked from serving AB/BA acceptance"
                        )

                # R2-11: Bind candidate & baseline expected artifact SHAs directly to persisted ledger build records!
                cand_bound_shas = self._resolve_persisted_experiment_artifact_shas(conn, cand_rec)
                if not cand_bound_shas:
                    raise ValueError(
                        f"candidate_build_record_missing_artifact_sha256: candidate experiment "
                        f"{cand_rec.exp_id!r} has no persisted release artifact SHA-256 in the ledger "
                        "(record loaded_so_sha256 or device_build_manifest)"
                    )
                if norm.candidate_expected_sha256 not in cand_bound_shas:
                    raise ValueError(
                        f"candidate_expected_sha256_not_bound_to_ledger_build_record: submitted "
                        f"{norm.candidate_expected_sha256[:12]} is not in candidate {cand_rec.exp_id!r} "
                        f"persisted ledger artifact SHAs {[s[:12] for s in sorted(cand_bound_shas)]}"
                    )
                base_bound_shas = self._resolve_persisted_experiment_artifact_shas(conn, base_rec)
                if not base_bound_shas:
                    raise ValueError(
                        f"baseline_build_record_missing_artifact_sha256: baseline experiment "
                        f"{base_rec.exp_id!r} has no persisted release artifact SHA-256 in the ledger "
                        "(record loaded_so_sha256 or device_build_manifest)"
                    )
                if norm.baseline_expected_sha256 not in base_bound_shas:
                    raise ValueError(
                        f"baseline_expected_sha256_not_bound_to_ledger_build_record: submitted "
                        f"{norm.baseline_expected_sha256[:12]} is not in baseline {base_rec.exp_id!r} "
                        f"persisted ledger artifact SHAs {[s[:12] for s in sorted(base_bound_shas)]}"
                    )

                if clean_node is not None:
                    node_exists = conn.execute(
                        "SELECT 1 FROM search_journal_nodes WHERE campaign_id = ? AND node_id = ?",
                        (self.campaign_id, clean_node),
                    ).fetchone()
                    if node_exists is None:
                        raise PreconditionError(
                            "JOURNAL_NODE_NOT_FOUND",
                            f"Journal node {clean_node!r} not found in campaign {self.campaign_id!r}.",
                            "Add the journal node first with `mindie exp journal add`.",
                        )

                new_rev = self.journal._next_journal_rev(conn)
                now = _utc_now()
                committed = _derive_serving_record_from_normalized(
                    norm,
                    idempotency_key=clean_idem,
                    bound_journal_rev=new_rev,
                    created_at_utc=now,
                )
                payload_json = json.dumps(asdict(committed), sort_keys=True, ensure_ascii=False)
                try:
                    conn.execute(
                        """
                        INSERT INTO serving_ab_rollbacks (
                            campaign_id, acceptance_id, node_id, baseline_exp_id, candidate_exp_id,
                            experiment_class, build_purpose, launch_command_sha256, workload_digest,
                            overlay_sha256, evidence_rev, comparison_digest,
                            idempotency_key, request_digest, bound_journal_rev,
                            verdict, promotion_allowed, serving_regressed,
                            rollback_verified, payload_json, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            committed.campaign_id,
                            committed.acceptance_id,
                            committed.node_id,
                            committed.baseline_exp_id,
                            committed.candidate_exp_id,
                            committed.experiment_class,
                            committed.build_purpose,
                            committed.launch_command_sha256,
                            committed.workload_digest,
                            committed.overlay_sha256,
                            committed.evidence_rev,
                            committed.comparison_digest,
                            committed.idempotency_key,
                            req_digest,
                            committed.bound_journal_rev,
                            committed.verdict,
                            int(committed.promotion_allowed),
                            int(committed.serving_regressed),
                            int(committed.rollback is not None and committed.rollback.rollback_verified),
                            payload_json,
                            committed.created_at_utc,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise PreconditionError(
                        "LOGICAL_ASSOCIATION_ALREADY_EXISTS",
                        f"DB uniqueness constraint rejected duplicate serving acceptance: {exc}",
                        "Replay with the original idempotency_key or submit new measured evidence.",
                    ) from exc
                if clean_node is not None:
                    self._update_bound_node(
                        conn,
                        node_id=clean_node,
                        new_rev=new_rev,
                        now=now,
                        note_append=(
                            f"ServingAB({committed.acceptance_id}, verdict={committed.verdict}, "
                            f"promotion_allowed={committed.promotion_allowed})"
                        ),
                    )
                return ServingAcceptanceBindingReceipt(
                    acceptance=committed,
                    journal_rev=new_rev,
                    idempotent_replay=False,
                    bound_node_id=clean_node,
                )

    def list_contrasts(
        self,
        *,
        factor_id: str | None = None,
        node_id: str | None = None,
    ) -> tuple[FactorContrast, ...]:
        resolved_factor = resolve_canonical_factor(factor_id)[0].factor_id if factor_id is not None else None
        clean_node = validate_artifact_id(node_id) if node_id is not None else None
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'factor_contrasts'"
            ).fetchone()
            if exists is None:
                return ()
            clauses = ["campaign_id = ?"]
            params: list[object] = [self.campaign_id]
            if resolved_factor is not None:
                clauses.append("factor_id = ?")
                params.append(resolved_factor)
            if clean_node is not None:
                clauses.append("node_id = ?")
                params.append(clean_node)
            rows = conn.execute(
                f"""
                SELECT payload_json
                FROM factor_contrasts
                WHERE {' AND '.join(clauses)}
                ORDER BY bound_journal_rev ASC, contrast_id ASC
                """,
                tuple(params),
            ).fetchall()
            return tuple(_decode_factor_contrast(str(row[0])) for row in rows)

    def get_contrast(self, contrast_id: str) -> FactorContrast:
        clean_cid = validate_artifact_id(contrast_id)
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'factor_contrasts'"
            ).fetchone()
            if exists is None:
                raise KeyError(f"FactorContrast {clean_cid!r} not found in campaign {self.campaign_id!r}")
            row = conn.execute(
                "SELECT payload_json FROM factor_contrasts WHERE campaign_id = ? AND contrast_id = ?",
                (self.campaign_id, clean_cid),
            ).fetchone()
            if row is None:
                raise KeyError(f"FactorContrast {clean_cid!r} not found in campaign {self.campaign_id!r}")
            return _decode_factor_contrast(str(row[0]))

    def list_serving_acceptances(
        self,
        *,
        candidate_exp_id: str | None = None,
        node_id: str | None = None,
    ) -> tuple[ServingAbRollbackRecord, ...]:
        clean_cand = validate_artifact_id(candidate_exp_id) if candidate_exp_id is not None else None
        clean_node = validate_artifact_id(node_id) if node_id is not None else None
        with self.ledger._connect(create=False, readonly=True) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'serving_ab_rollbacks'"
            ).fetchone()
            if exists is None:
                return ()
            clauses = ["campaign_id = ?"]
            params: list[object] = [self.campaign_id]
            if clean_cand is not None:
                clauses.append("candidate_exp_id = ?")
                params.append(clean_cand)
            if clean_node is not None:
                clauses.append("node_id = ?")
                params.append(clean_node)
            rows = conn.execute(
                f"""
                SELECT payload_json
                FROM serving_ab_rollbacks
                WHERE {' AND '.join(clauses)}
                ORDER BY bound_journal_rev ASC, acceptance_id ASC
                """,
                tuple(params),
            ).fetchall()
            return tuple(_decode_serving_acceptance(str(row[0])) for row in rows)


def _require_nonneg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


def _require_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string, got {value!r}")
    return value


def parse_factor_contrast_spec_payload(
    raw: Mapping[str, object],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse JSON payload for `mindie exp factor-contrast record`."""
    if not isinstance(raw, Mapping):
        raise ValueError("factor-contrast spec must be a JSON object")
    factor_id = _require_str(raw.get("factor_id"), "factor_id")
    base_id = _require_str(raw.get("baseline_exp_id"), "baseline_exp_id")
    cand_id = _require_str(raw.get("candidate_exp_id"), "candidate_exp_id")
    raw_params = raw.get("changed_parameters")
    parsed_params: dict[str, tuple[str, str]] = {}
    if isinstance(raw_params, Mapping):
        for k, pair in raw_params.items():
            if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                raise ValueError(f"changed_parameters[{k!r}] must be [baseline_val, candidate_val]")
            parsed_params[str(k)] = (str(pair[0]), str(pair[1]))
    else:
        raise ValueError("factor-contrast spec requires mapping 'changed_parameters'")
    trials: tuple[TrialMeasurement, ...] | None = None
    if "trials" in raw and raw["trials"] is not None:
        trials = parse_pr_ab_trials({"trials": raw["trials"]}, schema="mindie-factor-contrast/1")
    raw_trials_ev = raw.get("trials_evidence_path")
    trials_ev_path: Path | None = None
    if raw_trials_ev is not None:
        trials_ev_path = _resolve_relative_path(_require_str(raw_trials_ev, "trials_evidence_path"), base_dir)
    raw_b_op = raw.get("baseline_op_pipe_ref")
    raw_c_op = raw.get("candidate_op_pipe_ref")
    b_op: OpPipeEvidenceRef | None = None
    if raw_b_op is not None:
        if not isinstance(raw_b_op, Mapping):
            raise ValueError("baseline_op_pipe_ref must be a JSON object")
        b_op = parse_op_pipe_evidence_ref(raw_b_op)
    c_op: OpPipeEvidenceRef | None = None
    if raw_c_op is not None:
        if not isinstance(raw_c_op, Mapping):
            raise ValueError("candidate_op_pipe_ref must be a JSON object")
        c_op = parse_op_pipe_evidence_ref(raw_c_op)
    raw_purpose = raw.get("build_purpose")
    if raw_purpose is not None and type(raw_purpose) is not str:
        raise ValueError("build_purpose must be a string")
    return {
        "factor_id": factor_id,
        "baseline_exp_id": base_id,
        "candidate_exp_id": cand_id,
        "changed_parameters": parsed_params,
        "idempotency_key": raw.get("idempotency_key"),
        "expected_journal_rev": raw.get("expected_journal_rev"),
        "node_id": raw.get("node_id"),
        "contrast_id": raw.get("contrast_id"),
        "build_purpose": cast(PersistedBuildPurposeTag | None, raw_purpose),
        "trials": trials,
        "trials_evidence_path": trials_ev_path,
        "baseline_op_pipe_ref": b_op,
        "candidate_op_pipe_ref": c_op,
        "workload_id": raw.get("workload_id"),
        "update_node_status": bool(raw.get("update_node_status", False)),
    }


def _parse_rank_path_field(raw: object, label: str, base_dir: Path | None) -> dict[int, Path]:
    if isinstance(raw, str) and raw.strip():
        return {0: _resolve_relative_path(raw.strip(), base_dir)}
    if isinstance(raw, Mapping) and raw:
        mapped = _normalize_rank_path_map(raw, label)
        return {r: _resolve_relative_path(p, base_dir) for r, p in mapped.items()}
    raise ValueError(f"serving acceptance spec requires file path or rank->path mapping {label!r}")


def _parse_optional_rank_sha_map(raw: object, label: str) -> dict[int, str] | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip():
        return {0: _normalize_sha64(raw.strip(), label)}
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{label} must be a SHA string or mapping of rank -> sha256")
    out: dict[int, str] = {}
    for k, v in raw.items():
        rk = _parse_rank_key(k, label)
        out[rk] = _normalize_sha64(_require_str(v, f"{label}[{rk}]"), f"{label}[{rk}]")
    return out


def parse_serving_acceptance_spec_payload(
    raw: Mapping[str, object],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse evidence-bound JSON payload for `mindie exp factor-contrast serving-accept`.

    Strictly rejects self-certified aggregate metrics, hand-filled host gaps, caller-asserted SHAs,
    and bare rollback booleans.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("serving acceptance spec must be a JSON object")
    for forbidden in ("manual_host_gap_us", "host_gap_override_us", "synthesized_host_gap_us"):
        if forbidden in raw and raw[forbidden] is not None:
            raise ValueError(f"hand_filled_host_gap_rejected: forbidden field {forbidden!r}")
    for self_cert in (
        "baseline_metrics",
        "candidate_metrics",
        "host_gap_provenance",
        "candidate_measured_loaded_sha256",
        "candidate_hit_count",
        "rollback",
        "rollback_verified",
    ):
        if self_cert in raw and raw[self_cert] is not None:
            raise ValueError(
                f"self_certified_serving_input_rejected: field {self_cert!r} cannot be caller-asserted; "
                "supply raw evidence file references (baseline_trials_path, candidate_trials_path, "
                "baseline_trace_paths, candidate_trace_paths, candidate_hit_receipt_paths, rollback_receipt_path)"
            )
    raw_manifest = raw.get("comparison_manifest")
    parsed_manifest: ServingComparisonManifest | None = None
    if raw_manifest is not None:
        if not isinstance(raw_manifest, Mapping):
            raise ValueError("comparison_manifest must be a JSON object")
        parsed_manifest = ServingComparisonManifest.from_mapping(raw_manifest)

    req_strs = (
        "baseline_exp_id",
        "candidate_exp_id",
        "launch_command_sha256",
        "overlay_sha256",
        "weights_sha256",
        "state_format",
        "request_stream_sha256",
        "candidate_kernel_id",
        "candidate_expected_sha256",
        "baseline_expected_sha256",
        "baseline_trials_path",
        "candidate_trials_path",
    )
    for key in req_strs:
        _require_str(raw.get(key), key)

    if parsed_manifest is None:
        for frozen_key in ("comparison_id", "baseline_run_id", "candidate_run_id", "baseline_overlay_sha256"):
            _require_str(raw.get(frozen_key), frozen_key)

    b_trials_path = _resolve_relative_path(str(raw["baseline_trials_path"]), base_dir)
    c_trials_path = _resolve_relative_path(str(raw["candidate_trials_path"]), base_dir)
    b_trace_paths = _parse_rank_path_field(raw.get("baseline_trace_paths"), "baseline_trace_paths", base_dir)
    c_trace_paths = _parse_rank_path_field(raw.get("candidate_trace_paths"), "candidate_trace_paths", base_dir)
    c_hit_paths = _parse_rank_path_field(
        raw.get("candidate_hit_receipt_paths"), "candidate_hit_receipt_paths", base_dir
    )

    raw_rb_path = raw.get("rollback_receipt_path")
    rb_path: Path | None = None
    if raw_rb_path is not None:
        rb_path = _resolve_relative_path(_require_str(raw_rb_path, "rollback_receipt_path"), base_dir)

    b_steps: tuple[StepWorkloadSignature, ...] | None = None
    c_steps: tuple[StepWorkloadSignature, ...] | None = None
    if raw.get("baseline_steps") is not None:
        raw_bs = raw["baseline_steps"]
        if not isinstance(raw_bs, Sequence) or isinstance(raw_bs, (str, bytes)):
            raise ValueError("baseline_steps must be a list of step objects")
        b_steps = tuple(StepWorkloadSignature.from_mapping(item) for item in raw_bs)
    if raw.get("candidate_steps") is not None:
        raw_cs = raw["candidate_steps"]
        if not isinstance(raw_cs, Sequence) or isinstance(raw_cs, (str, bytes)):
            raise ValueError("candidate_steps must be a list of step objects")
        c_steps = tuple(StepWorkloadSignature.from_mapping(item) for item in raw_cs)

    exp_ranks = raw.get("expected_ranks")
    parsed_exp_ranks: tuple[int, ...] | None = None
    if exp_ranks is not None:
        if not isinstance(exp_ranks, Sequence) or isinstance(exp_ranks, (str, bytes)) or not exp_ranks:
            raise ValueError("expected_ranks must be a nonempty list of integers")
        parsed_exp_ranks = tuple(_require_nonneg_int(r, "expected_ranks[]") for r in exp_ranks)
    elif parsed_manifest is None:
        raise ValueError(
            "explicit_expected_ranks_required: serving acceptance spec requires explicit expected_ranks"
        )

    raw_purpose = raw.get("build_purpose")
    if raw_purpose is not None and type(raw_purpose) is not str:
        raise ValueError("build_purpose must be a string")
    raw_local_sp = raw.get("local_speedup_x")
    local_sp = (
        _require_finite_num(raw_local_sp, "local_speedup_x", positive=True)
        if raw_local_sp is not None
        else None
    )
    raw_max_hbm = raw.get("max_hbm_increase_bytes")
    max_hbm = _require_nonneg_int(raw_max_hbm, "max_hbm_increase_bytes") if raw_max_hbm is not None else None

    exp_b_trials_sha = raw.get("expected_baseline_trials_sha256")
    exp_c_trials_sha = raw.get("expected_candidate_trials_sha256")
    exp_rb_sha = raw.get("expected_rollback_receipt_sha256")

    raw_base_ov = raw.get("baseline_overlay_sha256")
    raw_comp_id = raw.get("comparison_id")
    raw_b_run = raw.get("baseline_run_id")
    raw_c_run = raw.get("candidate_run_id")
    raw_rb_run = raw.get("rollback_run_id")

    return {
        "comparison_manifest": parsed_manifest,
        "comparison_id": _require_str(raw_comp_id, "comparison_id") if raw_comp_id is not None else None,
        "baseline_run_id": _require_str(raw_b_run, "baseline_run_id") if raw_b_run is not None else None,
        "candidate_run_id": _require_str(raw_c_run, "candidate_run_id") if raw_c_run is not None else None,
        "rollback_run_id": _require_str(raw_rb_run, "rollback_run_id") if raw_rb_run is not None else None,
        "baseline_overlay_sha256": (
            _normalize_sha64(_require_str(raw_base_ov, "baseline_overlay_sha256"), "baseline_overlay_sha256")
            if raw_base_ov is not None
            else None
        ),
        "baseline_exp_id": raw["baseline_exp_id"],
        "candidate_exp_id": raw["candidate_exp_id"],
        "launch_command_sha256": raw["launch_command_sha256"],
        "overlay_sha256": raw["overlay_sha256"],
        "weights_sha256": raw["weights_sha256"],
        "state_format": raw["state_format"],
        "request_stream_sha256": raw["request_stream_sha256"],
        "baseline_trials_path": b_trials_path,
        "candidate_trials_path": c_trials_path,
        "baseline_trace_paths": b_trace_paths,
        "candidate_trace_paths": c_trace_paths,
        "candidate_hit_receipt_paths": c_hit_paths,
        "candidate_kernel_id": raw["candidate_kernel_id"],
        "candidate_expected_sha256": raw["candidate_expected_sha256"],
        "baseline_expected_sha256": raw["baseline_expected_sha256"],
        "rollback_receipt_path": rb_path,
        "expected_baseline_trials_sha256": (
            _normalize_sha64(_require_str(exp_b_trials_sha, "expected_baseline_trials_sha256"), "expected_baseline_trials_sha256")
            if exp_b_trials_sha is not None
            else None
        ),
        "expected_candidate_trials_sha256": (
            _normalize_sha64(_require_str(exp_c_trials_sha, "expected_candidate_trials_sha256"), "expected_candidate_trials_sha256")
            if exp_c_trials_sha is not None
            else None
        ),
        "expected_baseline_trace_sha256s": _parse_optional_rank_sha_map(
            raw.get("expected_baseline_trace_sha256s"), "expected_baseline_trace_sha256s"
        ),
        "expected_candidate_trace_sha256s": _parse_optional_rank_sha_map(
            raw.get("expected_candidate_trace_sha256s"), "expected_candidate_trace_sha256s"
        ),
        "expected_rollback_receipt_sha256": (
            _normalize_sha64(_require_str(exp_rb_sha, "expected_rollback_receipt_sha256"), "expected_rollback_receipt_sha256")
            if exp_rb_sha is not None
            else None
        ),
        "baseline_steps": b_steps,
        "candidate_steps": c_steps,
        "expected_ranks": parsed_exp_ranks,
        "local_speedup_x": local_sp,
        "build_purpose": cast(PersistedBuildPurposeTag | None, raw_purpose),
        "idempotency_key": raw.get("idempotency_key"),
        "expected_journal_rev": raw.get("expected_journal_rev"),
        "node_id": raw.get("node_id"),
        "acceptance_id": raw.get("acceptance_id"),
        "max_latency_regression_pct": _require_finite_num(
            raw.get("max_latency_regression_pct", 0.0), "max_latency_regression_pct", nonnegative=True
        ),
        "max_tail_regression_pct": _require_finite_num(
            raw.get("max_tail_regression_pct", 0.02), "max_tail_regression_pct", nonnegative=True
        ),
        "max_throughput_regression_pct": _require_finite_num(
            raw.get("max_throughput_regression_pct", 0.0), "max_throughput_regression_pct", nonnegative=True
        ),
        "max_error_rate_increase": _require_finite_num(
            raw.get("max_error_rate_increase", 0.0), "max_error_rate_increase", nonnegative=True
        ),
        "max_hbm_increase_bytes": max_hbm,
        "max_quality_drop": _require_finite_num(
            raw.get("max_quality_drop", 0.0), "max_quality_drop", nonnegative=True
        ),
        "rollback_tolerance_pct": _require_finite_num(
            raw.get("rollback_tolerance_pct", 0.03), "rollback_tolerance_pct", nonnegative=True
        ),
    }


def list_canonical_factors_payload() -> dict[str, object]:
    """Return deterministic JSON payload describing canonical factors and aliases."""
    return {
        "corpus": CANONICAL_ABLATION_CORPUS_RELPATH,
        "factors": [asdict(CANONICAL_SINGLE_FACTORS[fid]) for fid in CANONICAL_FACTOR_IDS],
        "aliases": [asdict(FACTOR_ALIASES[key]) for key in sorted(FACTOR_ALIASES)],
    }
