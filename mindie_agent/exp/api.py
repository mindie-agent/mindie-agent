# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Frozen public contracts for unified scientific experiment ledger (`mindie-agent exp`).

[Invariants] Zero runtime I/O, zero upward imports; all boundary DTOs are
@dataclass(frozen=True, slots=True) + Literal with fail-fast __post_init__ checks.
[Timeouts & Locks] Pure type declarations only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from mindie_agent.contracts.factor_contrast import (
    CANONICAL_ABLATION_CORPUS_RELPATH as CANONICAL_ABLATION_CORPUS_RELPATH,
)
from mindie_agent.contracts.factor_contrast import (
    CANONICAL_FACTOR_IDS as CANONICAL_FACTOR_IDS,
)
from mindie_agent.contracts.factor_contrast import (
    CANONICAL_SINGLE_FACTORS as CANONICAL_SINGLE_FACTORS,
)
from mindie_agent.contracts.factor_contrast import (
    EXPERIMENT_CLASSES as EXPERIMENT_CLASSES,
)
from mindie_agent.contracts.factor_contrast import (
    FACTOR_ALIASES as FACTOR_ALIASES,
)
from mindie_agent.contracts.factor_contrast import (
    FACTOR_CONTRAST_SCHEMA as FACTOR_CONTRAST_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    HOST_GAP_PROVENANCE_SCHEMA as HOST_GAP_PROVENANCE_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    NON_PROMOTABLE_PURPOSES as NON_PROMOTABLE_PURPOSES,
)
from mindie_agent.contracts.factor_contrast import (
    SERVING_AB_ROLLBACK_SCHEMA as SERVING_AB_ROLLBACK_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    SERVING_CLIENT_TRIALS_SCHEMA as SERVING_CLIENT_TRIALS_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    SERVING_COMPARISON_MANIFEST_SCHEMA as SERVING_COMPARISON_MANIFEST_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    SERVING_ROLLBACK_RECEIPT_SCHEMA as SERVING_ROLLBACK_RECEIPT_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    SPECIALIZED_SOURCE_SET_SCHEMA as SPECIALIZED_SOURCE_SET_SCHEMA,
)
from mindie_agent.contracts.factor_contrast import (
    VALID_BUILD_PURPOSE_TAGS as VALID_BUILD_PURPOSE_TAGS,
)
from mindie_agent.contracts.factor_contrast import (
    VALID_PERSISTED_BUILD_PURPOSE_TAGS as VALID_PERSISTED_BUILD_PURPOSE_TAGS,
)
from mindie_agent.contracts.factor_contrast import (
    VALID_SERVING_VERDICTS as VALID_SERVING_VERDICTS,
)
from mindie_agent.contracts.factor_contrast import (
    BuildPurposeTag as BuildPurposeTag,
)
from mindie_agent.contracts.factor_contrast import (
    CanonicalFactorId as CanonicalFactorId,
)
from mindie_agent.contracts.factor_contrast import (
    CanonicalFactorSpec as CanonicalFactorSpec,
)
from mindie_agent.contracts.factor_contrast import (
    CompileInputsSpec as CompileInputsSpec,
)
from mindie_agent.contracts.factor_contrast import (
    CounterDelta as CounterDelta,
)
from mindie_agent.contracts.factor_contrast import (
    CounterDirection as CounterDirection,
)
from mindie_agent.contracts.factor_contrast import (
    ExperimentClass as ExperimentClass,
)
from mindie_agent.contracts.factor_contrast import (
    FactorAliasSpec as FactorAliasSpec,
)
from mindie_agent.contracts.factor_contrast import (
    FactorContrast as FactorContrast,
)
from mindie_agent.contracts.factor_contrast import (
    FactorialInteraction2x2 as FactorialInteraction2x2,
)
from mindie_agent.contracts.factor_contrast import (
    FactorMechanismVerdict as FactorMechanismVerdict,
)
from mindie_agent.contracts.factor_contrast import (
    HostGapProvenance as HostGapProvenance,
)
from mindie_agent.contracts.factor_contrast import (
    OpPipeCounterSnapshot as OpPipeCounterSnapshot,
)
from mindie_agent.contracts.factor_contrast import (
    OpPipeEvidenceRef as OpPipeEvidenceRef,
)
from mindie_agent.contracts.factor_contrast import (
    OpPipeMetricState as OpPipeMetricState,
)
from mindie_agent.contracts.factor_contrast import (
    PersistedBuildPurposeTag as PersistedBuildPurposeTag,
)
from mindie_agent.contracts.factor_contrast import (
    RollbackVerification as RollbackVerification,
)
from mindie_agent.contracts.factor_contrast import (
    ServingAbRollbackRecord as ServingAbRollbackRecord,
)
from mindie_agent.contracts.factor_contrast import (
    ServingAcceptanceVerdict as ServingAcceptanceVerdict,
)
from mindie_agent.contracts.factor_contrast import (
    ServingComparisonManifest as ServingComparisonManifest,
)
from mindie_agent.contracts.factor_contrast import (
    ServingMetricsSnapshot as ServingMetricsSnapshot,
)
from mindie_agent.contracts.factor_contrast import (
    SpecializedSourceEntry as SpecializedSourceEntry,
)
from mindie_agent.contracts.factor_contrast import (
    SpecializedSourceRole as SpecializedSourceRole,
)
from mindie_agent.contracts.factor_contrast import (
    SpecializedSourceSet as SpecializedSourceSet,
)
from mindie_agent.contracts.factor_contrast import (
    StepWorkloadAlignmentResult as StepWorkloadAlignmentResult,
)
from mindie_agent.contracts.factor_contrast import (
    StepWorkloadSignature as StepWorkloadSignature,
)
from mindie_agent.contracts.factor_contrast import (
    WorkloadRole as WorkloadRole,
)
from mindie_agent.contracts.factor_contrast import (
    compute_serving_comparison_digest as compute_serving_comparison_digest,
)
from mindie_agent.contracts.factor_contrast import (
    recompute_effective_source_digest as recompute_effective_source_digest,
)
from mindie_agent.contracts.factor_contrast import (
    resolve_canonical_factor as resolve_canonical_factor,
)
from mindie_agent.contracts.factor_contrast import (
    validate_single_factor_isolation as validate_single_factor_isolation,
)
from mindie_agent.contracts.factor_contrast import (
    verify_specialized_source_distinctness as verify_specialized_source_distinctness,
)
from mindie_agent.contracts.factor_contrast import (
    verify_step_workload_alignment as verify_step_workload_alignment,
)
from mindie_agent.contracts.sim_screen import MetricDirection as MetricDirection
from mindie_agent.contracts.sim_screen import ScreenStatus as ScreenCandidateStatus
from mindie_agent.contracts.sim_screen import SimScreenEntry as ScreenCandidateLike
from mindie_agent.contracts.sim_screen import SimScreenEntry as ScreenCandidateRecord
from mindie_agent.contracts.sim_screen import SimScreenResult as ScreenResultLike
from mindie_agent.contracts.sim_screen import SimScreenResult as ScreenResultRecord
from mindie_agent.contracts.trace_structure import ProfileWindow

__all__ = (
    "AbGateVerdict", "AblationReceipt", "BuildPurposeTag",
    "CANONICAL_ABLATION_CORPUS_RELPATH", "CANONICAL_FACTOR_IDS", "CANONICAL_SINGLE_FACTORS",
    "CRITIC_VERDICTS", "CanonicalFactorId", "CanonicalFactorSpec", "CompileInputsSpec",
    "CounterDelta", "CounterDirection", "CriticReview", "CriticVerdict",
    "DEFAULT_CEILING_CONVERGENCE_RATIO", "DISTILL_CANDIDATE_SCHEMA", "DistillCandidate",
    "EXPERIMENT_CLASSES", "ExperimentBudget", "ExperimentClass", "ExperimentFingerprint",
    "ExperimentRecord", "ExperimentVerdict",
    "FACTOR_ALIASES", "FACTOR_CONTRAST_SCHEMA", "FactorAliasSpec", "FactorContrast",
    "FactorContrastBindingReceipt", "FactorMechanismVerdict", "FactorialInteraction2x2",
    "GOAL_MODES", "GoalMode", "HOST_GAP_PROVENANCE_SCHEMA", "HostGapProvenance", "IslandSummary",
    "JOURNAL_EMPIRICAL_PROMOTION_STAGES", "JOURNAL_EVIDENCE_SCOPES", "JOURNAL_LAYERS",
    "JOURNAL_NODE_STATUSES", "JOURNAL_OWNER_ROLES", "JOURNAL_PROMOTION_STAGES",
    "JOURNAL_SERVING_EVIDENCE_SCOPES",
    "JournalEvidenceScope", "JournalLayer", "JournalNodeStatus",
    "JournalOwnerRole", "JournalPromotionStage",
    "LoadedNativeLib", "METRIC_DIRECTIONS", "MetricDirection", "NON_PROMOTABLE_PURPOSES",
    "OpPipeCounterSnapshot", "OpPipeEvidenceRef", "OpPipeMetricState",
    "OptimizationPlan", "OptimizationPoint", "OptimizationQueue",
    "OptimizationTask", "PersistedBuildPurposeTag", "PreSubmitGateDecision", "PremiseInvalidationReceipt",
    "RollbackVerification", "RunStatus", "SERVING_AB_ROLLBACK_SCHEMA",
    "SERVING_CLIENT_TRIALS_SCHEMA", "SERVING_COMPARISON_MANIFEST_SCHEMA",
    "SERVING_ROLLBACK_RECEIPT_SCHEMA",
    "SPECIALIZED_SOURCE_SET_SCHEMA", "SearchFrontier", "SearchJournalNode",
    "ServingAbRollbackRecord", "ServingAcceptanceBindingReceipt", "ServingAcceptanceVerdict",
    "ServingComparisonManifest",
    "ServingMetricsSnapshot", "SpecializedSourceEntry", "SpecializedSourceRole",
    "SpecializedSourceSet", "StepWorkloadAlignmentResult", "StepWorkloadSignature", "TaskDispatch",
    "ScreenCandidateLike", "ScreenCandidateRecord", "ScreenCandidateStatus", "ScreenImportSummary",
    "ScreenLifecycleState", "ScreenResultLike", "ScreenResultRecord", "SimGateCalibration",
    "StagnationStatus", "StagnationVerdict", "TrialMeasurement",
    "VALID_BUILD_PURPOSE_TAGS", "VALID_PERSISTED_BUILD_PURPOSE_TAGS", "VALID_SERVING_VERDICTS", "WorkloadRole",
    "compute_serving_comparison_digest",
    "recompute_effective_source_digest", "resolve_canonical_factor",
    "validate_single_factor_isolation", "verify_specialized_source_distinctness",
    "verify_step_workload_alignment",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ZERO_SHA256 = "0" * 64
DISTILL_CANDIDATE_SCHEMA: Literal["mindie-distill-candidate/1"] = "mindie-distill-candidate/1"
EXP_RECORD_SCHEMA: Literal["mindie-exp-record/1"] = "mindie-exp-record/1"

ExperimentVerdict = Literal["supported", "subtarget_valid", "refuted", "inconclusive"]
METRIC_DIRECTIONS: tuple[MetricDirection, ...] = ("maximize", "minimize")
JournalLayer = Literal["framework", "kernel", "lower_layer"]
JournalNodeStatus = Literal["open", "active", "supported", "pruned", "blocked", "reopened"]
JournalEvidenceScope = Literal[
    "compile_only", "unit_op", "min_group_serving", "full_target_serving"
]
JournalPromotionStage = Literal[
    "none", "candidate_stackable", "scale_up_justified", "goal_converged"
]
JournalOwnerRole = Literal["fast_track", "core_codesign", "infra", "unspecified"]
CriticVerdict = Literal["continue", "stop_converged", "stop_budget", "stop_interrupted"]
GoalMode = Literal["ceiling_ratio", "explicit_target", "exploratory"]
JOURNAL_LAYERS: tuple[JournalLayer, ...] = ("framework", "kernel", "lower_layer")
JOURNAL_NODE_STATUSES: tuple[JournalNodeStatus, ...] = (
    "open", "active", "supported", "pruned", "blocked", "reopened",
)
JOURNAL_EVIDENCE_SCOPES: tuple[JournalEvidenceScope, ...] = (
    "compile_only", "unit_op", "min_group_serving", "full_target_serving",
)
JOURNAL_SERVING_EVIDENCE_SCOPES: tuple[JournalEvidenceScope, ...] = (
    "min_group_serving", "full_target_serving",
)
JOURNAL_PROMOTION_STAGES: tuple[JournalPromotionStage, ...] = (
    "none", "candidate_stackable", "scale_up_justified", "goal_converged",
)
JOURNAL_EMPIRICAL_PROMOTION_STAGES: tuple[JournalPromotionStage, ...] = (
    "candidate_stackable", "scale_up_justified", "goal_converged",
)
_EMPIRICAL_PROMOTION_STAGES: tuple[JournalPromotionStage, ...] = JOURNAL_EMPIRICAL_PROMOTION_STAGES
JOURNAL_OWNER_ROLES: tuple[JournalOwnerRole, ...] = (
    "fast_track", "core_codesign", "infra", "unspecified",
)
CRITIC_VERDICTS: tuple[CriticVerdict, ...] = (
    "continue", "stop_converged", "stop_budget", "stop_interrupted",
)
GOAL_MODES: tuple[GoalMode, ...] = ("ceiling_ratio", "explicit_target", "exploratory")
ScreenLifecycleState = Literal["queued", "screened_out", "pending", "measured"]
RunStatus = Literal[
    "completed",
    "compile_failed",
    "infra_failed",
    "measurement_invalid",
    "timeout",
    "interrupted",
    "unknown",
]
StagnationStatus = Literal[
    "no_attempts",
    "progressing",
    "monitoring",
    "repair_execution_conditions",
    "stalled",
]


def _validate_task_brief(brief: str) -> None:
    if not isinstance(brief, str) or not brief.strip() or len(brief) > 4096:
        raise ValueError("Provide a nonempty task brief of at most 4096 characters")


@dataclass(frozen=True, slots=True)
class OptimizationPoint:
    """One investigation. The observed time is a prioritization signal, never an estimated saving."""

    task_id: str
    kind: Literal["kernel", "framework"]
    rank_id: str
    name: str
    semantic_block: str
    measured_ms: float
    calls: int
    scope: str
    brief: str

    def __post_init__(self) -> None:
        _validate_task_brief(self.brief)
        labels = (self.task_id, self.rank_id, self.name, self.semantic_block, self.scope)
        if self.kind not in ("framework", "kernel") or not all(
            isinstance(value, str) and value.strip() and value.isprintable() for value in labels
        ):
            raise ValueError("Incomplete optimization point")
        if (type(self.measured_ms) not in (int, float) or not 0 < self.measured_ms < math.inf
                or type(self.calls) is not int or self.calls < 1):
            raise ValueError("Require positive time and observation count")


@dataclass(frozen=True, slots=True)
class OptimizationPlan:
    """Ranked points from a specific profile and baseline, in dispatch order."""

    plan_id: str
    profile_sha256: str
    baseline: str
    depends_on: tuple[str, ...]
    points: tuple[OptimizationPoint, ...]
    excluded_wait_anchors: int
    window: ProfileWindow
    config_key: str | None = None

    def __post_init__(self) -> None:
        if self.config_key is not None and (
            not self.config_key or self.config_key != self.config_key.strip() or not self.config_key.isprintable()
        ):
            raise ValueError("Use a nonempty, printable config key without outer whitespace")
        if (not _HEX64_RE.fullmatch(self.profile_sha256) or self.profile_sha256 == _ZERO_SHA256
                or not re.fullmatch("sha256:[a-f0-9]{64}", self.baseline) or self.baseline[7:] == _ZERO_SHA256):
            raise ValueError("Invalid optimization plan digests")
        if (not self.plan_id or not self.points or type(self.excluded_wait_anchors) is not int
                or self.excluded_wait_anchors < 0
                or len({p.task_id for p in self.points}) != len(self.points)):
            raise ValueError("Require a nonempty plan with distinct investigation points")


@dataclass(frozen=True, slots=True)
class TaskDispatch:
    """Only a new claim authorizes spawning a worker. A resumed owner must reconcile first."""

    state: Literal["claimed", "resume", "capacity", "blocked", "reconcile", "complete"]
    task: OptimizationTask | None

    def __post_init__(self) -> None:
        if self.state not in ("claimed", "resume", "capacity", "blocked", "reconcile", "complete"):
            raise ValueError("Unknown dispatch state")
        if (self.task is not None) != (self.state in ("claimed", "resume", "reconcile")):
            raise ValueError("Dispatch and assignment disagree")
        if self.task is not None and self.task.state != ("claimed" if self.state == "resume" else self.state):
            raise ValueError("Assignment state does not match dispatch")


@dataclass(frozen=True, slots=True)
class OptimizationQueue:
    """Task IDs at one read snapshot. Claim rechecks integrity and exclusivity before dispatch."""

    campaign_id: str
    ready: tuple[str, ...]
    blocked: tuple[str, ...]
    claimed: tuple[str, ...]
    reconcile: tuple[str, ...]
    submitted: tuple[str, ...]
    plan_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OptimizationTask:
    """Small, restartable assignment snapshot. A submission has no performance verdict."""

    campaign_id: str
    task_id: str
    brief: str
    depends_on: tuple[str, ...]
    scopes: tuple[str, ...]
    state: Literal["pending", "claimed", "reconcile", "submitted"]
    attempt: int
    owner: str | None
    expires_at: float | None
    sha256: str | None
    size_bytes: int

    def __post_init__(self) -> None:
        _validate_task_brief(self.brief)
        if self.state not in ("pending", "claimed", "reconcile", "submitted"):
            raise ValueError("Invalid task state")
        if self.attempt < 0 or (self.state != "pending" and self.attempt == 0):
            raise ValueError("Invalid task attempt")
        if (self.owner is None) != (self.state == "pending"):
            raise ValueError("Invalid task owner")
        if (self.expires_at is not None) != (self.state in ("claimed", "reconcile")):
            raise ValueError("Invalid task expiry")
        if self.state == "submitted":
            if self.size_bytes <= 0 or not _HEX64_RE.fullmatch(self.sha256 or ""):
                raise ValueError("Missing submission digest or content")
        elif self.sha256 is not None or self.size_bytes != 0:
            raise ValueError("Unexpected submission")


@dataclass(frozen=True, slots=True)
class LoadedNativeLib:
    """Immutable native `.so` runtime proof (all-zero fake SHA strictly rejected)."""

    path: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.path.strip():
            raise ValueError("loaded native lib path must be non-empty")
        norm = self.sha256.removeprefix("sha256:").lower()
        if not _HEX64_RE.match(norm) or norm == _ZERO_SHA256:
            raise ValueError(
                f"invalid or all-zero loaded_so_sha256 for {self.path!r}: {self.sha256!r}"
            )


@dataclass(frozen=True, slots=True)
class ExperimentFingerprint:
    """Deterministic source + native runtime proof."""

    source_digest: str  # "sha256:<64hex>" from core.io.source_fingerprint
    git_head: str  # 40-char git commit SHA
    dirty: bool
    config_key: str  # Canonical sorted key of runtime/model knobs
    loaded_so_sha256: tuple[LoadedNativeLib, ...] = field(default_factory=tuple)
    redacted_env: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # core/redact allow
    untracked_files: int = 0
    submodules: int = 0
    target_knobs: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    specialized_source_set: SpecializedSourceSet | None = None

    def __post_init__(self) -> None:
        digest_hex = self.source_digest.removeprefix("sha256:").lower()
        if not _HEX64_RE.match(digest_hex) or digest_hex == _ZERO_SHA256:
            raise ValueError(f"invalid source_digest: {self.source_digest!r}")
        if not _HEX40_RE.match(self.git_head.lower()):
            raise ValueError(f"git_head must be 40-char lowercase hex, got {self.git_head!r}")
        if self.specialized_source_set is not None:
            if not isinstance(self.specialized_source_set, SpecializedSourceSet):
                raise ValueError("specialized_source_set must be a SpecializedSourceSet")
            if digest_hex != self.specialized_source_set.effective_source_digest:
                raise ValueError(
                    f"ExperimentFingerprint.source_digest ({digest_hex}) does not match "
                    f"recomputed specialized_source_set.effective_source_digest "
                    f"({self.specialized_source_set.effective_source_digest})"
                )

    @property
    def effective_source_digest(self) -> str:
        return self.source_digest

    @property
    def base_repo_source_digest(self) -> str:
        if self.specialized_source_set is not None:
            return self.specialized_source_set.prefixed_base_repo_digest
        return self.source_digest


@dataclass(frozen=True, slots=True)
class SimGateCalibration:
    """Calibrated AB/BA gate thresholds derived from sim headroom + profiler jitter (A-INT-08)."""

    min_speedup_ratio: float
    noise_margin: float
    sim_headroom_ratio: float | None
    profiler_jitter_ratio: float
    reason: str


@dataclass(frozen=True, slots=True)
class TrialMeasurement:
    """One paired AB/BA (or ABBA) round measurement from `profiler bench pr-ab` or `compare`."""

    round_index: int
    order: Literal["AB", "BA"]
    baseline_metric: float | None
    candidate_metric: float | None
    baseline_status: RunStatus | Literal["unpaired"] = "completed"
    candidate_status: RunStatus | Literal["unpaired"] = "completed"
    evidence_sha256: str = ""
    thermal_throttled: bool = False
    card_seconds: float | None = None
    block_id: str | None = None
    baseline_evidence_sha256: str | None = None
    candidate_evidence_sha256: str | None = None
    baseline_source_digest: str | None = None
    candidate_source_digest: str | None = None
    candidate_id: str | None = None
    config_key: str | None = None
    workload_id: str | None = None
    metric_name: str | None = None
    direction: MetricDirection | None = None
    unit: str | None = None
    baseline_run_id: str | None = None
    candidate_run_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.round_index) is not int or self.round_index < 1:
            raise ValueError("round_index must be >= 1")
        if self.card_seconds is not None and (
            type(self.card_seconds) not in (float, int)
            or self.card_seconds < 0 or not math.isfinite(self.card_seconds)
        ):
            raise ValueError("card_seconds must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class AbGateVerdict:
    """Four-stage scientific gate evaluation verdict (Gate1..Gate4 + anti-multiply guard)."""

    verdict: ExperimentVerdict
    outcome: str
    gate_reached: Literal[1, 2, 3, 4]
    compile_ok: bool
    oracle_passed: bool
    measurement_passed: bool
    ablation_retained: bool | None
    paired_rounds: int
    direction: MetricDirection
    baseline_median: float | None
    candidate_median: float | None
    speedup_ratio: float | None
    min_speedup_ratio: float
    noise_margin: float
    ci_lower_ratio: float | None
    joint_measurement_verified: bool
    distill_ready: bool
    problems: tuple[str, ...] = field(default_factory=tuple)
    confidence_level: float = 0.95
    independent_block_count: int = 0
    confidence_method: str = "exact_binomial_sign_test_median_lower"
    pair_ratios: tuple[tuple[int, float], ...] = ()
    block_ratios: tuple[tuple[str, float], ...] = ()
    order_effects: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class StagnationVerdict:
    """Model-free stagnation verdict separating infra faults from algorithmic exhaustion."""

    status: StagnationStatus
    algorithmic_stagnation: bool
    promotion_ready: bool
    stalled_count: int
    consecutive_limit: int
    infra_failure_count: int
    distinct_refuted_hashes: tuple[str, ...]
    tail_exp_ids: tuple[str, ...]
    reason: str
    recommended_action: Literal[
        "continue", "repair_environment", "pivot_optimization_direction", "stop_budget_exhausted"
    ]


@dataclass(frozen=True, slots=True)
class ExperimentBudget:
    """Hard resource bounds for an optimization campaign."""

    max_runs: int | None = None
    max_card_seconds: float | None = None
    spent_runs: int = 0
    spent_card_seconds: float = 0.0
    outstanding_runs: int = 0
    outstanding_card_seconds: float = 0.0
    unknown_cost_runs: int = 0
    unknown_reserved_runs: int = 0


@dataclass(frozen=True, slots=True)
class PreSubmitGateDecision:
    """Pre-device submission gate output preventing duplicate NPU burn or budget overrun."""

    decision: Literal["submit", "duplicate", "screened_out", "budget_exhausted"]
    reason: str
    prior_exp_id: str | None = None
    prior_verdict: ExperimentVerdict | None = None
    budget: ExperimentBudget = field(default_factory=ExperimentBudget)
    exp_id: str | None = None
    slots: int | None = None
    duration_seconds: float | None = None
    reserved_card_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ScreenImportSummary:
    """Receipt returned by `mindie-agent exp screen-import`."""

    campaign_id: str
    imported_total: int
    queued_count: int
    screened_out_count: int
    pending_preserved_count: int  # Infra errors strictly preserved as pending


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """Immutable canonical record committed to `exp-ledger.sqlite3`."""

    campaign_id: str
    exp_id: str
    hypothesis: str
    fingerprint: ExperimentFingerprint
    direction: MetricDirection
    run_status: RunStatus
    run_ids: tuple[str, ...]
    conditions: tuple[tuple[str, str], ...]
    trials: tuple[TrialMeasurement, ...]
    gate_verdict: AbGateVerdict
    parent_exp_ids: tuple[str, ...] = field(default_factory=tuple)
    baseline_exp_id: str | None = None
    baseline_source_digest: str | None = None
    joint_measurement_digest: str | None = None  # Mandatory when len(parent_exp_ids) >= 2
    screen_state: ScreenLifecycleState = "measured"
    card_seconds: float | None = None
    supersedes_exp_id: str | None = None
    new_observation: bool = False
    divergent_layer_identified: bool = False
    created_at_utc: str = ""
    target_knobs: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    sim_headroom_ratio: float | None = None
    admission: Literal["reserved", "out_of_band", "overrun", "unknown_cost"] = "out_of_band"
    experiment_class: ExperimentClass = "standard"
    build_purpose: PersistedBuildPurposeTag = "unknown"

    def __post_init__(self) -> None:
        if self.sim_headroom_ratio is not None and (
            not math.isfinite(self.sim_headroom_ratio) or self.sim_headroom_ratio <= 0.0
        ):
            raise ValueError("sim_headroom_ratio must be finite and > 0")
        if self.experiment_class not in EXPERIMENT_CLASSES:
            raise ValueError(f"Unknown experiment_class: {self.experiment_class!r}")
        if self.build_purpose not in VALID_BUILD_PURPOSE_TAGS and self.build_purpose != "unknown":
            raise ValueError(f"Unknown build_purpose: {self.build_purpose!r}")


@dataclass(frozen=True, slots=True)
class AblationReceipt:
    """Immutable ablation & statistical verification receipt embedded in `mindie-distill-candidate/1`."""

    retained: bool | None
    speedup_ratio: float | None
    ci_lower_ratio: float | None
    paired_rounds: int
    joint_measurement_verified: bool
    distill_ready: bool
    confidence_level: float = 0.95
    independent_block_count: int = 0


@dataclass(frozen=True, slots=True)
class DistillCandidate:
    """Frozen S8 `mindie-distill-candidate/1` handoff payload from `exp` to `kb distill`."""

    exp_id: str
    campaign_id: str
    title: str
    domain: str
    tier: Literal["L1", "L2", "L3", "L4"]
    verdict: ExperimentVerdict
    conditions: tuple[tuple[str, str], ...]
    fingerprint: ExperimentFingerprint
    ablation_receipt: AblationReceipt
    observation: str
    root_cause: str
    fix: str
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)
    schema: Literal["mindie-distill-candidate/1"] = DISTILL_CANDIDATE_SCHEMA


@dataclass(frozen=True, slots=True)
class SearchJournalNode:
    """One hypothesis node in a multi-island optimization search journal."""

    campaign_id: str
    node_id: str
    island: str
    layer: JournalLayer
    hypothesis: str
    status: JournalNodeStatus
    parent_node_id: str | None = None
    premises: tuple[str, ...] = field(default_factory=tuple)
    invalidated_premises: tuple[str, ...] = field(default_factory=tuple)
    metric_value: float | None = None
    prune_reason: str | None = None
    note: str = ""
    created_at_utc: str = ""
    updated_at_utc: str = ""
    metric_name: str | None = None
    metric_unit: str | None = None
    metric_direction: MetricDirection | None = None
    workload_tag: str | None = None
    evidence_scope: JournalEvidenceScope | None = None
    promotion_stage: JournalPromotionStage | None = None
    owner_role: JournalOwnerRole | None = None
    evidence_run_id: str | None = None
    updated_rev: int | None = None
    quarantined_promotion_stage: JournalPromotionStage | None = None

    def __post_init__(self) -> None:
        if self.layer not in JOURNAL_LAYERS:
            raise ValueError(f"Unknown journal layer: {self.layer!r}")
        if self.status not in JOURNAL_NODE_STATUSES:
            raise ValueError(f"Unknown journal node status: {self.status!r}")
        if not self.island.strip() or not self.hypothesis.strip():
            raise ValueError("Journal node requires nonempty island and hypothesis")
        if self.metric_value is not None and (
            isinstance(self.metric_value, bool)
            or not isinstance(self.metric_value, (int, float))
            or not math.isfinite(self.metric_value)
        ):
            raise ValueError("Journal node metric_value must be finite")
        if self.metric_direction is not None and self.metric_direction not in METRIC_DIRECTIONS:
            raise ValueError(f"Unknown journal metric_direction: {self.metric_direction!r}")
        if self.evidence_scope is not None and self.evidence_scope not in JOURNAL_EVIDENCE_SCOPES:
            raise ValueError(f"Unknown journal evidence_scope: {self.evidence_scope!r}")
        if self.promotion_stage is not None and self.promotion_stage not in JOURNAL_PROMOTION_STAGES:
            raise ValueError(f"Unknown journal promotion_stage: {self.promotion_stage!r}")
        if (
            self.evidence_scope == "compile_only"
            and self.promotion_stage in JOURNAL_EMPIRICAL_PROMOTION_STAGES
        ):
            raise ValueError(
                f"compile_only journal node cannot claim empirical promotion_stage={self.promotion_stage!r}"
            )
        if self.quarantined_promotion_stage is not None:
            if self.quarantined_promotion_stage not in JOURNAL_EMPIRICAL_PROMOTION_STAGES:
                raise ValueError(
                    "quarantined_promotion_stage must be an empirical promotion stage, "
                    f"got {self.quarantined_promotion_stage!r}"
                )
            if self.evidence_scope != "compile_only" or self.promotion_stage is not None:
                raise ValueError(
                    "quarantined_promotion_stage requires evidence_scope='compile_only' and promotion_stage=None"
                )
        if self.owner_role is not None and self.owner_role not in JOURNAL_OWNER_ROLES:
            raise ValueError(f"Unknown journal owner_role: {self.owner_role!r}")
        if self.updated_rev is not None and (type(self.updated_rev) is not int or self.updated_rev < 0):
            raise ValueError("Journal node updated_rev must be a nonnegative integer")
        for field_name, field_value in (
            ("metric_name", self.metric_name),
            ("metric_unit", self.metric_unit),
            ("workload_tag", self.workload_tag),
            ("evidence_run_id", self.evidence_run_id),
        ):
            if field_value is not None and (
                not isinstance(field_value, str)
                or not field_value.strip()
                or not field_value.isprintable()
                or len(field_value) > 128
            ):
                raise ValueError(f"Journal node {field_name} must be 1..128 printable characters")


DEFAULT_CEILING_CONVERGENCE_RATIO: float = 0.65


@dataclass(frozen=True, slots=True)
class CriticReview:
    """Recorded Red-Team Critic checkpoint evaluating search coverage and stopping readiness."""

    campaign_id: str
    review_id: str
    verdict: CriticVerdict
    summary: str
    gaps: tuple[str, ...] = field(default_factory=tuple)
    created_at_utc: str = ""
    achieved_ceiling_ratio: float | None = None
    profile_wave: int | None = None
    goal_mode: GoalMode = "ceiling_ratio"
    reviewed_journal_rev: int | None = None
    interrupted_node_ids: tuple[str, ...] = field(default_factory=tuple)
    ceiling_target_ratio: float | None = None
    target_metric_name: str | None = None
    target_metric_unit: str | None = None
    target_metric_direction: MetricDirection | None = None
    target_threshold: float | None = None
    target_workload_tag: str | None = None
    target_evidence_scope: JournalEvidenceScope | None = None

    def __post_init__(self) -> None:
        if self.verdict not in CRITIC_VERDICTS:
            raise ValueError(f"Unknown critic verdict: {self.verdict!r}")
        if self.goal_mode not in GOAL_MODES:
            raise ValueError(f"Unknown goal mode: {self.goal_mode!r}")
        if not self.summary.strip():
            raise ValueError("Critic review requires a nonempty summary")
        if self.achieved_ceiling_ratio is not None and (
            isinstance(self.achieved_ceiling_ratio, bool)
            or not isinstance(self.achieved_ceiling_ratio, (int, float))
            or not math.isfinite(self.achieved_ceiling_ratio)
            or self.achieved_ceiling_ratio <= 0.0
            or self.achieved_ceiling_ratio > 2.0
        ):
            raise ValueError("achieved_ceiling_ratio must be finite in (0, 2]")
        if self.profile_wave is not None and (
            type(self.profile_wave) is not int or self.profile_wave < 1
        ):
            raise ValueError("profile_wave must be an integer >= 1")
        if self.reviewed_journal_rev is not None and (
            type(self.reviewed_journal_rev) is not int or self.reviewed_journal_rev < 0
        ):
            raise ValueError("reviewed_journal_rev must be a nonnegative integer")
        if self.ceiling_target_ratio is not None and (
            isinstance(self.ceiling_target_ratio, bool)
            or not isinstance(self.ceiling_target_ratio, (int, float))
            or not math.isfinite(self.ceiling_target_ratio)
            or self.ceiling_target_ratio <= 0.0
            or self.ceiling_target_ratio > 1.0
        ):
            raise ValueError("ceiling_target_ratio must be finite in (0, 1]")
        for node_id in self.interrupted_node_ids:
            if not isinstance(node_id, str) or not node_id.strip() or not node_id.isprintable():
                raise ValueError("interrupted_node_ids entries must be nonempty printable strings")
        if (
            self.target_metric_direction is not None
            and self.target_metric_direction not in METRIC_DIRECTIONS
        ):
            raise ValueError(
                f"Unknown critic target_metric_direction: {self.target_metric_direction!r}"
            )
        if self.target_threshold is not None and (
            isinstance(self.target_threshold, bool)
            or not isinstance(self.target_threshold, (int, float))
            or not math.isfinite(self.target_threshold)
        ):
            raise ValueError("target_threshold must be finite")
        if (
            self.target_evidence_scope is not None
            and self.target_evidence_scope not in JOURNAL_SERVING_EVIDENCE_SCOPES
        ):
            raise ValueError(
                "target_evidence_scope must be a serving scope "
                f"({', '.join(JOURNAL_SERVING_EVIDENCE_SCOPES)}), got {self.target_evidence_scope!r}"
            )
        for field_name, field_value in (
            ("target_metric_name", self.target_metric_name),
            ("target_metric_unit", self.target_metric_unit),
            ("target_workload_tag", self.target_workload_tag),
        ):
            if field_value is not None and (
                not isinstance(field_value, str)
                or not field_value.strip()
                or not field_value.isprintable()
                or len(field_value) > 128
            ):
                raise ValueError(f"Critic review {field_name} must be 1..128 printable characters")


@dataclass(frozen=True, slots=True)
class IslandSummary:
    """Per-island exploration summary for MAP-Elites / portfolio balance."""

    island: str
    total: int
    open_count: int
    active_count: int
    supported_count: int
    pruned_count: int
    blocked_count: int
    reopened_count: int
    best_metric: float | None
    best_node_id: str | None
    layers: tuple[JournalLayer, ...] = field(default_factory=tuple)
    metric_unit: str | None = None
    metric_direction: MetricDirection | None = None
    workload_tag: str | None = None
    mixed_metric_units: tuple[str, ...] = field(default_factory=tuple)
    comparable_groups_count: int = 0
    open_core_codesign_count: int = 0
    highest_promotion_stage: JournalPromotionStage | None = None
    metric_name: str | None = None
    evidence_scope: JournalEvidenceScope | None = None


@dataclass(frozen=True, slots=True)
class PremiseInvalidationReceipt:
    """Receipt returned when an empirical finding invalidates a prior pruning premise."""

    campaign_id: str
    premise_query: str
    reason: str
    reopened_nodes: tuple[SearchJournalNode, ...] = field(default_factory=tuple)
    reopened_islands: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class SearchFrontier:
    """Portfolio coverage, tunnel-vision, premise-invalidation, and stopping-readiness summary."""

    campaign_id: str
    direction: MetricDirection
    total_nodes: int
    islands: tuple[IslandSummary, ...]
    layer_explored_counts: tuple[tuple[JournalLayer, int], ...]
    untouched_layers: tuple[JournalLayer, ...]
    reopened_node_ids: tuple[str, ...]
    single_island_tunnel_vision: bool
    tunnel_vision_island: str | None
    latest_critic: CriticReview | None
    ready_to_stop: bool
    stop_blockers: tuple[str, ...]
    ceiling_target_ratio: float = DEFAULT_CEILING_CONVERGENCE_RATIO
    latest_ceiling_ratio: float | None = None
    latest_profile_wave: int | None = None
    goal_mode: GoalMode = "ceiling_ratio"
    active_node_ids: tuple[str, ...] = field(default_factory=tuple)
    open_core_codesign_node_ids: tuple[str, ...] = field(default_factory=tuple)
    interrupted_node_ids: tuple[str, ...] = field(default_factory=tuple)
    snapshot_journal_rev: int = 0
    quarantined_node_ids: tuple[str, ...] = field(default_factory=tuple)
    target_metric_name: str | None = None
    target_metric_unit: str | None = None
    target_metric_direction: MetricDirection | None = None
    target_threshold: float | None = None
    target_workload_tag: str | None = None
    target_evidence_scope: JournalEvidenceScope | None = None


@dataclass(frozen=True, slots=True)
class FactorContrastBindingReceipt:
    """Receipt returned after atomically recording a `FactorContrast` and binding `journal_rev`."""

    contrast: FactorContrast
    journal_rev: int
    idempotent_replay: bool
    bound_node_id: str | None = None


@dataclass(frozen=True, slots=True)
class ServingAcceptanceBindingReceipt:
    """Receipt returned after atomically recording a `ServingAbRollbackRecord` and binding `journal_rev`."""

    acceptance: ServingAbRollbackRecord
    journal_rev: int
    idempotent_replay: bool
    bound_node_id: str | None = None
