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

from mindie_agent.contracts.sim_screen import MetricDirection as MetricDirection
from mindie_agent.contracts.sim_screen import ScreenStatus as ScreenCandidateStatus
from mindie_agent.contracts.sim_screen import SimScreenEntry as ScreenCandidateLike
from mindie_agent.contracts.sim_screen import SimScreenEntry as ScreenCandidateRecord
from mindie_agent.contracts.sim_screen import SimScreenResult as ScreenResultLike
from mindie_agent.contracts.sim_screen import SimScreenResult as ScreenResultRecord

__all__ = (
    "AbGateVerdict", "AblationReceipt", "DISTILL_CANDIDATE_SCHEMA", "DistillCandidate",
    "ExperimentBudget", "ExperimentFingerprint", "ExperimentRecord", "ExperimentVerdict",
    "LoadedNativeLib", "MetricDirection", "PreSubmitGateDecision", "RunStatus",
    "ScreenCandidateLike", "ScreenCandidateRecord", "ScreenCandidateStatus", "ScreenImportSummary",
    "ScreenLifecycleState", "ScreenResultLike", "ScreenResultRecord", "SimGateCalibration",
    "StagnationStatus", "StagnationVerdict", "TrialMeasurement",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ZERO_SHA256 = "0" * 64
DISTILL_CANDIDATE_SCHEMA: Literal["mindie-distill-candidate/1"] = "mindie-distill-candidate/1"
EXP_RECORD_SCHEMA: Literal["mindie-exp-record/1"] = "mindie-exp-record/1"

ExperimentVerdict = Literal["supported", "subtarget_valid", "refuted", "inconclusive"]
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

    def __post_init__(self) -> None:
        digest_hex = self.source_digest.removeprefix("sha256:").lower()
        if not _HEX64_RE.match(digest_hex) or digest_hex == _ZERO_SHA256:
            raise ValueError(f"invalid source_digest: {self.source_digest!r}")
        if not _HEX40_RE.match(self.git_head.lower()):
            raise ValueError(f"git_head must be 40-char lowercase hex, got {self.git_head!r}")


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
    baseline_status: RunStatus = "completed"
    candidate_status: RunStatus = "completed"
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

    def __post_init__(self) -> None:
        if self.sim_headroom_ratio is not None and (
            not math.isfinite(self.sim_headroom_ratio) or self.sim_headroom_ratio <= 0.0
        ):
            raise ValueError("sim_headroom_ratio must be finite and > 0")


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
