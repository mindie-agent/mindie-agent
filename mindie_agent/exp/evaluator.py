# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scientific AB/BA gate evaluator, anti-multiply guard, budget gate, and stagnation detector.

[Role] Pure zero-I/O scientific evaluation engine for `mindie_agent.exp` implementing:
- Recursive evidence scanning (`walk`, `flagged`, `guard_regression`)
- Anti-unmeasured-speedup-multiplication guard for composite experiments
- AB/BA (ABBA) paired statistical significance + 4-stage funnel gate
- Budget gate (`max_runs`, `max_card_seconds`)
- `<5ms` zero-external-dependency model-free stagnation detector (`assess_stagnation`)
- Parsers for `mindie-bench-pr-ab/1` and `profiler compare` trial summaries
[Invariants]
- Imports ONLY Python stdlib and `mindie_agent.exp.api` (zero SQLite, network, or third-party deps).
- `assess_stagnation` strictly separates infra/environment failures from algorithmic exhaustion.
- Composite/stacked candidates cannot bypass fresh joint AB/BA verification.
[Timeouts & Locks] Pure in-memory computation (<5 ms for stagnation scan).
[Side-Effect Policy] Strictly pure and side-effect-free.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal, cast, get_args

from mindie_agent.contracts.sim_screen import metric_unit
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.result import unwrap_mindie_result
from mindie_agent.exp.api import (
    EXP_RECORD_SCHEMA,
    EXPERIMENT_CLASSES,
    NON_PROMOTABLE_PURPOSES,
    VALID_PERSISTED_BUILD_PURPOSE_TAGS,
    AbGateVerdict,
    ExperimentBudget,
    ExperimentClass,
    ExperimentRecord,
    ExperimentVerdict,
    MetricDirection,
    PersistedBuildPurposeTag,
    RunStatus,
    SimGateCalibration,
    SpecializedSourceSet,
    StagnationStatus,
    StagnationVerdict,
    TrialMeasurement,
    recompute_effective_source_digest,
    verify_specialized_source_distinctness,
)

__all__ = (
    "UnmeasuredCompositeSpeedupError",
    "assess_stagnation",
    "assert_no_unmeasured_speedup_multiplication",
    "evaluate_ab_gate",
    "evaluate_budget_gate",
    "flagged",
    "guard_regression",
    "parse_compare_trials",
    "parse_pr_ab_trials",
    "recommended_gate_from_sim",
    "required_pair_count",
    "walk",
)

_ZERO_SHA256 = "0" * 64
CI_LOWER_NOT_ABOVE_UNITY = "ci_lower_not_above_unity"

_INFRA_RUN_STATUSES: frozenset[str] = frozenset(
    {
        "compile_failed",
        "infra_failed",
        "timeout",
        "interrupted",
    }
)
_INFRA_OUTCOMES: frozenset[str] = frozenset(
    {
        "compile_failed",
        "infra_failed",
        "ssh_error",
        "oom_collision",
        "thermal_throttle",
        "lease_expired",
        "timeout",
        "interrupted",
    }
)
_TRUTHY_FLAG_IGNORE = frozenset({"", "0", "false", "no", "none", "ok", "pass", "passed"})
_INFRA_EVIDENCE_KEYS = frozenset({
    "infra_error", "infra_error_reason", "infra_failed", "ssh_error", "oom", "oom_collision",
    "lease_expired", "thermal_throttle",
})
_INFRA_LOG_RE = re.compile(
    r"\b(?:ssh(?:\s+connection)?[ :]+(?:connection[ :]+)?(?:reset|refused|closed|timed out|failed|error)"
    r"|out of memory|oom (?:collision|killer|error)|(?:lease|fence token) (?:expired|lost)"
    r"|infra(?:structure)?[ _-]+(?:error|fail(?:ed|ure)))\b",
    re.I,
)


class UnmeasuredCompositeSpeedupError(ValueError):
    """Raised when stacked/multi-parent speedup is estimated by multiplication without joint AB/BA."""


def assert_no_unmeasured_speedup_multiplication(
    *,
    parent_exp_ids: tuple[str, ...],
    is_stacked_patch: bool,
    claimed_speedup_ratio: float | None,
    joint_measurement_digest: str | None,
    parent_measurement_digests: frozenset[str],
    paired_rounds: int,
    estimated_by_product: bool = False,
) -> None:
    """Enforce composite anti-multiply guard: stacked changes MUST have fresh joint AB/BA evidence."""
    if estimated_by_product:
        raise UnmeasuredCompositeSpeedupError(
            "Multiplying independent parent speedups into ledger is strictly forbidden; "
            "run a joint AB/BA measurement on the combined source first."
        )
    is_composite = len(parent_exp_ids) >= 2 or is_stacked_patch
    if not is_composite or claimed_speedup_ratio is None:
        return
    digest = (joint_measurement_digest or "").strip()
    norm_digest = digest.removeprefix("sha256:").lower()
    if paired_rounds < 1 or _sha256(digest) is None:
        raise UnmeasuredCompositeSpeedupError(
            "Composite/stacked candidate requires >=1 fresh joint AB/BA paired round "
            "and a non-empty non-zero joint_measurement_digest."
        )
    norm_parents = {p.strip().removeprefix("sha256:").lower() for p in parent_measurement_digests}
    if digest in parent_measurement_digests or norm_digest in norm_parents:
        raise UnmeasuredCompositeSpeedupError(
            f"joint_measurement_digest {digest!r} reuses a parent measurement; "
            "fresh joint silicon measurement is required."
        )


def walk(obj: Any) -> Iterator[Any]:
    """Recursively yield every nested node in JSON-like evidence trees (cycle-safe)."""
    seen: set[int] = set()
    stack: list[Any] = [obj]
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, Mapping):
            obj_id = id(current)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            stack.extend(reversed(tuple(current.values())))
        elif isinstance(current, (list, tuple)):
            obj_id = id(current)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            stack.extend(reversed(current))


def flagged(evidence: Any, flag_keys: Collection[str]) -> bool:
    """Return True if any mapping in `walk(evidence)` carries a truthy value for any key."""
    if not flag_keys:
        return False
    targets = frozenset(flag_keys)
    for node in walk(evidence):
        if not isinstance(node, Mapping):
            continue
        for key in targets:
            if key not in node:
                continue
            val = node[key]
            if val is True:
                return True
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                return True
            if isinstance(val, str) and val.strip().lower() not in _TRUTHY_FLAG_IGNORE:
                return True
            if isinstance(val, (list, tuple, Mapping)) and len(val) > 0:
                return True
    return False


def classify_record_run_status(evidence: Mapping[str, object], status: RunStatus) -> RunStatus:
    """Recognize infrastructure failures from explicit failure and gate evidence."""
    if status in _INFRA_RUN_STATUSES:
        return status
    failures = (evidence.get("failure_evidence"), evidence.get("gate_evidence"))
    if flagged(failures, _INFRA_EVIDENCE_KEYS) or any(
        isinstance(node, str) and (
            node.strip().lower() in _INFRA_EVIDENCE_KEYS or _INFRA_LOG_RE.search(node)
        ) for node in walk(failures)
    ):
        return "infra_failed"
    return status


@dataclass(frozen=True, slots=True)
class _GuardObservation:
    name: str
    regression: float | None
    failure: str | None


def _required_number(value: object, name: str) -> float:
    number = _finite_float_or_none(value)
    if number is None:
        raise ValueError(f"{name} must be a finite number")
    return number


_GUARD_FIELDS = frozenset({
    "regressed", "passed", "ok", "status", "speedup_ratio", "ratio", "regression_pct",
    "baseline", "candidate", "baseline_metric", "candidate_metric", "direction",
})
_GUARD_METADATA = frozenset({"name", "rounds", "round_count", "paired_rounds"})


def _decode_guard(name: str, raw: object) -> _GuardObservation:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("guard name must be a nonempty string")
    if not isinstance(raw, Mapping):
        return _GuardObservation(name, _required_number(raw, name), None)
    if "name" in raw and (not isinstance(raw["name"], str) or not raw["name"].strip()):
        raise ValueError("guard name must be a nonempty string")
    # A summary flag must not silently swallow named workloads or a second metric.
    if raw.keys() - _GUARD_FIELDS - _GUARD_METADATA or any(
        arm in raw and f"{arm}_metric" in raw for arm in ("baseline", "candidate")
    ):
        raise ValueError(f"{name} requires one unambiguous guard observation")
    flag_keys = raw.keys() & {"passed", "ok", "regressed"}
    for key in flag_keys:
        if type(raw[key]) is not bool:
            raise ValueError(f"{name}.{key} must be a boolean")
    status = raw.get("status")
    if "status" in raw and status not in ("completed", "passed", "ok", "failed", "regressed", "error"):
        raise ValueError(f"{name}.status is invalid")
    for count in raw.keys() & {"rounds", "round_count", "paired_rounds"}:
        if type(raw[count]) is not int or raw[count] < 1:
            raise ValueError(f"{name}.{count} must be a positive integer")
    numeric_forms = sum((
        "regression_pct" in raw, "speedup_ratio" in raw, "ratio" in raw,
        bool(raw.keys() & {"baseline", "candidate", "baseline_metric", "candidate_metric", "direction"}),
    ))
    if numeric_forms > 1 or (not numeric_forms and not flag_keys and status is None):
        raise ValueError(f"{name} requires one unambiguous guard observation")
    regression = None
    if "regression_pct" in raw:
        regression = _required_number(raw["regression_pct"], name)
    elif "speedup_ratio" in raw or "ratio" in raw:
        ratio = _required_number(raw.get("speedup_ratio", raw.get("ratio")), name)
        if ratio <= 0:
            raise ValueError(f"{name} ratio must be positive")
        regression = 1 - ratio
    elif numeric_forms:
        baseline = _required_number(raw.get("baseline_metric", raw.get("baseline")), f"{name}.baseline")
        candidate = _required_number(raw.get("candidate_metric", raw.get("candidate")), f"{name}.candidate")
        direction = raw.get("direction")
        if baseline <= 0 or candidate <= 0 or direction not in ("minimize", "maximize"):
            raise ValueError(f"{name} requires positive metrics and direction minimize or maximize")
        ratio = candidate / baseline
        regression = _required_number(ratio - 1 if direction == "minimize" else 1 - ratio, name)
    failure = None
    if raw.get("regressed") is True or raw.get("passed") is False or raw.get("ok") is False:
        failure = "flagged_failure"
    if status in ("failed", "regressed", "error"):
        failure = f"status={status}"
    return _GuardObservation(name, regression, failure)


def guard_regression(
    guard_workloads: Any,
    *,
    max_regression_pct: float = 0.0,
) -> tuple[bool, tuple[str, ...]]:
    """Decode guard observations once. Regression thresholds are fractions (0.05 is 5%)."""
    threshold = _required_number(max_regression_pct, "max_guard_regression_pct")
    if threshold < 0:
        raise ValueError("max_guard_regression_pct must be nonnegative")
    if guard_workloads is None:
        return False, ()
    if isinstance(guard_workloads, Mapping):
        if guard_workloads.keys() & _GUARD_FIELDS:
            entries = [(guard_workloads.get("name", "guard"), guard_workloads)]
        else:
            entries = list(guard_workloads.items())
    elif isinstance(guard_workloads, (list, tuple)):
        entries = []
        for index, raw in enumerate(guard_workloads):
            if not isinstance(raw, Mapping):
                raise ValueError("each guard workload must be an object")
            entries.append((raw.get("name", f"guard[{index}]"), raw))
    else:
        raise ValueError("guard_workloads must be a named mapping or an array of records")

    reasons = []
    for name, raw in entries:
        guard = _decode_guard(name, raw)
        if guard.failure:
            reasons.append(f"guard_regression:{guard.name}:{guard.failure}")
        elif guard.regression is not None and guard.regression > threshold and not math.isclose(
            guard.regression, threshold, rel_tol=1e-12, abs_tol=1e-15,
        ):
            reasons.append(f"guard_regression:{guard.name}:regression_pct={guard.regression:.4f}")
    return bool(reasons), tuple(reasons)


def _sign_test_lower_bound(ratios: Sequence[float]) -> float | None:
    """Exact one-sided 95% lower confidence bound for the population median."""
    n = len(ratios)
    denominator = 2**n
    cumulative = 0
    k = 0
    for j in range(n):
        cumulative += math.comb(n, j)
        if cumulative * 20 > denominator:
            break
        k = j + 1
    return sorted(ratios)[k - 1] if k else None


def _sha256(value: str | None) -> str | None:
    digest = value.removeprefix("sha256:").lower() if value else ""
    return digest if digest != _ZERO_SHA256 and re.fullmatch(r"[0-9a-f]{64}", digest) else None


def canonical_trials(trials: Sequence[TrialMeasurement]) -> tuple[TrialMeasurement, ...]:
    """Order pairs by their immutable block and round identity, preserving recorded AB/BA."""
    ordered = tuple(sorted(trials, key=lambda row: (row.block_id or "", row.round_index)))
    if len({row.round_index for row in ordered}) != len(ordered):
        raise ValueError("duplicate round index")
    return ordered


@dataclass(frozen=True, slots=True)
class _PairedStatistics:
    baseline_median: float | None
    candidate_median: float | None
    pairs: tuple[tuple[int, float], ...]
    blocks: tuple[tuple[str, float], ...]
    order_effects: tuple[tuple[str, float], ...]
    problems: tuple[str, ...]


def _unpaired_observation(trial: TrialMeasurement) -> bool:
    """A one-sided observation carries no second execution to include in a pair."""
    if trial.thermal_throttled or trial.baseline_status != "unpaired" or trial.candidate_status != "unpaired":
        return False
    if trial.candidate_metric is None:
        metric = _finite_float_or_none(trial.baseline_metric)
        missing_run, missing_hash = trial.candidate_run_id, trial.candidate_evidence_sha256
    elif trial.baseline_metric is None:
        metric = _finite_float_or_none(trial.candidate_metric)
        missing_run, missing_hash = trial.baseline_run_id, trial.baseline_evidence_sha256
    else:
        return False
    return metric is not None and metric > 0 and not missing_run and not missing_hash


def required_pair_count(trials: Sequence[TrialMeasurement]) -> int:
    """Only explicit, valid one-sided observations may be omitted from pairing."""
    return sum(not _unpaired_observation(row) for row in trials)


def _qualification_problem(
    trial: TrialMeasurement, *, source_digest: str | None, baseline_source_digest: str | None,
    candidate_id: str | None, config_key: str | None, workload_id: str | None,
    metric_name: str | None, direction: MetricDirection, unit: str | None,
) -> str | None:
    if trial.thermal_throttled:
        return "thermal_throttled"
    if trial.baseline_status != "completed" or trial.candidate_status != "completed":
        return f"arm_status:{trial.baseline_status}/{trial.candidate_status}"
    if trial.order not in ("AB", "BA"):
        return "invalid_pair_order"
    for observed, expected, arm in (
        (trial.baseline_source_digest, baseline_source_digest, "baseline"),
        (trial.candidate_source_digest, source_digest, "candidate"),
    ):
        if _sha256(observed) is None or _sha256(observed) != _sha256(expected):
            return f"{arm}_source_digest_missing_or_mismatched"
    for observed, expected, label in (
        (trial.candidate_id, candidate_id, "candidate_id"), (trial.config_key, config_key, "config_key"),
        (trial.workload_id, workload_id, "workload_id"), (trial.metric_name, metric_name, "metric_name"),
        (trial.direction, direction, "direction"), (trial.unit, unit, "metric_unit"),
    ):
        if not expected or observed != expected:
            return f"{label}_missing_or_mismatched"
    if not trial.baseline_run_id or not trial.candidate_run_id or trial.baseline_run_id == trial.candidate_run_id:
        return "arm_execution_receipts_missing_or_shared"
    return None


def _extract_paired_stats(
    trials: Sequence[TrialMeasurement], *, direction: MetricDirection,
    source_digest: str | None, baseline_source_digest: str | None,
    candidate_id: str | None, config_key: str | None, workload_id: str | None,
    metric_name: str | None, unit: str | None,
    parent_arm_hashes: frozenset[str], parent_run_ids: frozenset[str],
) -> _PairedStatistics:
    problems: list[str] = []
    values: list[tuple[float, float]] = []
    pairs: list[tuple[int, float]] = []
    by_order: dict[str, list[float]] = defaultdict(list)
    by_block: dict[str, dict[str, list[float]]] = {}
    seen = set(parent_arm_hashes)
    seen_runs = set(parent_run_ids)
    for trial in canonical_trials(trials):
        label = f"round_{trial.round_index}"
        if reason := _qualification_problem(
            trial, source_digest=source_digest, baseline_source_digest=baseline_source_digest,
            candidate_id=candidate_id, config_key=config_key, workload_id=workload_id,
            metric_name=metric_name, direction=direction, unit=unit,
        ):
            problems.append(f"{label}_{reason}")
            continue
        baseline = _finite_float_or_none(trial.baseline_metric)
        candidate = _finite_float_or_none(trial.candidate_metric)
        if baseline is None or candidate is None or min(baseline, candidate) <= 0:
            problems.append(f"{label}_non_positive_or_non_finite_metric")
            continue
        base_hash = _sha256(trial.baseline_evidence_sha256)
        cand_hash = _sha256(trial.candidate_evidence_sha256)
        if base_hash is None or cand_hash is None or base_hash == cand_hash:
            problems.append(f"{label}_arm_evidence_hashes_missing_or_shared")
            continue
        hashes = {base_hash, cand_hash}
        runs = {trial.baseline_run_id, trial.candidate_run_id}
        duplicate = bool(hashes & seen or runs & seen_runs)
        seen.update(hashes)
        seen_runs.update(runs)
        if duplicate:
            problems.append(f"{label}_reused_physical_evidence")
            continue
        ratio = candidate / baseline if direction == "maximize" else baseline / candidate
        if not math.isfinite(ratio) or ratio <= 0:
            problems.append(f"{label}_unrepresentable_ratio")
            continue
        values.append((baseline, candidate))
        pairs.append((trial.round_index, ratio))
        by_order[trial.order].append(ratio)
        block = trial.block_id or f"round:{trial.round_index}"
        by_block.setdefault(block, defaultdict(list))[trial.order].append(math.log(ratio))

    blocks = tuple(
        (block, math.exp(statistics.mean(statistics.mean(logs) for logs in order_logs.values())))
        for block, order_logs in by_block.items()
    )
    if not by_order["AB"] or not by_order["BA"] or abs(len(by_order["AB"]) - len(by_order["BA"])) > 1:
        problems.append("unbalanced_ab_ba_order:expected_both_AB_and_BA")
    return _PairedStatistics(
        statistics.median(v[0] for v in values) if values else None,
        statistics.median(v[1] for v in values) if values else None,
        tuple(pairs), blocks,
        tuple((order, statistics.median(ratios)) for order, ratios in sorted(by_order.items()) if ratios),
        tuple(problems),
    )


def evaluate_ab_gate(
    trials: Sequence[TrialMeasurement],
    *,
    direction: MetricDirection = "maximize",
    min_speedup_ratio: float = 1.05,
    noise_margin: float = 0.01,
    run_status: RunStatus = "completed",
    compile_ok: bool | None = True,
    oracle_passed: bool | None = True,
    generalization_ok: bool | None = True,
    source_digest: str | None = None,
    baseline_source_digest: str | None = None,
    candidate_id: str | None = None,
    config_key: str | None = None,
    workload_id: str | None = None,
    metric_name: str | None = None,
    unit: str | None = None,
    ablation_retained: bool | None = None,
    require_ablation: bool = False,
    guard_workloads: Any = None,
    max_guard_regression_pct: float = 0.0,
    workspace_delta_bytes: int | None = None,
    max_workspace_delta_bytes: int | None = None,
    parent_exp_ids: tuple[str, ...] = (),
    is_stacked_patch: bool = False,
    claimed_speedup_ratio: float | None = None,
    joint_measurement_digest: str | None = None,
    parent_measurement_digests: frozenset[str] = frozenset(),
    parent_arm_hashes: frozenset[str] = frozenset(),
    parent_run_ids: frozenset[str] = frozenset(),
    estimated_by_product: bool = False,
    require_paired_order: bool = True,
    min_paired_rounds: int = 1,
    build_purpose: PersistedBuildPurposeTag | None = None,
    experiment_class: ExperimentClass = "standard",
    specialized_source_set: SpecializedSourceSet | None = None,
    baseline_specialized_source_set: SpecializedSourceSet | None = None,
    prior_gate_verdict: AbGateVerdict | None = None,
) -> AbGateVerdict:
    """Run the 4-stage scientific experiment gate with AB/BA stats and anti-multiply guard."""
    if min_speedup_ratio < 1.0 or not math.isfinite(min_speedup_ratio):
        raise ValueError(f"min_speedup_ratio must be finite and >= 1.0, got {min_speedup_ratio!r}")
    if noise_margin < 0.0 or not math.isfinite(noise_margin):
        raise ValueError(f"noise_margin must be finite and >= 0.0, got {noise_margin!r}")

    if type(min_paired_rounds) is not int or min_paired_rounds < 1:
        raise ValueError("min_paired_rounds must be a positive integer")
    if type(require_paired_order) is not bool or type(require_ablation) is not bool:
        raise ValueError("pairing and ablation requirements must be boolean")
    if ablation_retained is not None and type(ablation_retained) is not bool:
        raise ValueError("ablation_retained must be a boolean")
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be minimize or maximize")
    resolved_purpose: PersistedBuildPurposeTag = "unknown" if build_purpose is None else build_purpose
    if resolved_purpose not in VALID_PERSISTED_BUILD_PURPOSE_TAGS:
        raise ValueError(f"unknown build_purpose: {build_purpose!r}")
    if experiment_class not in EXPERIMENT_CLASSES:
        raise ValueError(f"unknown experiment_class: {experiment_class!r}")
    if specialized_source_set is not None and not isinstance(specialized_source_set, SpecializedSourceSet):
        raise ValueError("specialized_source_set must be a SpecializedSourceSet")
    if (
        baseline_specialized_source_set is not None
        and not isinstance(baseline_specialized_source_set, SpecializedSourceSet)
    ):
        raise ValueError("baseline_specialized_source_set must be a SpecializedSourceSet")
    if experiment_class == "config_only" and (
        specialized_source_set is not None or baseline_specialized_source_set is not None
    ):
        raise ValueError("config_only experiment_class forbids specialized_source_set")
    if prior_gate_verdict is not None and not isinstance(prior_gate_verdict, AbGateVerdict):
        raise ValueError("prior_gate_verdict must be an AbGateVerdict")
    is_diagnostic_non_promotable = (
        resolved_purpose in NON_PROMOTABLE_PURPOSES or experiment_class == "pipe_drop_diagnostic"
    )
    is_missing_purpose_non_promotable = (
        resolved_purpose == "unknown" and experiment_class != "config_only"
    )
    spec_problems: list[str] = []
    if specialized_source_set is not None:
        recomputed = recompute_effective_source_digest(
            specialized_source_set.base_repo_source_sha256,
            specialized_source_set.compile_inputs_sha256,
            specialized_source_set.entries,
        )
        if recomputed != specialized_source_set.effective_source_digest:
            spec_problems.append("forged_specialized_source_digest")
        if source_digest is not None and _sha256(source_digest) != specialized_source_set.effective_source_digest:
            spec_problems.append("specialized_source_digest_mismatch")
    if baseline_specialized_source_set is not None:
        base_recomputed = recompute_effective_source_digest(
            baseline_specialized_source_set.base_repo_source_sha256,
            baseline_specialized_source_set.compile_inputs_sha256,
            baseline_specialized_source_set.entries,
        )
        if base_recomputed != baseline_specialized_source_set.effective_source_digest:
            spec_problems.append("forged_baseline_specialized_source_digest")
        if (
            baseline_source_digest is not None
            and _sha256(baseline_source_digest) != baseline_specialized_source_set.effective_source_digest
        ):
            spec_problems.append("baseline_specialized_source_digest_mismatch")
    eff_base_digest = baseline_source_digest
    if eff_base_digest is None:
        for trial in trials:
            if trial.baseline_source_digest:
                eff_base_digest = trial.baseline_source_digest
                break
    eff_cand_digest = source_digest
    if eff_cand_digest is None:
        for trial in trials:
            if trial.candidate_source_digest:
                eff_cand_digest = trial.candidate_source_digest
                break
    spec_distinct_ok, spec_distinct_reason = verify_specialized_source_distinctness(
        baseline_specialized_source_set,
        specialized_source_set,
        baseline_source_digest=eff_base_digest,
        candidate_source_digest=eff_cand_digest,
    )
    if not spec_distinct_ok and spec_distinct_reason is not None:
        spec_problems.append(spec_distinct_reason)
    has_guard_reg, guard_reasons = guard_regression(
        guard_workloads, max_regression_pct=max_guard_regression_pct
    )
    stats = _extract_paired_stats(
        trials, direction=direction, source_digest=source_digest,
        baseline_source_digest=baseline_source_digest, candidate_id=candidate_id,
        config_key=config_key, workload_id=workload_id, metric_name=metric_name,
        unit=unit if unit is not None else metric_unit(metric_name) if metric_name else None,
        parent_arm_hashes=parent_arm_hashes, parent_run_ids=parent_run_ids,
    )
    ratios = tuple(ratio for _, ratio in stats.blocks)
    speedup = statistics.median(ratios) if ratios else None
    ci_lower = _sign_test_lower_bound(ratios)
    problems = list(stats.problems)
    if not trials:
        problems.append("no_paired_trials")
    if len(stats.pairs) < min_paired_rounds:
        problems.append(f"insufficient_paired_rounds:{len(stats.pairs)}<{min_paired_rounds}")
    if ci_lower is None:
        problems.append(f"insufficient_independent_blocks:{len(ratios)}<5")
    paired = "unbalanced_ab_ba_order:expected_both_AB_and_BA" not in problems
    # A declared one-sided row remains visible in the ledger and contributes no
    # pair. Reject damaged pairs even when the remaining subset looks sufficient.
    expected_pairs = required_pair_count(trials)
    stats_ok = len(stats.pairs) == expected_pairs and len(stats.pairs) >= min_paired_rounds and ci_lower is not None
    order_effects = dict(stats.order_effects)
    if paired and max(order_effects.values()) / min(order_effects.values()) > 1 + 2 * noise_margin:
        problems.append("material_ab_ba_order_effect")
        stats_ok = False
    run_status = parse_run_status(run_status, "run_status")
    missing = []
    for name, value in (
        ("compile_ok", compile_ok), ("oracle_passed", oracle_passed),
        ("generalization_ok", generalization_ok),
    ):
        if value is None:
            missing.append(f"missing_gate_evidence:{name}")
        elif type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
    is_composite = len(parent_exp_ids) >= 2 or is_stacked_patch
    effective_claimed = claimed_speedup_ratio
    if effective_claimed is None and require_paired_order and paired and stats_ok and not missing:
        effective_claimed = speedup
    assert_no_unmeasured_speedup_multiplication(
        parent_exp_ids=parent_exp_ids,
        is_stacked_patch=is_stacked_patch,
        claimed_speedup_ratio=effective_claimed,
        joint_measurement_digest=joint_measurement_digest,
        parent_measurement_digests=parent_measurement_digests,
        paired_rounds=len(stats.pairs),
        estimated_by_product=estimated_by_product,
    )
    joint_verified = (
        require_paired_order and paired and stats_ok and not missing
        and run_status == "completed"
        and compile_ok is True and oracle_passed is True and generalization_ok is True
        and not is_diagnostic_non_promotable
        and not is_missing_purpose_non_promotable
        and not spec_problems
        and _sha256(source_digest) != _sha256(baseline_source_digest)
        and (not is_composite or bool(joint_measurement_digest and joint_measurement_digest.strip()))
    )

    def _build(
        verdict: ExperimentVerdict,
        outcome: str,
        gate_reached: Literal[1, 2, 3, 4],
        *,
        c_ok: bool,
        o_ok: bool,
        m_ok: bool,
        distill_ready: bool = False,
    ) -> AbGateVerdict:
        return AbGateVerdict(
            verdict=verdict,
            outcome=outcome,
            gate_reached=gate_reached,
            compile_ok=c_ok,
            oracle_passed=o_ok,
            measurement_passed=m_ok,
            ablation_retained=ablation_retained,
            paired_rounds=len(stats.pairs),
            direction=direction,
            baseline_median=stats.baseline_median,
            candidate_median=stats.candidate_median,
            speedup_ratio=speedup,
            min_speedup_ratio=min_speedup_ratio,
            noise_margin=noise_margin,
            ci_lower_ratio=ci_lower,
            joint_measurement_verified=joint_verified,
            distill_ready=distill_ready,
            problems=tuple(problems),
            independent_block_count=len(ratios),
            pair_ratios=stats.pairs,
            block_ratios=stats.blocks,
            order_effects=stats.order_effects,
        )

    if missing:
        problems.extend(missing)
        if run_status != "completed":
            problems.append(f"run_status={run_status}")
        return _build(
            "inconclusive", "gate_evidence_incomplete", 1,
            c_ok=compile_ok is True,
            o_ok=oracle_passed is True and generalization_ok is True,
            m_ok=False,
        )

    # Gate 1a: compilation failure (always inconclusive)
    if not compile_ok or run_status == "compile_failed":
        problems.append("compile_failed")
        return _build(
            "inconclusive",
            "compile_failed",
            1,
            c_ok=False,
            o_ok=oracle_passed is True and generalization_ok is True,
            m_ok=False,
        )

    # Non-completed infra/timeout/interrupted/unknown run cannot produce a valid refutation
    if run_status != "completed":
        problems.append(f"run_status={run_status}")
        return _build(
            "inconclusive",
            run_status,
            2,
            c_ok=True,
            o_ok=oracle_passed is True and generalization_ok is True,
            m_ok=False,
        )

    # Gate 1b: correctness oracle & hidden-input structural generalization
    if not oracle_passed or not generalization_ok:
        if not oracle_passed:
            problems.append("oracle_failed")
        if not generalization_ok:
            problems.append("hidden_input_generalization_failed")
        return _build(
            "refuted",
            "oracle_failed",
            1,
            c_ok=True,
            o_ok=False,
            m_ok=False,
        )

    # Gate 1c: strict 3-category separation — pipe-drop / diagnostic builds can NEVER be promoted.
    if is_diagnostic_non_promotable:
        if resolved_purpose in NON_PROMOTABLE_PURPOSES:
            problems.append(f"diagnostic_purpose_not_promotable:{resolved_purpose}")
        if experiment_class == "pipe_drop_diagnostic":
            problems.append("pipe_drop_diagnostic_not_promotable")
        return _build(
            "inconclusive",
            "diagnostic_only_not_promotable",
            2,
            c_ok=True,
            o_ok=True,
            m_ok=False,
        )

    # Gate 2: measurement integrity & source distinctness (including recomputable JIT source sets)
    if spec_problems:
        problems.extend(spec_problems)
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    if (
        source_digest
        and baseline_source_digest
        and _sha256(source_digest) == _sha256(baseline_source_digest)
    ):
        problems.append("source_digest_identical_to_baseline")
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    if not require_paired_order:
        problems.append("exploratory_measurement")
        return _build("inconclusive", "exploratory_measurement", 2, c_ok=True, o_ok=True, m_ok=False)
    if not stats_ok or not paired or speedup is None or ci_lower is None:
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    # Gate 3: ablation, guard workloads, and workspace hygiene
    if ablation_retained is False:
        problems.append("ablation_not_retained")
        return _build("refuted", "ablation_failed", 3, c_ok=True, o_ok=True, m_ok=True)

    if has_guard_reg:
        problems.extend(guard_reasons)
        return _build("refuted", "guard_regression", 3, c_ok=True, o_ok=True, m_ok=True)

    if (
        workspace_delta_bytes is not None
        and max_workspace_delta_bytes is not None
        and workspace_delta_bytes > max_workspace_delta_bytes
    ):
        problems.append(
            f"workspace_delta_bytes={workspace_delta_bytes}>{max_workspace_delta_bytes}"
        )
        return _build(
            "refuted", "workspace_hygiene_exceeded", 3, c_ok=True, o_ok=True, m_ok=True
        )

    if (is_composite or require_ablation) and ablation_retained is None:
        problems.append("ablation_receipt_missing")
        return _build("inconclusive", "ablation_required", 3, c_ok=True, o_ok=True, m_ok=True)

    # Gate 4: paired significance & noise band
    low_band = 1.0 - noise_margin
    high_band = 1.0 + noise_margin
    if speedup < low_band:
        return _build("refuted", "speedup_below_target", 4, c_ok=True, o_ok=True, m_ok=True)

    if ci_lower <= 1.0:
        problems.append(CI_LOWER_NOT_ABOVE_UNITY)
    if speedup <= high_band or ci_lower <= 1.0:
        return _build("inconclusive", "speedup_within_noise", 4, c_ok=True, o_ok=True, m_ok=True)

    # Non-upgrade monotonicity guard: a weaker reevaluation can NEVER upgrade a previously
    # refuted or non-passing immutable ledger gate verdict into supported/subtarget_valid.
    if prior_gate_verdict is not None and prior_gate_verdict.verdict not in ("supported", "subtarget_valid"):
        merged_problems = tuple(
            dict.fromkeys(
                (
                    *problems,
                    *prior_gate_verdict.problems,
                    f"cannot_upgrade_rejected_ledger_gate:{prior_gate_verdict.verdict}:{prior_gate_verdict.outcome}",
                )
            )
        )
        return AbGateVerdict(
            verdict=prior_gate_verdict.verdict,
            outcome=prior_gate_verdict.outcome,
            gate_reached=prior_gate_verdict.gate_reached,
            compile_ok=bool(compile_ok) and prior_gate_verdict.compile_ok,
            oracle_passed=bool(oracle_passed and generalization_ok) and prior_gate_verdict.oracle_passed,
            measurement_passed=prior_gate_verdict.measurement_passed,
            ablation_retained=False if prior_gate_verdict.verdict == "refuted" else ablation_retained,
            paired_rounds=len(stats.pairs),
            direction=direction,
            baseline_median=stats.baseline_median,
            candidate_median=stats.candidate_median,
            speedup_ratio=speedup,
            min_speedup_ratio=min_speedup_ratio,
            noise_margin=noise_margin,
            ci_lower_ratio=ci_lower,
            joint_measurement_verified=False,
            distill_ready=False,
            problems=merged_problems,
            independent_block_count=len(ratios),
            pair_ratios=stats.pairs,
            block_ratios=stats.blocks,
            order_effects=stats.order_effects,
        )

    if is_missing_purpose_non_promotable:
        problems.append("missing_build_purpose_not_promotable")
        return _build(
            "inconclusive",
            "missing_build_purpose_not_promotable",
            2,
            c_ok=True,
            o_ok=True,
            m_ok=False,
        )

    if speedup >= min_speedup_ratio:
        distill_ok = joint_verified and (not is_composite or ablation_retained is True)
        return _build(
            "supported",
            "verified",
            4,
            c_ok=True,
            o_ok=True,
            m_ok=True,
            distill_ready=distill_ok,
        )

    return _build("subtarget_valid", "subtarget_valid", 4, c_ok=True, o_ok=True, m_ok=True)


def evaluate_budget_gate(budget: ExperimentBudget) -> tuple[bool, str]:
    """Check whether campaign hard run/card-second budgets still permit submission."""
    if budget.max_runs is not None and budget.spent_runs + budget.outstanding_runs >= budget.max_runs:
        return (
            False,
            f"Campaign run budget exhausted ({budget.spent_runs}/{budget.max_runs} runs).",
        )
    if (
        budget.max_card_seconds is not None
        and (budget.spent_card_seconds + budget.outstanding_card_seconds >= budget.max_card_seconds
             or budget.unknown_cost_runs or budget.unknown_reserved_runs)
    ):
        return (
            False,
            "Campaign card-seconds budget exhausted "
            f"({budget.spent_card_seconds:.1f}/{budget.max_card_seconds:.1f} s).",
        )
    return True, "Within campaign budget."


def _extract_stagnation_fields(
    entry: ExperimentRecord | Mapping[str, Any],
) -> tuple[str, str, str, str, str, bool, bool, bool]:
    """Normalize ExperimentRecord or Mapping into fields needed by stagnation detection."""
    if isinstance(entry, ExperimentRecord):
        cond_map = dict(entry.conditions)
        is_baseline = cond_map.get("is_baseline", "").strip().lower() == "true"
        return (
            entry.exp_id,
            entry.fingerprint.source_digest,
            entry.run_status,
            entry.gate_verdict.verdict,
            entry.gate_verdict.outcome,
            entry.new_observation,
            entry.divergent_layer_identified,
            is_baseline,
        )

    exp_id = str(entry.get("exp_id", ""))
    fp = entry.get("fingerprint")
    if isinstance(fp, Mapping):
        src_digest = str(fp.get("source_digest", ""))
    else:
        src_digest = str(entry.get("source_digest", ""))
    run_status = classify_record_run_status(entry, entry.get("run_status", "completed"))
    gv = entry.get("gate_verdict")
    if isinstance(gv, Mapping):
        verdict = str(gv.get("verdict", entry.get("verdict", "inconclusive")))
        outcome = str(gv.get("outcome", entry.get("outcome", "")))
    else:
        verdict = str(entry.get("verdict", "inconclusive"))
        outcome = str(entry.get("outcome", ""))
    new_obs = bool(entry.get("new_observation", False))
    div_layer = bool(entry.get("divergent_layer_identified", entry.get("divergent_layer_found", False)))
    is_baseline = bool(entry.get("is_baseline", False)) or outcome == "baseline"
    return exp_id, src_digest, run_status, verdict, outcome, new_obs, div_layer, is_baseline


def assess_stagnation(
    records: Sequence[ExperimentRecord | Mapping[str, Any]],
    *,
    consecutive_limit: int = 3,
    budget: ExperimentBudget | None = None,
) -> StagnationVerdict:
    """Model-free stagnation detector (<5 ms, zero external dependencies).

    Separates environment/infrastructure faults (`infra_failure_count`) from genuine
    algorithmic exhaustion (`>= consecutive_limit` consecutive distinct refuted
    source digests since the last effective progress signal).
    """
    if type(consecutive_limit) is not int or consecutive_limit < 1:
        raise ValueError("consecutive_limit must be a positive integer")
    limit = max(3, consecutive_limit)
    budget_ok = True
    if budget is not None:
        budget_ok, _ = evaluate_budget_gate(budget)

    non_baseline = [
        fields
        for rec in records
        if not (fields := _extract_stagnation_fields(rec))[7]
    ]
    if not non_baseline:
        return StagnationVerdict(
            status="no_attempts",
            algorithmic_stagnation=False,
            promotion_ready=False,
            stalled_count=0,
            consecutive_limit=limit,
            infra_failure_count=0,
            distinct_refuted_hashes=(),
            tail_exp_ids=(),
            reason="No optimization attempts recorded yet.",
            recommended_action="stop_budget_exhausted" if not budget_ok else "continue",
        )

    infra_failure_count = 0
    refuted_order: list[str] = []
    refuted_set: set[str] = set()
    tail_exp_by_hash: dict[str, str] = {}
    last_kind: Literal["progress", "infra", "refuted"] = "progress"

    for exp_id, src_digest, run_status, verdict, outcome, new_obs, div_layer, _ in non_baseline:
        is_infra = (
            run_status in _INFRA_RUN_STATUSES
            or outcome in _INFRA_OUTCOMES
        )
        if is_infra:
            infra_failure_count += 1
            last_kind = "infra"
            continue

        if verdict in ("supported", "subtarget_valid") or new_obs or div_layer:
            refuted_order.clear()
            refuted_set.clear()
            tail_exp_by_hash.clear()
            last_kind = "progress"
            continue

        if src_digest.strip() and (verdict == "refuted" or outcome == "speedup_within_noise"):
            normalized = _sha256(src_digest.strip().lower())
            digest_key = f"sha256:{normalized}" if normalized is not None else src_digest.strip().lower()
            if digest_key not in refuted_set:
                refuted_set.add(digest_key)
                refuted_order.append(digest_key)
            tail_exp_by_hash[digest_key] = exp_id
            last_kind = "refuted"

    stalled_count = len(refuted_order)
    distinct_hashes = tuple(refuted_order)
    tail_exp_ids = tuple(tail_exp_by_hash[h] for h in refuted_order)

    if stalled_count >= limit:
        return StagnationVerdict(
            status="stalled",
            algorithmic_stagnation=True,
            promotion_ready=True,
            stalled_count=stalled_count,
            consecutive_limit=limit,
            infra_failure_count=infra_failure_count,
            distinct_refuted_hashes=distinct_hashes,
            tail_exp_ids=tail_exp_ids,
            reason=(
                f"Algorithmic stagnation: {stalled_count} consecutive distinct refuted "
                f"source digests reached limit {limit}."
            ),
            recommended_action="pivot_optimization_direction",
        )

    if last_kind == "infra":
        status: StagnationStatus = "repair_execution_conditions"
        return StagnationVerdict(
            status=status,
            algorithmic_stagnation=False,
            promotion_ready=False,
            stalled_count=stalled_count,
            consecutive_limit=limit,
            infra_failure_count=infra_failure_count,
            distinct_refuted_hashes=distinct_hashes,
            tail_exp_ids=tail_exp_ids,
            reason=(
                f"Execution/infrastructure failures observed ({infra_failure_count}); "
                "repair environment rather than declaring algorithmic stagnation."
            ),
            recommended_action="repair_environment",
        )

    if stalled_count > 0:
        return StagnationVerdict(
            status="monitoring",
            algorithmic_stagnation=False,
            promotion_ready=False,
            stalled_count=stalled_count,
            consecutive_limit=limit,
            infra_failure_count=infra_failure_count,
            distinct_refuted_hashes=distinct_hashes,
            tail_exp_ids=tail_exp_ids,
            reason=(
                f"Monitoring: {stalled_count}/{limit} distinct refuted source digests "
                "since last effective progress."
            ),
            recommended_action="stop_budget_exhausted" if not budget_ok else "continue",
        )

    return StagnationVerdict(
        status="progressing",
        algorithmic_stagnation=False,
        promotion_ready=False,
        stalled_count=0,
        consecutive_limit=limit,
        infra_failure_count=infra_failure_count,
        distinct_refuted_hashes=(),
        tail_exp_ids=(),
        reason="Campaign is progressing with verified improvements or new observations.",
        recommended_action="stop_budget_exhausted" if not budget_ok else "continue",
    )


def recommended_gate_from_sim(
    sim_headroom_ratio: float | None,
    *,
    profiler_jitter_ratio: float | None = None,
    default_min_speedup: float = 1.05,
    default_noise_margin: float = 0.01,
    headroom_capture_fraction: float = 0.35,
    jitter_multiplier: float = 2.0,
    max_min_speedup: float = 1.25,
) -> SimGateCalibration:
    """Calibrate AB/BA `min_speedup_ratio` and `noise_margin` against `sim` headroom + profiler jitter."""
    if default_min_speedup < 1.0 or not math.isfinite(default_min_speedup):
        raise ValueError("default_min_speedup must be finite and >= 1.0")
    if default_noise_margin < 0.0 or not math.isfinite(default_noise_margin):
        raise ValueError("default_noise_margin must be finite and >= 0.0")
    if not (0.0 < headroom_capture_fraction <= 1.0) or not math.isfinite(headroom_capture_fraction):
        raise ValueError("headroom_capture_fraction must be finite and in (0.0, 1.0]")
    if jitter_multiplier < 1.0 or not math.isfinite(jitter_multiplier):
        raise ValueError("jitter_multiplier must be finite and >= 1.0")
    if max_min_speedup < 1.0 or not math.isfinite(max_min_speedup):
        raise ValueError("max_min_speedup must be finite and >= 1.0")
    if sim_headroom_ratio is not None and (
        isinstance(sim_headroom_ratio, bool)
        or not math.isfinite(sim_headroom_ratio)
        or sim_headroom_ratio <= 0.0
    ):
        raise ValueError("sim_headroom_ratio must be finite and > 0.0 when provided")
    if profiler_jitter_ratio is not None and (
        isinstance(profiler_jitter_ratio, bool)
        or not math.isfinite(profiler_jitter_ratio)
        or profiler_jitter_ratio < 0.0
    ):
        raise ValueError("profiler_jitter_ratio must be finite and >= 0.0 when provided")

    eff_jitter = float(default_noise_margin if profiler_jitter_ratio is None else profiler_jitter_ratio)
    noise_margin = round(eff_jitter, 6)
    noise_floor = 1.0 + jitter_multiplier * eff_jitter

    if sim_headroom_ratio is None:
        min_speedup = max(default_min_speedup, noise_floor)
        reason = (
            f"No sim headroom provided; using max(default={default_min_speedup:.4f}, "
            f"noise_floor={noise_floor:.4f})."
        )
    elif sim_headroom_ratio <= 1.0:
        min_speedup = noise_floor
        reason = (
            f"Sim headroom {sim_headroom_ratio:.4f}x <= 1.0x; clamping gate to statistical "
            f"noise floor {noise_floor:.4f}x."
        )
    else:
        target = 1.0 + headroom_capture_fraction * (sim_headroom_ratio - 1.0)
        bounded_target = min(target, sim_headroom_ratio, max_min_speedup)
        min_speedup = max(noise_floor, bounded_target)
        reason = (
            f"Calibrated from sim headroom {sim_headroom_ratio:.4f}x "
            f"(capture={headroom_capture_fraction:.2f}) and jitter {eff_jitter:.4f} "
            f"(noise_floor={noise_floor:.4f}x)."
        )

    return SimGateCalibration(
        min_speedup_ratio=round(min_speedup, 6),
        noise_margin=noise_margin,
        sim_headroom_ratio=float(sim_headroom_ratio) if sim_headroom_ratio is not None else None,
        profiler_jitter_ratio=noise_margin,
        reason=reason,
    )


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            fval = float(value)
        except OverflowError:
            return None
        if math.isfinite(fval):
            return fval
    return None


def parse_run_status(value: object, label: str) -> RunStatus:
    if value not in get_args(RunStatus):
        raise ValueError(f"Invalid {label}: {value!r}")
    return cast(RunStatus, value)


def _coerce_trial_entry(raw: Mapping[str, Any], default_index: int) -> TrialMeasurement:
    if any(raw.get(key) is not None for key in ("baseline_evidence_sha256", "candidate_evidence_sha256", "block_id")) and not (
        raw.keys() & {"round_index", "round", "trial"}
    ):
        raise ValueError("Evidence with physical identity requires an explicit round index")
    round_index = raw.get("round_index", raw.get("round", raw.get("trial", default_index)))
    if type(round_index) is not int or round_index < 1:
        raise ValueError("round index must be a positive integer")

    explicit_order = raw.get("order", raw.get("pair_order"))
    sequence = raw.get("sequence")
    sequence_order = None
    if "sequence" in raw:
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a nonnegative integer")
        sequence_order = "AB" if sequence % 2 == 0 else "BA"
    order = explicit_order if explicit_order is not None else sequence_order
    if order not in ("AB", "BA"):
        raise ValueError("trial requires order AB or BA, or a valid sequence")
    if sequence_order is not None and order != sequence_order:
        raise ValueError("trial order conflicts with sequence")

    pair_status = raw.get("status")
    outputs_ok = raw.get("outputs_ok")
    if "outputs_ok" in raw and type(outputs_ok) is not bool:
        raise ValueError("outputs_ok must be a boolean")
    if pair_status is not None and not isinstance(pair_status, str):
        raise ValueError("trial status must be a string")
    pair_invalid = (
        outputs_ok is False
        or pair_status in ("unpaired", "failed", "error")
        or (isinstance(pair_status, str) and pair_status.startswith("excluded_"))
    )
    default_status = "completed" if pair_status == "paired" else "unknown"
    base_status: RunStatus | Literal["unpaired"]
    cand_status: RunStatus | Literal["unpaired"]
    # The profiler uses a pair status. Serialized TrialMeasurement rows instead
    # carry both arm statuses. A conflicting declaration must never excuse a pair.
    explicit_arms = raw.keys() & {"baseline_status", "candidate_status"}
    unpaired = (
        pair_status == "unpaired" and not explicit_arms
        or pair_status is None and raw.get("baseline_status") == raw.get("candidate_status") == "unpaired"
    )
    if unpaired and outputs_ok is not False:
        base_status = cand_status = "unpaired"
    elif pair_invalid:
        base_status = cand_status = "measurement_invalid"
    else:
        if pair_status not in (None, "paired", "completed", "compared", "ok", "comparable", "succeeded"):
            raise ValueError(f"unrecognized trial status {pair_status!r}")
        base_status = parse_run_status(raw.get("baseline_status", default_status), "baseline_status")
        cand_status = parse_run_status(raw.get("candidate_status", default_status), "candidate_status")

    def metric(name: str, *aliases: str) -> float | None:
        keys = raw.keys() & set(aliases)
        if len(keys) > 1:
            raise ValueError(f"ambiguous {name}: {', '.join(sorted(keys))}")
        value = raw[next(iter(keys))] if keys else None
        if value is None:
            return None
        number = _finite_float_or_none(value)
        if number is None:
            raise ValueError(f"{name} must be a finite number")
        return number

    reserved_fields = {
        "round_index", "order", "baseline_metric", "candidate_metric", "baseline_status",
        "candidate_status", "evidence_sha256", "thermal_throttled", "card_seconds",
    }
    identity = {}
    for field in fields(TrialMeasurement):
        if field.name not in reserved_fields and (value := raw.get(field.name)) is not None:
            if type(value) is not str or not value.strip():
                raise ValueError(f"{field.name} must be a nonempty string")
            identity[field.name] = value
    thermal = raw.get("thermal_throttled", False)
    if type(thermal) is not bool:
        raise ValueError("thermal_throttled must be a boolean")
    card_seconds = raw.get("card_seconds")
    return TrialMeasurement(
        round_index=round_index,
        order=cast(Literal["AB", "BA"], order),
        baseline_metric=metric("baseline metric", "baseline_metric", "baseline", "base_ms"),
        candidate_metric=metric("candidate metric", "candidate_metric", "candidate", "pr_ms"),
        baseline_status=base_status,
        candidate_status=cand_status,
        evidence_sha256=str(raw.get("evidence_sha256", "")),
        thermal_throttled=thermal,
        card_seconds=None if card_seconds is None else _required_number(card_seconds, "card_seconds"),
        **identity,
    )


def _read_trial_rows(raw_items: Sequence[Any], label: str) -> tuple[TrialMeasurement, ...]:
    trials = []
    seen_rounds: set[int] = set()
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} trial entry #{index} must be a JSON object")
        try:
            trial = _coerce_trial_entry(item, index)
            if trial.round_index in seen_rounds:
                raise ValueError(f"duplicate round index {trial.round_index}")
            seen_rounds.add(trial.round_index)
            trials.append(trial)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{label} trial entry #{index}: {exc}") from exc
    return canonical_trials(trials)


def _extract_pr_ab_items(payload: Mapping[str, Any]) -> Sequence[Any] | None:
    keys = payload.keys() & {"rounds", "trials", "pairs", "differences"}
    if not keys:
        return None
    if len(keys) != 1:
        raise ValueError("Measurement payload contains multiple trial containers")
    key = next(iter(keys))
    value = payload[key]
    if key == "trials" and isinstance(value, Mapping):
        _validate_measurement_status(value, label="trials")
        if value.get("schema") not in ("mindie-pr-overlay-trials/1", "mindie-bench-pr-ab-trials/1") or value.get("status") != "completed":
            raise ValueError("PR A/B trials container requires a completed execution")
        key = "differences"
        value = value.get(key)
    if key == "differences":
        if not isinstance(value, Mapping):
            raise ValueError("Measurement differences must be a JSON object")
        _validate_measurement_status(value, label="differences")
        value = value.get("pairs")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"Measurement {key!r} must contain a trial array")
    return value


def _validate_measurement_status(
    payload: Mapping[str, Any], *, label: str,
) -> None:
    for key in ("ok", "comparable"):
        if key in payload and payload[key] is not True:
            raise ValueError(f"{label} payload has {key}={payload[key]!r}")
    if "compatibility" in payload:
        compat = payload["compatibility"]
        if not isinstance(compat, Mapping) or compat.get("compatible") is not True:
            raise ValueError(f"{label} payload compatibility is unconfirmed: {compat!r}")
    if "status" in payload:
        status = payload["status"]
        accepted = ("completed", "compared", "comparable", "ok", "succeeded")
        if status not in accepted:
            raise ValueError(f"{label} payload status is {status!r}")
    if "outcome" in payload and payload["outcome"] != OutcomeState.SUCCEEDED:
        raise ValueError(f"{label} outcome is {payload['outcome']!r}: {payload.get('error_code')}")
    if "is_error" in payload and payload["is_error"] is not False:
        raise ValueError(f"{label} error: {payload.get('error_code')}")
    if "exit_code" in payload and (type(payload["exit_code"]) is not int or payload["exit_code"] != 0):
        raise ValueError(f"{label} exit code is {payload['exit_code']!r}")


def _extract_measurement_result(
    payload: Mapping[str, Any],
    *,
    label: str,
) -> Mapping[str, Any]:
    """Consume only explicitly identified, successful worker envelopes."""
    for _ in range(4):
        _validate_measurement_status(payload, label=label)
        if payload.get("schema", payload.get("schema_version")) != "mindie.result/1":
            if any(key in payload for key in ("payload", "parsed_json", "result", "comparison", "pr_ab")):
                raise ValueError(f"Unsupported {label} result envelope")
            return payload
        if payload.get("outcome") != OutcomeState.SUCCEEDED or payload.get("is_error") is not False:
            raise ValueError(f"{label} envelope has no confirmed success outcome")
        payload = unwrap_mindie_result(payload, label=label, max_depth=1, reject_unknown=True)
    raise ValueError(f"{label} result exceeds envelope depth limit")


def parse_pr_ab_trials(
    payload: Mapping[str, Any], *, schema: str = "mindie-bench-pr-ab/1",
) -> tuple[TrialMeasurement, ...]:
    """Parse raw or explicitly wrapped PR A/B trial evidence."""
    payload = _extract_measurement_result(payload, label="pr-ab")
    for key in ("schema", "schema_version"):
        if key in payload and payload[key] != schema:
            raise ValueError(f"Unsupported pr-ab schema {payload[key]!r}")
    raw_items = _extract_pr_ab_items(payload)
    if raw_items is None:
        raise ValueError("pr-ab payload must contain a trial array")
    return _read_trial_rows(raw_items, "pr-ab")


def validate_record_evidence_schema(payload: Mapping[str, object]) -> None:
    for key in ("schema", "schema_version"):
        if key in payload and payload[key] != EXP_RECORD_SCHEMA:
            raise ValueError(f"Unsupported record evidence {key} {payload[key]!r}. Expected {EXP_RECORD_SCHEMA}.")


def _extract_profile_diff_pair(payload: Mapping[str, Any]) -> tuple[float, float] | None:
    # 1. profiler_bridge.compare_profile_summaries & flat mindie-profile-diff/1 totals
    base_tot = _finite_float_or_none(payload.get("base_total_ms"))
    cand_tot = _finite_float_or_none(payload.get("cand_total_ms"))
    if base_tot is not None and cand_tot is not None:
        return base_tot, cand_tot

    # 2. C7 mindie-profile-diff/1 / mindie-profile-comparison/1 step_accounting.metrics
    step_acc = payload.get("step_accounting")
    if isinstance(step_acc, Mapping):
        metrics = step_acc.get("metrics")
        if isinstance(metrics, Mapping):
            priority = (
                "wall_ms_p50",
                "observed_event_span_ms_p50",
                "device_busy_union_ms_p50",
            )
            keys = [*priority, *(k for k in metrics if k not in priority)]
            for key in keys:
                entry = metrics.get(key)
                if not isinstance(entry, Mapping):
                    continue
                if entry.get("status") not in (None, "compared"):
                    continue
                if key not in priority and entry.get("unit") != "ms":
                    continue
                b_val = _finite_float_or_none(
                    entry.get("baseline_p50", entry.get("baseline"))
                )
                c_val = _finite_float_or_none(
                    entry.get("candidate_p50", entry.get("candidate"))
                )
                if b_val is not None and c_val is not None:
                    return b_val, c_val

    # 3. Optional nested summary/totals container in mindie-profile-diff/1
    for nested_key in ("summary", "totals"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            b_val = _finite_float_or_none(
                nested.get("base_total_ms", nested.get("baseline_ms", nested.get("base_ms")))
            )
            c_val = _finite_float_or_none(
                nested.get("cand_total_ms", nested.get("candidate_ms", nested.get("cand_ms")))
            )
            if b_val is not None and c_val is not None:
                return b_val, c_val
    return None


def _extract_bench_diff_pair(payload: Mapping[str, Any]) -> tuple[float, float] | None:
    plan_deltas = payload.get("plan_weighted_deltas")
    if isinstance(plan_deltas, Sequence) and not isinstance(plan_deltas, (str, bytes)):
        b_sum = 0.0
        c_sum = 0.0
        matched = 0
        for row in plan_deltas:
            if not isinstance(row, Mapping):
                continue
            b_val = _finite_float_or_none(row.get("base_linear_sum_us"))
            c_val = _finite_float_or_none(row.get("cand_linear_sum_us"))
            if b_val is not None and c_val is not None and b_val > 0.0 and c_val > 0.0:
                b_sum += b_val
                c_sum += c_val
                matched += 1
        if matched > 0:
            return b_sum, c_sum

    kernels = payload.get("kernels")
    if isinstance(kernels, Sequence) and not isinstance(kernels, (str, bytes)):
        b_sum = 0.0
        c_sum = 0.0
        matched = 0
        for row in kernels:
            if not isinstance(row, Mapping):
                continue
            b_val = _finite_float_or_none(row.get("base_p50_us"))
            c_val = _finite_float_or_none(row.get("cand_p50_us"))
            if b_val is not None and c_val is not None and b_val > 0.0 and c_val > 0.0:
                b_sum += b_val
                c_sum += c_val
                matched += 1
        if matched > 0:
            return b_sum, c_sum
    return None


def parse_compare_trials(payload: Mapping[str, Any]) -> tuple[TrialMeasurement, ...]:
    """Parse `profiler compare` / `mindie-profile-diff/1` / `mindie-bench-diff/1` JSON (raw or `mindie.result/1`)."""
    payload = _extract_measurement_result(payload, label="compare")
    raw_items = _extract_pr_ab_items(payload)
    if raw_items is not None:
        return _read_trial_rows(raw_items, "compare")

    pair = _extract_profile_diff_pair(payload) or _extract_bench_diff_pair(payload)
    if pair is not None:
        row = dict(payload, baseline_metric=pair[0], candidate_metric=pair[1])
        return _read_trial_rows((row,), "compare")
    if "baseline_metric" in payload or "baseline" in payload or "base_ms" in payload:
        return _read_trial_rows((payload,), "compare")
    raise ValueError(
        "compare payload must include 'rounds'/'trials', 'base_total_ms'+'cand_total_ms', "
        "mindie-profile-diff/1 metrics, mindie-bench-diff/1 kernels, or 'baseline_metric'+'candidate_metric'"
    )
