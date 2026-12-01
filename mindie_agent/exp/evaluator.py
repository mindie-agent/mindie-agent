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
import statistics
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any, Literal, cast, get_args

from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.result import unwrap_mindie_result
from mindie_agent.exp.api import (
    AbGateVerdict,
    ExperimentBudget,
    ExperimentRecord,
    ExperimentVerdict,
    MetricDirection,
    RunStatus,
    SimGateCalibration,
    StagnationStatus,
    StagnationVerdict,
    TrialMeasurement,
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
    "walk",
)

_ZERO_SHA256 = "0" * 64

_INFRA_RUN_STATUSES: frozenset[str] = frozenset(
    {
        "compile_failed",
        "infra_failed",
        "measurement_invalid",
        "timeout",
        "interrupted",
        "unknown",
    }
)
_INFRA_OUTCOMES: frozenset[str] = frozenset(
    {
        "compile_failed",
        "infra_failed",
        "measurement_invalid",
        "ssh_error",
        "oom_collision",
        "thermal_throttle",
        "lease_expired",
        "timeout",
        "interrupted",
        "unknown",
    }
)
_TRUTHY_FLAG_IGNORE = frozenset({"", "0", "false", "no", "none", "ok", "pass", "passed"})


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
    if paired_rounds < 1 or not digest or norm_digest == _ZERO_SHA256:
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


def guard_regression(
    guard_workloads: Any,
    *,
    max_regression_pct: float = 0.0,
) -> tuple[bool, tuple[str, ...]]:
    """Inspect guard workload results for regressions or failures."""
    if not guard_workloads:
        return False, ()

    reasons: list[str] = []
    entries: list[tuple[str, Mapping[str, Any]]] = []

    if isinstance(guard_workloads, Mapping):
        if any(
            k in guard_workloads
            for k in ("regressed", "passed", "ok", "status", "speedup_ratio", "regression_pct")
        ):
            entries.append((str(guard_workloads.get("name", "guard")), guard_workloads))
        else:
            for name, item in guard_workloads.items():
                if isinstance(item, Mapping):
                    entries.append((str(name), item))
    elif isinstance(guard_workloads, Sequence) and not isinstance(guard_workloads, (str, bytes)):
        for idx, item in enumerate(guard_workloads):
            if isinstance(item, Mapping):
                entries.append((str(item.get("name", f"guard[{idx}]")), item))

    threshold_ratio = 1.0 - max(0.0, max_regression_pct)
    for name, item in entries:
        if item.get("regressed") is True:
            reasons.append(f"guard_regression:{name}:flagged_regressed")
            continue
        if item.get("passed") is False or item.get("ok") is False:
            reasons.append(f"guard_regression:{name}:check_failed")
            continue
        status_raw = str(item.get("status", "")).strip().lower()
        if status_raw in {"failed", "regressed", "error"}:
            reasons.append(f"guard_regression:{name}:status={status_raw}")
            continue
        reg_pct = item.get("regression_pct")
        if (
            isinstance(reg_pct, (int, float))
            and not isinstance(reg_pct, bool)
            and math.isfinite(reg_pct)
            and float(reg_pct) > max_regression_pct
        ):
            reasons.append(f"guard_regression:{name}:regression_pct={reg_pct:.4f}")
            continue
        ratio = item.get("speedup_ratio", item.get("ratio"))
        if (
            isinstance(ratio, (int, float))
            and not isinstance(ratio, bool)
            and math.isfinite(ratio)
            and float(ratio) < threshold_ratio
        ):
            reasons.append(f"guard_regression:{name}:ratio={ratio:.4f}<{threshold_ratio:.4f}")

    return bool(reasons), tuple(reasons)


def _conservative_lower_bound(ratios: Sequence[float]) -> float | None:
    """Compute conservative lower bound across AB/BA paired ratios.

    For k < 4: min(r_i).
    For k >= 4: Wilcoxon/Hodges-Lehmann 1-outlier-trimmed lower bound (min of second-smallest
    ratio and second-smallest Walsh pairwise average), suppressing 1-2% single-round thermal
    jitter while still catching catastrophic single-round drops.
    """
    k = len(ratios)
    if k == 0:
        return None
    sorted_r = sorted(ratios)
    if k < 4:
        return sorted_r[0]
    walsh: list[float] = []
    for i in range(k):
        for j in range(i, k):
            walsh.append((sorted_r[i] + sorted_r[j]) / 2.0)
    walsh.sort()
    return min(sorted_r[1], walsh[1])


def _extract_paired_stats(
    trials: Sequence[TrialMeasurement],
    *,
    direction: MetricDirection,
    min_paired_rounds: int,
) -> tuple[bool, float | None, float | None, float | None, float | None, list[str]]:
    problems: list[str] = []
    if not trials:
        problems.append("no_paired_trials")
        return False, None, None, None, None, problems

    valid_b: list[float] = []
    valid_c: list[float] = []
    ratios: list[float] = []
    orders: Counter[str] = Counter()
    invalid_found = False

    for trial in trials:
        valid_trial = True
        if trial.thermal_throttled:
            problems.append(f"round_{trial.round_index}_thermal_throttled")
            valid_trial = False
        if trial.baseline_status != "completed":
            problems.append(f"round_{trial.round_index}_baseline_status={trial.baseline_status}")
            valid_trial = False
        if trial.candidate_status != "completed":
            problems.append(f"round_{trial.round_index}_candidate_status={trial.candidate_status}")
            valid_trial = False
        if (
            not math.isfinite(trial.baseline_metric)
            or trial.baseline_metric <= 0.0
            or not math.isfinite(trial.candidate_metric)
            or trial.candidate_metric <= 0.0
        ):
            problems.append(f"round_{trial.round_index}_non_positive_or_non_finite_metric")
            invalid_found = True
            continue
        if not valid_trial:
            invalid_found = True
            continue
        if trial.order not in ("AB", "BA"):
            problems.append(f"round_{trial.round_index}_invalid_pair_order")
            invalid_found = True
            continue
        orders[trial.order] += 1
        valid_b.append(trial.baseline_metric)
        valid_c.append(trial.candidate_metric)
        if direction == "maximize":
            ratios.append(trial.candidate_metric / trial.baseline_metric)
        else:
            ratios.append(trial.baseline_metric / trial.candidate_metric)

    if len(ratios) < min_paired_rounds:
        problems.append(f"insufficient_paired_rounds:{len(ratios)}<{min_paired_rounds}")
        invalid_found = True

    if not orders["AB"] or not orders["BA"] or abs(orders["AB"] - orders["BA"]) > 1:
        problems.append("unbalanced_ab_ba_order:expected_both_AB_and_BA")

    if not ratios:
        return False, None, None, None, None, problems

    baseline_med = float(statistics.median(valid_b))
    candidate_med = float(statistics.median(valid_c))
    speedup = float(statistics.median(ratios))
    ci_lower = _conservative_lower_bound(ratios)
    return not invalid_found, baseline_med, candidate_med, speedup, ci_lower, problems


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
    estimated_by_product: bool = False,
    require_paired_order: bool = True,
    min_paired_rounds: int = 1,
) -> AbGateVerdict:
    """Run the 4-stage scientific experiment gate with AB/BA stats and anti-multiply guard."""
    if min_speedup_ratio < 1.0 or not math.isfinite(min_speedup_ratio):
        raise ValueError(f"min_speedup_ratio must be finite and >= 1.0, got {min_speedup_ratio!r}")
    if noise_margin < 0.0 or not math.isfinite(noise_margin):
        raise ValueError(f"noise_margin must be finite and >= 0.0, got {noise_margin!r}")

    (
        stats_ok,
        baseline_med,
        candidate_med,
        speedup,
        ci_lower,
        problems,
    ) = _extract_paired_stats(
        trials,
        direction=direction,
        min_paired_rounds=min_paired_rounds,
    )

    paired = "unbalanced_ab_ba_order:expected_both_AB_and_BA" not in problems
    if type(min_paired_rounds) is not int or min_paired_rounds < 1:
        raise ValueError("min_paired_rounds must be a positive integer")
    if type(require_paired_order) is not bool:
        raise ValueError("require_paired_order must be a boolean")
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
        paired_rounds=len(trials),
        estimated_by_product=estimated_by_product,
    )
    joint_verified = (
        require_paired_order and paired and stats_ok and not missing
        and run_status == "completed"
        and compile_ok is True and oracle_passed is True and generalization_ok is True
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
            paired_rounds=len(trials),
            direction=direction,
            baseline_median=baseline_med,
            candidate_median=candidate_med,
            speedup_ratio=speedup,
            min_speedup_ratio=min_speedup_ratio,
            noise_margin=noise_margin,
            ci_lower_ratio=ci_lower,
            joint_measurement_verified=joint_verified,
            distill_ready=distill_ready,
            problems=tuple(problems),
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

    # Gate 2: measurement integrity & source distinctness
    if (
        source_digest
        and baseline_source_digest
        and source_digest.strip().lower() == baseline_source_digest.strip().lower()
    ):
        problems.append("source_digest_identical_to_baseline")
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    if not stats_ok or speedup is None or ci_lower is None:
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    if not require_paired_order:
        problems.append("exploratory_measurement")
        return _build("inconclusive", "exploratory_measurement", 2, c_ok=True, o_ok=True, m_ok=False)
    if not paired:
        return _build("inconclusive", "measurement_invalid", 2, c_ok=True, o_ok=True, m_ok=False)

    # Gate 3: ablation, guard workloads, and workspace hygiene
    if ablation_retained is False:
        problems.append("ablation_not_retained")
        return _build("refuted", "ablation_failed", 3, c_ok=True, o_ok=True, m_ok=True)

    has_guard_reg, guard_reasons = guard_regression(
        guard_workloads, max_regression_pct=max_guard_regression_pct
    )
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

    if is_composite and ablation_retained is None:
        problems.append("ablation_receipt_missing")
        if require_ablation:
            return _build("inconclusive", "ablation_required", 3, c_ok=True, o_ok=True, m_ok=True)
    elif require_ablation and ablation_retained is None:
        problems.append("ablation_receipt_missing")
        return _build("inconclusive", "ablation_required", 3, c_ok=True, o_ok=True, m_ok=True)

    # Gate 4: paired significance & noise band
    low_band = 1.0 - noise_margin
    high_band = 1.0 + noise_margin
    if speedup < low_band:
        return _build("refuted", "speedup_below_target", 4, c_ok=True, o_ok=True, m_ok=True)

    if speedup <= high_band or ci_lower < 1.0:
        if speedup > high_band and ci_lower < 1.0:
            problems.append(f"ci_lower_crossed_unity:{ci_lower:.4f}<1.0")
        return _build("inconclusive", "speedup_within_noise", 4, c_ok=True, o_ok=True, m_ok=True)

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
    if budget.max_runs is not None and budget.spent_runs >= budget.max_runs:
        return (
            False,
            f"Campaign run budget exhausted ({budget.spent_runs}/{budget.max_runs} runs).",
        )
    if (
        budget.max_card_seconds is not None
        and budget.spent_card_seconds >= budget.max_card_seconds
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
    run_status = str(entry.get("run_status", "completed"))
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
    algorithmic exhaustion (`>= max(consecutive_limit, 3)` consecutive distinct refuted
    source digests since the last effective progress signal).
    """
    limit = max(int(consecutive_limit), 3)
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
            or (verdict == "inconclusive" and outcome != "speedup_within_noise")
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

        if verdict == "refuted" or outcome == "speedup_within_noise":
            digest_key = src_digest.strip().lower() or f"exp:{exp_id}"
            if digest_key not in refuted_set:
                refuted_set.add(digest_key)
                refuted_order.append(digest_key)
            tail_exp_by_hash[digest_key] = exp_id
            last_kind = "refuted"

    stalled_count = len(refuted_order)
    distinct_hashes = tuple(refuted_order)
    tail_exp_ids = tuple(tail_exp_by_hash[h] for h in refuted_order)

    if stalled_count >= limit and len(distinct_hashes) >= limit:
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

    if last_kind == "infra" and (stalled_count == 0 or infra_failure_count > 0):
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
    if pair_invalid:
        base_status = cand_status = "measurement_invalid"
    else:
        if pair_status not in (None, "paired", "completed", "compared", "ok", "comparable", "succeeded"):
            raise ValueError(f"unrecognized trial status {pair_status!r}")
        base_status = parse_run_status(raw.get("baseline_status", default_status), "baseline_status")
        cand_status = parse_run_status(raw.get("candidate_status", default_status), "candidate_status")

    def metric(value: object, name: str) -> float:
        if value is None and pair_invalid:
            return 0.0  # Explicitly excluded pairs do not contribute to measurements.
        number = _finite_float_or_none(value)
        if number is None:
            raise ValueError(f"{name} must be a finite number")
        return number

    return TrialMeasurement(
        round_index=round_index,
        order=cast(Literal["AB", "BA"], order),
        baseline_metric=metric(
            raw.get("baseline_metric", raw.get("baseline", raw.get("base_ms"))), "baseline metric"
        ),
        candidate_metric=metric(
            raw.get("candidate_metric", raw.get("candidate", raw.get("pr_ms"))), "candidate metric"
        ),
        baseline_status=base_status,
        candidate_status=cand_status,
        evidence_sha256=str(raw.get("evidence_sha256", "")),
        thermal_throttled=bool(raw.get("thermal_throttled", False)),
        card_seconds=float(raw.get("card_seconds", 0.0)),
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
    return tuple(trials)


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
        if value.get("schema") != "mindie-bench-pr-ab-trials/1" or value.get("status") != "completed":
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


def parse_pr_ab_trials(payload: Mapping[str, Any]) -> tuple[TrialMeasurement, ...]:
    """Parse raw or explicitly wrapped PR A/B trial evidence."""
    payload = _extract_measurement_result(payload, label="pr-ab")
    schema = payload.get("schema_version") or payload.get("schema")
    if schema is not None and schema != "mindie-bench-pr-ab/1":
        raise ValueError(f"Unsupported pr-ab schema {schema!r}")
    raw_items = _extract_pr_ab_items(payload)
    if raw_items is None:
        raise ValueError("pr-ab payload must contain a trial array")
    return _read_trial_rows(raw_items, "pr-ab")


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
