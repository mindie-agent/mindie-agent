# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified scientific experiment ledger, AB/BA gates, and model-free stagnation detection subsystem.

[Role] PEP 562 lazy public package export surface for `mindie_agent.exp` (zero resident MCP tools).
[Invariants]
- PERF-009: Zero eager imports of `ledger`, `evaluator`, `cli`, or `sqlite3` on `import mindie_agent.exp`.
- Zero torch/torch_npu imports; zero `mindie_agent.cli` or `mindie_agent.integrations` imports.
- Frozen contracts live in `mindie_agent.exp.api` (re-exported lazily alongside ledger/evaluator).
[Timeouts & Locks] None on import.
[Side-Effect Policy] Strictly import-safe and side-effect-free.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Frozen api.py contracts
    "DISTILL_CANDIDATE_SCHEMA": ("mindie_agent.exp.api", "DISTILL_CANDIDATE_SCHEMA"),
    "AbGateVerdict": ("mindie_agent.exp.api", "AbGateVerdict"),
    "AblationReceipt": ("mindie_agent.exp.api", "AblationReceipt"),
    "CriticReview": ("mindie_agent.exp.api", "CriticReview"),
    "CriticVerdict": ("mindie_agent.exp.api", "CriticVerdict"),
    "DistillCandidate": ("mindie_agent.exp.api", "DistillCandidate"),
    "ExperimentBudget": ("mindie_agent.exp.api", "ExperimentBudget"),
    "ExperimentFingerprint": ("mindie_agent.exp.api", "ExperimentFingerprint"),
    "ExperimentRecord": ("mindie_agent.exp.api", "ExperimentRecord"),
    "ExperimentVerdict": ("mindie_agent.exp.api", "ExperimentVerdict"),
    "IslandSummary": ("mindie_agent.exp.api", "IslandSummary"),
    "JournalLayer": ("mindie_agent.exp.api", "JournalLayer"),
    "JournalNodeStatus": ("mindie_agent.exp.api", "JournalNodeStatus"),
    "LoadedNativeLib": ("mindie_agent.exp.api", "LoadedNativeLib"),
    "MetricDirection": ("mindie_agent.exp.api", "MetricDirection"),
    "OptimizationPlan": ("mindie_agent.exp.api", "OptimizationPlan"),
    "OptimizationPoint": ("mindie_agent.exp.api", "OptimizationPoint"),
    "OptimizationQueue": ("mindie_agent.exp.api", "OptimizationQueue"),
    "OptimizationTask": ("mindie_agent.exp.api", "OptimizationTask"),
    "PreSubmitGateDecision": ("mindie_agent.exp.api", "PreSubmitGateDecision"),
    "PremiseInvalidationReceipt": ("mindie_agent.exp.api", "PremiseInvalidationReceipt"),
    "RunStatus": ("mindie_agent.exp.api", "RunStatus"),
    "SearchFrontier": ("mindie_agent.exp.api", "SearchFrontier"),
    "SearchJournalNode": ("mindie_agent.exp.api", "SearchJournalNode"),
    "ScreenCandidateLike": ("mindie_agent.exp.api", "ScreenCandidateLike"),
    "ScreenCandidateRecord": ("mindie_agent.exp.api", "ScreenCandidateRecord"),
    "ScreenCandidateStatus": ("mindie_agent.exp.api", "ScreenCandidateStatus"),
    "ScreenImportSummary": ("mindie_agent.exp.api", "ScreenImportSummary"),
    "ScreenLifecycleState": ("mindie_agent.exp.api", "ScreenLifecycleState"),
    "ScreenResultLike": ("mindie_agent.exp.api", "ScreenResultLike"),
    "ScreenResultRecord": ("mindie_agent.exp.api", "ScreenResultRecord"),
    "StagnationStatus": ("mindie_agent.exp.api", "StagnationStatus"),
    "StagnationVerdict": ("mindie_agent.exp.api", "StagnationVerdict"),
    "TrialMeasurement": ("mindie_agent.exp.api", "TrialMeasurement"),
    # Evaluator
    "UnmeasuredCompositeSpeedupError": ("mindie_agent.exp.evaluator", "UnmeasuredCompositeSpeedupError"),
    "assert_no_unmeasured_speedup_multiplication": (
        "mindie_agent.exp.evaluator",
        "assert_no_unmeasured_speedup_multiplication",
    ),
    "assess_stagnation": ("mindie_agent.exp.evaluator", "assess_stagnation"),
    "evaluate_ab_gate": ("mindie_agent.exp.evaluator", "evaluate_ab_gate"),
    "evaluate_budget_gate": ("mindie_agent.exp.evaluator", "evaluate_budget_gate"),
    "flagged": ("mindie_agent.exp.evaluator", "flagged"),
    "guard_regression": ("mindie_agent.exp.evaluator", "guard_regression"),
    "parse_compare_trials": ("mindie_agent.exp.evaluator", "parse_compare_trials"),
    "parse_pr_ab_trials": ("mindie_agent.exp.evaluator", "parse_pr_ab_trials"),
    "walk": ("mindie_agent.exp.evaluator", "walk"),
    # Ledger & RunManifest / distill helpers
    "ALLOWED_ENV_PREFIXES": ("mindie_agent.exp.ledger", "ALLOWED_ENV_PREFIXES"),
    "CampaignConfig": ("mindie_agent.exp.ledger", "CampaignConfig"),
    "CampaignInitReceipt": ("mindie_agent.exp.ledger", "CampaignInitReceipt"),
    "CampaignStatus": ("mindie_agent.exp.ledger", "CampaignStatus"),
    "ExperimentLedger": ("mindie_agent.exp.ledger", "ExperimentLedger"),
    "SearchJournal": ("mindie_agent.exp.journal", "SearchJournal"),
    "TaskBoard": ("mindie_agent.exp.tasks", "TaskBoard"),
    "TaskDispatch": ("mindie_agent.exp.api", "TaskDispatch"),
    "RecordCommitReceipt": ("mindie_agent.exp.ledger", "RecordCommitReceipt"),
    "build_distill_candidate": ("mindie_agent.exp.ledger", "build_distill_candidate"),
    "build_experiment_fingerprint": ("mindie_agent.exp.ledger", "build_experiment_fingerprint"),
    "canonical_conditions_json": ("mindie_agent.exp.ledger", "canonical_conditions_json"),
    "get_run_manifest": ("mindie_agent.exp.ledger", "get_run_manifest"),
    "link_run_artifact": ("mindie_agent.exp.ledger", "link_run_artifact"),
    "parse_loaded_so_spec": ("mindie_agent.exp.ledger", "parse_loaded_so_spec"),
    "sanitize_runtime_env": ("mindie_agent.exp.ledger", "sanitize_runtime_env"),
    "validate_screen_result_payload": ("mindie_agent.exp.ledger", "validate_screen_result_payload"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
