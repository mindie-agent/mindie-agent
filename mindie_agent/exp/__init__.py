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
    "BuildPurposeTag": ("mindie_agent.exp.api", "BuildPurposeTag"),
    "CANONICAL_ABLATION_CORPUS_RELPATH": ("mindie_agent.exp.api", "CANONICAL_ABLATION_CORPUS_RELPATH"),
    "CANONICAL_FACTOR_IDS": ("mindie_agent.exp.api", "CANONICAL_FACTOR_IDS"),
    "CANONICAL_SINGLE_FACTORS": ("mindie_agent.exp.api", "CANONICAL_SINGLE_FACTORS"),
    "CanonicalFactorId": ("mindie_agent.exp.api", "CanonicalFactorId"),
    "CanonicalFactorSpec": ("mindie_agent.exp.api", "CanonicalFactorSpec"),
    "CompileInputsSpec": ("mindie_agent.exp.api", "CompileInputsSpec"),
    "CounterDelta": ("mindie_agent.exp.api", "CounterDelta"),
    "DISTILL_CANDIDATE_SCHEMA": ("mindie_agent.exp.api", "DISTILL_CANDIDATE_SCHEMA"),
    "EXPERIMENT_CLASSES": ("mindie_agent.exp.api", "EXPERIMENT_CLASSES"),
    "AbGateVerdict": ("mindie_agent.exp.api", "AbGateVerdict"),
    "AblationReceipt": ("mindie_agent.exp.api", "AblationReceipt"),
    "CRITIC_VERDICTS": ("mindie_agent.exp.api", "CRITIC_VERDICTS"),
    "CriticReview": ("mindie_agent.exp.api", "CriticReview"),
    "CriticVerdict": ("mindie_agent.exp.api", "CriticVerdict"),
    "DEFAULT_CEILING_CONVERGENCE_RATIO": ("mindie_agent.exp.api", "DEFAULT_CEILING_CONVERGENCE_RATIO"),
    "DistillCandidate": ("mindie_agent.exp.api", "DistillCandidate"),
    "ExperimentBudget": ("mindie_agent.exp.api", "ExperimentBudget"),
    "ExperimentClass": ("mindie_agent.exp.api", "ExperimentClass"),
    "ExperimentFingerprint": ("mindie_agent.exp.api", "ExperimentFingerprint"),
    "ExperimentRecord": ("mindie_agent.exp.api", "ExperimentRecord"),
    "ExperimentVerdict": ("mindie_agent.exp.api", "ExperimentVerdict"),
    "FACTOR_ALIASES": ("mindie_agent.exp.api", "FACTOR_ALIASES"),
    "FACTOR_CONTRAST_SCHEMA": ("mindie_agent.exp.api", "FACTOR_CONTRAST_SCHEMA"),
    "FactorContrast": ("mindie_agent.exp.api", "FactorContrast"),
    "FactorContrastBindingReceipt": ("mindie_agent.exp.api", "FactorContrastBindingReceipt"),
    "FactorialInteraction2x2": ("mindie_agent.exp.api", "FactorialInteraction2x2"),
    "GOAL_MODES": ("mindie_agent.exp.api", "GOAL_MODES"),
    "GoalMode": ("mindie_agent.exp.api", "GoalMode"),
    "HostGapProvenance": ("mindie_agent.exp.api", "HostGapProvenance"),
    "IslandSummary": ("mindie_agent.exp.api", "IslandSummary"),
    "JOURNAL_EVIDENCE_SCOPES": ("mindie_agent.exp.api", "JOURNAL_EVIDENCE_SCOPES"),
    "JOURNAL_LAYERS": ("mindie_agent.exp.api", "JOURNAL_LAYERS"),
    "JOURNAL_NODE_STATUSES": ("mindie_agent.exp.api", "JOURNAL_NODE_STATUSES"),
    "JOURNAL_OWNER_ROLES": ("mindie_agent.exp.api", "JOURNAL_OWNER_ROLES"),
    "JOURNAL_PROMOTION_STAGES": ("mindie_agent.exp.api", "JOURNAL_PROMOTION_STAGES"),
    "JournalEvidenceScope": ("mindie_agent.exp.api", "JournalEvidenceScope"),
    "JournalLayer": ("mindie_agent.exp.api", "JournalLayer"),
    "JournalNodeStatus": ("mindie_agent.exp.api", "JournalNodeStatus"),
    "JournalOwnerRole": ("mindie_agent.exp.api", "JournalOwnerRole"),
    "JournalPromotionStage": ("mindie_agent.exp.api", "JournalPromotionStage"),
    "LoadedNativeLib": ("mindie_agent.exp.api", "LoadedNativeLib"),
    "METRIC_DIRECTIONS": ("mindie_agent.exp.api", "METRIC_DIRECTIONS"),
    "MetricDirection": ("mindie_agent.exp.api", "MetricDirection"),
    "NON_PROMOTABLE_PURPOSES": ("mindie_agent.exp.api", "NON_PROMOTABLE_PURPOSES"),
    "OpPipeCounterSnapshot": ("mindie_agent.exp.api", "OpPipeCounterSnapshot"),
    "OpPipeEvidenceRef": ("mindie_agent.exp.api", "OpPipeEvidenceRef"),
    "OptimizationPlan": ("mindie_agent.exp.api", "OptimizationPlan"),
    "OptimizationPoint": ("mindie_agent.exp.api", "OptimizationPoint"),
    "OptimizationQueue": ("mindie_agent.exp.api", "OptimizationQueue"),
    "OptimizationTask": ("mindie_agent.exp.api", "OptimizationTask"),
    "PreSubmitGateDecision": ("mindie_agent.exp.api", "PreSubmitGateDecision"),
    "PremiseInvalidationReceipt": ("mindie_agent.exp.api", "PremiseInvalidationReceipt"),
    "RollbackVerification": ("mindie_agent.exp.api", "RollbackVerification"),
    "RunStatus": ("mindie_agent.exp.api", "RunStatus"),
    "SERVING_AB_ROLLBACK_SCHEMA": ("mindie_agent.exp.api", "SERVING_AB_ROLLBACK_SCHEMA"),
    "SPECIALIZED_SOURCE_SET_SCHEMA": ("mindie_agent.exp.api", "SPECIALIZED_SOURCE_SET_SCHEMA"),
    "SearchFrontier": ("mindie_agent.exp.api", "SearchFrontier"),
    "SearchJournalNode": ("mindie_agent.exp.api", "SearchJournalNode"),
    "ServingAbRollbackRecord": ("mindie_agent.exp.api", "ServingAbRollbackRecord"),
    "ServingAcceptanceBindingReceipt": ("mindie_agent.exp.api", "ServingAcceptanceBindingReceipt"),
    "ServingMetricsSnapshot": ("mindie_agent.exp.api", "ServingMetricsSnapshot"),
    "SpecializedSourceEntry": ("mindie_agent.exp.api", "SpecializedSourceEntry"),
    "SpecializedSourceSet": ("mindie_agent.exp.api", "SpecializedSourceSet"),
    "StepWorkloadAlignmentResult": ("mindie_agent.exp.api", "StepWorkloadAlignmentResult"),
    "StepWorkloadSignature": ("mindie_agent.exp.api", "StepWorkloadSignature"),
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
    "FactorContrastStore": ("mindie_agent.exp.factor_contrast", "FactorContrastStore"),
    "SearchJournal": ("mindie_agent.exp.journal", "SearchJournal"),
    "TaskBoard": ("mindie_agent.exp.tasks", "TaskBoard"),
    "TaskDispatch": ("mindie_agent.exp.api", "TaskDispatch"),
    "RecordCommitReceipt": ("mindie_agent.exp.ledger", "RecordCommitReceipt"),
    "build_distill_candidate": ("mindie_agent.exp.ledger", "build_distill_candidate"),
    "build_experiment_fingerprint": ("mindie_agent.exp.ledger", "build_experiment_fingerprint"),
    "build_specialized_source_set_from_files": (
        "mindie_agent.exp.ledger",
        "build_specialized_source_set_from_files",
    ),
    "compute_factorial_interaction_2x2": (
        "mindie_agent.exp.factor_contrast",
        "compute_factorial_interaction_2x2",
    ),
    "evaluate_op_pipe_mechanism": (
        "mindie_agent.exp.factor_contrast",
        "evaluate_op_pipe_mechanism",
    ),
    "evaluate_rollback_verification": (
        "mindie_agent.exp.factor_contrast",
        "evaluate_rollback_verification",
    ),
    "evaluate_serving_ab_rollback": (
        "mindie_agent.exp.factor_contrast",
        "evaluate_serving_ab_rollback",
    ),
    "load_canonical_factor_corpus": (
        "mindie_agent.exp.factor_contrast",
        "load_canonical_factor_corpus",
    ),
    "recompute_effective_source_digest": (
        "mindie_agent.exp.api",
        "recompute_effective_source_digest",
    ),
    "resolve_canonical_factor": ("mindie_agent.exp.api", "resolve_canonical_factor"),
    "validate_single_factor_isolation": ("mindie_agent.exp.api", "validate_single_factor_isolation"),
    "verify_specialized_source_distinctness": (
        "mindie_agent.exp.api",
        "verify_specialized_source_distinctness",
    ),
    "verify_step_workload_alignment": ("mindie_agent.exp.api", "verify_step_workload_alignment"),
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
