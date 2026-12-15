# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Agent-first counterfactual exploration, prediction, and decision surface (L7)."""

from __future__ import annotations

from . import expert as expert
from . import intervene as intervene
from .api import (
    AgentAdmissionTier,
    AgentDeploymentMode,
    AgentStepPhase,
    AnalysisBackend,
    AnalysisReport,
    CalibrationBadge,
    CompiledStep,
    ExplainReport,
    MemoryResidencyRef,
    ReconcileSummary,
    ServiceBackend,
    ServicePrediction,
    StepBackend,
    StepCompiler,
    StepPrediction,
    SweepPoint,
    SweepPointStatus,
    SweepRankKey,
    SweepResult,
    analyze,
    compare,
    compile_step,
    explain,
    predict,
    reconcile,
    sweep,
)
from .compare import (
    ArmEvaluationResult,
    BaselineAdmissionTier,
    BaselineContext,
    CounterfactualEvaluator,
    FrontendCounterfactualEvaluator,
    PreparedArm,
    baseline_context_from_step,
    build_compared_step_from_compiled,
)
from .intervene import (
    CounterfactualAdmissionError,
    ExtraCostEstimate,
    InterventionSpec,
    VerifiedStatus,
    enforce_counterfactual_tier,
)

__all__ = [
    "AgentAdmissionTier",
    "AgentDeploymentMode",
    "AgentStepPhase",
    "AnalysisBackend",
    "AnalysisReport",
    "ArmEvaluationResult",
    "BaselineAdmissionTier",
    "BaselineContext",
    "CalibrationBadge",
    "CompiledStep",
    "CounterfactualAdmissionError",
    "CounterfactualEvaluator",
    "ExplainReport",
    "ExtraCostEstimate",
    "FrontendCounterfactualEvaluator",
    "InterventionSpec",
    "MemoryResidencyRef",
    "PreparedArm",
    "ReconcileSummary",
    "ServiceBackend",
    "ServicePrediction",
    "StepBackend",
    "StepCompiler",
    "StepPrediction",
    "SweepPoint",
    "SweepPointStatus",
    "SweepRankKey",
    "SweepResult",
    "VerifiedStatus",
    "analyze",
    "baseline_context_from_step",
    "build_compared_step_from_compiled",
    "compare",
    "compile_step",
    "enforce_counterfactual_tier",
    "expert",
    "explain",
    "intervene",
    "predict",
    "reconcile",
    "sweep",
]
