# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Conserved Engine attribution and resource-choice certificates."""

from .attribution import build_attribution, capture_execution
from .bounds import build_bounds, build_device_problem, check_bounds
from .contracts import (
    Bottleneck,
    BottleneckBreakdown,
    BoundSummary,
    CriticalInterval,
    DualSubgradientReport,
    FusionOpportunity,
    GapBreakdown,
    MegaKernelFeasibilityProof,
    ModelingExecution,
    ModelingReport,
    OptimizationKind,
    OptimizationOpportunity,
    ResourceBound,
    ResourceChoiceProgram,
)
from .formula import FormulaCubeMode, FormulaKernelEvaluation, FormulaPipe, evaluate_formula_kernel
from .formula_math import (
    ContractionStage,
    FormulaKernelSpec,
    FormulaLinkTier,
    FormulaPrecision,
    FormulaStage,
    FormulaTensorSpec,
    VectorKind,
    VectorStage,
    build_formula_kernel_from_math,
)
from .formula_scorecard import (
    RooflineRegime,
    RooflineScorecard,
    RooflineTier,
    RooflineVerdict,
    score_measured_kernel,
)
from .linear_program import (
    check_bound_certificate,
    check_farkas_dual,
    eval_checked_path,
    solve_checked_critical_path,
    solve_farkas_dual,
)
from .opportunity_engine import ModelingReplay, OptimizationTrial
from .report_builder import build_modeling_report

__all__ = [
    "ContractionStage", "FormulaCubeMode", "FormulaKernelEvaluation", "FormulaKernelSpec", "FormulaLinkTier",
    "FormulaPipe", "FormulaPrecision", "FormulaStage", "FormulaTensorSpec", "VectorKind",
    "RooflineRegime", "RooflineScorecard", "RooflineTier", "RooflineVerdict", "VectorStage",
    "build_formula_kernel_from_math", "evaluate_formula_kernel", "score_measured_kernel",
    "Bottleneck", "BottleneckBreakdown", "BoundSummary", "CriticalInterval", "DualSubgradientReport",
    "FusionOpportunity", "GapBreakdown", "MegaKernelFeasibilityProof", "ModelingExecution",
    "ModelingReplay", "ModelingReport", "OptimizationKind", "OptimizationTrial",
    "OptimizationOpportunity", "ResourceBound", "ResourceChoiceProgram",
    "build_attribution", "build_bounds", "build_device_problem", "build_modeling_report", "capture_execution", "check_bounds",
    "check_bound_certificate", "check_farkas_dual", "eval_checked_path", "solve_checked_critical_path", "solve_farkas_dual",
]
