# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only comparison of evaluated Sim receipts and profiler captures."""

from mindie_agent.contracts.reconciliation import effective_ape_pct

from .contracts import (
    EXECUTION_SLICE_LABELS,
    CaptureAccounting,
    CapturePair,
    ClockSample,
    DvfsEstimate,
    ExecutionSlice,
    KernelPMU,
    ObservedKernel,
    ProfilerCapture,
    ReconciliationReport,
    ReconciliationWaterfall,
    StepSelection,
    TimingBasis,
)
from .projection import (
    project_expected_step_plan,
    project_observed_capture_pair,
    project_observed_step_bundle,
)
from .ruler import (
    CaptureCaseEvaluation,
    CapturePredictionApi,
    CaptureRescore,
    ClockReplay,
    ReconciliationRuntime,
    diff_campaigns,
    evaluate_capture_case,
    reconcile_four_layer,
    register_reconciliation_runtime,
    require_reconciliation_runtime,
    rescore_capture_cases,
    score_capture_cases,
    select_steady_decode_step,
    use_reconciliation_runtime,
)

__all__ = [
    "CaptureAccounting", "CaptureCaseEvaluation", "CapturePair", "CapturePredictionApi", "CaptureRescore", "ClockReplay",
    "ClockSample", "DvfsEstimate", "EXECUTION_SLICE_LABELS", "ExecutionSlice", "KernelPMU", "StepSelection",
    "ObservedKernel", "ProfilerCapture", "ReconciliationReport", "ReconciliationRuntime", "ReconciliationWaterfall",
    "TimingBasis", "diff_campaigns", "effective_ape_pct", "evaluate_capture_case", "project_expected_step_plan",
    "project_observed_capture_pair", "project_observed_step_bundle", "reconcile_four_layer",
    "register_reconciliation_runtime", "require_reconciliation_runtime",
    "score_capture_cases", "rescore_capture_cases", "select_steady_decode_step", "use_reconciliation_runtime",
]
