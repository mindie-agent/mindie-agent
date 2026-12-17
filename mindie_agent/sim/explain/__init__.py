# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent causal explain layer (L6), strictly decoupled from IR provenance."""

from __future__ import annotations

from .diff_trace import (
    CorrespondenceStatus,
    DivergenceKind,
    KernelCorrespondenceRecord,
    KernelTraceEntry,
    LayeredKernelTrace,
    ParentCallTraceEntry,
    SignatureMismatchDetail,
    SignatureMismatchField,
    SliceAttributionKind,
    SliceAttributionRecord,
    TraceDiffReport,
    TraceGranularity,
    explain_against_trace,
    kernel_trace_from_plan,
    layered_kernel_trace_from_plan,
    load_kernel_details_csv,
)
from .render import (
    ONE_SCREEN_MAX_LINES,
    CalibrationBadgeStatus,
    ExplainAdmissionTier,
    ExplainSummaryPayload,
    RenderFormat,
    render_explain,
)
from .trace_map import (
    CAUSAL_STAGE_ORDER,
    BackwardCauseResult,
    CausalExplainMap,
    CausalExplainMapBuilder,
    CausalLink,
    CausalNode,
    CausalRelation,
    CausalStage,
    ForwardImpactResult,
    KernelImpactEntry,
    NodeKey,
)

__all__ = [
    "CAUSAL_STAGE_ORDER",
    "ONE_SCREEN_MAX_LINES",
    "BackwardCauseResult",
    "CalibrationBadgeStatus",
    "CausalExplainMap",
    "CausalExplainMapBuilder",
    "CausalLink",
    "CausalNode",
    "CausalRelation",
    "CausalStage",
    "CorrespondenceStatus",
    "DivergenceKind",
    "ExplainAdmissionTier",
    "ExplainSummaryPayload",
    "ForwardImpactResult",
    "KernelCorrespondenceRecord",
    "KernelImpactEntry",
    "KernelTraceEntry",
    "LayeredKernelTrace",
    "NodeKey",
    "ParentCallTraceEntry",
    "RenderFormat",
    "SignatureMismatchDetail",
    "SignatureMismatchField",
    "SliceAttributionKind",
    "SliceAttributionRecord",
    "TraceDiffReport",
    "TraceGranularity",
    "explain_against_trace",
    "kernel_trace_from_plan",
    "layered_kernel_trace_from_plan",
    "load_kernel_details_csv",
    "render_explain",
]
