# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet L5 frontend package for MindIE-Sim.

[Role] Expose the canonical clean-sheet logical graph builder, ownership-separated
  step-boundary emitters, iteration/repeat & layer-group assembly, post-lowering
  capture boundary audit, detached explain traces, and end-to-end admission,
  compilation, and Engine replay driver.
[Invariants] Strictly L5 (never imports L6 ``explain/`` or L7 ``agent/``);
  never self-certifies source obligations; zero model-name branching (AG014).
[Timeouts & Locks] Pure module re-exports; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from .common import (
    CompiledExplainLink,
    CompiledExplainNode,
    CompiledExplainTrace,
    FrontendExplainLink,
    FrontendExplainNode,
    FrontendExplainTrace,
)
from .driver import (
    AuditedCaptureSegment,
    CapsuleDispatchRegistry,
    FrontendBuildResult,
    FrontendCompiledStep,
    IterationStepEntry,
    LayerGroupFoldingSchedule,
    LayerGroupScheduleEntry,
    MultiStepAssemblyPlan,
    PostLoweringCaptureAudit,
    admit_and_compile_step,
    assemble_multi_step_repeat,
    audit_post_lowering_capture,
    build_compiled_explain_trace,
    build_iteration_graph,
    build_logical_graph,
    compile_iteration_step,
    compile_logical_step,
    evaluate_compiled_step,
    plan_layer_group_folding,
    resolve_capsule_registry,
    serving_iteration_lowerer,
)
from .step_boundary import (
    FORBIDDEN_ABI_COMPANION_SYMBOLS,
    BoundaryStateHandle,
    CrossStreamHandoffNodes,
    EngramLookbackOutputs,
    LogitsBoundaryOutputs,
    RopeBoundaryOutputs,
    emit_boundary_state_commit,
    emit_boundary_state_prepare,
    emit_cross_stream_handoff,
    emit_engram_lookback_prepare,
    emit_explicit_buffer_fill,
    emit_kv_slot_mapping_prepare,
    emit_logits_and_sampling_exit,
    emit_rope_position_prepare,
    emit_step_embedding,
    emit_step_sync_barrier,
    lookup_triton_boundary_template,
    verify_step_boundary_ownership,
)

__all__ = [
    "AuditedCaptureSegment",
    "BoundaryStateHandle",
    "CapsuleDispatchRegistry",
    "CompiledExplainLink",
    "CompiledExplainNode",
    "CompiledExplainTrace",
    "CrossStreamHandoffNodes",
    "EngramLookbackOutputs",
    "FORBIDDEN_ABI_COMPANION_SYMBOLS",
    "FrontendBuildResult",
    "FrontendCompiledStep",
    "FrontendExplainLink",
    "FrontendExplainNode",
    "FrontendExplainTrace",
    "IterationStepEntry",
    "LayerGroupFoldingSchedule",
    "LayerGroupScheduleEntry",
    "LogitsBoundaryOutputs",
    "MultiStepAssemblyPlan",
    "PostLoweringCaptureAudit",
    "RopeBoundaryOutputs",
    "admit_and_compile_step",
    "assemble_multi_step_repeat",
    "audit_post_lowering_capture",
    "build_compiled_explain_trace",
    "build_iteration_graph",
    "build_logical_graph",
    "compile_iteration_step",
    "compile_logical_step",
    "emit_boundary_state_commit",
    "emit_boundary_state_prepare",
    "emit_cross_stream_handoff",
    "emit_engram_lookback_prepare",
    "emit_explicit_buffer_fill",
    "emit_kv_slot_mapping_prepare",
    "emit_logits_and_sampling_exit",
    "emit_rope_position_prepare",
    "emit_step_embedding",
    "emit_step_sync_barrier",
    "evaluate_compiled_step",
    "lookup_triton_boundary_template",
    "plan_layer_group_folding",
    "resolve_capsule_registry",
    "serving_iteration_lowerer",
    "verify_step_boundary_ownership",
]
