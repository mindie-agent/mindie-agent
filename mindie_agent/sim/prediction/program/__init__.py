# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared kernel, stage, pipeline, and execution contracts."""
from __future__ import annotations

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import NATIVE_WORK_UNITS
from mindie_agent.sim.schema.operators import ProgramFragment

from ..engine import (
    Allocation,
    Engine,
    Event,
)
from ..ownership import (
    unit_group,
)
from ..runtime.l2_residency import AdmissionMemoryView, DirtyWriteback
from ..runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    ConstraintTerm,
    CounterTerm,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    VisibilityContract,
)
from ..runtime.prepared_terms import (
    BoundVectorOp,
    VectorInstructionGroup,
)
from .pipeline import (
    PIPELINE_COHORT_WINDOW,
    PIPELINE_FOLD_WINDOW,
    PipelinePhase,
    PipelineProgram,
    PipelineTemplate,
    PipelineTemplateProgram,
    fold_interior_pipeline,
    indexed_pipeline_consumer_available,
    interior_fold_plan,
)
from .stages import (
    PIPELINE_UNROLL_LIMIT,
    KernelProgram,
    NativeProgram,
    ParallelProgram,
    Program,
    Stage,
    scope_allocations,
    stage_from_fragment,
)

__all__ = [
    'AddressRun',
    'AddressRunPlan',
    'AdmissionMemoryView',
    'Allocation',
    'BoundAccess',
    'BoundVectorOp',
    'BurstTurnRule',
    'ByteLedger',
    'ConstraintTerm',
    'CounterTerm',
    'DirtyWriteback',
    'Engine',
    'Event',
    'HbmBusSpec',
    'KernelProgram',
    'MemoryAccessPattern',
    'ModelingError',
    'NATIVE_WORK_UNITS',
    'NativeProgram',
    'PIPELINE_COHORT_WINDOW',
    'PIPELINE_FOLD_WINDOW',
    'PIPELINE_UNROLL_LIMIT',
    'ParallelProgram',
    'PipelinePhase',
    'PipelineProgram',
    'PipelineTemplate',
    'PipelineTemplateProgram',
    'Program',
    'ProgramFragment',
    'ReuseKey',
    'Stage',
    'VectorInstructionGroup',
    'VisibilityContract',
    'fold_interior_pipeline',
    'indexed_pipeline_consumer_available',
    'interior_fold_plan',
    'scope_allocations',
    'stage_from_fragment',
    'unit_group',
]
