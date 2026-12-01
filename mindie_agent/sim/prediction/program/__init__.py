# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Composable kernel programs, recipes, pipelines, and cohort lowering.

[Role] Re-export the public ``mindie_sim.prediction.program`` surface across
  its focused submodules (``stages``, ``pipeline``, ``binding``, ``lowering``)
  together with 3-ledger memory access and vector sub-pipe binding contracts.
[Invariants] Every historical ``mindie_sim.prediction.program`` public symbol
  remains importable directly from this package with identical semantics.
[Timeouts & Locks] Pure module re-export; zero I/O, threads, or locks.
[Side-Effect Policy] Import-only side-effect-free package facade.
"""
from __future__ import annotations

from importlib import import_module

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import NATIVE_WORK_UNITS
from mindie_agent.sim.schema.operators import ProgramFragment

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
    'GENERIC_MATRIX_PROGRAM',
    'HbmBusSpec',
    'HostStaging',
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
    'Recipe',
    'RecipeBook',
    'RecipeContext',
    'RecurrentScan',
    'ResourceEnvelope',
    'ReuseKey',
    'Stage',
    'TransferRecipe',
    'VectorInstructionGroup',
    'VisibilityContract',
    'coalesce_execution_program',
    'coalesce_programs',
    'fold_interior_pipeline',
    'indexed_pipeline_consumer_available',
    'interior_fold_plan',
    'is_pure_static_program',
    'merge_programs',
    'proportional_coupled_placement',
    'scope_allocations',
    'stage_from_fragment',
    'unit_group',
]

_EXPORT_LOADERS = {
    'AddressRun': lambda: import_module('..runtime.memory_physics', __name__).AddressRun,
    'AddressRunPlan': lambda: import_module('..runtime.memory_physics', __name__).AddressRunPlan,
    'AdmissionMemoryView': lambda: import_module('..runtime.memory_physics', __name__).AdmissionMemoryView,
    'BoundAccess': lambda: import_module('..runtime.memory_physics', __name__).BoundAccess,
    'BurstTurnRule': lambda: import_module('..runtime.memory_physics', __name__).BurstTurnRule,
    'ByteLedger': lambda: import_module('..runtime.memory_physics', __name__).ByteLedger,
    'ConstraintTerm': lambda: import_module('..runtime.memory_physics', __name__).ConstraintTerm,
    'CounterTerm': lambda: import_module('..runtime.memory_physics', __name__).CounterTerm,
    'DirtyWriteback': lambda: import_module('..runtime.memory_physics', __name__).DirtyWriteback,
    'HbmBusSpec': lambda: import_module('..runtime.memory_physics', __name__).HbmBusSpec,
    'MemoryAccessPattern': lambda: import_module('..runtime.memory_physics', __name__).MemoryAccessPattern,
    'ReuseKey': lambda: import_module('..runtime.memory_physics', __name__).ReuseKey,
    'VisibilityContract': lambda: import_module('..runtime.memory_physics', __name__).VisibilityContract,
    'Allocation': lambda: import_module('..engine', __name__).Allocation,
    'Engine': lambda: import_module('..engine', __name__).Engine,
    'Event': lambda: import_module('..engine', __name__).Event,
    'BoundVectorOp': lambda: import_module('..runtime.prepared_terms', __name__).BoundVectorOp,
    'VectorInstructionGroup': lambda: import_module('..runtime.prepared_terms', __name__).VectorInstructionGroup,
    'GENERIC_MATRIX_PROGRAM': lambda: import_module('.recipes', __name__).GENERIC_MATRIX_PROGRAM,
    'HostStaging': lambda: import_module('.recipes', __name__).HostStaging,
    'RecipeBook': lambda: import_module('.recipes', __name__).RecipeBook,
    'RecurrentScan': lambda: import_module('.recipes', __name__).RecurrentScan,
    'KernelProgram': lambda: import_module('.stages', __name__).KernelProgram,
    'NativeProgram': lambda: import_module('.stages', __name__).NativeProgram,
    'PIPELINE_UNROLL_LIMIT': lambda: import_module('.stages', __name__).PIPELINE_UNROLL_LIMIT,
    'ParallelProgram': lambda: import_module('.stages', __name__).ParallelProgram,
    'Program': lambda: import_module('.stages', __name__).Program,
    'Stage': lambda: import_module('.stages', __name__).Stage,
    'scope_allocations': lambda: import_module('.stages', __name__).scope_allocations,
    'stage_from_fragment': lambda: import_module('.stages', __name__).stage_from_fragment,
    'PIPELINE_COHORT_WINDOW': lambda: import_module('.pipeline', __name__).PIPELINE_COHORT_WINDOW,
    'PIPELINE_FOLD_WINDOW': lambda: import_module('.pipeline', __name__).PIPELINE_FOLD_WINDOW,
    'PipelinePhase': lambda: import_module('.pipeline', __name__).PipelinePhase,
    'PipelineProgram': lambda: import_module('.pipeline', __name__).PipelineProgram,
    'PipelineTemplate': lambda: import_module('.pipeline', __name__).PipelineTemplate,
    'PipelineTemplateProgram': lambda: import_module('.pipeline', __name__).PipelineTemplateProgram,
    'fold_interior_pipeline': lambda: import_module('.pipeline', __name__).fold_interior_pipeline,
    'indexed_pipeline_consumer_available': lambda: import_module('.pipeline', __name__).indexed_pipeline_consumer_available,
    'interior_fold_plan': lambda: import_module('.pipeline', __name__).interior_fold_plan,
    'Recipe': lambda: import_module('.binding', __name__).Recipe,
    'RecipeContext': lambda: import_module('.binding', __name__).RecipeContext,
    'ResourceEnvelope': lambda: import_module('.binding', __name__).ResourceEnvelope,
    'TransferRecipe': lambda: import_module('.binding', __name__).TransferRecipe,
    'proportional_coupled_placement': lambda: import_module('.binding', __name__).proportional_coupled_placement,
    '_FloorParallelProgram': lambda: import_module('.coalesce', __name__)._FloorParallelProgram,
    'coalesce_execution_program': lambda: import_module('.coalesce', __name__).coalesce_execution_program,
    'is_pure_static_program': lambda: import_module('.coalesce', __name__).is_pure_static_program,
    'coalesce_programs': lambda: import_module('.lowering', __name__).coalesce_programs,
    'merge_programs': lambda: import_module('.lowering', __name__).merge_programs,
    'unit_group': lambda: import_module('..ownership', __name__).unit_group,
}


def __getattr__(name: str):
    try:
        load = _EXPORT_LOADERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = load()
    globals()[name] = value
    return value
