# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unique causal runtime: frozen contracts, one state root, one Engine.

[Role] Public import surface for every T04 producer/consumer.
[Invariants] Engine/Event are resolved lazily from the single runtime.engine
  implementation; no second engine or compatibility shim is exported.
[Timeouts & Locks] None.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .contracts import (
    AllocationBinding, AllocationKey, BackingKey, BindingFrame, CapacityDomainState,
    CapTerm, CatalogGeneration, EdgeSpec, EventKey, FiniteProgramSpec, GrantResult,
    HostProgramSpec, OccurrenceKey, PlacementSpec, PoolKey, PortBinding, PortSpec,
    ProgramCatalog, ReaderKey, ReleaseResult, ReleaseSpec, Submission,
    TranslationCertificate, VersionBinding, WorkTerm,
)
from .memory_physics import (
    AddressRun, AddressRunPlan, AdmissionMemoryView, BoundAccess, BurstTurnRule,
    ByteLedger, ConstraintTerm, CounterTerm, DirtyWriteback, HbmBusSpec,
    MemoryAccessPattern, ReuseKey, VisibilityContract, bind_memory_access,
    burst_turnaround_efficiency,
)
from .prepared_terms import (
    BoundVectorOp, VectorInstructionGroup, bind_vector_groups,
)
from .ring_buffer import (
    DepRecord, GenerationEvents, RingBuffer, SlotGenRecord, SlotGenerationId,
    lower_generation,
)
from .tile_solver import (
    LiveBufferSpec, OwnerPoolPeak, SubtileWaveSpec, TileCandidate,
    TileInfeasibleError, TilePipelineSpec, TileRejection, TileShape,
    TileSolution, solve as solve_tiles,
)

_ENGINE_NAMES = frozenset({
    "Allocation", "Engine", "Event", "ExecutionError", "Resource",
    "PreparedStage",
})


def __getattr__(name):
    if name in _ENGINE_NAMES:
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)


__all__ = [
    "AddressRun", "AddressRunPlan", "AdmissionMemoryView", "Allocation",
    "AllocationBinding", "AllocationKey", "BackingKey", "BindingFrame",
    "BoundAccess", "BoundVectorOp",
    "BurstTurnRule", "ByteLedger", "CapTerm", "CapacityDomainState",
    "CatalogGeneration", "ConstraintTerm", "CounterTerm", "DepRecord",
    "DirtyWriteback", "EdgeSpec", "Engine", "Event", "EventKey", "ExecutionError",
    "FiniteProgramSpec", "GenerationEvents",
    "GrantResult", "HbmBusSpec", "HostProgramSpec",
    "LiveBufferSpec", "MemoryAccessPattern", "OccurrenceKey",
    "OwnerPoolPeak", "PlacementSpec", "PoolKey",
    "PortBinding", "PortSpec", "PreparedStage",
    "ProgramCatalog", "ReaderKey", "ReleaseResult",
    "ReleaseSpec", "Resource", "ReuseKey", "RingBuffer",
    "SlotGenRecord", "SlotGenerationId", "Submission", "SubtileWaveSpec",
    "TileCandidate", "TileInfeasibleError", "TilePipelineSpec",
    "TileRejection", "TileShape", "TileSolution",
    "TranslationCertificate", "VectorInstructionGroup", "VersionBinding",
    "VisibilityContract", "WorkTerm",
    "bind_memory_access", "bind_vector_groups",
    "burst_turnaround_efficiency",
    "lower_generation", "solve_tiles",
]
