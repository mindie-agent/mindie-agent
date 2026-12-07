# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unique public Engine/Event/Resource surface.

[Role] Re-export the one runtime.engine implementation and its typed records.
[Invariants] No duplicate implementation, no old-executor fallback and no
  alternate state root lives here.
[Timeouts & Locks] None.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .runtime import (
    AddressRun,
    AddressRunPlan,
    AdmissionMemoryView,
    AllocationBinding,
    AllocationKey,
    BackingKey,
    BindingFrame,
    BoundAccess,
    BoundVectorOp,
    BurstTurnRule,
    ByteLedger,
    CapacityDomainState,
    CapTerm,
    CatalogGeneration,
    ConstraintTerm,
    CounterTerm,
    DepRecord,
    DirtyWriteback,
    EdgeSpec,
    EventKey,
    FiniteProgramSpec,
    GenerationEvents,
    GrantResult,
    HbmBusSpec,
    HostProgramSpec,
    LiveBufferSpec,
    MemoryAccessPattern,
    OccurrenceKey,
    OwnerPoolPeak,
    PlacementSpec,
    PoolKey,
    PortBinding,
    PortSpec,
    ProgramCatalog,
    ReaderKey,
    ReleaseResult,
    ReleaseSpec,
    ReuseKey,
    RingBuffer,
    SlotGenerationId,
    SlotGenRecord,
    Submission,
    SubtileWaveSpec,
    TileCandidate,
    TileInfeasibleError,
    TilePipelineSpec,
    TileRejection,
    TileShape,
    TileSolution,
    TranslationCertificate,
    VectorInstructionGroup,
    VersionBinding,
    VisibilityContract,
    WorkTerm,
    bind_memory_access,
    bind_vector_groups,
    burst_turnaround_efficiency,
    lower_generation,
    solve_tiles,
)
from .runtime.contracts import (
    AllocationSpec,
    EngineObserver,
    LocalBoundaryToken,
    ScalarExpr,
    StageClass,
    StageSpec,
    empty_map,
)
from .runtime.engine import (
    Allocation,
    Engine,
    Event,
    ExecutionError,
    PreparedStage,
    Resource,
    unit_rates,
)

__all__ = [
    "AddressRun", "AddressRunPlan", "AdmissionMemoryView", "Allocation",
    "AllocationBinding", "AllocationKey", "AllocationSpec", "BackingKey",
    "BindingFrame", "BoundAccess", "BoundVectorOp", "BurstTurnRule", "ByteLedger",
    "CapTerm", "CapacityDomainState", "CatalogGeneration", "ConstraintTerm",
    "CounterTerm", "DepRecord", "DirtyWriteback", "EdgeSpec", "Engine",
    "EngineObserver", "Event", "EventKey", "ExecutionError", "FiniteProgramSpec",
    "GenerationEvents", "GrantResult", "HbmBusSpec", "HostProgramSpec",
    "LiveBufferSpec", "LocalBoundaryToken", "MemoryAccessPattern", "OccurrenceKey",
    "OwnerPoolPeak", "PlacementSpec", "PoolKey", "PortBinding", "PortSpec",
    "PreparedStage", "ProgramCatalog", "ReaderKey", "ReleaseResult", "ReleaseSpec",
    "Resource", "ReuseKey", "RingBuffer", "ScalarExpr", "SlotGenRecord",
    "SlotGenerationId", "StageClass", "StageSpec", "Submission", "SubtileWaveSpec",
    "TileCandidate", "TileInfeasibleError", "TilePipelineSpec", "TileRejection",
    "TileShape", "TileSolution", "TranslationCertificate", "VectorInstructionGroup",
    "VersionBinding", "VisibilityContract", "WorkTerm", "bind_memory_access",
    "bind_vector_groups", "burst_turnaround_efficiency", "empty_map",
    "lower_generation", "solve_tiles", "unit_rates",
]
