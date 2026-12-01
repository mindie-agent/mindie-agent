# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Governed operator-family contracts, planning contexts, and ISA strategy protocols.

[Role] Define the typed interfaces shared by every governed
  ``mindie_sim/prediction/operators/<family>/`` package, its single public
  entrypoint, and any ISA-specific leaf strategies.
[Invariants] Family dispatch consumes explicit ``ComputeArchIdentity`` and
  ``DatapathCapabilitySpec`` records, never SKU strings, ``compute_peaks`` or
  ``service_modes`` sniffing. Every ``ArchStrategy`` declares verified
  ``SourceRef`` provenance.
[Timeouts & Locks] Pure protocol and immutable dataclass declarations; no I/O
  or locks.
[Side-Effect Policy] Zero side effects on import or instantiation.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from mindie_agent.sim.schema.datapath import (
    ArchId,
    ComputeArchIdentity,
    DatapathCapabilitySpec,
    SourceRef,
)
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OpSpec,
    OwnerScheduleSpec,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.workload import RequestView
from ..mechanism import Geometry, OperatorPlan
from ..program import Recipe, RecipeBook
from ..results import FusedPipelineDescriptor, OpOccurrence
from ..runtime.l2_residency import (
    AdmissionMemoryView,
    RawDieL2Bytes,
    UsableL2Bytes,
    resolve_usable_l2_bytes,
)
from ..streams import StreamOwners


@dataclass(frozen=True, slots=True)
class OperatorPlanningContext:
    """Immutable planning context delivered to a governed family resolver."""

    occurrence: OpOccurrence
    geometry: Geometry
    datapath: DatapathCapabilitySpec
    recipe_book: RecipeBook | None = None
    requested_abi: str | None = None
    stream_owners: StreamOwners | None = None
    admission_memory_view: AdmissionMemoryView | None = None
    allocation_versions: tuple[tuple[str, int], ...] = ()
    requests: tuple[RequestView, ...] = ()
    padded_tokens: int = 0
    layout: str = ""

    @property
    def compute_arch(self) -> ComputeArchIdentity:
        return self.datapath.compute_arch

    @property
    def effective_aic_cores(self) -> int:
        return (
            self.stream_owners.aic_limit
            if self.stream_owners is not None else self.datapath.aic_count
        )

    @property
    def effective_aiv_cores(self) -> int:
        return (
            self.stream_owners.aiv_limit
            if self.stream_owners is not None else self.datapath.aiv_count
        )

    @property
    def usable_l2_bytes(self) -> UsableL2Bytes:
        """Live usable L2 capacity on this occurrence's die."""
        die = (
            int(self.occurrence.rank)
            if self.occurrence.rank is not None
            else (int(self.geometry.rank) if self.geometry.rank is not None else 0)
        )
        view = (
            self.admission_memory_view
            if self.admission_memory_view is not None
            else self.geometry.admission_memory_view
        )
        if "l2" in self.geometry.buffers:
            raw = RawDieL2Bytes(max(0, int(self.geometry.buffers["l2"])))
        else:
            dp_buffers = dict(self.datapath.buffers)
            if "l2" in dp_buffers:
                raw = RawDieL2Bytes(max(0, int(dp_buffers["l2"])))
            else:
                raw = self.geometry.raw_l2_bytes
        return resolve_usable_l2_bytes(view, die, fallback_raw_l2=raw)


@dataclass(frozen=True, slots=True)
class ResolvedOperator:
    """Resolved governed operator binding ready for execution and projection."""

    occurrence: OpOccurrence
    op: OpSpec
    recipe: Recipe
    implementation: str
    sources: tuple[SourceRef, ...] = ()
    descriptor: FusedPipelineDescriptor | None = None
    precision_abi: TensorPrecisionABI | None = None
    kernel_binding: KernelBinding | None = None
    owner_schedule: OwnerScheduleSpec | None = None


class ArchStrategy(Protocol):
    """Contract implemented by governed ``arch22.py`` / ``arch35.py`` leaf modules."""

    @property
    def arch_id(self) -> ArchId: ...

    @property
    def abi(self) -> str: ...

    @property
    def sources(self) -> tuple[SourceRef, ...]: ...

    def accepts(self, op: OpSpec, ctx: OperatorPlanningContext, /) -> bool: ...

    def build(self, op: OpSpec, ctx: OperatorPlanningContext, /) -> OperatorPlan: ...


FamilyResolver = Callable[[OpSpec, OperatorPlanningContext], ResolvedOperator]


@dataclass(frozen=True, slots=True)
class OperatorFamilySpec:
    """Single-owner registration record for one governed operator family package."""

    name: str
    families: frozenset[str]
    owned_recipe_ids: frozenset[str]
    resolve: FamilyResolver
    rewrite_rules: tuple[Any, ...] = ()
    traffic_rewrite_capable: bool = False
    delegated_legacy_recipe_ids: frozenset[str] = frozenset()


__all__ = [
    "ArchStrategy",
    "FamilyResolver",
    "OperatorFamilySpec",
    "OperatorPlan",
    "OperatorPlanningContext",
    "ResolvedOperator",
    "SourceRef",
]
