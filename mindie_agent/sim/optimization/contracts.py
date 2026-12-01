# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contracts shared by constructive search and lower-bound assembly.

[Role] Carry semantic work, memory obligations and physically bound kernel specs.
[Invariants] Work and tensor ranges belong to explicit physical scopes. Hardware
  primitive rate capacities belong exclusively to ``mindie_sim/primitives/schema.py:PrimitiveTable``.
[Timeouts & Locks] Value construction and finite lookups take no locks.
[Side-Effect Policy] Immutable records with no I/O or runtime initialization.
"""
from __future__ import annotations

from mindie_agent.sim.hub.spine import CanonicalOriginSpine

BilinearContractionSpec = CanonicalOriginSpine.BilinearContractionSpec
CatlassKernelSpec = CanonicalOriginSpine.CatlassKernelSpec
DslKernelSpec = CanonicalOriginSpine.DslKernelSpec
EdgeRouteBinding = CanonicalOriginSpine.EdgeRouteBinding
EvgVisitorNode = CanonicalOriginSpine.EvgVisitorNode
FusedRegionSummary = CanonicalOriginSpine.FusedRegionSummary
FuseRegionSpec = CanonicalOriginSpine.FuseRegionSpec
SemanticWorkItem = CanonicalOriginSpine.SemanticWorkItem
TensorRangeObligation = CanonicalOriginSpine.TensorRangeObligation

__all__ = (
    "TensorRangeObligation", "SemanticWorkItem", "EvgVisitorNode",
    "CatlassKernelSpec", "DslKernelSpec", "EdgeRouteBinding", "FuseRegionSpec",
    "FusedRegionSummary", "BilinearContractionSpec",
)
