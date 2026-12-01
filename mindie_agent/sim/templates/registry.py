# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog and lowering dispatch for K2/K3 kernel template tiers.

[Role] Enumerate K2 CATLASS and K3 DSL references, and lower CATLASS and FuseRegion.
[Invariants] Executable templates lower through CATLASS or FuseRegion.
  Zero upward/cyclic imports into ``mindie_sim.prediction.operators``.
[Timeouts & Locks] Local dispatch and a single cached builtin catalog.
[Side-Effect Policy] Imports no device runtime and performs no external work.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError

from .catlass_catalog import CATLASS_SOURCE_REFS, CATLASS_TEMPLATE_IDS, enumerate_catlass_specs
from .catlass_lower import lower_catlass_spec
from .contracts import CatlassKernelSpec, TemplateSourceRef
from .dsl_catalog import DSL_KERNEL_IDS, DSL_SOURCE_REFS, enumerate_dsl_specs
from .fuse_region import compile_fuse_region

Tier = Literal["K2", "K3"]


def all_template_source_refs() -> tuple[TemplateSourceRef, ...]:
    """Return the full pinned reference inventory, independent of hardware."""
    return tuple(dict.fromkeys((*CATLASS_SOURCE_REFS, *DSL_SOURCE_REFS)))


class TemplateCatalog:
    """Public dispatcher for K2/K3 template specs."""

    __slots__ = ()

    def ids(self, tier: Tier) -> tuple[str, ...]:
        if tier == "K2":
            return CATLASS_TEMPLATE_IDS
        if tier == "K3":
            return (*DSL_KERNEL_IDS, "fuse_region")
        raise ModelingError(f"template_tier_unknown:{tier}")

    def enumerate(self, tier: Tier, problem, datapath, *, template_id=None, **options):
        """Enumerate supported specializations before any performance ranking."""
        if tier == "K2":
            if template_id is not None:
                if "template_ids" in options:
                    raise ModelingError("catlass_template_filters_conflict")
                options["template_ids"] = (template_id,)
            return enumerate_catlass_specs(problem, datapath, **options)
        if tier == "K3" and template_id is not None and template_id != "fuse_region":
            return enumerate_dsl_specs(template_id, problem, datapath, **options)
        raise ModelingError(f"template_enumeration_requires_catalog_kernel:{tier}:{template_id}")

    def compile_region(self, region_id, op_ids, datapath, **options):
        return compile_fuse_region(region_id, op_ids, datapath, **options)

    def lower(self, tier: Tier, spec, problem=None, datapath=None, **options):
        """Dispatch a K2 CATLASS spec or a K3 FuseRegion declaration.

        CATLASS receives a catalog specialization and its original problem.
        FuseRegion receives a region id and graph op ids.
        """
        if tier == "K2" and isinstance(spec, CatlassKernelSpec):
            return lower_catlass_spec(spec, problem, datapath, **options)
        if tier == "K3" and isinstance(spec, str):
            return self.compile_region(spec, problem, datapath, **options)
        raise ModelingError(f"template_tier_spec_mismatch:{tier}:{type(spec).__name__}")

    @staticmethod
    def all_template_source_refs() -> tuple[TemplateSourceRef, ...]:
        return all_template_source_refs()


@lru_cache(maxsize=1)
def builtin_template_catalog() -> TemplateCatalog:
    return TemplateCatalog()
