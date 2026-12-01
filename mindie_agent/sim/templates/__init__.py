# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public API for the CPU-only three-tier kernel template catalog.

[Role] Expose specialization, compilation, and whole-step accounting records.
[Invariants] Imports are independent of device libraries and weights.
[Timeouts & Locks] Pure local imports. No I/O or runtime initialization.
[Side-Effect Policy] No filesystem or device mutation.
"""
from ._catlass_periodic import _PeriodicCatlassProgram as PeriodicCatlassProgram
from ._catlass_streaming import _StreamingCatlassProgram as StreamingCatlassProgram
from .catlass_catalog import CatlassProblem, enumerate_catlass_specs
from .catlass_lower import lower_catlass_spec
from .contracts import (
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    EvgVisitorNode,
    FusedRegionSummary,
    FuseRegionSpec,
    SemanticWorkItem,
    TemplateLoweringResult,
    TemplateSourceRef,
    TensorRangeObligation,
    TileLangLoweringProfile,
    compose_step_obligations,
)
from .dsl_catalog import (
    AttnResProblem,
    CommitRecurrentKdaProblem,
    FlashKdaProblem,
    MegaRecurrentKdaProblem,
    MixedQuantSparseMlaProblem,
    MlaPrologProblem,
    QkvQuantMode,
    QsliProblem,
    enumerate_dsl_specs,
    resolve_flash_kda_route,
)
from .fuse_region import compile_fuse_region, resolve_tilelang_profile
from .registry import TemplateCatalog, all_template_source_refs, builtin_template_catalog

__all__ = [
    "AttnResProblem",
    "CatlassKernelSpec",
    "CatlassProblem",
    "CommitRecurrentKdaProblem",
    "DslKernelSpec",
    "EdgeRouteBinding",
    "EvgVisitorNode",
    "FlashKdaProblem",
    "FusedRegionSummary",
    "FuseRegionSpec",
    "MegaRecurrentKdaProblem",
    "MixedQuantSparseMlaProblem",
    "MlaPrologProblem",
    "PeriodicCatlassProgram",
    "QkvQuantMode",
    "QsliProblem",
    "SemanticWorkItem",
    "StreamingCatlassProgram",
    "TemplateCatalog",
    "TemplateLoweringResult",
    "TemplateSourceRef",
    "TensorRangeObligation",
    "TileLangLoweringProfile",
    "all_template_source_refs",
    "builtin_template_catalog",
    "compile_fuse_region",
    "compose_step_obligations",
    "enumerate_catlass_specs",
    "enumerate_dsl_specs",
    "lower_catlass_spec",
    "resolve_flash_kda_route",
    "resolve_tilelang_profile",
]
