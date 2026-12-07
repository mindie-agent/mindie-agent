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

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, TypedDict, Unpack

from mindie_agent.sim.ir.bindings import TileLangCalibrationBinding as _TileLangCalibrationLike
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.stages import Stage
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.tile_solver import AlgorithmKind, LiveBufferSpec, TileShape
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.json_wire import JsonTree

from .catlass_catalog import (
    CATLASS_SOURCE_REFS,
    CATLASS_TEMPLATE_IDS,
    DEFAULT_L1_TILES,
    DEFAULT_SIMT_BLOCK,
    DEFAULT_SWIZZLE_OFFSETS,
    FINALIZE_ROUTING_POLICY,
    CatlassProblem,
    enumerate_catlass_specs,
)
from .catlass_lower import lower_catlass_spec
from .contracts import (
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    EvgVisitorNode,
    FuseRegionSpec,
    SemanticWorkItem,
    TemplateLoweringResult,
    TemplateSourceRef,
    TensorRangeObligation,
    TileLangCubeEpilogue,
    TileLangDispatchMode,
    TileLangDmaPattern,
)
from .dsl_catalog import DSL_KERNEL_IDS, DSL_SOURCE_REFS, DslProblem, enumerate_dsl_specs
from .fuse_region import (
    TileLangCalibrationSource,
    _AliasViews,
    _RecipeContextLike,
    _RouteTiles,
    compile_fuse_region,
)

Tier = Literal["K2", "K3"]


class _OptionalRegionOptions(TypedDict, total=False):
    live_buffers: Sequence[LiveBufferSpec]
    tile_shape: TileShape
    tile_count: int
    reduction_class: AlgorithmKind
    backend: str
    live_in_obligations: Sequence[TensorRangeObligation]
    live_out_obligations: Sequence[TensorRangeObligation]
    reads_by_op: Slot[Mapping[str, Sequence[TensorRangeObligation]]]
    writes_by_op: Slot[Mapping[str, Sequence[TensorRangeObligation]]]
    semantic_work: Sequence[SemanticWorkItem]
    collective_ops: Sequence[str]
    waits: Sequence[tuple[str, str]]
    numerical_contracts: Mapping[str, tuple[str, str]]
    alias_views: _AliasViews
    edge_owners: Mapping[str, tuple[int, int]]
    route_tiles: _RouteTiles
    resource_units: Mapping[str, int]
    second_pass_stages: Mapping[str, Stage]
    l2_reservation_bytes: int
    uses_simt: bool
    tilelang_stages: Slot[int]
    tilelang_dma_pattern: TileLangDmaPattern
    tilelang_dispatch_mode: TileLangDispatchMode
    tilelang_vector_mode: str
    tilelang_cube_epilogue: TileLangCubeEpilogue
    tilelang_blockscaled: bool
    tilelang_hf32: bool
    tilelang_calibration: Slot[_TileLangCalibrationLike]
    calibration_source: Slot[TileLangCalibrationSource]
    sku: str


class _RegionOptions(_OptionalRegionOptions, total=False):
    dependencies: Mapping[str, Sequence[str]]
    op_stages: Mapping[str, Stage]
    edge_routes: Sequence[EdgeRouteBinding]
    edge_bytes: Mapping[str, int]


def all_template_source_refs() -> tuple[TemplateSourceRef, ...]:
    """Return the full pinned reference inventory, independent of hardware."""
    return tuple({ref: True for ref in (*CATLASS_SOURCE_REFS, *DSL_SOURCE_REFS)})


class TemplateCatalog:
    """Public dispatcher for K2/K3 template specs."""

    __slots__ = ()

    def ids(self, tier: Tier) -> tuple[str, ...]:
        if tier == "K2":
            return CATLASS_TEMPLATE_IDS
        if tier == "K3":
            return (*DSL_KERNEL_IDS, "fuse_region")
        raise ModelingError(f"template_tier_unknown:{tier}")

    def enumerate(
        self, tier: Tier, problem: CatlassProblem | DslProblem | Mapping[str, JsonTree],
        datapath: DatapathCapabilitySpec, *, template_id: Slot[str] = EMPTY_SLOT,
        template_ids: Slot[Iterable[str]] = EMPTY_SLOT,
        l1_tiles: Iterable[tuple[int, int, int]] = DEFAULT_L1_TILES,
        l0_tiles: Slot[Iterable[tuple[int, int, int]]] = EMPTY_SLOT,
        stage_options: Slot[Iterable[tuple[int, int, int, int, int]]] = EMPTY_SLOT,
        swizzle_offsets: Iterable[int] = DEFAULT_SWIZZLE_OFFSETS,
        evg_tree: tuple[EvgVisitorNode, ...] = (),
        simt_variants: Iterable[str] = ("MatmulGatherScatterSimt", "tla_dsl", FINALIZE_ROUTING_POLICY),
        simt_thread_blocks: Iterable[tuple[int, int, int]] = (DEFAULT_SIMT_BLOCK,),
        aic_budget: Slot[int] = EMPTY_SLOT, aiv_budget: Slot[int] = EMPTY_SLOT,
        enable_unit_flag: bool = False, enable_l1_resident: bool = False,
        all_variants: bool = False, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
        die: int = 0, variant: Slot[str] = EMPTY_SLOT,
    ) -> tuple[CatlassKernelSpec, ...] | tuple[DslKernelSpec, ...]:
        """Enumerate supported specializations before any performance ranking."""
        if tier == "K2" and isinstance(problem, CatlassProblem):
            if template_id.present and template_ids.present:
                raise ModelingError("catlass_template_filters_conflict")
            filters = (template_id.value,) if template_id.present else template_ids.value_or(CATLASS_TEMPLATE_IDS)
            return enumerate_catlass_specs(
                problem, datapath, template_ids=filters, l1_tiles=l1_tiles, l0_tiles=l0_tiles,
                stage_options=stage_options, swizzle_offsets=swizzle_offsets, evg_tree=evg_tree,
                simt_variants=simt_variants, simt_thread_blocks=simt_thread_blocks,
                aic_budget=aic_budget, aiv_budget=aiv_budget,
                enable_unit_flag=enable_unit_flag, enable_l1_resident=enable_l1_resident,
            )
        if tier == "K3" and template_id.present and template_id.value != "fuse_region":
            if isinstance(problem, CatlassProblem):
                raise ModelingError("dsl_template_problem_mismatch")
            if variant.present:
                return enumerate_dsl_specs(
                    template_id.value, problem, datapath, all_variants=all_variants,
                    aic_budget=aic_budget, aiv_budget=aiv_budget, memory_view=memory_view, die=die,
                    variant=variant,
                )
            return enumerate_dsl_specs(
                template_id.value, problem, datapath, all_variants=all_variants,
                aic_budget=aic_budget, aiv_budget=aiv_budget, memory_view=memory_view, die=die,
            )
        raise ModelingError(f"template_enumeration_requires_catalog_kernel:{tier}:{(template_id.value if template_id.present else None)}")

    compile_region = staticmethod(compile_fuse_region)

    def lower(
        self, tier: Tier, spec: CatlassKernelSpec | str, problem: CatlassProblem | Sequence[str],
        datapath: DatapathCapabilitySpec, *, region_id: str = "",
        context: Slot[_RecipeContextLike] = EMPTY_SLOT, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
        die: int = 0, live_admission: bool = False, **options: Unpack[_RegionOptions],
    ) -> TemplateLoweringResult | tuple[FuseRegionSpec, TemplateLoweringResult]:
        """Dispatch a CATLASS specialization or a fused-region declaration."""
        if tier == "K2" and isinstance(spec, CatlassKernelSpec) and isinstance(problem, CatlassProblem):
            if options:
                raise ModelingError("catlass_lowering_region_options_invalid")
            return lower_catlass_spec(
                spec, problem, datapath, region_id=region_id, context=context, memory_view=memory_view,
                die=die, live_admission=live_admission,
            )
        if tier == "K3" and isinstance(spec, str) and not isinstance(problem, CatlassProblem):
            if region_id:
                raise ModelingError("fuse_region_id_conflict")
            if not {"dependencies", "op_stages", "edge_routes", "edge_bytes"} <= options.keys():
                raise ModelingError("fuse_region_graph_options_required")
            return self.compile_region(
                spec, problem, datapath, context=context, memory_view=memory_view,
                die=die, live_admission=live_admission, **options,
            )
        raise ModelingError(f"template_tier_spec_mismatch:{tier}:{type(spec).__name__}")

    @staticmethod
    def all_template_source_refs() -> tuple[TemplateSourceRef, ...]:
        return all_template_source_refs()


_BUILTIN_TEMPLATE_CATALOG = TemplateCatalog()


def builtin_template_catalog() -> TemplateCatalog:
    return _BUILTIN_TEMPLATE_CATALOG
