# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind sealed primitive evidence for fusion templates and formula evaluation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from mindie_agent.sim.ir.bindings import (
    DispatchEnvelopeSpec,
    PrimitiveTableBinding,
    TileLangCalibrationBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Slot
from mindie_agent.sim.prediction.runtime.tile_solver import TilePipelineSpec
from mindie_agent.sim.primitives.loader import (
    CalibratedRateOverlay,
    load_manifest,
    resolve_dispatch_envelope,
    resolve_sim_rate_overlay,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.primitives.tilelang import (
    load_tilelang_calibration,
    try_load_tilelang_calibration,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_wire import wire_array, wire_mapping
from mindie_agent.sim.templates import fuse_region
from mindie_agent.sim.templates.contracts import FormulaKernelEvaluation, FormulaKernelSpec

_cache_nominal_skus: Callable[[Callable[[], frozenset[str]]], Callable[[], frozenset[str]]] = lru_cache(maxsize=1)


@_cache_nominal_skus
def _nominal_skus() -> frozenset[str]:
    """Use the sealed SKU declarations to distinguish nominal and measured silicon."""
    tables = wire_mapping(load_manifest()["tables"], "primitive_manifest_tables_invalid")
    nominal: set[str] = set()
    for key, value in tables.items():
        entry = wire_mapping(value, "primitive_manifest_entry_invalid")
        if entry.get("calibrated") is not False:
            continue
        aliases = wire_array(entry.get("compatible_skus", []), "primitive_manifest_aliases_invalid")
        for sku in (entry.get("sku", key), *aliases):
            if not isinstance(sku, str):
                raise ModelingError("primitive_manifest_sku_invalid")
            nominal.add(sku)
    return frozenset(nominal)


class _SealedTileLangCalibration:
    __slots__ = ()

    def is_nominal_sku(self, sku: str) -> bool:
        return sku in _nominal_skus()

    def load(self, arch: str) -> TileLangCalibrationBinding:
        return load_tilelang_calibration(arch).to_binding()

    def lookup(self, arch: str) -> LookupResult[TileLangCalibrationBinding]:
        result = try_load_tilelang_calibration(arch)
        return LookupResult.hit(result.value.to_binding()) if result.found else LookupResult.miss()


SEALED_TILELANG_CALIBRATION = _SealedTileLangCalibration()


@dataclass(frozen=True, slots=True)
class FormulaPrimitiveCalibration:
    table: PrimitiveTable | PrimitiveTableBinding

    @property
    def sku(self) -> str:
        return self.table.sku_id if isinstance(self.table, PrimitiveTableBinding) else self.table.sku

    def dispatch(self, datapath: DatapathCapabilitySpec) -> Slot[DispatchEnvelopeSpec]:
        if isinstance(self.table, PrimitiveTableBinding):
            return self.table.dispatch_envelope
        return resolve_dispatch_envelope(self.table, datapath)

    def rates(self, datapath: DatapathCapabilitySpec, *, sku: str) -> CalibratedRateOverlay:
        return resolve_sim_rate_overlay(self.table, datapath, sku=sku)


def evaluate_formula_kernel(
    spec: FormulaKernelSpec,
    hardware: Case | Hardware | Device | DatapathCapabilitySpec,
    *,
    primitive_table: Slot[PrimitiveTable | PrimitiveTableBinding] = EMPTY_SLOT,
    active_aic: int | None = None,
    active_aiv: int | None = None,
    replica: int = 0,
) -> FormulaKernelEvaluation:
    return fuse_region.evaluate_formula_kernel(
        spec, hardware, calibration_source=SEALED_TILELANG_CALIBRATION,
        formula_calibration=Slot.of(FormulaPrimitiveCalibration(primitive_table.value)) if primitive_table.present else EMPTY_SLOT,
        active_aic=active_aic, active_aiv=active_aiv, replica=replica,
    )


simulate_formula_kernel = evaluate_formula_kernel


def solve_formula_sram(
    spec: FormulaKernelSpec,
    datapath: DatapathCapabilitySpec,
    *,
    cube_budget: Slot[int] = EMPTY_SLOT,
    vec_budget: Slot[int] = EMPTY_SLOT,
    sku: str = "",
) -> tuple[Slot[TilePipelineSpec], str, str, int, int, int, int, int, int, int, bool]:
    return fuse_region.solve_formula_sram(
        spec, datapath, calibration_source=SEALED_TILELANG_CALIBRATION,
        cube_budget=cube_budget, vec_budget=vec_budget, sku=sku,
    )


def resolve_tilelang_dual_tier_bounds(
    *,
    datapath: DatapathCapabilitySpec,
    before_ms: float,
    l_star_ms: float,
    tiled_ms: float,
    ub_live_bytes: int,
    has_cube: bool,
    has_aiv: bool,
    cube_dtype: str = "",
    vector_ops: float = 0.0,
    is_vector_or_norm_region: bool = True,
    sku: str = "",
) -> tuple[Slot[float], Slot[float], Slot[str]]:
    return fuse_region.resolve_tilelang_dual_tier_bounds(
        datapath=datapath, calibration_source=SEALED_TILELANG_CALIBRATION,
        before_ms=before_ms, l_star_ms=l_star_ms, tiled_ms=tiled_ms, ub_live_bytes=ub_live_bytes,
        has_cube=has_cube, has_aiv=has_aiv, cube_dtype=cube_dtype, vector_ops=vector_ops,
        is_vector_or_norm_region=is_vector_or_norm_region, sku=sku,
    )
