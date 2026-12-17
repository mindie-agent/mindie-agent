# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-die physical lower bounds and calibrated projections for unbound kernels."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.bindings import PrimitiveTableBinding
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError

from .formula_math import FormulaKernelSpec as FormulaKernelSpec
from .formula_math import FormulaTensorSpec as FormulaTensorSpec
from .formula_math import formula_precision
from .formula_supply import (
    FormulaHardware,
    FormulaServicePipe,
    FormulaSupply,
    resolve_formula_supply,
    service_us,
)

FormulaPipe: TypeAlias = Literal["cube", "vector", "hbm", "fixpipe", "mte2", "mte3", "link", "l2"]
FormulaCubeMode: TypeAlias = ComputePrecision | Literal[""]


@dataclass(frozen=True, slots=True)
class FormulaKernelEvaluation:
    """The resource cut excludes launches, synchronization, skew, wave tails and cold startup."""

    name: str
    abi_signature_id: str
    composed_equations: tuple[str, ...]
    sku: str
    read_bytes: int
    write_bytes: int
    cube_us: float
    vector_us: float
    hbm_us: float
    dominant_pipe: FormulaPipe
    resource_limit_us: float
    calibration_sha256: str
    binding_state: Literal["unbound_formula_projection"] = "unbound_formula_projection"
    has_unbound_formula_ops: Literal[True] = True
    hbm_read_us: float = 0.0
    hbm_write_us: float = 0.0
    fixpipe_us: float = 0.0
    mte2_us: float = 0.0
    mte3_us: float = 0.0
    l2_us: float = 0.0
    link_us: float = 0.0
    launch_floor_us: float = 0.0
    projected_us: float = 0.0
    projected_hbm_us: float = 0.0
    projected_fixpipe_us: float = 0.0
    barrier_us: float = 0.0
    aic_wave_ratio: float = 1.0
    aiv_wave_ratio: float = 1.0
    load_skew_ratio: float = 1.0
    cube_flops: float = 0.0
    vector_ops_fp32: float = 0.0
    cube_precision: FormulaCubeMode = ""
    cube_peak_flops_per_s: float = 0.0
    directional_hbm_peak_bytes_per_s: float = 0.0
    spill_bytes: int = 0
    diagnostics: tuple[str, ...] = ()
    projection_calibration_sha256: str = ""

    @property
    def l_star_us(self) -> float:
        return self.resource_limit_us

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "abi_signature_id": self.abi_signature_id, "sku": self.sku,
            "composed_equations": list(self.composed_equations), "binding_state": self.binding_state,
            "has_unbound_formula_ops": self.has_unbound_formula_ops, "dominant_pipe": self.dominant_pipe,
            "read_bytes": self.read_bytes, "write_bytes": self.write_bytes, "cube_us": self.cube_us,
            "vector_us": self.vector_us, "hbm_us": self.hbm_us, "resource_limit_us": self.resource_limit_us,
            "calibration_sha256": self.calibration_sha256, "l_star_us": self.l_star_us,
            "hbm_read_us": self.hbm_read_us, "hbm_write_us": self.hbm_write_us,
            "fixpipe_us": self.fixpipe_us, "mte2_us": self.mte2_us, "mte3_us": self.mte3_us,
            "l2_us": self.l2_us, "link_us": self.link_us, "launch_floor_us": self.launch_floor_us,
            "projected_us": self.projected_us, "projected_hbm_us": self.projected_hbm_us,
            "projected_fixpipe_us": self.projected_fixpipe_us, "barrier_us": self.barrier_us,
            "aic_wave_ratio": self.aic_wave_ratio, "aiv_wave_ratio": self.aiv_wave_ratio,
            "load_skew_ratio": self.load_skew_ratio, "cube_flops": self.cube_flops,
            "vector_ops_fp32": self.vector_ops_fp32, "cube_precision": self.cube_precision,
            "cube_peak_flops_per_s": self.cube_peak_flops_per_s,
            "directional_hbm_peak_bytes_per_s": self.directional_hbm_peak_bytes_per_s,
            "spill_bytes": self.spill_bytes, "diagnostics": list(self.diagnostics),
            "projection_calibration_sha256": self.projection_calibration_sha256,
        }


def _active(active: int | None, total: int, kind: Literal["aic", "aiv"]) -> int:
    if total <= 0 or (active is not None and (type(active) is not int or not 0 < active <= total)):
        raise ModelingError(f"formula_invalid_core_count:{kind}:{active}:{total}")
    return total if active is None else active


def _wave_ratio(tiles: int, cores: int) -> float:
    return ((tiles + cores - 1) // cores) * cores / tiles if tiles else 1.0


def _spill(spec: FormulaKernelSpec, supply: FormulaSupply, aic: int, aiv: int) -> tuple[int, tuple[str, ...]]:
    # An explicit budget can constrain the participating owners below the die maximum.
    available = sum(size * (aiv if name == "ub" else aic)
                    for name, size in supply.datapath.buffers if name in ("ub", "l1"))
    capacity = min(available, spec.die_sram_capacity_bytes.value_or(available))
    if spec.sram_bytes_required > capacity:
        if not spec.spill_on_sram_overflow or not spec.intermediates:
            raise ModelingError(f"formula_sram_overflow:{spec.sram_bytes_required}>{capacity}")
        spilled = sum(t.accessed_bytes for t in spec.intermediates)
        names = ", ".join(t.name for t in spec.intermediates)
        return spilled, (
            f"SRAM overflow ({spec.sram_bytes_required} > {capacity} bytes). "
            f"Spilled {names}, adding {spilled} bytes each to HBM reads and writes.",
        )
    return sum(t.accessed_bytes for t in spec.intermediates if t.hbm_resident), ()


@dataclass(frozen=True, slots=True)
class _Service:
    floor: float
    projected: float


def _cube(spec: FormulaKernelSpec, supply: FormulaSupply, share: float) -> tuple[_Service, FormulaCubeMode, float]:
    calibrated = dict(supply.overlay.value.compute_peaks) if supply.overlay.present else {}
    # Serialize all issued modes on the shared Cube. Pick the precision with
    # the largest total demand even if its stages were split in the declaration.
    work: defaultdict[ComputePrecision, float] = defaultdict(float)
    for mode, amount in spec.matrix_flops:
        if amount:
            work[formula_precision(mode)] += amount
    floors: list[float] = []
    projected: list[float] = []
    dominant: FormulaCubeMode = ""
    largest = peak = 0.0
    for fmt, amount in work.items():
        rate = supply.datapath.cube_peak(fmt) * share
        replay = calibrated[fmt] * share if fmt in calibrated else rate
        demand = service_us(amount, rate, fmt)
        floors.append(demand)
        projected.append(service_us(amount, replay, fmt))
        if demand > largest:
            dominant, largest, peak = fmt, demand, rate
    return _Service(fsum(floors), fsum(projected)), dominant, peak


def evaluate_formula_kernel(
    spec: FormulaKernelSpec, hardware: FormulaHardware, *,
    primitive_table: Slot[PrimitiveTable | PrimitiveTableBinding] = EMPTY_SLOT,
    active_aic: int | None = None, active_aiv: int | None = None,
) -> FormulaKernelEvaluation:
    """Sum serialized work on each resource and bound perfect overlap by the busiest pipe."""
    supply = resolve_formula_supply(hardware, primitive_table)
    dp = supply.datapath
    aic, aiv = _active(active_aic, dp.aic_count, "aic"), _active(active_aiv, dp.aiv_count, "aiv")
    cube_share, vector_share = aic / dp.aic_count, aiv / dp.aiv_count
    spill, notes = _spill(spec, supply, aic, aiv)
    read = sum(t.accessed_bytes for t in (*spec.inputs, *spec.weights) if t.hbm_resident) + spill
    write = sum(t.accessed_bytes for t in spec.outputs if t.hbm_resident) + spill
    read_us, write_us, hbm = supply.floor_bus.times(read, write)
    cube, precision, peak = _cube(spec, supply, cube_share)

    def price(amount: float, name: FormulaServicePipe, share: float = 1.0) -> _Service:
        if not amount:
            return _Service(0.0, 0.0)
        physical, calibrated = (supply.link_rates(spec.link_tier) if name == "link"
                                else supply.pipe_rates(name))
        return _Service(service_us(amount, physical * share, name), service_us(amount, calibrated * share, name))

    vector = price(spec.vector_ops_fp32, "vector", vector_share)
    fixpipe = price(spec.fixpipe_bytes, "fixpipe", cube_share)
    mte2 = (price(spec.mte2_bytes, "mte2_aic", cube_share) if cube.floor
            else price(spec.mte2_bytes, "mte2_aiv", vector_share))
    mte3 = price(spec.mte3_bytes, "mte3", vector_share)
    l2 = price(spec.l2_bytes, "l2")
    link = price(spec.link_bytes, "link")
    # FIX wins an exact tie with its Cube producer. This preserves the
    # writeback constraint on shallow contractions with a wide result plane.
    floors: tuple[tuple[FormulaPipe, float], ...] = (
        ("fixpipe", fixpipe.floor), ("cube", cube.floor), ("vector", vector.floor), ("hbm", hbm),
        ("mte2", mte2.floor), ("mte3", mte3.floor), ("l2", l2.floor), ("link", link.floor),
    )
    limit = max(value for _, value in floors)
    pipe = next(name for name, value in floors if value == limit)
    if not isfinite(limit) or limit <= 0:
        raise ModelingError(f"formula_work_required:{spec.name}")

    aic_wave = _wave_ratio(spec.num_aic_tiles, aic)
    aiv_wave = _wave_ratio(spec.num_aiv_tiles, aiv)
    # Only a concrete AIC geometry warrants the per-reader cold-MTE2 cap.
    readers = min(aic, spec.num_aic_tiles) if cube.floor else 0
    projected_hbm = supply.projected_hbm_us(read, write, readers)
    scheduled = max(
        max(cube.projected, fixpipe.projected) * aic_wave,
        max(vector.projected, mte3.projected) * aiv_wave,
        mte2.projected * (aic_wave if cube.floor else aiv_wave),
        l2.projected, link.projected, projected_hbm,
    )
    barriers = supply.barriers_us(spec.cross_core_barriers)
    projected = max(limit, supply.launch_us, scheduled * spec.load_skew_ratio) + barriers
    if not isfinite(projected):
        raise ModelingError(f"formula_invalid_projection:{spec.name}")
    return FormulaKernelEvaluation(
        name=spec.name, abi_signature_id=spec.resolved_abi_signature(), composed_equations=spec.equations,
        sku=dp.sku, read_bytes=read, write_bytes=write, cube_us=cube.floor, vector_us=vector.floor,
        hbm_us=hbm, dominant_pipe=pipe, resource_limit_us=limit,
        calibration_sha256="" if supply.pinned else supply.calibration,
        hbm_read_us=read_us, hbm_write_us=write_us, fixpipe_us=fixpipe.floor,
        mte2_us=mte2.floor, mte3_us=mte3.floor, l2_us=l2.floor, link_us=link.floor,
        launch_floor_us=supply.launch_us, projected_us=projected, projected_hbm_us=projected_hbm,
        projected_fixpipe_us=fixpipe.projected * aic_wave, barrier_us=barriers,
        aic_wave_ratio=aic_wave, aiv_wave_ratio=aiv_wave, load_skew_ratio=spec.load_skew_ratio,
        cube_flops=fsum(amount for _, amount in spec.matrix_flops), vector_ops_fp32=spec.vector_ops_fp32,
        cube_precision=precision, cube_peak_flops_per_s=peak,
        directional_hbm_peak_bytes_per_s=(read + write) * 1e6 / hbm if hbm else 0.0,
        spill_bytes=spill, diagnostics=notes, projection_calibration_sha256=supply.calibration,
    )
