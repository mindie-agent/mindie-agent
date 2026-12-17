# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Measured roofline coordinates and a deterministic acceptance gate for a single die."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, ulp
from typing import Literal, TypeAlias

from mindie_agent.contracts.ir.types import RooflineVerdict as RooflineVerdict
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_object, slot_wire_value
from mindie_agent.sim.schema.roofline import ROOFLINE_TIERS, STRICT_TIER
from mindie_agent.sim.schema.roofline import RooflineRegime as RooflineRegime
from mindie_agent.sim.schema.roofline import RooflineTier as RooflineTier
from mindie_agent.sim.spec.overrides import UNSET, UnsetType

from .formula import FormulaCubeMode, FormulaKernelEvaluation, FormulaPipe

_Observed: TypeAlias = Literal["mfu", "mbu", "dominant_pipe_util", "vs_projected_ratio"]

_LAUNCH_CUT_US = 15.0
_PHYSICS_TOLERANCE = 1.02
_LAUNCH_BAR = 1.5
_LAUNCH_WARNING = 2.0
_STRICT_COMPUTE = 0.90
_STANDARD_COMPUTE = 0.85
_COMPUTE_MARGIN = 0.05
_STRICT_MEMORY = 0.55
_STANDARD_MEMORY = 0.50
_MEMORY_MARGIN = 0.07
_STRICT_PIPE = 0.70
_STANDARD_PIPE = 0.60
_FLOPS_PER_US_PER_TFLOPS = 1_000_000
_BYTES_PER_US_PER_GBPS = 1_000


@dataclass(frozen=True, slots=True)
class RooflineScorecard:
    """Rates are decimal, efficiencies are fractions and absent observations serialize as null."""

    name: str
    sku: str
    abi_signature_id: str
    calibration_sha256: str
    projection_calibration_sha256: str
    dominant_pipe: FormulaPipe
    cube_floor_us: float
    hbm_floor_us: float
    hbm_read_us: float
    hbm_write_us: float
    fixpipe_floor_us: float
    vector_floor_us: float
    mte2_floor_us: float
    mte3_floor_us: float
    l2_floor_us: float
    link_floor_us: float
    launch_floor_us: float
    l_star_us: float
    projected_us: float
    projected_hbm_us: float
    projected_fixpipe_us: float
    barrier_us: float
    aic_wave_ratio: float
    aiv_wave_ratio: float
    load_skew_ratio: float
    total_flops: float
    cube_flops: float
    cube_precision: FormulaCubeMode
    cube_peak_flops_per_s: float
    directional_hbm_peak_bytes_per_s: float
    read_bytes: int
    write_bytes: int
    spill_bytes: int
    compulsory_hbm_bytes: int
    arithmetic_intensity_flops_per_byte: float
    ridge_point_flops_per_byte: float
    regime: RooflineRegime
    theoretical_max_mfu: float
    tier: RooflineTier
    target_bar: float
    observed_metric_name: _Observed
    observed_metric_value: float | UnsetType
    verdict: RooflineVerdict
    diagnosis: str
    diagnostics: tuple[str, ...]
    measured_us: Slot[float] = EMPTY_SLOT
    achieved_tflops: Slot[float] = EMPTY_SLOT
    mfu: Slot[float] = EMPTY_SLOT
    achieved_hbm_gbps: Slot[float] = EMPTY_SLOT
    mbu: Slot[float] = EMPTY_SLOT
    dominant_pipe_util: Slot[float] = EMPTY_SLOT
    headroom_x: Slot[float] = EMPTY_SLOT
    vs_projected_ratio: Slot[float] = EMPTY_SLOT
    physics_consistent: Slot[bool] = EMPTY_SLOT

    def to_dict(self) -> dict[str, PlainJsonValue]:
        """Return a strict, flat JSON document suitable for stdlib json.dumps."""
        return plain_json_object({
            "schema": "mindie-sim.formula-score/1",
            "name": self.name, "sku": self.sku, "abi_signature_id": self.abi_signature_id,
            "calibration_sha256": self.calibration_sha256,
            "projection_calibration_sha256": self.projection_calibration_sha256,
            "dominant_pipe": self.dominant_pipe, "cube_floor_us": self.cube_floor_us,
            "hbm_floor_us": self.hbm_floor_us, "hbm_read_us": self.hbm_read_us,
            "hbm_write_us": self.hbm_write_us, "fixpipe_floor_us": self.fixpipe_floor_us,
            "vector_floor_us": self.vector_floor_us, "mte2_floor_us": self.mte2_floor_us,
            "mte3_floor_us": self.mte3_floor_us, "l2_floor_us": self.l2_floor_us,
            "link_floor_us": self.link_floor_us, "launch_floor_us": self.launch_floor_us,
            "l_star_us": self.l_star_us, "projected_us": self.projected_us,
            "projected_hbm_us": self.projected_hbm_us, "projected_fixpipe_us": self.projected_fixpipe_us,
            "barrier_us": self.barrier_us, "aic_wave_ratio": self.aic_wave_ratio,
            "aiv_wave_ratio": self.aiv_wave_ratio, "load_skew_ratio": self.load_skew_ratio,
            "total_flops": self.total_flops, "cube_flops": self.cube_flops,
            "cube_precision": self.cube_precision, "cube_peak_flops_per_s": self.cube_peak_flops_per_s,
            "directional_hbm_peak_bytes_per_s": self.directional_hbm_peak_bytes_per_s,
            "compulsory_hbm_bytes": self.compulsory_hbm_bytes, "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes, "spill_bytes": self.spill_bytes,
            "arithmetic_intensity_flops_per_byte": self.arithmetic_intensity_flops_per_byte,
            "ridge_point_flops_per_byte": self.ridge_point_flops_per_byte, "regime": self.regime,
            "measured_us": slot_wire_value(self.measured_us),
            "achieved_tflops": slot_wire_value(self.achieved_tflops),
            "mfu": slot_wire_value(self.mfu), "theoretical_max_mfu": self.theoretical_max_mfu,
            "achieved_hbm_gbps": slot_wire_value(self.achieved_hbm_gbps), "mbu": slot_wire_value(self.mbu),
            "dominant_pipe_util": slot_wire_value(self.dominant_pipe_util),
            "headroom_x": slot_wire_value(self.headroom_x),
            "vs_projected_ratio": slot_wire_value(self.vs_projected_ratio),
            "physics_consistent": slot_wire_value(self.physics_consistent),
            "tier": self.tier, "verdict": self.verdict.value, "target_bar": self.target_bar,
            "observed_metric_name": self.observed_metric_name,
            "observed_metric_value": (JsonNull.NULL if isinstance(self.observed_metric_value, UnsetType)
                                      else self.observed_metric_value),
            "diagnosis": self.diagnosis, "diagnostics": list(self.diagnostics),
        })


def _at_least(value: float, threshold: float) -> bool:
    # A measured ratio and a threshold difference can each round by one ulp.
    return value >= threshold or threshold - value <= ulp(threshold) + ulp(value)


@dataclass(frozen=True, slots=True)
class _Bar:
    regime: RooflineRegime
    metric: _Observed
    target: float
    margin: float = 0.0

    def grade(self, value: float, consistent: bool) -> RooflineVerdict:
        if not consistent:
            return RooflineVerdict.FAIL_PHYSICS_INVERSION
        if self.metric == "vs_projected_ratio":
            if _at_least(self.target, value):
                return RooflineVerdict.PASS
            return RooflineVerdict.WARN_HEADROOM if _at_least(_LAUNCH_WARNING, value) else RooflineVerdict.FAIL_BELOW_BAR
        if _at_least(value, self.target):
            return RooflineVerdict.PASS
        return RooflineVerdict.WARN_HEADROOM if _at_least(value, self.target - self.margin) else RooflineVerdict.FAIL_BELOW_BAR


def _bar(result: FormulaKernelEvaluation, tier: RooflineTier) -> _Bar:
    if tier not in ROOFLINE_TIERS:
        raise ModelingError(f"formula_invalid_tier:{tier}")
    strict = tier == STRICT_TIER
    if result.l_star_us < _LAUNCH_CUT_US:
        return _Bar("launch_bound", "vs_projected_ratio", _LAUNCH_BAR)
    if result.dominant_pipe == "cube":
        return _Bar("compute_bound", "mfu", _STRICT_COMPUTE if strict else _STANDARD_COMPUTE, _COMPUTE_MARGIN)
    if result.dominant_pipe == "hbm":
        return _Bar("hbm_bound", "mbu", _STRICT_MEMORY if strict else _STANDARD_MEMORY, _MEMORY_MARGIN)
    # Explicit on-chip copy work has no compulsory DRAM denominator.
    regime: RooflineRegime = "hbm_bound"
    if result.dominant_pipe == "fixpipe":
        regime = "fixpipe_bound"
    elif result.dominant_pipe == "vector":
        regime = "vector_bound"
    elif result.dominant_pipe == "link":
        regime = "link_bound"
    return _Bar(regime, "dominant_pipe_util", _STRICT_PIPE if strict else _STANDARD_PIPE)


def score_measured_kernel(
    result: FormulaKernelEvaluation, measured_us: float | UnsetType = UNSET, *,
    tier: RooflineTier = STRICT_TIER,
) -> RooflineScorecard:
    """Score against the physical cut first. Only tiny kernels are gated on projected time."""
    if not (isfinite(result.projected_us) and result.projected_us >= result.l_star_us > 0):
        raise ModelingError("formula_invalid_evaluation")
    bar = _bar(result, tier)
    traffic = result.read_bytes + result.write_bytes
    total = result.cube_flops + result.vector_ops_fp32
    peak, bandwidth = result.cube_peak_flops_per_s, result.directional_hbm_peak_bytes_per_s
    intensity = total / traffic if traffic else 0.0
    ridge = peak / bandwidth if bandwidth else 0.0
    ceiling = min(1.0, intensity / ridge) if ridge else float(bool(peak))
    measured: Slot[float] = EMPTY_SLOT
    observed: float | UnsetType = UNSET
    verdict: RooflineVerdict = RooflineVerdict.UNMEASURED
    diagnosis = f"{bar.regime} on {result.dominant_pipe}. Supply a measured duration to evaluate {bar.metric}."
    if not isinstance(measured_us, UnsetType):
        if type(measured_us) not in (int, float) or not isfinite(measured_us) or measured_us <= 0:
            raise ModelingError("formula_positive_measured_us_required")
        measured = Slot.of(float(measured_us))
    # Count useful Cube FLOPs for MFU. Vector-only operations still contribute
    # to the arithmetic ledger and achieved throughput, never to Cube utilization.
    mfu = measured.map(lambda t: result.cube_flops * 1e6 / (t * peak) if peak else 0.0)
    mbu = measured.map(lambda t: result.hbm_us / t)
    utilization = measured.map(lambda t: result.l_star_us / t)
    ratio = measured.map(lambda t: t / result.projected_us)
    headroom = measured.map(lambda t: t / result.l_star_us)
    consistent = measured.map(lambda t: result.l_star_us <= t * _PHYSICS_TOLERANCE)
    if measured.present:
        if bar.metric == "mfu":
            observed = mfu.value
        elif bar.metric == "mbu":
            observed = mbu.value
        elif bar.metric == "vs_projected_ratio":
            observed = ratio.value
        else:
            observed = utilization.value
        verdict = bar.grade(observed, consistent.value)
        if not consistent.value:
            diagnosis = (f"Physics inversion on {result.dominant_pipe}. L* {result.l_star_us:.3f} us exceeds "
                         f"102% of {measured.value:.3f} us. Check the workload, cache residency and clock.")
        else:
            comparison = "<=" if bar.metric == "vs_projected_ratio" else ">="
            diagnosis = (f"{bar.regime} on {result.dominant_pipe}. {bar.metric} {observed:.4f}, "
                         f"target {comparison} {bar.target:.2f}. Physical headroom {headroom.value:.2f}x.")
    return RooflineScorecard(
        name=result.name, sku=result.sku, abi_signature_id=result.abi_signature_id,
        calibration_sha256=result.calibration_sha256,
        projection_calibration_sha256=result.projection_calibration_sha256,
        dominant_pipe=result.dominant_pipe, cube_floor_us=result.cube_us, vector_floor_us=result.vector_us,
        hbm_floor_us=result.hbm_us, hbm_read_us=result.hbm_read_us, hbm_write_us=result.hbm_write_us,
        fixpipe_floor_us=result.fixpipe_us, mte2_floor_us=result.mte2_us, mte3_floor_us=result.mte3_us,
        l2_floor_us=result.l2_us, link_floor_us=result.link_us, launch_floor_us=result.launch_floor_us,
        l_star_us=result.l_star_us, projected_us=result.projected_us, projected_hbm_us=result.projected_hbm_us,
        projected_fixpipe_us=result.projected_fixpipe_us, barrier_us=result.barrier_us,
        aic_wave_ratio=result.aic_wave_ratio, aiv_wave_ratio=result.aiv_wave_ratio, load_skew_ratio=result.load_skew_ratio,
        total_flops=total, cube_flops=result.cube_flops, cube_precision=result.cube_precision,
        cube_peak_flops_per_s=peak, directional_hbm_peak_bytes_per_s=bandwidth,
        read_bytes=result.read_bytes, write_bytes=result.write_bytes, spill_bytes=result.spill_bytes,
        compulsory_hbm_bytes=traffic, arithmetic_intensity_flops_per_byte=intensity,
        ridge_point_flops_per_byte=ridge, regime=bar.regime, theoretical_max_mfu=ceiling,
        tier=tier, target_bar=bar.target, observed_metric_name=bar.metric, observed_metric_value=observed,
        verdict=verdict, diagnosis=diagnosis, diagnostics=result.diagnostics, measured_us=measured,
        achieved_tflops=measured.map(lambda t: total / t / _FLOPS_PER_US_PER_TFLOPS),
        achieved_hbm_gbps=measured.map(lambda t: traffic / t / _BYTES_PER_US_PER_GBPS),
        mfu=mfu, mbu=mbu, dominant_pipe_util=utilization, headroom_x=headroom,
        vs_projected_ratio=ratio, physics_consistent=consistent,
    )
