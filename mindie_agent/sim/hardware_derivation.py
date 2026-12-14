# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware SKU derivation and utilization efficiency curve interpolation.

[Role] Define monotone efficiency curves and derive scaled/what-if hardware
  SKU profiles from calibrated baseline Ascend dies.
[Invariants] Derived hardware preserves physical unit consistency and non-negative rates.
[Timeouts & Locks] Pure arithmetic derivation; no I/O or locks.
[Side-Effect Policy] Pure computation."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeAlias, overload, runtime_checkable

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.ir.bindings import PrimitiveBandKey, PrimitiveTableBinding
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import (
    AIC_RATE_KEYS,
    AIV_RATE_KEYS,
    DRAM_BOUND_MODES,
    _scale_buffer_units,
    _scale_owner_units,
    _scale_rates,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_wire import (
    JsonObject,
    JsonTree,
    JsonValue,
    wire_integer,
    wire_mapping,
    wire_number,
)

AXIS_AIC_COUNT = "aic_count"
AXIS_HBM_PEAK = "hbm_peak_bytes_per_s"
AXES = frozenset({AXIS_AIC_COUNT, AXIS_HBM_PEAK})
EXTRAPOLATION_CLAMP = "clamp"
EXTRAPOLATIONS = frozenset({EXTRAPOLATION_CLAMP})


@dataclass(frozen=True)
class _EfficiencyCurveFields:
    axis: str
    knots: tuple[tuple[float, float], ...]
    extrapolation: str = EXTRAPOLATION_CLAMP
    provenance: str = ""


@dataclass(frozen=True)
class EfficiencyCurve(_EfficiencyCurveFields):
    """One declared efficiency response ``y(x)`` with linear interpolation."""

    def __post_init__(self) -> None:
        axis = str(self.axis).strip().lower()
        if axis not in AXES:
            raise ModelingError(f"efficiency_curve_axis_unsupported:{self.axis}")
        extrapolation = str(self.extrapolation).strip().lower()
        if extrapolation not in EXTRAPOLATIONS:
            raise ModelingError(
                f"efficiency_curve_extrapolation_unsupported:{self.extrapolation}")
        knots = tuple((float(x), float(y)) for x, y in self.knots)
        if not knots:
            raise ModelingError("efficiency_curve_requires_knots")
        previous: float | None = None
        for x, y in knots:
            if not math.isfinite(x) or x < 0.0:
                raise ModelingError(f"efficiency_curve_knot_x_invalid:{x}")
            if not math.isfinite(y) or y <= 0.0 or y > 1.0:
                raise ModelingError(f"efficiency_curve_knot_y_invalid:{y}")
            if previous is not None and x <= previous:
                raise ModelingError("efficiency_curve_knots_not_increasing")
            previous = x
        _EfficiencyCurveFields.__init__(self, axis, knots, extrapolation, self.provenance)

    def resolve(self, x: float) -> float:
        """Linear interpolation with explicitly declared clamp extrapolation."""
        value = float(x)
        if not math.isfinite(value) or value < 0.0:
            raise ModelingError(f"efficiency_curve_x_invalid:{x}")
        knots = self.knots
        if value <= knots[0][0]:
            if self.extrapolation == EXTRAPOLATION_CLAMP:
                return knots[0][1]
            raise ModelingError(f"efficiency_curve_below_range:{value}")
        if value >= knots[-1][0]:
            if self.extrapolation == EXTRAPOLATION_CLAMP:
                return knots[-1][1]
            raise ModelingError(f"efficiency_curve_above_range:{value}")
        for index in range(1, len(knots)):
            left_x, left_y = knots[index - 1]
            right_x, right_y = knots[index]
            if value <= right_x:
                span = right_x - left_x
                if span <= 0.0:
                    return right_y
                return left_y + (right_y - left_y) * (value - left_x) / span
        return knots[-1][1]

    def to_dict(self) -> JsonObject:
        return {
            "axis": self.axis,
            "knots": [list(knot) for knot in self.knots],
            "extrapolation": self.extrapolation,
            **({"provenance": self.provenance} if self.provenance else {}),
        }


_CurveField: TypeAlias = JsonTree | Iterable[Iterable[float | str]]
_EfficiencyInput: TypeAlias = EfficiencyCurve | Mapping[str, _CurveField] | JsonTree


def coerce_curve(value: _EfficiencyInput, *, axis_hint: str = "") -> EfficiencyCurve | None:
    """Accept an ``EfficiencyCurve``, a mapping declaration, or ``None``."""
    if value is None:
        return None
    if isinstance(value, EfficiencyCurve):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # A scalar efficiency is a constant curve, not a fitted trend.
        return EfficiencyCurve(axis_hint or AXIS_AIC_COUNT,
                               ((0.0, float(value)),))
    if isinstance(value, dict):
        axis = value.get("axis", axis_hint)
        knots: _CurveField = value.get("knots", ())
        if not isinstance(knots, Iterable):
            raise TypeError(f"efficiency_curve_knots_invalid:{knots!r}")
        return EfficiencyCurve(
            axis=str(axis), knots=tuple(_curve_knot(item) for item in knots),
            extrapolation=str(value.get("extrapolation", EXTRAPOLATION_CLAMP)),
            provenance=str(value.get("provenance", "")),
        )
    raise ModelingError(f"efficiency_curve_invalid:{value!r}")


def _curve_knot(item: _CurveField | Iterable[float | str]) -> tuple[float, float]:
    if not isinstance(item, Iterable):
        raise TypeError(f"efficiency_curve_knot_invalid:{item!r}")
    x, y = item
    return _curve_coordinate(x), _curve_coordinate(y)


def _curve_coordinate(value: JsonTree | Iterable[float | str]) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"efficiency_curve_coordinate_invalid:{value!r}")


def apply_mte2_ceiling(
    supplies: dict[str, float], ceiling: float | None,
) -> dict[str, float]:
    """Scale split MTE2 supplies under one shared coupling ceiling."""
    result = dict(supplies)
    if ceiling is None:
        return result
    cap = float(ceiling)
    if not math.isfinite(cap) or cap <= 0.0:
        raise ModelingError(f"mte2_ceiling_invalid:{ceiling}")
    keys = [name for name in ("mte2_aic", "mte2_aiv") if name in result]
    if not keys:
        if "mte2" in result:
            result["mte2"] = min(result["mte2"], cap)
        return result
    total = sum(max(0.0, float(result[name])) for name in keys)
    if total > cap:
        factor = cap / total
        for name in keys:
            result[name] = float(result[name]) * factor
    if "mte2" in result:
        result["mte2"] = min(float(result["mte2"]), cap)
    return result


DEFAULT_DEVICE_COUNT = 1
TOLERANCE: float = 1e-9
HBM_CACHELINE_SERVICE = "gm_hbm_cacheline_128b"
HBM_CACHELINE_BYTES = 128
A5_FAMILY = "A5"
MXFP4_ALIAS = "mxfp4"
FP8_E4M3 = "fp8_e4m3"
FP8_GENERIC = "fp8"
DEFAULT_SKU = "derived-sku"
HARDWARE_KEYS = (
    "aic_count", "aiv_count", "memory_bytes", "hbm_peak_bytes_per_s",
    "hbm_efficiency", "mte2_ceiling_bytes_per_s", "mte2_efficiency",
)


def _load_base(base: Hardware | Mapping[str, JsonValue] | str) -> Hardware:
    if isinstance(base, Hardware):
        return base
    if isinstance(base, Mapping):
        return parse_hardware(dict(base))
    if isinstance(base, str) and base:
        return parse_hardware({"backend": "ascend", "sku": base,
                               "num_devices": DEFAULT_DEVICE_COUNT})
    raise ModelingError(f"hardware_derivation_base_invalid:{base!r}")


def _finite_positive(value: _EfficiencyInput, reason: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ModelingError(reason)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError(reason) from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ModelingError(reason)
    return result


def _positive_count(value: _EfficiencyInput, reason: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ModelingError(reason)
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError(reason) from exc
    if result < 1 or float(value) != float(result):
        raise ModelingError(reason)
    return result


def _exact_scaled(value: int, factor: float, reason: str) -> int:
    scaled = float(value) * float(factor)
    nearest = int(round(scaled))
    if abs(scaled - nearest) > TOLERANCE * max(1.0, abs(scaled)):
        raise ModelingError(reason)
    if nearest < 1:
        raise ModelingError(reason)
    return nearest


def _resolve_efficiency(
    value: _EfficiencyInput, *, axis_hint: str, aic_count: int, hbm_peak: float,
) -> tuple[float, dict[str, str]]:
    if value is None:
        return 1.0, {}
    curve = coerce_curve(value, axis_hint=axis_hint)
    assert curve is not None
    if curve.axis == AXIS_AIC_COUNT:
        x = float(aic_count)
    elif curve.axis == AXIS_HBM_PEAK:
        x = float(hbm_peak)
    else:  # pragma: no cover - guarded by EfficiencyCurve
        raise ModelingError(f"efficiency_curve_axis_unsupported:{curve.axis}")
    resolved = curve.resolve(x)
    provenance = {
        "derivation.efficiency_axis": curve.axis,
        "derivation.efficiency_x": repr(x),
        "derivation.efficiency_y": repr(resolved),
        "derivation.efficiency_knots": repr([list(knot) for knot in curve.knots]),
    }
    if curve.provenance:
        provenance["derivation.efficiency_provenance"] = curve.provenance
    return resolved, provenance


def _base_die_hbm_peak(
    device: JsonObject, base_assumptions: Mapping[str, str],
    *, device_index: int | None = None,
) -> float:
    current_hbm = wire_number(_device_section(device, "rates").get("hbm", 1.0), "hbm")
    candidates: list[tuple[str, str]] = []
    if device_index is not None:
        candidates.append((
            f"derivation.die.{device_index}.hbm_peak_bytes_per_s",
            f"derivation.die.{device_index}.hbm_rate_bytes_per_s",
        ))
    candidates.append(("derivation.hbm_peak_bytes_per_s", "derivation.hbm_rate_bytes_per_s"))
    for peak_key, rate_key in candidates:
        raw_peak = base_assumptions.get(peak_key)
        raw_rate = base_assumptions.get(rate_key)
        if raw_peak is None or raw_rate is None:
            continue
        try:
            peak_val = float(raw_peak)
            rate_val = float(raw_rate)
        except ValueError:
            continue
        if (math.isfinite(peak_val) and peak_val > 0.0
                and math.isclose(current_hbm, rate_val)):
            return peak_val
    return current_hbm


def physical_hbm_peak_bytes_per_s(hardware: Hardware) -> float:
    """Return the per-die physical HBM peak for homogeneous hardware."""
    return _base_die_hbm_peak(hardware.dies[0].to_dict(), dict(hardware.assumptions), device_index=0)


def derived_l2_read_ratio(
    binding: PrimitiveTableBinding, *, aic_count: int, aiv_count: int,
) -> float:
    """Scale die-wide L2 saturation from enabled read ports, independent of HBM bandwidth."""
    aic = binding.aic_read_bw(aic_count, warm=True)
    aiv = binding.lookup_band(PrimitiveBandKey("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core"))
    saturated = binding.lookup_band(PrimitiveBandKey("P05_l2_residency_reuse", "l2_die_bytes_per_s"))
    if not (aic.found and aiv.found and saturated.found and saturated.value > 0):
        raise ModelingError(f"hardware_derivation_warm_read_evidence_missing:{binding.sku_id}")
    return max(aic.value, aiv_count * aiv.value) / saturated.value


def _device_section(device: JsonObject, key: str) -> JsonObject:
    if key in device:
        return wire_mapping(device[key], f"hardware_derivation_invalid_section:{key}")
    return {}


def _strip_derived_instruction_rates(
    data: JsonObject,
    base_die: Device,
    assumptions: dict[str, str],
    *,
    preserved_rates: frozenset[str] = frozenset(),
) -> None:
    """Let the schema recompute aggregate per-owner supplies exactly once."""
    rates = _device_section(data, "rates")
    units = _device_section(data, "resource_units")
    base_rates = dict(base_die.rates)
    base_units = dict(base_die.resource_units)
    linked_overrides = frozenset(base_die.linked_rate_overrides) | preserved_rates
    unit_overrides = frozenset(base_die.instruction_unit_overrides)
    for service in base_die.compute_arch.instruction_services:
        name = service.name
        if service.resource.present:
            continue
        base_axis_owners = int(
            base_units.get(service.owner_axis, base_die.compute_units) or DEFAULT_DEVICE_COUNT
        )
        if name in units and name not in unit_overrides and int(base_units.get(name, 0)) == base_axis_owners:
            units.pop(name)
        if name not in rates:
            continue
        if name in linked_overrides:
            assumptions[f"derivation.explicit_service_override.{name}"] = "preserved"
            continue
        base_canonical = float(service.per_owner_rate) * base_axis_owners
        new_owners = wire_integer(
            units.get(service.owner_axis, data.get("compute_units", DEFAULT_DEVICE_COUNT)) or DEFAULT_DEVICE_COUNT,
            service.owner_axis,
        )
        new_canonical = float(service.per_owner_rate) * new_owners
        base_current = wire_number(base_rates.get(name, rates[name]), name)
        current = wire_number(rates[name], name)
        if (abs(base_current - base_canonical) <= TOLERANCE * max(1.0, abs(base_canonical))
                or abs(current - new_canonical) <= TOLERANCE * max(1.0, abs(new_canonical))):
            rates.pop(name)
            assumptions[f"derivation.recomputed_service.{name}"] = "from_owner_supply"
        else:
            assumptions[f"derivation.explicit_service_override.{name}"] = "preserved"
    data["resource_units"] = units
    data["rates"] = rates


def _derive_single_device(
    device: JsonObject,
    base_die: Device,
    *,
    device_index: int,
    arch_family: str,
    sku: str,
    core_override: bool,
    new_aic: int,
    new_aiv: int,
    s_c: float,
    s_v: float,
    memory_bytes: _EfficiencyInput,
    raw_peak: float | None,
    die_hbm_peak: float,
    record_hbm_assumptions: bool,
    hbm_efficiency: _EfficiencyInput,
    hbm_eta: float,
    mte2_efficiency: _EfficiencyInput,
    mte2_eta: float,
    ceiling: float | None,
    assumptions: dict[str, str],
) -> None:
    """Apply scaled core, buffer, peak, HBM/MTE2 rate and cacheline derivation to one die."""
    dev_aic = wire_integer(device.get("compute_units", 1) or 1, "compute_units")
    dev_aiv = wire_integer(_device_section(device, "resource_units").get("vector", dev_aic), "vector")
    device["compute_units"] = new_aic if core_override else dev_aic
    units = _scale_owner_units(_device_section(device, "resource_units"), s_c, s_v)
    units["vector"] = new_aiv if core_override else dev_aiv
    device["buffer_units"] = _scale_buffer_units(_device_section(device, "buffer_units"), s_c, s_v)

    aliases = _device_section(device, "compute_peak_aliases")
    alias_keys = set(aliases)
    peaks: JsonObject = {
        name: wire_number(value, name) * (s_c if name not in alias_keys else 1.0)
        for name, value in _device_section(device, "compute_peaks").items()
    }
    for name, alias_target in aliases.items():
        if isinstance(alias_target, str) and alias_target in peaks:
            peaks[name] = peaks[alias_target]
    if arch_family == A5_FAMILY and MXFP4_ALIAS not in peaks and MXFP4_ALIAS not in aliases:
        target = FP8_E4M3 if FP8_E4M3 in peaks else (FP8_GENERIC if FP8_GENERIC in peaks else None)
        if target is not None:
            aliases[MXFP4_ALIAS] = target
            peaks[MXFP4_ALIAS] = peaks[target]
            assumptions["derivation.mxfp4_supply_alias"] = target
    device["compute_peak_aliases"] = aliases
    device["compute_peaks"] = peaks

    base_rates = dict(base_die.rates)
    rates = _scale_rates(_device_section(device, "rates"), s_c, s_v)
    if memory_bytes is not None:
        device["memory_bytes"] = _positive_count(memory_bytes, "hardware_derivation_memory_invalid")
    if raw_peak is not None:
        rates["hbm"] = raw_peak * hbm_eta
        assumptions[f"derivation.die.{device_index}.hbm_peak_bytes_per_s"] = repr(raw_peak)
        assumptions[f"derivation.die.{device_index}.hbm_rate_bytes_per_s"] = repr(rates["hbm"])
        if record_hbm_assumptions:
            assumptions["derivation.hbm_peak_bytes_per_s"] = repr(raw_peak)
            assumptions["derivation.hbm_rate_bytes_per_s"] = repr(rates["hbm"])
    elif hbm_efficiency is not None and "hbm" in rates:
        rates["hbm"] = float(die_hbm_peak) * hbm_eta
        assumptions[f"derivation.die.{device_index}.hbm_peak_bytes_per_s"] = repr(die_hbm_peak)
        assumptions[f"derivation.die.{device_index}.hbm_rate_bytes_per_s"] = repr(rates["hbm"])
        if record_hbm_assumptions:
            assumptions["derivation.hbm_peak_bytes_per_s"] = repr(die_hbm_peak)
            assumptions["derivation.hbm_rate_bytes_per_s"] = repr(rates["hbm"])
    mte2_preserved: set[str] = set()
    if mte2_efficiency is not None or ceiling is not None:
        for name in ("mte2_aic", "mte2_aiv", "mte2"):
            if name not in rates and name in base_rates:
                scale = s_c if name in AIC_RATE_KEYS else (s_v if name in AIV_RATE_KEYS else 1.0)
                rates[name] = float(base_rates[name]) * scale
                mte2_preserved.add(name)
    if mte2_efficiency is not None:
        for name in ("mte2_aic", "mte2_aiv", "mte2"):
            if name in rates:
                rates[name] = wire_number(rates[name], name) * mte2_eta
    if ceiling is not None:
        split_rates: dict[str, float] = {
            name: wire_number(rates[name], name)
            for name in ("mte2", "mte2_aic", "mte2_aiv") if name in rates
        }
        rates.update(apply_mte2_ceiling(split_rates, ceiling))
        assumptions["derivation.mte2_ceiling_bytes_per_s"] = repr(ceiling)
    if "mte2_aic" in rates and "mte2_aiv" in rates:
        split_min = min(wire_number(rates["mte2_aic"], "mte2_aic"), wire_number(rates["mte2_aiv"], "mte2_aiv"))
        if "mte2" not in base_rates or math.isclose(
            float(base_rates["mte2"]),
            min(float(base_rates.get("mte2_aic", float("inf"))),
                float(base_rates.get("mte2_aiv", float("inf")))),
        ):
            rates["mte2"] = split_min
        else:
            rates["mte2"] = min(wire_number(rates["mte2"], "mte2"), split_min)

    hbm_scale = wire_number(rates["hbm"], "hbm") / float(base_rates["hbm"])
    service_modes = _device_section(device, "service_modes")
    for name, raw_mode in service_modes.items():
        mode = wire_mapping(raw_mode, f"hardware_derivation_invalid_service_mode:{name}")
        resource = mode.get("resource")
        if "rate" not in mode:
            continue
        rate = wire_number(mode["rate"], name)
        if resource == "hbm":
            mode["rate"] = rate * hbm_scale
        elif name in DRAM_BOUND_MODES:
            scaled = rate * hbm_scale
            if isinstance(resource, str) and resource in rates:
                scaled = min(scaled, wire_number(rates[resource], resource))
            mode["rate"] = scaled
        elif isinstance(resource, str) and resource in ("mte2_aic", "mte2_aiv", "mte2") and resource in rates and resource in base_rates:
            mode["rate"] = rate * (wire_number(rates[resource], resource) / float(base_rates[resource]))
        elif resource in AIC_RATE_KEYS:
            mode["rate"] = rate * s_c
        elif resource in AIV_RATE_KEYS:
            mode["rate"] = rate * s_v

    services = _device_section(_device_section(device, "compute_arch"), "instruction_services")
    cacheline = services.get(HBM_CACHELINE_SERVICE)
    if isinstance(cacheline, dict) and cacheline.get("clock_hz") is None:
        if HBM_CACHELINE_SERVICE not in base_die.instruction_unit_overrides:
            units.pop(HBM_CACHELINE_SERVICE, None)
        owners = max(1, wire_integer(units.get(HBM_CACHELINE_SERVICE, units.get("vector", new_aiv)), HBM_CACHELINE_SERVICE))
        cacheline["per_owner_rate"] = wire_number(rates["hbm"], "hbm") / (HBM_CACHELINE_BYTES * owners)
        if HBM_CACHELINE_SERVICE not in base_die.linked_rate_overrides:
            rates.pop(HBM_CACHELINE_SERVICE, None)
            assumptions[f"derivation.recomputed_service.{HBM_CACHELINE_SERVICE}"] = "from_owner_supply"
        cacheline_mode = service_modes.get(HBM_CACHELINE_SERVICE)
        if isinstance(cacheline_mode, dict) and HBM_CACHELINE_SERVICE not in base_die.instruction_mode_overrides:
            cacheline_mode.pop("rate", None)
    device["resource_units"] = units
    device["rates"] = rates
    _strip_derived_instruction_rates(
        device, base_die, assumptions,
        preserved_rates=frozenset(mte2_preserved),
    )
    device["sku"] = sku


def derive_hardware_sku(
    base: Hardware | Mapping[str, JsonValue] | str, *, sku: str,
    aic_count: int | None = None, aiv_count: int | None = None,
    memory_bytes: int | None = None,
    hbm_peak_bytes_per_s: float | None = None,
    hbm_efficiency: float | EfficiencyCurve | None = None,
    mte2_ceiling_bytes_per_s: float | None = None,
    mte2_efficiency: float | EfficiencyCurve | None = None,
    collective_protocols: Mapping[str, str] | None = None,
) -> Hardware:
    """Derive one immutable SKU declaration from ``base``."""
    return _derive_hardware_sku(
        base, sku=sku, aic_count=aic_count, aiv_count=aiv_count,
        memory_bytes=memory_bytes, hbm_peak_bytes_per_s=hbm_peak_bytes_per_s,
        hbm_efficiency=hbm_efficiency, mte2_ceiling_bytes_per_s=mte2_ceiling_bytes_per_s,
        mte2_efficiency=mte2_efficiency, collective_protocols=collective_protocols,
    )


def _derive_hardware_sku(
    base: Hardware | Mapping[str, JsonValue] | str, *, sku: str,
    aic_count: _EfficiencyInput, aiv_count: _EfficiencyInput,
    memory_bytes: _EfficiencyInput,
    hbm_peak_bytes_per_s: _EfficiencyInput,
    hbm_efficiency: _EfficiencyInput,
    mte2_ceiling_bytes_per_s: _EfficiencyInput,
    mte2_efficiency: _EfficiencyInput,
    collective_protocols: Mapping[str, str] | None = None,
) -> Hardware:
    if not isinstance(sku, str) or not sku.strip():
        raise ModelingError("hardware_derivation_sku_required")
    base_hardware = _load_base(base)
    if not base_hardware.dies:
        raise ModelingError("hardware_derivation_requires_devices")
    if (aic_count is not None or aiv_count is not None) and not base_hardware.homogeneous:
        raise ModelingError("hardware_derivation_requires_per_device_core_mapping")
    data = base_hardware.to_dict()
    raw_devices = data["devices"]
    assert isinstance(raw_devices, list)
    devices = [wire_mapping(device, "hardware_derivation_invalid_device") for device in raw_devices]
    core_override = aic_count is not None or aiv_count is not None
    base_aic = wire_integer(devices[0].get("compute_units", 1) or 1, "compute_units")
    base_aiv = wire_integer(_device_section(devices[0], "resource_units").get("vector", base_aic), "vector")
    new_aic = base_aic if aic_count is None else _positive_count(
        aic_count, "hardware_derivation_aic_count_invalid")
    s_c = float(new_aic) / float(base_aic) if core_override else 1.0
    if aiv_count is None:
        new_aiv = (_exact_scaled(base_aiv, s_c, "hardware_derivation_aiv_count_not_integral")
                   if core_override else base_aiv)
    else:
        new_aiv = _positive_count(aiv_count, "hardware_derivation_aiv_count_invalid")
    s_v = float(new_aiv) / float(base_aiv) if core_override else 1.0
    base_assumptions: dict[str, str] = dict(base_hardware.assumptions)
    assumptions: dict[str, str] = dict(base_assumptions)
    assumptions.update({
        "derivation.base": base_hardware.sku or base_hardware.name,
        "derivation.sku": sku,
        "derivation.aic_scale": repr(s_c),
        "derivation.aiv_scale": repr(s_v),
    })
    if core_override or base_hardware.homogeneous:
        assumptions["derivation.aic_count"] = str(new_aic)
        assumptions["derivation.aiv_count"] = str(new_aiv)
    raw_peak = None if hbm_peak_bytes_per_s is None else _finite_positive(
        hbm_peak_bytes_per_s, "hardware_derivation_hbm_peak_invalid")
    ceiling = None if mte2_ceiling_bytes_per_s is None else _finite_positive(
        mte2_ceiling_bytes_per_s, "hardware_derivation_mte2_ceiling_invalid")
    record_hbm_assumptions = raw_peak is not None or base_hardware.homogeneous
    for device_index, device in enumerate(devices):
        die_hbm_peak = (
            raw_peak if raw_peak is not None
            else _base_die_hbm_peak(device, base_assumptions, device_index=device_index)
        )
        die_aic = new_aic if core_override else wire_integer(device.get("compute_units", 1) or 1, "compute_units")
        hbm_eta, hbm_provenance = _resolve_efficiency(
            hbm_efficiency, axis_hint=AXIS_HBM_PEAK, aic_count=die_aic,
            hbm_peak=die_hbm_peak)
        mte2_eta, mte2_provenance = _resolve_efficiency(
            mte2_efficiency, axis_hint=AXIS_AIC_COUNT, aic_count=die_aic,
            hbm_peak=die_hbm_peak)
        if device_index == 0:
            assumptions.update(hbm_provenance)
            if hbm_efficiency is not None:
                assumptions["derivation.hbm_efficiency"] = repr(hbm_eta)
            elif raw_peak is not None:
                assumptions["derivation.hbm_efficiency"] = repr(hbm_eta)
                for stale_key in (
                    "derivation.efficiency_axis", "derivation.efficiency_x",
                    "derivation.efficiency_y", "derivation.efficiency_knots",
                    "derivation.efficiency_provenance",
                ):
                    assumptions.pop(stale_key, None)
            assumptions.update({
                key.replace("efficiency", "mte2_efficiency", 1): value
                for key, value in mte2_provenance.items()
            })
        _derive_single_device(
            device, base_hardware.dies[device_index],
            device_index=device_index,
            arch_family=base_hardware.arch_family, sku=sku,
            core_override=core_override, new_aic=new_aic, new_aiv=new_aiv,
            s_c=s_c, s_v=s_v, memory_bytes=memory_bytes,
            raw_peak=raw_peak, die_hbm_peak=die_hbm_peak,
            record_hbm_assumptions=record_hbm_assumptions and device_index == 0,
            hbm_efficiency=hbm_efficiency, hbm_eta=hbm_eta,
            mte2_efficiency=mte2_efficiency, mte2_eta=mte2_eta,
            ceiling=ceiling, assumptions=assumptions,
        )
    data["name"] = sku
    data["sku"] = sku
    data["hardware_key"] = sku
    data["assumptions"] = dict(assumptions)
    if collective_protocols is not None:
        data["collective_protocols"] = dict(collective_protocols)
    return parse_hardware(data)


_Machine: TypeAlias = Hardware | Mapping[str, JsonValue] | str


@overload
def derived_machine(machine: Hardware, overrides: Mapping[str, _EfficiencyInput]) -> Hardware: ...


@overload
def derived_machine(machine: _Machine, overrides: Mapping[str, _EfficiencyInput]) -> _Machine: ...


def derived_machine(machine: _Machine, overrides: Mapping[str, _EfficiencyInput]) -> _Machine:
    """Apply explicitly declared overrides without mutating the base machine."""
    if not any(key in overrides for key in HARDWARE_KEYS):
        return machine
    sku = str(overrides.get("sku") or _machine_sku(machine) or DEFAULT_SKU)
    return _derive_hardware_sku(
        machine, sku=sku,
        aic_count=overrides.get("aic_count"),
        aiv_count=overrides.get("aiv_count"),
        memory_bytes=overrides.get("memory_bytes"),
        hbm_peak_bytes_per_s=overrides.get("hbm_peak_bytes_per_s"),
        hbm_efficiency=overrides.get("hbm_efficiency"),
        mte2_ceiling_bytes_per_s=overrides.get("mte2_ceiling_bytes_per_s"),
        mte2_efficiency=overrides.get("mte2_efficiency"),
    )


@runtime_checkable
class _NamedMachine(Protocol):
    @property
    def sku(self) -> str: ...


def _machine_sku(machine: _Machine) -> str:
    match machine:
        case _NamedMachine(sku=sku):
            return sku
        case _:
            return ""
