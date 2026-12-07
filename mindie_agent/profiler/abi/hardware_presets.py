# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone Ascend hardware peaks and topology resolved from packaged presets.

[Role]
  Resolve a hardware alias or exact Ascend SKU into ``HardwareSpec`` peaks for
  one execution dtype, and expose the declared chip topology (AIC/AIV, dies,
  clock, L2, HBM, Cube/Vector rates) for ACLGraph region defaults and roofline
  bounds with zero ``mindie-sim`` dependency.

[Invariants]
  * All numeric SKU specifications live declaratively in
    ``mindie_profiler/knowledge/ascend_hardware_presets.json``.
  * Only compute peaks declared by the preset are exposed; unsupported dtypes
    or unknown SKUs raise ``ProfilerUsageError`` instead of fabricating peaks.
  * Importing this module performs no disk read and no device work; presets
    load lazily via ``@lru_cache``.
  * ``SUPPORTED_SKUS`` is materialized on first access.

[Timeouts & Locks]
  One bounded packaged JSON read on first lookup; no locks, subprocesses, or
  network access.

[Side-Effect Policy]
  Pure in-memory resolution; no filesystem writes.
"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mindie_agent.contracts.ascend_identity import HARDWARE_TOPOLOGY_ALIASES, resolve_ascend_sku
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError
from mindie_agent.profiler.sources.values import is_finite_number as _is_number


@dataclass(frozen=True)
class HardwareSpec:
    """Raw physical peaks for one declared Ascend SKU and execution dtype."""

    name: str
    peak_flops_per_s: float
    memory_bandwidth_bytes_per_s: float

    def validation_errors(self) -> tuple[str, ...]:
        errors: list[str] = []
        if not isinstance(self.name, str) or not self.name.strip():
            errors.append("hardware_name")
        if not _is_number(self.peak_flops_per_s) or float(self.peak_flops_per_s) <= 0:
            errors.append("hardware_peak_flops_per_s")
        if not _is_number(self.memory_bandwidth_bytes_per_s) or float(self.memory_bandwidth_bytes_per_s) <= 0:
            errors.append("hardware_memory_bandwidth_bytes_per_s")
        return tuple(errors)

    @classmethod
    def from_sku(cls, sku_or_alias: str, *, dtype: str = "bf16") -> HardwareSpec:
        """Resolve a declared Ascend SKU/alias to peaks for one execution dtype."""
        return resolve_hardware_preset(sku_or_alias, dtype=dtype)

    def canonical(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "peak_flops_per_s": self.peak_flops_per_s,
            "memory_bandwidth_bytes_per_s": self.memory_bandwidth_bytes_per_s,
        }

#: Lossless dtype spelling aliases -> canonical operand dtype name.
_DTYPE_PEAK_KEYS = {
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16", "half": "fp16",
    "fp32": "fp32", "float32": "fp32", "float": "fp32",
    "hf32": "hf32", "int8": "int8", "uint8": "int8",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3", "mxfp8": "fp8_e4m3", "w8a8_mxfp8": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2", "float8_e5m2": "fp8_e5m2",
    "hif8": "hif8", "hifloat8": "hif8",
    "fp4": "fp4_e2m1", "fp4_e2m1": "fp4_e2m1", "float4_e2m1": "fp4_e2m1",
    "mxfp4": "fp4_e2m1", "w4a8_mxfp4": "fp4_e2m1",
    "int4": "int4", "uint4": "int4", "w4a4": "int4",
}
#: One TFLOPS expressed in FLOPS; unit tokens stay explicit for numeric hygiene.
FLOPS_PER_TFLOPS = 1000000000 * 1000
_PRESET_SCHEMA = "mindie-profiler-hardware-presets/1"
_PRESETS_PATH = Path(__file__).resolve().parents[1] / "data" / "ascend_hardware_presets.json"


@lru_cache(maxsize=1)
def _preset_payload() -> Mapping[str, Any]:
    try:
        payload = json.loads(_PRESETS_PATH.read_text(encoding="utf-8"))
        schema = payload.get("schema_version") if isinstance(payload, Mapping) else None
        if schema != _PRESET_SCHEMA or not isinstance(payload.get("skus"), Mapping):
            raise ProfilerSchemaError(f"Invalid hardware preset envelope schema={schema!r}; expected {_PRESET_SCHEMA}")
        if not isinstance(payload.get("aliases"), Mapping) or not payload["skus"]:
            raise ProfilerSchemaError(f"Invalid hardware preset envelope schema={schema!r}; expected aliases and SKUs")
        for sku, profile in payload["skus"].items():
            try:
                _validate_topology_fields(sku, profile)
            except ProfilerSchemaError as exc:
                raise ProfilerSchemaError(f"Invalid hardware preset schema={schema!r}, SKU={sku}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ProfilerSchemaError(f"Invalid hardware preset JSON; expected {_PRESET_SCHEMA}: {exc}") from exc
    return payload


def _profiles() -> Mapping[str, Mapping[str, Any]]:
    return _preset_payload()["skus"]


def hardware_aliases() -> Mapping[str, str]:
    """Return canonical lowercase hardware alias -> SKU mapping."""
    return {alias: resolve_hardware_sku(alias) for alias in _preset_payload()["aliases"]}


def hardware_topology_aliases() -> Mapping[str, tuple[str, str]]:
    """Return canonical lowercase topology alias -> ``(sku, preset)`` mapping."""
    return dict(HARDWARE_TOPOLOGY_ALIASES)


def supported_hardware_skus() -> tuple[str, ...]:
    """Exact declared Ascend SKU tuple from packaged presets."""
    return tuple(sorted(_profiles()))


def __getattr__(name: str) -> Any:
    """Materialize ``SUPPORTED_SKUS`` on first access."""
    if name != "SUPPORTED_SKUS":
        raise AttributeError(name)
    value = supported_hardware_skus()
    globals()[name] = value
    return value


@dataclass(frozen=True, slots=True)
class ChipTopologySpec:
    """Declared chip topology independent of any modeled execution dtype."""

    sku: str
    arch: str
    aic_cores: int
    aiv_cores: int
    dies_per_package: int
    clock_mhz: float
    l2_bytes_per_die: int
    hbm_gbps: float
    cube_tflops_by_dtype: dict[str, float] = field(default_factory=dict)
    vector_tflops_bf16: float = 0.0
    source: str = 'mindie_agent.profiler.knowledge.ascend_hardware_presets'
    assumptions: tuple[str, ...] = ()
    memory_bytes: int | None = None
    topology_preset: str | None = None
    compute_peaks: Mapping[str, float] = field(default_factory=dict)
    hbm_bytes_per_s: float = 0.0
    vector_ops_per_s: float = 0.0


def _positive_number(value: Any) -> bool:
    if type(value) is int:
        return 0 < value <= int(sys.float_info.max)
    return type(value) is float and math.isfinite(value) and value > 0


def _validate_topology_fields(sku: str, profile: Mapping[str, Any]) -> None:
    if not isinstance(profile, Mapping):
        raise ProfilerSchemaError(f"{sku}: invalid topology profile")
    arch = profile.get("architecture")
    if not isinstance(arch, str) or arch not in {"A2", "A3", "A5"}:
        raise ProfilerSchemaError(f"{sku}: missing or invalid topology field architecture")
    for field_name in ("aic_cores", "aiv_cores", "dies_per_package", "l2_bytes_per_die"):
        value = profile.get(field_name)
        if type(value) is not int or value <= 0:
            raise ProfilerSchemaError(f"{sku}: missing or invalid topology field {field_name}")
    if not _positive_number(profile.get("clock_mhz")):
        raise ProfilerSchemaError(f"{sku}: missing or invalid topology field clock_mhz")


def _required_peak(sku: str, field_name: str, value: Any) -> float:
    if not _positive_number(value):
        raise ProfilerUsageError(f"hardware_missing_peak:{sku}:{field_name}")
    return float(value)


def _compute_table(sku: str, profile: Mapping[str, Any]) -> Mapping[str, Any]:
    table = profile.get("compute_peaks")
    if not isinstance(table, Mapping) or not table:
        raise ProfilerUsageError(f"hardware_missing_peak:{sku}:compute_peaks")
    return table


def _topology_from_profile(sku: str, profile: Mapping[str, Any]) -> ChipTopologySpec:
    _validate_topology_fields(sku, profile)
    peaks = {
        key: _required_peak(sku, f"compute_peaks.{key}", value)
        for key, value in _compute_table(sku, profile).items()
    }
    hbm = _required_peak(sku, "hbm_bytes_per_s", profile.get("hbm_bytes_per_s"))
    vector = _required_peak(sku, "vector_ops_per_s", profile.get("vector_ops_per_s"))
    return ChipTopologySpec(
        sku=sku, arch=profile["architecture"], aic_cores=profile["aic_cores"],
        aiv_cores=profile["aiv_cores"], dies_per_package=profile["dies_per_package"],
        clock_mhz=float(profile["clock_mhz"]), l2_bytes_per_die=profile["l2_bytes_per_die"],
        hbm_gbps=hbm / 1e9, cube_tflops_by_dtype={key: value / FLOPS_PER_TFLOPS for key, value in peaks.items()},
        vector_tflops_bf16=vector / FLOPS_PER_TFLOPS, memory_bytes=profile.get("memory_bytes"),
        topology_preset=profile.get("topology_preset"), compute_peaks=MappingProxyType(peaks),
        hbm_bytes_per_s=hbm, vector_ops_per_s=vector,
    )


def resolve_hardware_sku(sku_or_alias: str) -> str:
    """Resolve one alias/SKU to an exact declared Ascend profile name."""
    if not isinstance(sku_or_alias, str) or not sku_or_alias.strip():
        raise ProfilerUsageError(
            "hardware SKU is required (a2, a3, a5, or an exact Ascend SKU)")
    raw = sku_or_alias.strip()
    profs = _profiles()
    if raw in profs:
        return raw
    low = raw.casefold()
    if low in {"9362", "9382"}:
        low = "910_" + low
    for candidate in (low, low.replace("_", "-"), low.replace("-", "_")):
        resolved = resolve_ascend_sku(candidate)
        if resolved is not None and resolved[0] in profs:
            return resolved[0]
    raise ProfilerUsageError(
        f"unsupported or unrecognized hardware: {sku_or_alias}; "
        f"supported={','.join(supported_hardware_skus())}")


def resolve_chip_topology(sku_or_alias: str) -> ChipTopologySpec:
    """Return AIC/AIV/die/clock/L2/HBM/Vector topology for one declared SKU."""
    sku = resolve_hardware_sku(sku_or_alias)
    return _topology_from_profile(sku, _profiles()[sku])


def efficiency_tolerances() -> tuple[float, float]:
    """Return declarative ``(cube_sum_rel_tol, cube_sum_abs_tol)`` from packaged presets."""
    tol = _preset_payload().get("efficiency_tolerances") or {}
    return float(tol["cube_sum_rel_tol"]), float(tol["cube_sum_abs_tol"])


def resolve_hardware_peaks(sku_or_alias: str) -> dict[str, Any]:
    """Return declared SI compute/vector/HBM peaks for subgraph efficiency math."""
    sku = resolve_hardware_sku(sku_or_alias)
    profile = _profiles()[sku]
    return {
        "compute_peaks": {
            key: _required_peak(sku, f"compute_peaks.{key}", value)
            for key, value in _compute_table(sku, profile).items()
        },
        "vector_peak_ops_per_s": _required_peak(sku, "vector_ops_per_s", profile.get("vector_ops_per_s")),
        "hbm_peak_bytes_per_s": _required_peak(sku, "hbm_bytes_per_s", profile.get("hbm_bytes_per_s")),
    }


def resolve_hardware_preset(sku_or_alias: str, *, dtype: str = "bf16") -> HardwareSpec:
    """Return the compute/HBM peaks for one SKU and one execution dtype."""
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("hardware_preset_dtype_required")
    sku = resolve_hardware_sku(sku_or_alias)
    profile = _profiles()[sku]
    folded = dtype.strip().lower().replace("-", "_")
    key = _DTYPE_PEAK_KEYS.get(folded, folded)
    peaks = _compute_table(sku, profile)
    if key not in peaks:
        raise ProfilerUsageError(
            f"hardware_compute_dtype_unsupported:{sku}:{dtype}:missing_peak:{key}")
    return HardwareSpec(
        name=sku,
        peak_flops_per_s=_required_peak(sku, f"compute_peaks.{key}", peaks[key]),
        memory_bandwidth_bytes_per_s=_required_peak(sku, "hbm_bytes_per_s", profile.get("hbm_bytes_per_s")),
    )
