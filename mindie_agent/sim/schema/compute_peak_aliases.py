# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validated compute-peak supply aliases.

[Role]
  Distinguish a declared *supply alias* (a reporting name that reuses another
  native peak) from a native operand capability.  A packed MXFP4 checkpoint may
  therefore publish ``compute_peaks["mxfp4"]`` on a derivative SKU while the
  Cube still executes native FP8.

[Invariants]
  * Aliases are acyclic, point directly at a native peak/mode and carry the
    exact same finite positive value as their target.
  * An alias name is never admitted as a native operand mode; resolving it for
    reporting returns the native target.
  * Native peak projection removes validated alias keys before architecture
    capability validation, so the native-mode rules stay strict.

[Timeouts & Locks]
  Pure mapping arithmetic; no I/O or locks.

[Side-Effect Policy]
  Read-only; callers own serialization and provenance.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol, TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot

from .common import ModelingError

T = TypeVar("T")
_NativeModeT = TypeVar("_NativeModeT", covariant=True)
PeakValues = Mapping[str, float | str] | Sequence[tuple[str, float | str]]
PeakAliases = Mapping[str, str] | Sequence[tuple[str, str]]


class _NativeModesArch(Protocol[_NativeModeT]):
    def has_native_modes(self) -> bool: ...

    def native_mode(self, kind: str, operand: str, /) -> _NativeModeT: ...

    def native_modes_for(self, kind: str, operand: str, /) -> tuple[_NativeModeT, ...]: ...


_FORMAT_ALIASES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "float8_e4m3": "fp8_e4m3", "float8_e5m2": "fp8_e5m2",
    "hif8": "hifloat8",
}


def canonical_format(value: JsonValue) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(f"representation_format_invalid:{value}")
    return _FORMAT_ALIASES.get(value, value)


def _items(value: Mapping[str, T] | Sequence[tuple[str, T]], reason: str) -> tuple[tuple[str, T], ...]:
    if isinstance(value, Mapping):
        return tuple(value.items())
    entries = value
    if not isinstance(value, (tuple, list)):
        raise ModelingError(reason)
    if any(type(item) not in (tuple, list) or len(item) != 2 for item in entries):
        raise ModelingError(reason)
    return tuple((key, item) for key, item in entries)


def _peak_map(peaks: PeakValues) -> dict[str, float]:
    try:
        values = dict(_items(peaks, "compute_peaks_invalid"))
    except (TypeError, ValueError) as exc:
        raise ModelingError("compute_peaks_invalid") from exc
    result: dict[str, float] = {}
    for name, value in values.items():
        key = canonical_format(name)
        if key in result and result[key] != value:
            raise ModelingError(f"compute_peak_spelling_conflict:{key}")
        result[key] = float(value)
    return result


def _alias_map(aliases: PeakAliases) -> dict[str, str]:
    values = _items(aliases, "compute_peak_aliases_invalid")
    result: dict[str, str] = {}
    for name, target in values:
        if type(name) is not str or not name:
            raise ModelingError(f"compute_peak_alias_invalid:{name!r}")
        if type(target) is not str or not target:
            raise ModelingError(f"compute_peak_alias_invalid:{name}")
        name, target = canonical_format(name), canonical_format(target)
        if name in result and result[name] != target:
            raise ModelingError(f"compute_peak_alias_conflict:{name}")
        result[name] = target
    return result


def resolve_compute_peak_name(dtype: str, aliases: PeakAliases) -> str:
    """Return the native peak name for ``dtype`` (one validated hop chain)."""
    name = canonical_format(dtype)
    mapping = _alias_map(aliases)
    seen: set[str] = set()
    while name in mapping:
        if name in seen:
            raise ModelingError(f"compute_peak_alias_cycle:{name}")
        seen.add(name)
        name = mapping[name]
    return name


def matrix_peak(
    dtype: str, peaks: PeakValues, aliases: PeakAliases, arch: Slot[_NativeModesArch[_NativeModeT]],
    *, require_native: bool = False,
) -> float:
    """Resolve a reporting alias and check the exact executing matrix format."""
    name = resolve_compute_peak_name(dtype, aliases)
    if arch.present and arch.value.has_native_modes():
        arch.value.native_mode("matrix", name)
    elif require_native:
        raise ModelingError(f"fuse_region_matrix_precision_unsupported:{dtype}")
    rates = _peak_map(peaks)
    if name not in rates and name in {"fp8_e4m3", "fp8_e5m2"}:
        name = "fp8"
    if name not in rates:
        raise ModelingError(f"compute_precision_rate_required:{dtype}")
    return rates[name]


def native_compute_peak_items(
    peaks: PeakValues, aliases: PeakAliases,
) -> tuple[tuple[str, float], ...]:
    """Project declared peaks onto native supplies, preserving declaration order."""
    values = _peak_map(peaks)
    alias_names = set(_alias_map(aliases))
    return tuple((name, value) for name, value in values.items()
                 if name not in alias_names)


def validate_compute_peak_aliases(
    peaks: PeakValues, aliases: PeakAliases, compute_arch: Slot[_NativeModesArch[_NativeModeT]] = EMPTY_SLOT,
) -> None:
    """Validate aliases against declared peaks and native compute modes."""
    values = _peak_map(peaks)
    mapping = _alias_map(aliases)
    if not mapping:
        return
    for name, target in mapping.items():
        if name not in values:
            raise ModelingError(f"compute_peak_alias_undeclared_peak:{name}")
        if target in mapping:
            seen = {name}
            cursor = target
            while cursor in mapping:
                if cursor in seen:
                    raise ModelingError(f"compute_peak_alias_cycle:{name}")
                seen.add(cursor)
                cursor = mapping[cursor]
            raise ModelingError(f"compute_peak_alias_chain:{name}->{target}")
        if target not in values:
            raise ModelingError(
                f"compute_peak_alias_unknown_target:{name}->{target}")
        value = values[name]
        target_value = values[target]
        if (not math.isfinite(value) or value <= 0.0
                or not math.isfinite(target_value) or target_value <= 0.0):
            raise ModelingError(f"compute_peak_alias_invalid_value:{name}")
        if not math.isclose(value, target_value, rel_tol=0.0, abs_tol=0.0):
            raise ModelingError(
                f"compute_peak_alias_value_mismatch:{name}:{value}!={target_value}")
        if compute_arch.present and compute_arch.value.has_native_modes():
            arch = compute_arch.value
            try:
                arch.native_mode("matrix", target)
            except ModelingError as exc:
                raise ModelingError(
                    f"compute_peak_alias_target_not_native:{name}->{target}") from exc
            if arch.native_modes_for("matrix", name):
                raise ModelingError(f"compute_peak_alias_is_native_mode:{name}")
