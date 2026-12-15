# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared representation, native-compute, cast, runtime and data-path capability.

[Role] Normalize owner-local issue/service capacity and the separate capability
  facts a physical device declares: payload representations, native compute
  modes, legal casts, directional local data paths and runtime implementations.
[Invariants] A source API call is not an ISA instruction. Storing or transferring
  a format, casting it, computing it natively and having a current software
  implementation are four different capabilities. A compute rate never enables a
  native mode; a native mode names its operands, accumulator and execution unit.
  Paths are directional and keep their representation role, owner reach, target
  buffer and synchronization constraint. Missing declarations stay missing.
[Timeouts & Locks] Bounded input metadata; no waits or locks.
[Side-Effect Policy] Immutable declarations; no measurements, drivers or I/O.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypedDict

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)

from .common import ModelingError
from .compute_arch_presets import CAPABILITY_PRESETS, DataPath
from .compute_peak_aliases import (
    PeakAliases,
    PeakValues,
    canonical_format,
    native_compute_peak_items,
    validate_compute_peak_aliases,
)
from .device_input import HBM_CACHELINE_SERVICE

REPRESENTATION_ROLES = frozenset({"storage", "transfer", "operand", "accumulator"})
NATIVE_COMPUTE_KINDS = frozenset({"matrix", "vector", "scalar"})
PATH_SYNCS = frozenset({"pipe", "event", "barrier", "none"})
STORAGE_DOMAINS = frozenset({
    "gm", "hbm", "l1", "l0a", "l0b", "l0c", "ub", "ssbuffer", "reg",
})

_CAPABILITY_MAP_FIELDS = (
    "instruction_services", "representations", "native_compute", "casts",
    "paths", "runtimes",
)


def _text(value: JsonValue, reason: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ModelingError(f"{reason}:{value}")
    return value


def _positive_int(value: JsonValue, reason: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{reason}:{value}")
    return value


@dataclass(frozen=True)
class InstructionService:
    name: str
    unit: str
    owner_axis: str
    per_owner_rate: float
    provenance: JsonValue
    scale_with: Slot[tuple[str, float]] = EMPTY_SLOT
    resource: Slot[str] = EMPTY_SLOT
    clock_hz: Slot[float] = EMPTY_SLOT
    cycles_per_unit: Slot[float] = EMPTY_SLOT

    @property
    def has_linked_supply(self) -> bool:
        return self.scale_with.present or self.clock_hz.present or self.name == HBM_CACHELINE_SERVICE

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"unit": self.unit, "owner_axis": self.owner_axis, "provenance": self.provenance}
        if self.clock_hz.present:
            result["clock_hz"] = self.clock_hz.value
            result["cycles_per_unit"] = self.cycles_per_unit.value if self.cycles_per_unit.present else JsonNull.NULL
        else:
            result["per_owner_rate"] = self.per_owner_rate
        if self.resource.present and self.resource.value:
            result["resource"] = self.resource.value
        if self.scale_with.present:
            resource, reference = self.scale_with.value
            result["scale_with"] = {"resource": resource, "reference_per_owner_rate": reference}
        return result

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "clock_hz": encode(self.clock_hz),
            "cycles_per_unit": encode(self.cycles_per_unit),
            "name": encode(self.name),
            "owner_axis": encode(self.owner_axis),
            "per_owner_rate": encode(self.per_owner_rate),
            "provenance": encode(self.provenance),
            "resource": encode(self.resource),
            "scale_with": encode(self.scale_with),
            "unit": encode(self.unit),
        }


@dataclass(frozen=True)
class RepresentationCapability:
    """One payload format and the roles that format may legally fill.

    ``storage``/``transfer`` are byte-payload roles. ``operand`` means a native
    compute mode consumes it and ``accumulator`` means a native mode produces it.
    An FP8 payload that may be stored and copied is therefore not thereby a
    native FP8 matrix operand.
    """

    name: str
    bits: int
    roles: tuple[str, ...]
    alignment_bytes: int = 1
    provenance: JsonValue = field(default_factory=dict)

    def supports(self, role: str) -> bool:
        return role in self.roles

    def to_dict(self) -> JsonObject:
        return {"bits": self.bits, "roles": list(self.roles),
                "alignment_bytes": self.alignment_bytes,
                "provenance": self.provenance}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alignment_bytes": encode(self.alignment_bytes),
            "bits": encode(self.bits),
            "name": encode(self.name),
            "provenance": encode(self.provenance),
            "roles": encode(self.roles),
        }


@dataclass(frozen=True)
class NativeComputeMode:
    """A native operand/accumulator pair on one declared execution unit."""

    name: str
    kind: str
    operands: tuple[str, ...]
    unit: str
    accumulators: tuple[str, ...] = ()
    implementations: tuple[str, ...] = ()
    provenance: JsonValue = field(default_factory=dict)

    def accepts(self, operand: str, accumulator: Slot[str] = EMPTY_SLOT) -> bool:
        if canonical_format(operand) not in self.operands and operand not in self.operands:
            return False
        if not accumulator.present:
            return True
        return canonical_format(accumulator.value) in self.accumulators

    def to_dict(self) -> JsonObject:
        return {"kind": self.kind, "operands": list(self.operands),
                "unit": self.unit,
                **({"accumulators": list(self.accumulators)}
                   if self.accumulators else {}),
                **({"implementations": list(self.implementations)}
                   if self.implementations else {}),
                "provenance": self.provenance}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accumulators": encode(self.accumulators),
            "implementations": encode(self.implementations),
            "kind": encode(self.kind),
            "name": encode(self.name),
            "operands": encode(self.operands),
            "provenance": encode(self.provenance),
            "unit": encode(self.unit),
        }


@dataclass(frozen=True)
class CastCapability:
    """A declared representation conversion (not a native compute mode)."""

    source: str
    target: str
    implementation: str = ""
    lossless: bool = False
    provenance: JsonValue = field(default_factory=dict)

    def to_dict(self) -> JsonObject:
        return {"source": self.source, "target": self.target,
                **({"implementation": self.implementation}
                   if self.implementation else {}),
                "lossless": self.lossless, "provenance": self.provenance}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation),
            "lossless": encode(self.lossless),
            "provenance": encode(self.provenance),
            "source": encode(self.source),
            "target": encode(self.target),
        }


@dataclass(frozen=True)
class RuntimeCapability:
    """A concrete software implementation set, separate from architecture."""

    name: str
    version: str
    provides: tuple[str, ...] = ()
    conditions: tuple[tuple[str, str], ...] = ()
    provenance: JsonValue = field(default_factory=dict)

    def implements(self, implementation: str) -> bool:
        return implementation in self.provides

    def to_dict(self) -> JsonObject:
        return {"name": self.name, "version": self.version,
                **({"provides": list(self.provides)} if self.provides else {}),
                **({"conditions": dict(self.conditions)} if self.conditions else {}),
                "provenance": self.provenance}

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "conditions": encode(self.conditions),
            "name": encode(self.name),
            "provenance": encode(self.provenance),
            "provides": encode(self.provides),
            "version": encode(self.version),
        }


class _ServiceModeSupply(TypedDict):
    resource: str
    rate: float


_EMPTY_RATES: Mapping[str, float] = MappingProxyType({})
_FLOPS_PER_TFLOP = 1e12


@dataclass(frozen=True)
class ComputeArchSpec:
    instruction_services: tuple[InstructionService, ...] = ()
    preset: str = ""
    representations: tuple[RepresentationCapability, ...] = ()
    native_modes: tuple[NativeComputeMode, ...] = ()
    casts: tuple[CastCapability, ...] = ()
    paths: tuple[DataPath, ...] = ()
    runtimes: tuple[RuntimeCapability, ...] = ()
    clock_hz: Slot[float] = EMPTY_SLOT

    @staticmethod
    def bind_calibrated_cube_peaks(
        nominal_peaks_tflops: tuple[tuple[str, float], ...],
        overlay_peaks_flops: tuple[tuple[str, float], ...],
        *,
        native_matrix_dtypes: frozenset[str] = frozenset(),
    ) -> tuple[tuple[str, float], ...]:
        """Clamp nominal Cube peaks (TFLOPS) to calibrated device service rates (FLOPS/s).

        Only native matrix dtypes declared by the architecture and present in
        ``nominal_peaks_tflops`` are bound; calibrated overlays never lower nominal
        metadata below zero or invent unsupported matrix dtypes.
        """
        if not overlay_peaks_flops:
            return nominal_peaks_tflops
        calibrated_tflops = {
            dtype: rate_flops / _FLOPS_PER_TFLOP
            for dtype, rate_flops in overlay_peaks_flops
            if rate_flops > 0.0
        }
        bound: list[tuple[str, float]] = []
        for dtype, nominal_peak in nominal_peaks_tflops:
            if native_matrix_dtypes and dtype not in native_matrix_dtypes:
                bound.append((dtype, nominal_peak))
                continue
            calibrated = calibrated_tflops.get(dtype)
            bound.append((dtype, min(nominal_peak, calibrated) if calibrated is not None else nominal_peak))
        return tuple(bound)

    # ---- capability queries ------------------------------------------------
    @property
    def declared(self) -> bool:
        return bool(self.preset or self.clock_hz.present or self.instruction_services or self.has_capabilities())

    def has_capabilities(self) -> bool:
        return bool(self.representations or self.native_modes or self.casts
                    or self.paths or self.runtimes)

    def has_native_modes(self) -> bool:
        return bool(self.native_modes)

    def representation(self, name: str) -> RepresentationCapability:
        wanted = canonical_format(name)
        for item in self.representations:
            if item.name == wanted:
                return item
        raise ModelingError(f"representation_undeclared:{name}")

    def representation_supports(self, name: str, role: str) -> bool:
        if role not in REPRESENTATION_ROLES:
            raise ModelingError(f"representation_role_unknown:{role}")
        wanted = canonical_format(name)
        return any(item.name == wanted and item.supports(role) for item in self.representations)

    def native_modes_for(self, kind: str, operand: str,
                         accumulator: Slot[str] = EMPTY_SLOT
                         ) -> tuple[NativeComputeMode, ...]:
        """All declared native modes for one operand, not one forced API."""
        if kind not in NATIVE_COMPUTE_KINDS:
            raise ModelingError(f"native_compute_kind_unknown:{kind}")
        return tuple(mode for mode in self.native_modes
                     if mode.kind == kind and mode.accepts(operand, accumulator))

    def native_mode(self, kind: str, operand: str,
                    accumulator: Slot[str] = EMPTY_SLOT) -> NativeComputeMode:
        candidates = self.native_modes_for(kind, operand, accumulator)
        if not candidates:
            detail = f"{kind}:{operand}"
            if accumulator.present:
                detail += f":acc={accumulator.value}"
            raise ModelingError(f"native_compute_mode_unsupported:{detail}")
        return candidates[0]

    def supports_native(self, kind: str, operand: str,
                        accumulator: Slot[str] = EMPTY_SLOT) -> bool:
        return bool(self.native_modes_for(kind, operand, accumulator))

    def implemented_native_mode(self, kind: str, operand: str,
                                accumulator: Slot[str],
                                runtime: RuntimeCapability) -> NativeComputeMode:
        """Resolve an implemented candidate, not merely the first declaration.

        A semantic operand can have multiple native candidates. A runtime may
        implement a later candidate even when the first declared candidate is
        unavailable; only a candidate whose implementation id is provided by
        ``runtime`` is selected.
        """
        candidates = self.native_modes_for(kind, operand, accumulator)
        if not candidates:
            detail = f"{kind}:{operand}"
            if accumulator.present:
                detail += f":acc={accumulator.value}"
            raise ModelingError(f"native_compute_mode_unsupported:{detail}")
        implemented = [
            mode for mode in candidates
            if mode.implementations
            and any(runtime.implements(item) for item in mode.implementations)
        ]
        if implemented:
            return implemented[0]
        undeclared = [mode.name for mode in candidates if not mode.implementations]
        if undeclared:
            raise ModelingError(
                f"native_mode_implementation_undeclared:{undeclared[0]}")
        raise ModelingError(
            "native_mode_not_implemented:"
            + ",".join(mode.name for mode in candidates)
            + ":" + runtime.name)

    def cast_rule(self, source: str, target: str) -> LookupResult[CastCapability]:
        wanted = (canonical_format(source), canonical_format(target))
        for item in self.casts:
            if (item.source, item.target) == wanted:
                return LookupResult.hit(item)
        return LookupResult.miss()

    def can_cast(self, source: str, target: str) -> bool:
        wanted = canonical_format(source)
        if wanted == canonical_format(target):
            return any(item.name == wanted for item in self.representations)
        return self.cast_rule(source, target).found

    def path(self, source: str, target: str, representation: Slot[str] = EMPTY_SLOT,
             *, executor: Slot[str] = EMPTY_SLOT) -> LookupResult[DataPath]:
        registry = {item.name: item for item in self.representations}
        for item in self.paths:
            if item.source != source or item.target != target:
                continue
            if executor.present and item.executor != executor.value:
                continue
            if not representation.present or item.supports(representation.value, registry):
                return LookupResult.hit(item)
        return LookupResult.miss()

    def require_path(self, source: str, target: str,
                     representation: Slot[str] = EMPTY_SLOT, *,
                     executor: Slot[str] = EMPTY_SLOT) -> DataPath:
        found = self.path(source, target, representation, executor=executor)
        if not found.found:
            detail = f"{source}->{target}"
            if representation.present:
                detail += f":{representation.value}"
            raise ModelingError(f"data_path_unsupported:{detail}")
        return found.value

    def paths_from(self, source: str,
                   representation: Slot[str] = EMPTY_SLOT) -> tuple[DataPath, ...]:
        registry = {item.name: item for item in self.representations}
        return tuple(item for item in self.paths if item.source == source
                     and (not representation.present
                          or item.supports(representation.value, registry)))

    def runtime(self, name: str) -> RuntimeCapability:
        for item in self.runtimes:
            if item.name == name:
                return item
        raise ModelingError(f"runtime_undeclared:{name}")

    def validate_peaks(self, peaks: PeakValues, *, aliases: PeakAliases = ()) -> None:
        """Native peaks need a declared native mode; aliases are removed first."""
        validate_compute_peak_aliases(peaks, aliases, Slot.of(self))
        _validate_peak_formats(dict(native_compute_peak_items(peaks, aliases)),
                               self.native_modes)

    # ---- parsing -----------------------------------------------------------
    @classmethod
    def from_mapping(cls, raw: JsonValue, *, source: str = "compute_arch") -> ComputeArchSpec:
        declared = dict(_document({} if raw is JsonNull.NULL else raw, f"{source}_mapping_required"))
        preset_name = declared.pop("preset", "")
        if not isinstance(preset_name, str):
            raise ModelingError(f"compute_arch_preset_unknown:{preset_name}")
        if preset_name:
            if preset_name not in CAPABILITY_PRESETS:
                raise ModelingError(f"compute_arch_preset_unknown:{preset_name}")
            preset = CAPABILITY_PRESETS[preset_name]
            base: JsonObject = {
                "representations": preset["representations"], "native_compute": preset["native_compute"],
                "casts": preset["casts"], "paths": preset["paths"],
            }
            effective = {**base, **declared}
            for key in _CAPABILITY_MAP_FIELDS:
                if key in base and key in declared:
                    reason = f"{key}_mapping_required"
                    effective[key] = {**_document(base[key], reason), **_document(declared[key], reason)}
        else:
            effective = declared
        raw_clock = effective.get("clock_hz", JsonNull.NULL)
        clock_hz: Slot[float] = EMPTY_SLOT
        if raw_clock is not JsonNull.NULL:
            clock_hz = Slot.of(float(_positive_supply(raw_clock, f"compute_arch_clock_hz_invalid:{raw_clock}")))
        services = _parse_instruction_services(effective.get("instruction_services", {}))
        representations = _parse_representations(effective.get("representations", {}))
        native_modes = _parse_native_modes(effective.get("native_compute", {}))
        casts = _parse_casts(effective.get("casts", {}))
        paths = _parse_paths(effective.get("paths", {}))
        runtimes = _parse_runtimes(effective.get("runtimes", {}))
        services.sort(key=lambda item: item.name)
        representations.sort(key=lambda item: item.name)
        native_modes.sort(key=lambda item: item.name)
        casts.sort(key=lambda item: (item.source, item.target))
        paths.sort(key=lambda item: (item.source, item.target, item.name))
        runtimes.sort(key=lambda item: item.name)
        spec = cls(
            instruction_services=tuple(services),
            preset=preset_name,
            representations=tuple(representations),
            native_modes=tuple(native_modes),
            casts=tuple(casts),
            paths=tuple(paths),
            runtimes=tuple(runtimes),
            clock_hz=clock_hz,
        )
        spec._validate_declarations()
        return spec

    def _validate_declarations(self) -> None:
        registry = {item.name: item for item in self.representations}
        for mode in self.native_modes:
            if mode.kind not in NATIVE_COMPUTE_KINDS:
                raise ModelingError(f"native_compute_kind_unknown:{mode.name}:{mode.kind}")
            for name in mode.operands:
                representation = registry.get(name)
                if representation is None:
                    raise ModelingError(
                        f"native_compute_representation_missing:{mode.name}:{name}")
                if not representation.supports("operand"):
                    raise ModelingError(
                        f"native_compute_operand_role_missing:{mode.name}:{name}")
            for name in mode.accumulators:
                representation = registry.get(name)
                if representation is None:
                    raise ModelingError(
                        f"native_compute_representation_missing:{mode.name}:{name}")
                if not representation.supports("accumulator"):
                    raise ModelingError(
                        f"native_compute_accumulator_role_missing:{mode.name}:{name}")
        for item in self.paths:
            if item.source not in STORAGE_DOMAINS or item.target not in STORAGE_DOMAINS:
                raise ModelingError(f"data_path_domain_unknown:{item.name}")
            if item.source == item.target:
                raise ModelingError(f"data_path_requires_distinct_domains:{item.name}")
            if not item.roles or not set(item.roles) <= REPRESENTATION_ROLES:
                raise ModelingError(f"data_path_roles_invalid:{item.name}")
            if item.sync not in PATH_SYNCS:
                raise ModelingError(f"data_path_sync_unknown:{item.name}:{item.sync}")
            for name in item.representations:
                if name not in registry:
                    raise ModelingError(
                        f"data_path_representation_missing:{item.name}:{name}")
                if not item.supports(name, registry):
                    raise ModelingError(f"data_path_representation_role_mismatch:{item.name}:{name}")
        for conversion in self.casts:
            if conversion.source not in registry or conversion.target not in registry:
                raise ModelingError(
                    f"cast_representation_missing:{conversion.source}->{conversion.target}")

    # ---- supply ------------------------------------------------------------
    def supplies(
        self, compute_units: int, resource_units: Mapping[str, int],
        physical_rates: Mapping[str, float] = _EMPTY_RATES,
    ) -> tuple[dict[str, float], dict[str, int], dict[str, str], dict[str, _ServiceModeSupply]]:
        """Device totals retain per-owner partitioning; explicit rates override."""
        rates: dict[str, float] = {}
        units: dict[str, int] = {}
        work_units: dict[str, str] = {}
        modes: dict[str, _ServiceModeSupply] = {}
        # Resource owners must exist before a mode claims to share them,
        # regardless of alphabetical key order (e.g. get_sff... sharing
        # pipe_s_issue).
        services = list(self.instruction_services)
        services.sort(key=lambda item: (item.resource.present, item.name))
        for service in services:
            count = resource_units.get(service.owner_axis, compute_units)
            rate = service.per_owner_rate
            if service.scale_with.present:
                role, reference = service.scale_with.value
                # This is an explicit transfer assumption, not a deduction from
                # PMU correlation. Divide aggregate supply by its own owners;
                # adding idle cores must not accelerate one pinned instruction.
                if role not in physical_rates:
                    raise ModelingError("instruction_service_scale_resource_missing:" + role)
                source_owners = resource_units.get(role, compute_units)
                rate *= physical_rates[role] / source_owners / reference
            if service.resource.present and service.resource.value:
                resource = service.resource.value
                # A source-owned pipe mode shares its physical queue and owner
                # capacity; it must not become a second independent resource.
                resource_count = units.get(
                    resource, resource_units.get(resource, compute_units))
                if resource_count != count:
                    raise ModelingError("instruction_service_owner_mismatch:" + service.name)
                modes[service.name] = {"resource": resource,
                                       "rate": rate * count}
            else:
                rates[service.name] = rate * count
                units[service.name] = count
            work_units[service.name] = service.unit
        return rates, units, work_units, modes

    def to_dict(self) -> JsonObject:
        """Emit the resolved declaration, not only a preset reference.

        A serialized hardware document stays self-describing and reproducible
        even if the preset registry later gains a different declaration.
        """
        result: JsonObject = {}
        if self.preset:
            result["preset"] = self.preset
        if self.clock_hz.present:
            result["clock_hz"] = self.clock_hz.value
        if self.instruction_services:
            result["instruction_services"] = {
                item.name: item.to_dict() for item in self.instruction_services}
        if self.representations:
            result["representations"] = {
                item.name: item.to_dict() for item in self.representations}
        if self.native_modes:
            result["native_compute"] = {
                item.name: item.to_dict() for item in self.native_modes}
        if self.casts:
            result["casts"] = {
                f"{item.source}->{item.target}": item.to_dict() for item in self.casts}
        if self.paths:
            result["paths"] = {item.name: item.to_dict() for item in self.paths}
        if self.runtimes:
            result["runtimes"] = {
                item.name: item.to_dict() for item in self.runtimes}
        return result

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "casts": encode(self.casts),
            "clock_hz": encode(self.clock_hz),
            "instruction_services": encode(self.instruction_services),
            "native_modes": encode(self.native_modes),
            "paths": encode(self.paths),
            "preset": encode(self.preset),
            "representations": encode(self.representations),
            "runtimes": encode(self.runtimes),
        }


def _validate_peak_formats(peaks: Mapping[str, float], modes: Sequence[NativeComputeMode]) -> None:
    matrix = tuple(mode for mode in modes if mode.kind == "matrix")
    for dtype in peaks:
        aliases = {dtype, canonical_format(dtype)}
        covered = any(alias in mode.operands for mode in matrix for alias in aliases)
        if not covered:
            raise ModelingError(f"compute_peak_without_native_compute_mode:{dtype}")


def _document(value: JsonValue, reason: str) -> JsonObject:
    if not isinstance(value, dict):
        raise ModelingError(reason)
    return value


def _array(value: JsonValue, reason: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ModelingError(reason)
    return value


def _positive_supply(value: JsonValue, reason: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ModelingError(reason)
    return value


def _parse_instruction_services(raw: JsonValue) -> list[InstructionService]:
    services = []
    for name, entry in _document(raw, "instruction_services_mapping_required").items():
        item = _document(entry, f"instruction_service_mapping_required:{name}")
        has_rate, has_interval = "per_owner_rate" in item, "issue_ns" in item
        has_cycles = "cycles_per_unit" in item
        if sum((has_rate, has_interval, has_cycles)) != 1:
            raise ModelingError("instruction_service_requires_rate_or_interval:" + name)
        value = _positive_supply(
            item["per_owner_rate"] if has_rate else item["cycles_per_unit" if has_cycles else "issue_ns"],
            "instruction_service_nonpositive_supply:" + name,
        )
        reason = "instruction_service_requires_unit_and_owner:" + name
        unit, axis = _text(item["unit"], reason), _text(item["owner_axis"], reason)
        clock: Slot[float] = EMPTY_SLOT
        cycles: Slot[float] = EMPTY_SLOT
        if has_cycles:
            clock = Slot.of(_positive_supply(item.get("clock_hz", JsonNull.NULL),
                                             "instruction_service_requires_positive_clock:" + name))
            cycles = Slot.of(float(value))
        raw_scale = item.get("scale_with", JsonNull.NULL)
        scale: Slot[tuple[str, float]] = EMPTY_SLOT
        if raw_scale is not JsonNull.NULL:
            scale_spec = _document(raw_scale, f"instruction_service_scale_invalid:{name}")
            reference = _positive_supply(scale_spec["reference_per_owner_rate"],
                                         "instruction_service_invalid_reference_supply:" + name)
            scale = Slot.of((_text(scale_spec["resource"], f"instruction_service_scale_resource_invalid:{name}"),
                             float(reference)))
        raw_resource = item.get("resource", JsonNull.NULL)
        resource = (Slot.of(_text(raw_resource, f"instruction_service_resource_invalid:{name}", allow_empty=True))
                    if raw_resource is not JsonNull.NULL else EMPTY_SLOT)
        services.append(InstructionService(
            name, unit, axis, float(value) if has_rate else clock.value_or(1e9) / value,
            item.get("provenance", {}), scale, resource, clock, cycles,
        ))
    return services


def _parse_representations(raw: JsonValue) -> list[RepresentationCapability]:
    result: list[RepresentationCapability] = []
    for name, entry in _document(raw, "representations_mapping_required").items():
        item = _document(entry, f"representation_mapping_required:{name}")
        roles = tuple(sorted(set(str(role) for role in _array(item.get("roles", []), f"roles_array_required:{name}"))))
        if not roles or not set(roles) <= REPRESENTATION_ROLES:
            raise ModelingError(f"representation_roles_invalid:{name}")
        result.append(RepresentationCapability(
            canonical_format(name),
            _positive_int(item.get("bits", JsonNull.NULL), f"representation_bits_invalid:{name}"),
            roles,
            _positive_int(item.get("alignment_bytes", 1),
                          f"representation_alignment_invalid:{name}"),
            deepcopy(item.get("provenance", {})),
        ))
    return result


def _parse_native_modes(raw: JsonValue) -> list[NativeComputeMode]:
    result: list[NativeComputeMode] = []
    for name, entry in _document(raw, "native_compute_mapping_required").items():
        item = _document(entry, f"native_compute_mapping_required:{name}")
        kind = _text(item.get("kind", JsonNull.NULL), f"native_compute_kind_invalid:{name}")
        operands = tuple(sorted({canonical_format(value)
                                 for value in _array(item.get("operands", []), f"operands_array_required:{name}")}))
        accumulators = tuple(sorted({canonical_format(value)
                                     for value in _array(item.get("accumulators", []), f"accumulators_array_required:{name}")}))
        if not operands:
            raise ModelingError(f"native_compute_operands_required:{name}")
        result.append(NativeComputeMode(
            name, kind, operands,
            _text(item.get("unit", JsonNull.NULL), f"native_compute_unit_invalid:{name}"),
            accumulators,
            tuple(sorted(set(str(value) for value in _array(item.get("implementations", []), f"implementations_array_required:{name}")))),
            deepcopy(item.get("provenance", {})),
        ))
    return result


def _parse_casts(raw: JsonValue) -> list[CastCapability]:
    result: list[CastCapability] = []
    for name, entry in _document(raw, "casts_mapping_required").items():
        item = _document(entry, f"cast_mapping_required:{name}")
        source = canonical_format(item.get("source", ""))
        target = canonical_format(item.get("target", ""))
        if not source or not target or source == target:
            raise ModelingError(f"cast_requires_distinct_representations:{name}")
        result.append(CastCapability(
            source, target,
            _text(item.get("implementation", ""),
                  f"cast_implementation_invalid:{name}", allow_empty=True),
            bool(item.get("lossless", False)),
            deepcopy(item.get("provenance", {})),
        ))
    return result


def _parse_paths(raw: JsonValue) -> list[DataPath]:
    result: list[DataPath] = []
    for name, entry in _document(raw, "paths_mapping_required").items():
        item = _document(entry, f"path_mapping_required:{name}")
        roles = tuple(sorted(set(str(role) for role in _array(item.get("roles", ["storage", "transfer"]),
                                   f"roles_array_required:{name}"))))
        result.append(DataPath(
            name,
            _text(item.get("source", JsonNull.NULL), f"path_source_invalid:{name}"),
            _text(item.get("target", JsonNull.NULL), f"path_target_invalid:{name}"),
            roles,
            _text(item.get("unit", ""), f"path_unit_invalid:{name}", allow_empty=True),
            _text(item.get("executor", ""), f"path_executor_invalid:{name}",
                  allow_empty=True),
            tuple(sorted(set(str(value) for value in _array(item.get("reach", []), f"reach_array_required:{name}")))),
            _text(item.get("buffer", ""), f"path_buffer_invalid:{name}", allow_empty=True),
            str(item.get("sync", "pipe")),
            _positive_int(item.get("alignment_bytes", 1),
                          f"path_alignment_invalid:{name}"),
            tuple(sorted({canonical_format(value)
                          for value in _array(item.get("representations", []), f"representations_array_required:{name}")})),
            deepcopy(item.get("provenance", {})),
        ))
    return result


def _parse_runtimes(raw: JsonValue) -> list[RuntimeCapability]:
    result: list[RuntimeCapability] = []
    for name, entry in _document(raw, "runtimes_mapping_required").items():
        item = _document(entry, f"runtime_mapping_required:{name}")
        conditions = _document(item.get("conditions", {}), f"runtime_conditions_invalid:{name}")
        result.append(RuntimeCapability(
            _text(item.get("name", name), f"runtime_name_invalid:{name}"),
            _text(item.get("version", JsonNull.NULL), f"runtime_version_invalid:{name}"),
            tuple(sorted(set(str(value) for value in _array(item.get("provides", []), f"provides_array_required:{name}")))),
            tuple(sorted((str(key), str(value))
                         for key, value in conditions.items())),
            deepcopy(item.get("provenance", {})),
        ))
    return result


__all__ = [
    "CAPABILITY_PRESETS",
    "NATIVE_COMPUTE_KINDS",
    "PATH_SYNCS",
    "REPRESENTATION_ROLES",
    "STORAGE_DOMAINS",
    "CastCapability",
    "ComputeArchSpec",
    "DataPath",
    "InstructionService",
    "NativeComputeMode",
    "RepresentationCapability",
    "RuntimeCapability",
]
